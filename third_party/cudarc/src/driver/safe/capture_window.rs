//! Allocation and host copies while a stream is capturing a CUDA graph.
//!
//! This module is a local addition; see `UPSTREAM.md` at the crate root.
//!
//! While a stream captures, its launches are recorded and run later, when
//! the graph is launched. Three ordinary operations are wrong in that
//! window:
//!
//! - `cuMemFreeAsync` of memory allocated before the capture invalidates the
//!   capture;
//! - `cuMemAllocAsync` creates graph-owned memory with its own lifetime
//!   rules;
//! - an asynchronous host-to-device copy records the host pointer and reads
//!   it at launch, after the caller's buffer may be gone.
//!
//! A capture window, opened on the capturing thread with [`begin`], changes
//! what the stream's safe wrappers do until [`end`]:
//!
//! - [`CudaStream::alloc`](super::CudaStream::alloc) takes memory from a
//!   process-wide pool of `cuMemAlloc` blocks instead of the stream;
//! - dropping a [`CudaSlice`](super::CudaSlice) holds the memory until
//!   [`end`], so nothing recorded in the graph can lose its buffer and no
//!   buffer is reused inside the window;
//! - a host upload (`clone_htod`, `memcpy_stod`) completes before the call
//!   returns, on a separate non-blocking stream (a synchronous copy would
//!   make the default stream wait on the capturing one, which the driver
//!   rejects), into a block that no pending work can touch; any other
//!   host-to-device copy, and every device-to-host copy, is an error.
//!
//! [`end`] must be called after the window's last graph has been launched
//! (or the capture abandoned). Pool blocks then return to the pool and other
//! memory is freed on the stream, ordered after the launch.
//!
//! A window may hold several captures in a row, each launched before the
//! next begins, so earlier work may still be running while later launches
//! are recorded. The pool therefore keeps released blocks apart from idle
//! ones: a block released since the stream was last known to be idle may
//! still be in use by work that has been launched but has not run. Recorded
//! launches may reuse such a block, because the stream runs them after that
//! work. A host upload runs at once, so it only takes a block that was
//! released before the stream was last idle, or a new one.
//! [`mark_idle`] tells the pool the stream has no work pending.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;
use std::thread::ThreadId;

use crate::driver::{result, sys};

use super::{CudaStream, DriverError};

/// Smallest pool block.
const MIN_BLOCK_BYTES: usize = 256;
/// Largest request served from the pool outside a window. A decode step
/// allocates hundreds of buffers of a few megabytes at most, and the stream
/// allocator costs about a microsecond for each allocation and free.
const DIRECT_POOL_MAX_BYTES: usize = 4 << 20;
/// Blocks above this size are rounded to a multiple of it, not doubled.
const LARGE_BLOCK_BYTES: usize = 2 << 20;

/// Pool and capture-window key. Including the CUDA context isolates sentinel
/// handles (`0x0` default stream, `0x2` per-thread stream) across contexts.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct StreamKey {
    ctx: usize,
    stream: usize,
}

fn stream_key(ctx: sys::CUcontext, stream: sys::CUstream) -> StreamKey {
    StreamKey {
        ctx: ctx as usize,
        stream: stream as usize,
    }
}

struct Window {
    /// Thread that opened this capture window.
    owner: ThreadId,
    /// Memory dropped during the window: pointer and whether the pool owns it.
    held: Vec<(sys::CUdeviceptr, bool)>,
    /// The most recent upload allocation, the only valid target of a one-shot
    /// host copy.
    last_upload: Option<sys::CUdeviceptr>,
}

#[derive(Default)]
struct Pool {
    /// Blocks no pending work can touch, by (stream key, block size).
    free: HashMap<(StreamKey, usize), Vec<sys::CUdeviceptr>>,
    /// Blocks released since the stream was last idle, by (stream key, block
    /// size). Work already launched may still read or write them.
    released: HashMap<(StreamKey, usize), Vec<sys::CUdeviceptr>>,
    /// Every block the pool owns, with its stream key and size.
    owned: HashMap<sys::CUdeviceptr, (StreamKey, usize)>,
    /// Open capture windows keyed by (context, stream) so cross-thread slice
    /// drops and idle-pool trims observe active captures.
    windows: HashMap<StreamKey, Window>,
}

impl Pool {
    fn open_window(&mut self, key: StreamKey, owner: ThreadId) -> Result<(), DriverError> {
        if self.windows.contains_key(&key)
            || self.windows.values().any(|window| window.owner == owner)
        {
            return Err(DriverError(sys::cudaError_enum::CUDA_ERROR_ILLEGAL_STATE));
        }
        self.windows.insert(
            key,
            Window {
                owner,
                held: Vec::new(),
                last_upload: None,
            },
        );
        Ok(())
    }

    fn is_open_on_thread(&self, key: StreamKey, owner: ThreadId) -> bool {
        self.windows
            .get(&key)
            .is_some_and(|window| window.owner == owner)
    }

    /// Close `(key, owner)`'s capture window, return pooled held blocks to
    /// `released`, and return any non-pooled held blocks for the caller to free.
    fn close_window(&mut self, key: StreamKey, owner: ThreadId) -> Option<Vec<sys::CUdeviceptr>> {
        if !self.is_open_on_thread(key, owner) {
            return None;
        }
        let window = self.windows.remove(&key)?;
        let mut non_pooled = Vec::new();
        for (pointer, pooled) in window.held {
            if pooled {
                if let Some(owned_key) = self.owned.get(&pointer).copied() {
                    self.released.entry(owned_key).or_default().push(pointer);
                }
            } else {
                non_pooled.push(pointer);
            }
        }
        Some(non_pooled)
    }

    fn mark_idle_key(&mut self, owner: StreamKey) {
        let keys = self
            .released
            .keys()
            .filter(|(stream, _)| *stream == owner)
            .copied()
            .collect::<Vec<_>>();
        for key in keys {
            if let Some(mut blocks) = self.released.remove(&key) {
                self.free.entry(key).or_default().append(&mut blocks);
            }
        }
    }

    /// Remove all blocks owned by `owner` (called when an owned `CudaStream` is
    /// being destroyed). Returns `(owned_blocks, orphaned_non_pooled_blocks)`.
    fn drain_dropped_stream(
        &mut self,
        owner: StreamKey,
    ) -> (Vec<sys::CUdeviceptr>, Vec<sys::CUdeviceptr>) {
        let mut orphaned_non_pooled = Vec::new();
        if let Some(window) = self.windows.remove(&owner) {
            for (pointer, pooled) in window.held {
                if !pooled {
                    orphaned_non_pooled.push(pointer);
                }
            }
        }
        self.free.retain(|(stream, _), _| *stream != owner);
        self.released.retain(|(stream, _), _| *stream != owner);
        let blocks = self
            .owned
            .iter()
            .filter(|(_, (stream, _))| *stream == owner)
            .map(|(pointer, _)| *pointer)
            .collect::<Vec<_>>();
        for pointer in &blocks {
            self.owned.remove(pointer);
        }
        (blocks, orphaned_non_pooled)
    }

    /// Drain idle (`free` and `released`) blocks for `owner`, skipping when any
    /// capture window is open on `owner`.
    fn drain_idle_for_stream(&mut self, owner: StreamKey) -> (Vec<sys::CUdeviceptr>, bool) {
        if self.windows.contains_key(&owner) {
            return (Vec::new(), false);
        }
        let mut drained = Vec::new();
        let mut had_released = false;
        let released_keys = self
            .released
            .keys()
            .filter(|(stream, _)| *stream == owner)
            .copied()
            .collect::<Vec<_>>();
        for key in released_keys {
            if let Some(mut list) = self.released.remove(&key) {
                if !list.is_empty() {
                    had_released = true;
                    drained.append(&mut list);
                }
            }
        }
        let free_keys = self
            .free
            .keys()
            .filter(|(stream, _)| *stream == owner)
            .copied()
            .collect::<Vec<_>>();
        for key in free_keys {
            if let Some(mut list) = self.free.remove(&key) {
                drained.append(&mut list);
            }
        }
        for pointer in &drained {
            self.owned.remove(pointer);
        }
        (drained, had_released)
    }

    /// Drain idle (`free` and `released`) blocks for every stream belonging to
    /// `ctx`, leaving any checked-out blocks (for another handle to the same
    /// primary context) untouched. Returns `None` if an active capture window
    /// exists on `ctx`.
    fn drain_context_idle(
        &mut self,
        ctx: usize,
    ) -> Option<(Vec<sys::CUdeviceptr>, bool, HashSet<StreamKey>)> {
        if self.windows.keys().any(|key| key.ctx == ctx) {
            return None;
        }
        let mut drained = Vec::new();
        let mut had_released = false;
        let released_keys = self
            .released
            .keys()
            .filter(|(stream, _)| stream.ctx == ctx)
            .copied()
            .collect::<Vec<_>>();
        for key in released_keys {
            if let Some(mut list) = self.released.remove(&key) {
                if !list.is_empty() {
                    had_released = true;
                    drained.append(&mut list);
                }
            }
        }
        let free_keys = self
            .free
            .keys()
            .filter(|(stream, _)| stream.ctx == ctx)
            .copied()
            .collect::<Vec<_>>();
        for key in free_keys {
            if let Some(mut list) = self.free.remove(&key) {
                drained.append(&mut list);
            }
        }
        for pointer in &drained {
            self.owned.remove(pointer);
        }
        let live_streams = self
            .owned
            .values()
            .filter(|(stream, _)| stream.ctx == ctx)
            .map(|(stream, _)| *stream)
            .collect::<HashSet<_>>();
        Some((drained, had_released, live_streams))
    }

    fn try_reuse_block(
        &mut self,
        owner: StreamKey,
        size: usize,
        upload: bool,
        caller: ThreadId,
    ) -> Option<Option<sys::CUdeviceptr>> {
        let window_open = self.windows.contains_key(&owner);
        if !window_open && (upload || size > DIRECT_POOL_MAX_BYTES) {
            return None;
        }
        let key = (owner, size);
        let released = if upload {
            None
        } else {
            self.released.get_mut(&key).and_then(Vec::pop)
        };
        let reused = released.or_else(|| self.free.get_mut(&key).and_then(Vec::pop));
        if let (Some(pointer), true) = (reused, upload) {
            if let Some(window) = self.windows.get_mut(&owner) {
                if window.owner == caller {
                    window.last_upload = Some(pointer);
                }
            }
        }
        Some(reused)
    }

    fn record_new_block(
        &mut self,
        owner: StreamKey,
        size: usize,
        pointer: sys::CUdeviceptr,
        upload: bool,
        caller: ThreadId,
    ) {
        self.owned.insert(pointer, (owner, size));
        if upload {
            if let Some(window) = self.windows.get_mut(&owner) {
                if window.owner == caller {
                    window.last_upload = Some(pointer);
                }
            }
        }
    }

    fn release_block(&mut self, owner: StreamKey, pointer: sys::CUdeviceptr) -> bool {
        let pooled = self.owned.get(&pointer).copied();
        if let Some(window) = self.windows.get_mut(&owner) {
            if window.last_upload == Some(pointer) {
                window.last_upload = None;
            }
            window.held.push((pointer, pooled.is_some()));
            return true;
        }
        match pooled {
            Some(owned_key) => {
                self.released.entry(owned_key).or_default().push(pointer);
                true
            }
            None => false,
        }
    }

    fn take_host_copy_allowed(
        &mut self,
        owner: StreamKey,
        pointer: sys::CUdeviceptr,
        caller: ThreadId,
    ) -> Option<bool> {
        self.windows.get_mut(&owner).map(|window| {
            if window.owner == caller && window.last_upload == Some(pointer) {
                window.last_upload = None;
                true
            } else {
                false
            }
        })
    }
}

static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// One non-blocking helper stream per (context, capturing stream), for host copies.
static COPY_STREAMS: Mutex<Option<HashMap<StreamKey, usize>>> = Mutex::new(None);

fn copy_stream(ctx: sys::CUcontext, stream: sys::CUstream) -> Result<sys::CUstream, DriverError> {
    let key = stream_key(ctx, stream);
    let mut streams = COPY_STREAMS
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let streams = streams.get_or_insert_with(HashMap::new);
    if let Some(copy) = streams.get(&key) {
        return Ok(*copy as sys::CUstream);
    }
    let copy = result::stream::create(result::stream::StreamKind::NonBlocking)?;
    streams.insert(key, copy as usize);
    Ok(copy)
}

/// Copy `src` to `dst` and wait for it, without involving `stream`.
///
/// # Safety
/// `dst` must be valid for `src.len()` values of `T`, and nothing may be
/// using it.
pub(crate) unsafe fn copy_from_host<T>(
    ctx: sys::CUcontext,
    stream: sys::CUstream,
    dst: sys::CUdeviceptr,
    src: &[T],
) -> Result<(), DriverError> {
    let copy = copy_stream(ctx, stream)?;
    result::memcpy_htod_async(dst, src, copy)?;
    result::stream::synchronize(copy)
}

thread_local! {
    /// The block this thread last allocated for a host upload outside a
    /// window.
    static UPLOAD_BLOCK: std::cell::Cell<sys::CUdeviceptr> = const { std::cell::Cell::new(0) };
}

/// Note a block allocated outside a window for the host upload that
/// follows. It came from the stream allocator, not the pool.
pub(crate) fn note_upload(pointer: sys::CUdeviceptr) {
    UPLOAD_BLOCK.with(|block| block.set(pointer));
}

/// Whether `pointer` is the block this thread just allocated for a host
/// upload. Any other destination of a host copy may be a pool block that
/// launched work still uses, and the caller must drain the stream first.
pub(crate) fn take_upload(pointer: sys::CUdeviceptr) -> bool {
    UPLOAD_BLOCK.with(|block| block.replace(0) == pointer && pointer != 0)
}

fn block_bytes(bytes: usize) -> usize {
    let bytes = bytes.max(MIN_BLOCK_BYTES);
    if bytes <= LARGE_BLOCK_BYTES {
        bytes.next_power_of_two()
    } else {
        bytes.div_ceil(LARGE_BLOCK_BYTES) * LARGE_BLOCK_BYTES
    }
}

fn with_pool<R>(f: impl FnOnce(&mut Pool) -> R) -> R {
    let mut pool = POOL.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    f(pool.get_or_insert_with(Pool::default))
}

/// Open a capture window for `stream` on this thread. Call before
/// `begin_capture`.
pub fn begin(stream: &CudaStream) -> Result<(), DriverError> {
    let key = stream_key(stream.ctx.cu_ctx, stream.cu_stream);
    let owner = std::thread::current().id();
    with_pool(|pool| pool.open_window(key, owner))
}

/// Close this thread's capture window and release what it held. Call after
/// the captured graph has been launched or the capture has been abandoned.
pub fn end(stream: &CudaStream) -> Result<(), DriverError> {
    let key = stream_key(stream.ctx.cu_ctx, stream.cu_stream);
    let owner = std::thread::current().id();
    if !with_pool(|pool| pool.is_open_on_thread(key, owner)) {
        return Ok(());
    }
    stream.ctx.bind_to_thread()?;
    let Some(non_pooled) = with_pool(|pool| pool.close_window(key, owner)) else {
        return Ok(());
    };
    if non_pooled.is_empty() {
        return Ok(());
    }
    let mut first_error = None;
    if stream.ctx.has_async_alloc {
        for pointer in non_pooled {
            if let Err(error) = unsafe { result::free_async(pointer, stream.cu_stream) } {
                first_error.get_or_insert(error);
            }
        }
    } else {
        if let Err(error) = unsafe { result::stream::synchronize(stream.cu_stream) } {
            first_error.get_or_insert(error);
        }
        for pointer in non_pooled {
            if let Err(error) = unsafe { result::free_sync(pointer) } {
                first_error.get_or_insert(error);
            }
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// Whether this thread has a window open for `stream`.
pub fn is_open(stream: sys::CUstream) -> bool {
    let owner = std::thread::current().id();
    let raw = stream as usize;
    with_pool(|pool| {
        pool.windows
            .iter()
            .any(|(key, window)| key.stream == raw && window.owner == owner)
    })
}

/// Whether any thread currently has a capture window open for `(ctx, stream)`.
pub(crate) fn is_open_for(ctx: sys::CUcontext, stream: sys::CUstream) -> bool {
    let key = stream_key(ctx, stream);
    with_pool(|pool| pool.windows.contains_key(&key))
}

/// Tell the pool that `stream` has no work pending: every block released so
/// far is idle and may take a host upload.
pub fn mark_idle(stream: &CudaStream) {
    let key = stream_key(stream.ctx.cu_ctx, stream.cu_stream);
    with_pool(|pool| pool.mark_idle_key(key));
}

/// Return a stream's pool blocks to the driver. Called when an owned stream is
/// dropped, before it is destroyed: by then every slice allocated on it is
/// gone, so all of its blocks are in the pool. The stream is drained first,
/// because work it still has pending may write to them. Without this a new
/// stream that is given the same handle would inherit blocks that the old
/// stream's work can still touch.
pub(crate) fn stream_dropped(
    ctx: sys::CUcontext,
    stream: sys::CUstream,
) -> Result<(), DriverError> {
    let key = stream_key(ctx, stream);
    let (blocks, orphaned_non_pooled) = with_pool(|pool| pool.drain_dropped_stream(key));
    let mut first_error = None;
    if !blocks.is_empty() || !orphaned_non_pooled.is_empty() {
        let drained = unsafe { result::stream::synchronize(stream) };
        first_error = drained.err();
        for pointer in blocks.into_iter().chain(orphaned_non_pooled) {
            if let Err(error) = unsafe { result::free_sync(pointer) } {
                first_error.get_or_insert(error);
            }
        }
    }
    let copy = {
        let mut streams = COPY_STREAMS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        streams
            .as_mut()
            .and_then(|map| map.remove(&key))
            .map(|raw| raw as sys::CUstream)
    };
    if let Some(copy) = copy {
        if let Err(error) = unsafe { result::stream::synchronize(copy) } {
            first_error.get_or_insert(error);
        }
        if let Err(error) = unsafe { result::stream::destroy(copy) } {
            first_error.get_or_insert(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// Return idle pool blocks and helper copy streams owned by non-owned streams
/// (default, per-thread, or borrowed) in `ctx` when a `CudaContext` drops.
/// The caller must have `ctx` bound to the current thread.
pub(crate) fn context_dropped(ctx: sys::CUcontext) -> Result<(), DriverError> {
    let ctx_addr = ctx as usize;
    let Some((blocks, had_released, live_streams)) =
        with_pool(|pool| pool.drain_context_idle(ctx_addr))
    else {
        return Ok(());
    };
    let copy_streams = {
        let mut streams = COPY_STREAMS
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match streams.as_mut() {
            Some(map) => {
                let keys = map
                    .keys()
                    .filter(|key| key.ctx == ctx_addr && !live_streams.contains(key))
                    .copied()
                    .collect::<Vec<_>>();
                keys.into_iter()
                    .filter_map(|key| map.remove(&key).map(|raw| raw as sys::CUstream))
                    .collect::<Vec<_>>()
            }
            None => Vec::new(),
        }
    };
    let mut first_error = None;
    if !blocks.is_empty() {
        if had_released {
            if let Err(error) = result::ctx::synchronize() {
                first_error.get_or_insert(error);
            }
        }
        for pointer in blocks {
            if let Err(error) = unsafe { result::free_sync(pointer) } {
                first_error.get_or_insert(error);
            }
        }
    }
    for copy in copy_streams {
        if let Err(error) = unsafe { result::stream::synchronize(copy) } {
            first_error.get_or_insert(error);
        }
        if let Err(error) = unsafe { result::stream::destroy(copy) } {
            first_error.get_or_insert(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// Return idle pool blocks owned by `stream` to the CUDA driver while no
/// capture window is open. Synchronizes `stream` if any blocks were released
/// since the last idle boundary before freeing them.
pub fn trim_idle_pool(stream: &CudaStream) -> Result<(), DriverError> {
    let key = stream_key(stream.ctx.cu_ctx, stream.cu_stream);
    if with_pool(|pool| pool.windows.contains_key(&key)) {
        return Ok(());
    }
    stream.ctx.bind_to_thread()?;
    let (blocks, had_released) = with_pool(|pool| pool.drain_idle_for_stream(key));
    if blocks.is_empty() {
        return Ok(());
    }
    let mut first_error = if had_released {
        unsafe { result::stream::synchronize(stream.cu_stream) }.err()
    } else {
        None
    };
    for pointer in blocks {
        if let Err(error) = unsafe { result::free_sync(pointer) } {
            first_error.get_or_insert(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// Bytes of device memory the pool owns.
pub fn pool_bytes() -> usize {
    with_pool(|pool| pool.owned.values().map(|(_, bytes)| *bytes).sum())
}

/// Allocation from the pool, or `None` when the caller should use the
/// stream allocator.
///
/// With a window open for the stream every request is served. An `upload`
/// block will be written at once by a host copy, so it must be idle; other
/// blocks are only touched by recorded launches.
///
/// Without a window, small requests that are not uploads are served: a
/// released block is reused at once, which is sound because launches on a
/// stream run in the order issued. Uploads keep the stream allocator. With
/// several streams active, uploads into pool blocks were corrupted in
/// about one parallel test run in ten, also into blocks no pending work
/// used; the cause was not found, and with uploads left alone sixty runs
/// were clean.
pub(crate) fn alloc(
    ctx: sys::CUcontext,
    stream: sys::CUstream,
    bytes: usize,
    upload: bool,
) -> Option<Result<sys::CUdeviceptr, DriverError>> {
    let owner = stream_key(ctx, stream);
    let caller = std::thread::current().id();
    let size = block_bytes(bytes);
    let reused = with_pool(|pool| {
        if !pool.windows.contains_key(&owner) && (upload || bytes > DIRECT_POOL_MAX_BYTES) {
            return None;
        }
        pool.try_reuse_block(owner, size, upload, caller)
    })?;
    let pointer = match reused {
        Some(pointer) => Ok(pointer),
        None => unsafe { result::malloc_sync(size) }.inspect(|pointer| {
            with_pool(|pool| pool.record_new_block(owner, size, *pointer, upload, caller));
        }),
    };
    Some(pointer)
}

/// Take over the release of `pointer`. Returns `false` when the caller
/// should free it the usual way.
pub(crate) fn release(
    ctx: sys::CUcontext,
    stream: sys::CUstream,
    pointer: sys::CUdeviceptr,
) -> bool {
    let key = stream_key(ctx, stream);
    with_pool(|pool| pool.release_block(key, pointer))
}

/// Whether a host copy into `pointer` may run at once in the window: it must
/// be the window's most recent upload allocation, which is idle and which no
/// recorded launch uses yet. Consumes the one-shot upload token when approved.
/// Returns `None` when `(ctx, stream)` has no open window.
pub(crate) fn host_copy_allowed(
    ctx: sys::CUcontext,
    stream: sys::CUstream,
    pointer: sys::CUdeviceptr,
) -> Option<bool> {
    let key = stream_key(ctx, stream);
    let caller = std::thread::current().id();
    with_pool(|pool| pool.take_host_copy_allowed(key, pointer, caller))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(ctx: usize, stream: usize) -> StreamKey {
        StreamKey { ctx, stream }
    }

    #[test]
    fn isolates_default_and_per_thread_streams_across_contexts() {
        let mut pool = Pool::default();
        let caller = std::thread::current().id();
        let gpu0_default = key(0x1000, 0x0);
        let gpu1_default = key(0x2000, 0x0);
        let gpu0_per_thread = key(0x1000, 0x2);

        pool.record_new_block(gpu0_default, 256, 0xA000, false, caller);
        pool.record_new_block(gpu0_per_thread, 256, 0xA100, false, caller);
        assert!(pool.release_block(gpu0_default, 0xA000));
        assert!(pool.release_block(gpu0_per_thread, 0xA100));

        // GPU 1 on default stream (0x0) must never reuse GPU 0's block.
        assert_eq!(pool.try_reuse_block(gpu1_default, 256, false, caller), Some(None));
        // GPU 0 on default stream (0x0) reuses its own block.
        assert_eq!(
            pool.try_reuse_block(gpu0_default, 256, false, caller),
            Some(Some(0xA000))
        );

        // Draining GPU 0 context must not disturb GPU 1.
        pool.record_new_block(gpu1_default, 256, 0xB000, false, caller);
        assert!(pool.release_block(gpu1_default, 0xB000));
        assert!(pool.release_block(gpu0_default, 0xA000));
        let (drained, had_released, live) = pool.drain_context_idle(0x1000).unwrap();
        assert!(had_released);
        assert!(live.is_empty());
        assert_eq!(drained.len(), 2);
        assert!(drained.contains(&0xA000));
        assert!(drained.contains(&0xA100));
        assert_eq!(
            pool.try_reuse_block(gpu1_default, 256, false, caller),
            Some(Some(0xB000))
        );
    }

    #[test]
    fn host_copy_allowed_is_one_shot_and_owner_scoped() {
        let mut pool = Pool::default();
        let owner = std::thread::current().id();
        let stream = key(0x1000, 0x10);
        pool.open_window(stream, owner).unwrap();
        pool.record_new_block(stream, 256, 0xC000, true, owner);

        // First copy into the upload block is allowed and consumes last_upload.
        assert_eq!(pool.take_host_copy_allowed(stream, 0xC000, owner), Some(true));
        // Second copy into the same block is rejected to prevent racing with launched segments.
        assert_eq!(pool.take_host_copy_allowed(stream, 0xC000, owner), Some(false));

        // Another thread cannot approve a copy even before consumption.
        pool.record_new_block(stream, 256, 0xC100, true, owner);
        let other = std::thread::spawn(|| std::thread::current().id())
            .join()
            .unwrap();
        assert_eq!(pool.take_host_copy_allowed(stream, 0xC100, other), Some(false));
        assert_eq!(pool.take_host_copy_allowed(stream, 0xC100, owner), Some(true));
    }

    #[test]
    fn cross_thread_release_and_trim_respect_active_window() {
        let mut pool = Pool::default();
        let owner = std::thread::current().id();
        let stream = key(0x1000, 0x20);

        pool.record_new_block(stream, 256, 0xD000, false, owner);
        pool.record_new_block(stream, 256, 0xD100, false, owner);
        assert!(pool.release_block(stream, 0xD100));

        pool.open_window(stream, owner).unwrap();

        // Cross-thread trim must see the open window and drain nothing.
        let (drained, had_released) = pool.drain_idle_for_stream(stream);
        assert!(drained.is_empty());
        assert!(!had_released);

        // Dropping a pooled and a non-pooled slice from any thread defers both.
        assert!(pool.release_block(stream, 0xD000));
        assert!(pool.release_block(stream, 0xE000));

        // 0xD000 must NOT be reusable while the capture window is open (0xD100 was already released before).
        assert_eq!(pool.try_reuse_block(stream, 256, false, owner), Some(Some(0xD100)));
        assert_eq!(pool.try_reuse_block(stream, 256, false, owner), Some(None));

        // Closing the window moves 0xD000 to released and yields non-pooled 0xE000.
        let non_pooled = pool.close_window(stream, owner).unwrap();
        assert_eq!(non_pooled, vec![0xE000]);
        assert_eq!(pool.try_reuse_block(stream, 256, false, owner), Some(Some(0xD000)));
    }

    #[test]
    fn context_drop_preserves_live_blocks_for_shared_primary_context() {
        let mut pool = Pool::default();
        let owner = std::thread::current().id();
        let default_stream = key(0x1000, 0x0);

        pool.record_new_block(default_stream, 256, 0xF000, false, owner);
        pool.record_new_block(default_stream, 256, 0xF100, false, owner);
        // Only 0xF000 is released; 0xF100 is still live in another handle.
        assert!(pool.release_block(default_stream, 0xF000));

        let (drained, had_released, live) = pool.drain_context_idle(0x1000).unwrap();
        assert_eq!(drained, vec![0xF000]);
        assert!(had_released);
        assert!(live.contains(&default_stream));
        assert!(pool.owned.contains_key(&0xF100));
        assert!(!pool.owned.contains_key(&0xF000));

        // When another handle to the same primary context has an active capture
        // window, context drop defers cleanup so it never calls cuCtxSynchronize
        // mid-capture.
        let other_stream = key(0x1000, 0x30);
        pool.open_window(other_stream, owner).unwrap();
        assert!(pool.drain_context_idle(0x1000).is_none());

        // Dropping the current upload block clears last_upload.
        pool.record_new_block(other_stream, 256, 0xF200, true, owner);
        assert!(pool.release_block(other_stream, 0xF200));
        assert_eq!(pool.take_host_copy_allowed(other_stream, 0xF200, owner), Some(false));
    }
}

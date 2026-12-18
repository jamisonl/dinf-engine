use super::{Buffer, CommandQueue, Device};
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{
    MTLAllocation, MTLCommandQueue as _, MTLDevice as _, MTLResidencySet, MTLResidencySetDescriptor,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Minimum size for batch-registered buffers (`insert_batch`) to be placed in
/// the dedicated static `MTLResidencySet` once both internal sets have been
/// attached to a queue via [`ResidencySet::attach_to_queue`]. Long-lived single
/// or batched weights can also be placed there explicitly via
/// [`ResidencySet::insert_static`] and [`ResidencySet::insert_static_batch`].
/// Single transient buffers inserted via [`ResidencySet::insert`] always stay
/// in the dynamic set so dropping large activations/KV/scratch never forces a
/// synchronous commit over multi-GiB static weights.
const STATIC_BATCH_MIN_BYTES: usize = 1024 * 1024;

static NEXT_RESIDENCY_SET_ID: AtomicU64 = AtomicU64::new(1);

/// Keeps Metal buffers resident in GPU memory, removing the need for `useResource` calls.
///
/// Attach the set to a command queue once via [`ResidencySet::attach_to_queue`]
/// (or iterate [`ResidencySet::raw_sets`] and pass each to
/// `MTLCommandQueue::addResidencySet`). Then register buffers at allocation
/// time and unregister at free time.
#[derive(Clone)]
pub struct ResidencySet {
    raw: Option<Arc<ResidencyState>>,
    static_raw: Option<Arc<ResidencyState>>,
}

#[derive(Debug)]
pub(crate) struct ResidencyState {
    /// Shared identity for both internal sets (`raw` and `static_raw`) owned by
    /// one logical `ResidencySet`, preventing double registration across them.
    owner_id: u64,
    raw: Retained<ProtocolObject<dyn MTLResidencySet>>,
    // Metal residency set methods do not support concurrent calls.
    lock: Mutex<()>,
    attached: AtomicBool,
    deferred: AtomicBool,
    dirty: AtomicBool,
}

unsafe impl Send for ResidencyState {}
unsafe impl Sync for ResidencyState {}

impl ResidencyState {
    pub(crate) fn same_logical_set(&self, other: &Self) -> bool {
        self.owner_id == other.owner_id
    }

    pub(crate) fn remove(&self, allocation: &ProtocolObject<dyn MTLAllocation>) {
        let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
        self.raw.removeAllocation(allocation);
        self.dirty.store(false, Ordering::Release);
        self.raw.commit();
    }

    pub(crate) fn commit_if_dirty(&self) {
        if self.dirty.load(Ordering::Acquire) {
            let _guard = self.lock.lock().unwrap_or_else(|error| error.into_inner());
            if self.dirty.swap(false, Ordering::AcqRel) {
                self.raw.commit();
            }
        }
    }
}

unsafe impl Send for ResidencySet {}
unsafe impl Sync for ResidencySet {}

impl ResidencySet {
    fn new_state(device: &Device, owner_id: u64) -> Option<Arc<ResidencyState>> {
        let descriptor = MTLResidencySetDescriptor::new();
        let raw = device
            .as_ref()
            .newResidencySetWithDescriptor_error(&descriptor)
            .ok()
            .inspect(|set| set.requestResidency())?;
        Some(Arc::new(ResidencyState {
            owner_id,
            raw,
            lock: Mutex::new(()),
            attached: AtomicBool::new(false),
            deferred: AtomicBool::new(false),
            dirty: AtomicBool::new(false),
        }))
    }

    pub fn new(device: &Device) -> Self {
        let owner_id = NEXT_RESIDENCY_SET_ID.fetch_add(1, Ordering::Relaxed);
        let raw = Self::new_state(device, owner_id);
        let static_raw = if raw.is_some() {
            Self::new_state(device, owner_id)
        } else {
            None
        };
        ResidencySet { raw, static_raw }
    }

    /// Attach all underlying `MTLResidencySet` instances (dynamic and static)
    /// to `queue` and enable deferred add commits before command-buffer submit.
    pub fn attach_to_queue(&self, queue: &CommandQueue) {
        if let Some(state) = &self.raw {
            queue.addResidencySet(state.raw.as_ref());
            state.attached.store(true, Ordering::Release);
            state.deferred.store(true, Ordering::Release);
        }
        if let Some(state) = &self.static_raw {
            queue.addResidencySet(state.raw.as_ref());
            state.attached.store(true, Ordering::Release);
            state.deferred.store(true, Ordering::Release);
        }
    }

    /// Batch residency commits until `commit_if_dirty()` is called before
    /// command buffer submission (eliminates hundreds of per-buffer commits/token).
    #[cfg(test)]
    pub(crate) fn enable_deferred_commit(&self) {
        if let Some(state) = &self.raw {
            state.deferred.store(true, Ordering::Release);
        }
        if let Some(state) = &self.static_raw {
            state.deferred.store(true, Ordering::Release);
        }
    }

    pub(crate) fn commit_if_dirty(&self) {
        if let Some(state) = &self.raw {
            state.commit_if_dirty();
        }
        if let Some(state) = &self.static_raw {
            state.commit_if_dirty();
        }
    }

    /// Return all underlying `MTLResidencySet` handles managed by this
    /// `ResidencySet` (dynamic and static, when supported). Prefer
    /// [`Self::attach_to_queue`] when attaching to an `MTLCommandQueue`.
    pub fn raw_sets(&self) -> Vec<&ProtocolObject<dyn MTLResidencySet>> {
        let mut sets = Vec::with_capacity(2);
        if let Some(state) = &self.raw {
            sets.push(state.raw.as_ref());
        }
        if let Some(state) = &self.static_raw {
            sets.push(state.raw.as_ref());
        }
        sets
    }

    /// Return the dynamic `MTLResidencySet` handle.
    ///
    /// Note: long-lived static allocations placed via [`Self::insert_static`],
    /// [`Self::insert_static_batch`], or [`Self::insert_batch`] after
    /// [`Self::attach_to_queue`] reside in a separate static set. Attach queues
    /// via [`Self::attach_to_queue`] or iterate [`Self::raw_sets`] to ensure
    /// every managed allocation is resident.
    pub fn raw(&self) -> Option<&ProtocolObject<dyn MTLResidencySet>> {
        self.raw.as_ref().map(|state| state.raw.as_ref())
    }

    #[cfg(test)]
    pub(crate) fn allocation_count(&self) -> usize {
        let count = |state: &Arc<ResidencyState>| {
            let _guard = state.lock.lock().unwrap_or_else(|error| error.into_inner());
            state.raw.allocationCount()
        };
        let state = self.raw.as_ref().expect("test requires a residency set");
        let base = count(state);
        base + self.static_raw.as_ref().map_or(0, count)
    }

    /// Register a buffer in the dynamic residency set.
    ///
    /// Single-buffer inserts never route into the static weight set so dropping
    /// large transient buffers (activations, prefill scratch, KV) never forces
    /// a synchronous commit over long-lived weights.
    pub fn insert(&self, buf: &Buffer) {
        if let Some(set) = &self.raw {
            Self::insert_into(set, &[buf]);
        }
    }

    /// Explicitly register a long-lived buffer (such as model weights or expert
    /// slabs) in the static residency set when available, falling back to the
    /// dynamic set otherwise.
    pub fn insert_static(&self, buf: &Buffer) {
        if let Some(static_set) = &self.static_raw {
            Self::insert_into(static_set, &[buf]);
        } else if let Some(set) = &self.raw {
            Self::insert_into(set, &[buf]);
        }
    }

    /// Explicitly batch-register long-lived buffers in the static residency set
    /// in a single commit, retaining last-owner cleanup.
    pub fn insert_static_batch<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        if self.raw.is_none() {
            return;
        }
        let bufs: Vec<_> = bufs.into_iter().collect();
        if let Some(static_set) = &self.static_raw {
            Self::insert_into(static_set, &bufs);
        } else if let Some(set) = &self.raw {
            Self::insert_into(set, &bufs);
        }
    }

    /// Adds multiple buffers in a single commit, retaining last-owner cleanup.
    ///
    /// Once both internal sets are queue-attached via [`Self::attach_to_queue`],
    /// batch-registered buffers `>= 1 MiB` (such as long-lived weight slabs)
    /// route to the dedicated static set so transient commits stay fast. Before
    /// `attach_to_queue`, all buffers remain in the dynamic set exposed by
    /// [`Self::raw`].
    pub fn insert_batch<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        if self.raw.is_none() {
            return;
        }
        // An iterator may drop another registered buffer while it advances or
        // drops. Run that caller code before locking the set, since a buffer's
        // last-owner cleanup takes the same lock.
        let bufs: Vec<_> = bufs.into_iter().collect();
        if let Some(static_set) = self
            .static_raw
            .as_ref()
            .filter(|set| set.attached.load(Ordering::Acquire))
        {
            let mut small = Vec::new();
            let mut large = Vec::new();
            for buf in bufs {
                if buf.length() >= STATIC_BATCH_MIN_BYTES {
                    large.push(buf);
                } else {
                    small.push(buf);
                }
            }
            if !large.is_empty() {
                Self::insert_into(static_set, &large);
            }
            if !small.is_empty() {
                if let Some(set) = &self.raw {
                    Self::insert_into(set, &small);
                }
            }
        } else if let Some(set) = &self.raw {
            Self::insert_into(set, &bufs);
        }
    }

    fn insert_into(set: &Arc<ResidencyState>, bufs: &[&Buffer]) {
        let mut added = 0u64;
        let _guard = set.lock.lock().unwrap_or_else(|error| error.into_inner());
        for buf in bufs {
            if buf.register_residency(set) {
                set.raw.addAllocation(as_allocation(buf));
                added += 1;
            }
        }
        if added > 0 {
            if set.deferred.load(Ordering::Relaxed) {
                set.dirty.store(true, Ordering::Release);
            } else {
                set.raw.commit();
            }
        }
    }

    /// Removes multiple buffers in a single commit under the shared set lock.
    pub fn remove_batch<'a>(&self, bufs: impl IntoIterator<Item = &'a Buffer>) {
        if self.raw.is_none() {
            return;
        }
        let bufs: Vec<_> = bufs.into_iter().collect();
        self.remove_buffers(&bufs);
    }

    fn remove_from(set: &Arc<ResidencyState>, bufs: &[&Buffer]) {
        let mut removed = 0u64;
        let _guard = set.lock.lock().unwrap_or_else(|error| error.into_inner());
        for buf in bufs {
            if buf.unregister_residency(set) {
                set.raw.removeAllocation(as_allocation(buf));
                removed += 1;
            }
        }
        if removed > 0 {
            // Always commit removals immediately even when deferred adds are
            // enabled: `MetalDevice::drop_unused_buffers` invokes
            // `remove_batch` *after* `wait_until_completed` inside
            // `device.synchronize()`. Deferring the commit leaves removed
            // buffers strongly retained by `MTLResidencySet` until a future
            // command buffer submits, breaking synchronous memory reclamation.
            set.dirty.store(false, Ordering::Release);
            set.raw.commit();
        }
    }

    fn remove_buffers(&self, bufs: &[&Buffer]) {
        if bufs.is_empty() {
            return;
        }
        if let Some(set) = &self.raw {
            Self::remove_from(set, bufs);
        }
        if let Some(static_set) = &self.static_raw {
            Self::remove_from(static_set, bufs);
        }
    }

    pub fn remove(&self, buf: &Buffer) {
        self.remove_buffers(&[buf]);
    }
}

/// Cast a `&Buffer` to `&ProtocolObject<dyn MTLAllocation>`.
///
/// Safe because `MTLBuffer: MTLResource: MTLAllocation`. All `ProtocolObject<P>` are
/// `repr(C)` thin ObjC pointers — the cast only changes the static protocol marker,
/// not the pointer value or runtime dispatch.
fn as_allocation(buf: &Buffer) -> &ProtocolObject<dyn MTLAllocation> {
    unsafe {
        &*(buf.as_ref() as *const ProtocolObject<dyn objc2_metal::MTLBuffer>
            as *const ProtocolObject<dyn MTLAllocation>)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::MTLResourceOptions;

    #[test]
    fn unsupported_residency_does_not_advance_batch_iterators() {
        let set = ResidencySet {
            raw: None,
            static_raw: None,
        };
        set.insert_batch(std::iter::from_fn(|| -> Option<&Buffer> {
            panic!("unsupported residency must not advance an insertion iterator")
        }));
        set.remove_batch(std::iter::from_fn(|| -> Option<&Buffer> {
            panic!("unsupported residency must not advance a removal iterator")
        }));
    }

    #[test]
    fn batch_iterators_can_drop_other_registered_buffers_without_deadlock() {
        let device = Device::system_default().expect("test requires Metal");
        let set = ResidencySet::new(&device);
        let baseline = set.allocation_count();
        let new_buffer = || {
            device
                .new_buffer(4096, MTLResourceOptions::StorageModePrivate)
                .unwrap()
        };
        let buffer = new_buffer();
        let mut retired = Some(new_buffer());
        set.insert(retired.as_ref().unwrap());
        set.insert_batch(std::iter::once(&buffer).inspect(|_| {
            assert!(
                set.raw.as_ref().unwrap().lock.try_lock().is_ok(),
                "insertion iterator must run outside the residency lock"
            );
            drop(retired.take());
        }));
        assert_eq!(set.allocation_count(), baseline + 1);

        retired = Some(new_buffer());
        set.insert(retired.as_ref().unwrap());
        set.remove_batch(std::iter::once(&buffer).inspect(|_| {
            assert!(
                set.raw.as_ref().unwrap().lock.try_lock().is_ok(),
                "removal iterator must run outside the residency lock"
            );
            drop(retired.take());
        }));
        assert_eq!(set.allocation_count(), baseline);
        drop(buffer);
        assert_eq!(set.allocation_count(), baseline);
    }

    #[test]
    fn batch_registered_buffers_leave_residency_on_last_drop() {
        let device = Device::system_default().expect("test requires Metal");
        let set = ResidencySet::new(&device);
        let baseline = set.allocation_count();
        let buffers: Vec<_> = (0..3)
            .map(|_| {
                device
                    .new_buffer(4096, MTLResourceOptions::StorageModePrivate)
                    .unwrap()
            })
            .collect();
        set.insert_batch(&buffers);
        set.insert_batch(&buffers);
        assert_eq!(set.allocation_count(), baseline + 3);
        let last = buffers[0].clone();
        drop(buffers);
        assert_eq!(set.allocation_count(), baseline + 1);
        set.remove_batch([&last]);
        assert_eq!(set.allocation_count(), baseline);
        set.insert_batch([&last]);
        drop(last);
        assert_eq!(set.allocation_count(), baseline);
    }

    #[test]
    fn private_buffers_leave_residency_when_the_last_wrapper_drops() {
        let device = Device::system_default().expect("test requires Metal");
        let set = ResidencySet::new(&device);
        let raw = set.raw().expect("test requires a residency set");
        let baseline = raw.allocationCount();
        for _ in 0..256 {
            let buffer = device
                .new_buffer(1024 * 1024, MTLResourceOptions::StorageModePrivate)
                .unwrap();
            set.insert(&buffer);
            set.insert(&buffer);
            assert_eq!(raw.allocationCount(), baseline + 1);
            let clone = buffer.clone();
            drop(buffer);
            assert_eq!(raw.allocationCount(), baseline + 1);
            drop(clone);
            assert_eq!(raw.allocationCount(), baseline);
        }
        let buffer = device
            .new_buffer(4096, MTLResourceOptions::StorageModeShared)
            .unwrap();
        set.insert(&buffer);
        set.remove(&buffer);
        assert_eq!(raw.allocationCount(), baseline);
        drop(buffer);
        assert_eq!(raw.allocationCount(), baseline);
    }

    #[test]
    fn deferred_remove_batch_commits_immediately() {
        let device = Device::system_default().expect("test requires Metal");
        let set = ResidencySet::new(&device);
        let baseline = set.allocation_count();
        set.enable_deferred_commit();

        let buffers: Vec<_> = (0..3)
            .map(|_| {
                device
                    .new_buffer(4096, MTLResourceOptions::StorageModePrivate)
                    .unwrap()
            })
            .collect();
        set.insert_batch(&buffers);
        // Deferred insert marks dirty until committed before submission.
        assert!(set.raw.as_ref().unwrap().dirty.load(Ordering::Acquire));
        set.commit_if_dirty();
        assert_eq!(set.allocation_count(), baseline + 3);

        // Batch removal must commit immediately so `device.synchronize()`
        // releases pooled buffers without waiting for a future submission.
        set.remove_batch(&buffers);
        assert!(!set.raw.as_ref().unwrap().dirty.load(Ordering::Acquire));
        assert_eq!(set.allocation_count(), baseline);
    }

    #[test]
    fn large_batch_buffers_isolate_from_transient_residency_set() {
        let device = Device::system_default().expect("test requires Metal");
        let queue = device.new_command_queue().unwrap();
        let set = ResidencySet::new(&device);
        set.attach_to_queue(&queue);
        assert_eq!(set.raw_sets().len(), 2);
        let baseline_raw = set.raw.as_ref().unwrap().raw.allocationCount();
        let baseline_static = set.static_raw.as_ref().unwrap().raw.allocationCount();

        let slab = device
            .new_buffer(
                STATIC_BATCH_MIN_BYTES,
                MTLResourceOptions::StorageModeShared,
            )
            .unwrap();
        set.insert_batch([&slab]);
        assert!(!set.raw.as_ref().unwrap().dirty.load(Ordering::Acquire));
        assert!(set
            .static_raw
            .as_ref()
            .unwrap()
            .dirty
            .load(Ordering::Acquire));
        set.commit_if_dirty();
        assert_eq!(
            set.raw.as_ref().unwrap().raw.allocationCount(),
            baseline_raw
        );
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static + 1
        );

        let transient = device
            .new_buffer(4096, MTLResourceOptions::StorageModeShared)
            .unwrap();
        set.insert(&transient);
        assert!(set.raw.as_ref().unwrap().dirty.load(Ordering::Acquire));
        assert!(!set
            .static_raw
            .as_ref()
            .unwrap()
            .dirty
            .load(Ordering::Acquire));
        set.commit_if_dirty();
        drop(transient);
        drop(slab);
        assert_eq!(
            set.raw.as_ref().unwrap().raw.allocationCount(),
            baseline_raw
        );
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static
        );
    }

    #[test]
    fn single_insert_keeps_large_transients_out_of_static_set() {
        let device = Device::system_default().expect("test requires Metal");
        let queue = device.new_command_queue().unwrap();
        let set = ResidencySet::new(&device);
        set.attach_to_queue(&queue);
        let baseline_raw = set.raw.as_ref().unwrap().raw.allocationCount();
        let baseline_static = set.static_raw.as_ref().unwrap().raw.allocationCount();

        // A 4 MiB+ transient single buffer (e.g. activations/prefill/KV) must
        // stay in the dynamic set so dropping it never re-commits static weights.
        let transient_large = device
            .new_buffer(4 * 1024 * 1024, MTLResourceOptions::StorageModePrivate)
            .unwrap();
        set.insert(&transient_large);
        assert!(set.raw.as_ref().unwrap().dirty.load(Ordering::Acquire));
        assert!(!set
            .static_raw
            .as_ref()
            .unwrap()
            .dirty
            .load(Ordering::Acquire));
        set.commit_if_dirty();
        assert_eq!(
            set.raw.as_ref().unwrap().raw.allocationCount(),
            baseline_raw + 1
        );
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static
        );
        drop(transient_large);
        assert_eq!(
            set.raw.as_ref().unwrap().raw.allocationCount(),
            baseline_raw
        );
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static
        );
    }

    #[test]
    fn residency_deduplicates_across_dynamic_and_static_sets() {
        let device = Device::system_default().expect("test requires Metal");
        let queue = device.new_command_queue().unwrap();
        let set = ResidencySet::new(&device);
        set.attach_to_queue(&queue);
        let baseline_raw = set.raw.as_ref().unwrap().raw.allocationCount();
        let baseline_static = set.static_raw.as_ref().unwrap().raw.allocationCount();

        // 2 MiB buffer inserted via `insert` then `insert_batch` and `insert_static`
        // must never be registered in both internal sets.
        let buf_dyn = device
            .new_buffer(2 * 1024 * 1024, MTLResourceOptions::StorageModeShared)
            .unwrap();
        set.insert(&buf_dyn);
        set.insert_batch([&buf_dyn]);
        set.insert_static(&buf_dyn);
        set.commit_if_dirty();
        assert_eq!(
            set.raw.as_ref().unwrap().raw.allocationCount(),
            baseline_raw + 1
        );
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static
        );

        // Reverse order: explicit `insert_static` then `insert` keeps the buffer
        // solely in the static set.
        let buf_static = device
            .new_buffer(2 * 1024 * 1024, MTLResourceOptions::StorageModeShared)
            .unwrap();
        set.insert_static(&buf_static);
        set.insert(&buf_static);
        set.insert_static_batch([&buf_static]);
        set.commit_if_dirty();
        assert_eq!(
            set.raw.as_ref().unwrap().raw.allocationCount(),
            baseline_raw + 1
        );
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static + 1
        );
        assert_eq!(set.allocation_count(), baseline_raw + baseline_static + 2);

        drop(buf_dyn);
        drop(buf_static);
        assert_eq!(
            set.raw.as_ref().unwrap().raw.allocationCount(),
            baseline_raw
        );
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static
        );
    }

    #[test]
    fn unattached_insert_batch_keeps_large_buffers_in_raw() {
        let device = Device::system_default().expect("test requires Metal");
        let set = ResidencySet::new(&device);
        let raw = set.raw().expect("test requires a residency set");
        let baseline_raw = raw.allocationCount();
        let baseline_static = set.static_raw.as_ref().unwrap().raw.allocationCount();

        // Without `attach_to_queue`, callers using `raw()` alone must still see
        // every `insert_batch` allocation in `raw`.
        let large = device
            .new_buffer(2 * 1024 * 1024, MTLResourceOptions::StorageModeShared)
            .unwrap();
        set.insert_batch([&large]);
        assert_eq!(raw.allocationCount(), baseline_raw + 1);
        assert_eq!(
            set.static_raw.as_ref().unwrap().raw.allocationCount(),
            baseline_static
        );
        drop(large);
        assert_eq!(raw.allocationCount(), baseline_raw);
    }
}

//! Stage-local prompt reuse. Entries never cross a loaded stage or scope.
//!
//! Scopes prefixed with [`RESERVED_PROMPT_SCOPE_PREFIX`] are reserved scopes:
//! they must be registered explicitly before entries can be matched or
//! published, and revoking the scope drops every entry it owns.

use std::collections::VecDeque;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use anyhow::Result;
use candle_core::Tensor;

use crate::{
    KvTokenBudget, PipelineStage, PipelineStageSessionState, TextArithmeticPolicy,
    TextRequestContext,
    architectures::{self, ImageSpanKey, MropePositionIds},
    disk_kv_cache::StoredPrefixTag,
};

/// Minimum extra reused prompt tokens a disk KV snapshot must provide over a
/// shorter RAM prompt-cache hit before preferring disk restore over RAM fork.
pub(crate) const DISK_OVER_RAM_MIN_TOKEN_GAIN: usize = 512;

/// A caller-supplied name for one prefix of a prompt. The engine keeps it
/// with the state it caches for that prompt and lists it in
/// [`PipelineStage::prompt_cache_inventory`], so a caller that no longer
/// holds a prompt's tokens can still tell which cached state a new prompt
/// could resume from. Tags never decide reuse: that is always an exact
/// token match.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PromptPrefixTag {
    /// The caller's name for the prefix.
    pub tag: u64,
    /// The share of the whole prompt the prefix covers, in parts per
    /// million. A value of 1,000,000 or more names the whole prompt.
    pub weight_ppm: u32,
}

impl PromptPrefixTag {
    const WHOLE_PROMPT_PPM: u32 = 1_000_000;

    /// About how many of `prompt_tokens` the prefix covers.
    pub(crate) fn estimated_tokens(&self, prompt_tokens: usize) -> usize {
        if self.weight_ppm >= Self::WHOLE_PROMPT_PPM {
            return prompt_tokens;
        }
        (prompt_tokens as u128 * u128::from(self.weight_ppm) / u128::from(Self::WHOLE_PROMPT_PPM))
            as usize
    }
}

/// One prefix a later prompt can resume from instead of processing it again.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptCacheInventoryEntry {
    /// The scope the state was cached under.
    pub scope: String,
    /// The [`PromptPrefixTag::tag`] of the prefix.
    pub tag: u64,
    /// Prompt tokens a prompt with this prefix would not have to process.
    pub tokens: usize,
    /// The state is on disk only; `false` means it is held in memory.
    pub on_disk: bool,
    /// The speculative draft's state is cached with it.
    pub has_draft: bool,
}

/// Combine prefixes held in memory with prefixes on disk, each newest first,
/// into one list of at most `max_entries`. Plain and draft states are tracked
/// separately so one never hides the other; a `(scope, tag, has_draft)` held
/// by both is listed once, as held in memory, with the larger token count.
pub fn merge_prompt_cache_inventory(
    memory: Vec<PromptCacheInventoryEntry>,
    disk: Vec<PromptCacheInventoryEntry>,
    max_entries: usize,
) -> Vec<PromptCacheInventoryEntry> {
    let mut places: std::collections::HashMap<(String, u64, bool), usize> =
        std::collections::HashMap::new();
    let mut merged: Vec<PromptCacheInventoryEntry> = Vec::new();
    for entry in memory.into_iter().chain(disk) {
        let mut upsert = |candidate: PromptCacheInventoryEntry| match places.get(&(
            candidate.scope.clone(),
            candidate.tag,
            candidate.has_draft,
        )) {
            Some(&place) => {
                let held = &mut merged[place];
                if candidate.tokens > held.tokens {
                    held.tokens = candidate.tokens;
                }
            }
            None => {
                places.insert(
                    (candidate.scope.clone(), candidate.tag, candidate.has_draft),
                    merged.len(),
                );
                merged.push(candidate);
            }
        };
        let also_plain_disk = entry.on_disk && entry.has_draft;
        let plain_disk_copy = also_plain_disk.then(|| PromptCacheInventoryEntry {
            scope: entry.scope.clone(),
            tag: entry.tag,
            tokens: entry.tokens,
            on_disk: true,
            has_draft: false,
        });
        upsert(entry);
        // A drafted disk checkpoint can also restore a plain target state even
        // when a drafted RAM entry merges the `has_draft = true` record to Ram.
        if let Some(plain_disk) = plain_disk_copy {
            upsert(plain_disk);
        }
    }
    merged.truncate(max_entries);
    merged
}

pub(crate) struct PromptEntry {
    scope: String,
    tokens: Vec<u32>,
    image_keys: Vec<ImageSpanKey>,
    mrope_positions: Option<MropePositionIds>,
    draft: bool,
    shared_prefix: bool,
    // Caller-supplied names for prefixes of `tokens`.
    prefix_tags: Vec<StoredPrefixTag>,
    state: PipelineStageSessionState,
    logits: Option<Tensor>,
    bytes: usize,
    pub(crate) last_used: Instant,
    pending: Option<Weak<()>>,
    // Active split-negotiation leases that prevent eviction between
    // CACHE_PROPOSE and CACHE_COMMIT.
    pins: Vec<Weak<()>>,
    // Session accounting already charges attention storage. Snapshots also
    // retain fixed recurrent/draft state, logits, and the token identity.
    extra_allocation_slots: usize,
    budget: Arc<KvTokenBudget>,
}

impl PromptEntry {
    fn is_pinned(&self) -> bool {
        self.pins.iter().any(|pin| pin.strong_count() > 0)
    }
}

impl Drop for PromptEntry {
    fn drop(&mut self) {
        self.budget
            .release_fixed_allocated(self.extra_allocation_slots);
        self.budget.mark_idle_release_pending();
    }
}

pub(crate) struct PromptCache {
    pub(crate) entries: VecDeque<PromptEntry>,
    max_bytes: usize,
    automatic_bytes: bool,
    // Caller-chosen byte ceiling for the automatic limit; `None` scales it
    // from admitted KV memory alone.
    byte_ceiling: Option<usize>,
    max_entries: usize,
    ttl: Duration,
    // Idle lifetime of entries in reserved scopes. Their owner revokes them
    // explicitly, so they outlive a pause between turns of one conversation.
    reserved_ttl: Duration,
    // Registered reserved scopes. Only trusted caller code should register
    // these. Removing membership fences active/queued requests without
    // tombstones.
    reserved_scopes: Vec<String>,
}

/// Largest automatic snapshot byte limit, reached only on machines whose
/// admitted KV memory is at least four times this.
const AUTOMATIC_PROMPT_CACHE_CEILING_BYTES: usize = 16 * 1024 * 1024 * 1024;

/// Prefix for prompt-cache scopes that must be registered with
/// [`PipelineStage::register_reserved_prompt_scope`] before use.
pub const RESERVED_PROMPT_SCOPE_PREFIX: &str = "reserved:";

impl Default for PromptCache {
    fn default() -> Self {
        Self {
            entries: VecDeque::new(),
            max_bytes: 512 * 1024 * 1024,
            automatic_bytes: true,
            byte_ceiling: None,
            max_entries: 4,
            ttl: Duration::from_secs(300),
            reserved_ttl: Duration::from_secs(3600),
            reserved_scopes: Vec::new(),
        }
    }
}

impl PromptCache {
    fn ttl_for(&self, scope: &str) -> Duration {
        if scope.starts_with(RESERVED_PROMPT_SCOPE_PREFIX) {
            self.reserved_ttl
        } else {
            self.ttl
        }
    }
}

/// Returns true iff every image span in `query` starting before `cached_len`
/// ends at or before `cached_len` and matches `cached` in exact order and digest.
fn prefix_image_keys_match(
    query: &[ImageSpanKey],
    cached: &[ImageSpanKey],
    cached_len: usize,
) -> bool {
    let mut matched = 0usize;
    for key in query {
        if key.start >= cached_len {
            break;
        }
        if key.start.saturating_add(key.len) > cached_len {
            return false;
        }
        if cached.get(matched) != Some(key) {
            return false;
        }
        matched += 1;
    }
    matched == cached.len()
}

impl PipelineStage {
    /// Register one fresh, in-memory reserved scope. The caller must never
    /// reuse a revoked scope identifier. This registry is bounded independently
    /// of KV.
    pub fn register_reserved_prompt_scope(&mut self, scope: String) -> bool {
        if !scope.starts_with(RESERVED_PROMPT_SCOPE_PREFIX)
            || self.prompt_cache.reserved_scopes.len() >= 4
            || self.prompt_cache.reserved_scopes.contains(&scope)
        {
            return false;
        }
        self.prompt_cache.reserved_scopes.push(scope);
        true
    }

    /// Return whether this stage still has the reserved scope registered.
    pub fn reserved_prompt_scope_registered(&self, scope: &str) -> bool {
        self.prompt_cache
            .reserved_scopes
            .iter()
            .any(|registered| registered == scope)
    }

    fn prompt_scope_allowed(&self, scope: &str) -> bool {
        !scope.starts_with(RESERVED_PROMPT_SCOPE_PREFIX)
            || self.reserved_prompt_scope_registered(scope)
    }

    /// Remove scope membership and pending/published snapshots. This alone is
    /// not a complete purge: the caller must first stop enqueueing and drain
    /// matching active, scheduler-waiting and queued work at a completion
    /// boundary. Membership checks remain a second barrier against publication.
    pub fn revoke_reserved_prompt_scope(&mut self, scope: &str) {
        self.prompt_cache
            .reserved_scopes
            .retain(|registered| registered != scope);
        self.prompt_cache
            .entries
            .retain(|entry| entry.scope != scope);
        if let Some(dir) = self.disk_prompt_cache_purge_dir() {
            crate::disk_kv_cache::purge_scope(&dir, scope);
        }
    }

    /// Inspect published exact-prefix matches without copying GPU state,
    /// refreshing TTL/LRU, or reserving memory. Returns (plain, draft).
    /// Hints can race with eviction; `reuse_prompt` remains authoritative.
    pub fn prompt_cache_match_tokens(&self, scope: &str, tokens: &[u32]) -> (usize, usize) {
        if !self.prompt_scope_allowed(scope) {
            return (0, 0);
        }
        let Ok(context) = TextRequestContext::new(tokens.len()) else {
            return (0, 0);
        };
        let desired = self.desired_text_arithmetic(context);
        let matches = [false, true].map(|draft| {
            if draft && self.speculative.is_none() {
                return 0;
            }
            self.prompt_cache
                .entries
                .iter()
                .filter(|entry| {
                    entry.pending.is_none()
                        && entry.last_used.elapsed() < self.prompt_cache.ttl_for(scope)
                        && entry.scope == scope
                        && entry.draft == draft
                        && (!draft || self.session_speculative_ready(&entry.state))
                        && tokens.starts_with(&entry.tokens)
                        && TextArithmeticPolicy::compatible(
                            entry.state.text_arithmetic,
                            desired,
                            entry.tokens.len(),
                        )
                        && (entry.logits.is_some() || tokens.len() > entry.tokens.len())
                        && self.can_fork_prompt_state(&entry.state)
                })
                .max_by_key(|entry| entry.tokens.len())
                .map_or(0, |entry| entry.tokens.len())
        });
        (matches[0], matches[1])
    }

    /// Drop stage-local prompt snapshots without changing active session state.
    pub fn clear_prompt_cache(&mut self) {
        self.prompt_cache.entries.clear();
    }

    /// Bound stage-local prompt snapshots, including draft and recurrent state.
    /// Zero bytes or entries disables reuse. Changing limits drops old entries.
    pub fn set_prompt_cache_limits(&mut self, max_bytes: usize, max_entries: usize, ttl: Duration) {
        self.prompt_cache = PromptCache {
            entries: VecDeque::new(),
            max_bytes,
            automatic_bytes: false,
            byte_ceiling: None,
            max_entries,
            ttl,
            reserved_ttl: ttl,
            reserved_scopes: std::mem::take(&mut self.prompt_cache.reserved_scopes),
        };
    }

    /// Effective snapshot byte ceiling; aggregate allocation admission remains
    /// authoritative for active state, copies and every retained snapshot.
    pub fn prompt_cache_max_bytes(&self) -> usize {
        self.prompt_cache.max_bytes
    }

    /// Choose the snapshot byte ceiling for the automatic limit, or `None`
    /// to scale it from admitted KV memory alone. A chosen ceiling may use up
    /// to half of the admitted resident KV bytes; aggregate allocation
    /// admission still bounds every retained snapshot. Explicit
    /// [`Self::set_prompt_cache_limits`] values are left unchanged.
    pub fn set_prompt_cache_byte_ceiling(&mut self, ceiling: Option<usize>) {
        self.prompt_cache.byte_ceiling = ceiling;
        if !self.prompt_cache.automatic_bytes {
            return;
        }
        match (self.max_total_kv_tokens, ceiling) {
            (Some(resident), _) => self.configure_prompt_cache_headroom(resident),
            (None, Some(ceiling)) => self.prompt_cache.max_bytes = ceiling,
            (None, None) => self.prompt_cache.max_bytes = PromptCache::default().max_bytes,
        }
        const AUTOMATIC_PROMPT_CACHE_MIN_ENTRIES: usize = 4;
        const AUTOMATIC_PROMPT_CACHE_MAX_ENTRIES: usize = 16;
        const GIB: usize = 1024 * 1024 * 1024;
        self.prompt_cache.max_entries = (self.prompt_cache.max_bytes / GIB).clamp(
            AUTOMATIC_PROMPT_CACHE_MIN_ENTRIES,
            AUTOMATIC_PROMPT_CACHE_MAX_ENTRIES,
        );
        while self.prompt_cache_bytes() > self.prompt_cache.max_bytes
            || self.prompt_cache.entries.len() > self.prompt_cache.max_entries
        {
            let Some(victim) = self.select_pressure_eviction_victim() else {
                break;
            };
            self.prompt_cache.entries.remove(victim);
        }
    }

    pub(crate) fn configure_prompt_cache_headroom(&mut self, resident_tokens: usize) {
        if !self.prompt_cache.automatic_bytes {
            return;
        }
        // Scale with admitted resident KV bytes while leaving at least half
        // for active sessions. High-fixed-state hybrid/speculative models
        // include one snapshot's fixed state plus a quarter of the remaining
        // resident bytes (still bounded by half of resident bytes) so their
        // fixed recurrent/draft state does not lock them out of prompt reuse.
        let resident_bytes = resident_tokens
            .saturating_mul(usize::try_from(self.kv_budget_bytes_per_token).unwrap_or(usize::MAX));
        let half_resident = resident_bytes / 2;
        self.prompt_cache.max_bytes = match self.prompt_cache.byte_ceiling {
            Some(ceiling) => ceiling.min(half_resident),
            None => {
                let auto = if self.fixed_cache_bytes > 0 && self.fixed_cache_bytes < half_resident {
                    let remaining_after_fixed =
                        resident_bytes.saturating_sub(self.fixed_cache_bytes);
                    self.fixed_cache_bytes
                        .saturating_add(remaining_after_fixed / 4)
                        .min(half_resident)
                } else {
                    resident_bytes / 4
                };
                auto.min(AUTOMATIC_PROMPT_CACHE_CEILING_BYTES)
            }
        };
        const AUTOMATIC_PROMPT_CACHE_MIN_ENTRIES: usize = 4;
        const AUTOMATIC_PROMPT_CACHE_MAX_ENTRIES: usize = 16;
        const GIB: usize = 1024 * 1024 * 1024;
        self.prompt_cache.max_entries = (self.prompt_cache.max_bytes / GIB).clamp(
            AUTOMATIC_PROMPT_CACHE_MIN_ENTRIES,
            AUTOMATIC_PROMPT_CACHE_MAX_ENTRIES,
        );
        while self.prompt_cache_bytes() > self.prompt_cache.max_bytes
            || self.prompt_cache.entries.len() > self.prompt_cache.max_entries
        {
            let Some(victim) = self.select_pressure_eviction_victim() else {
                break;
            };
            self.prompt_cache.entries.remove(victim);
        }
    }

    /// Select the least-recently-used unpinned entry for eviction under byte or
    /// KV pressure, preferring non-shared turn snapshots over shared prefixes.
    fn select_pressure_eviction_victim(&self) -> Option<usize> {
        self.prompt_cache
            .entries
            .iter()
            .position(|entry| !entry.is_pinned() && !entry.shared_prefix)
            .or_else(|| {
                self.prompt_cache
                    .entries
                    .iter()
                    .position(|entry| !entry.is_pinned())
            })
    }

    /// Plan which entries to evict in LRU order (non-shared before shared,
    /// respecting `is_eligible`) so a new snapshot fits both byte/entry limits
    /// and aggregate KV headroom. Returns `None` if even evicting all eligible
    /// entries cannot fit, leaving existing snapshots untouched.
    fn plan_capture_evictions(
        &self,
        new_bytes: usize,
        additional_attn: usize,
        additional_fixed: usize,
        is_eligible: impl Fn(&PromptEntry) -> bool,
    ) -> Option<Vec<usize>> {
        if self.prompt_cache.max_entries == 0 || new_bytes > self.prompt_cache.max_bytes {
            return None;
        }
        let mut remaining_entries = self.prompt_cache.entries.len();
        let mut remaining_bytes = self.prompt_cache_bytes();
        let mut evicted_attn = 0usize;
        let mut evicted_retained = 0usize;
        let mut evicted_fixed = 0usize;
        let mut victims = Vec::new();
        let candidates = self
            .prompt_cache
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| !entry.is_pinned() && !entry.shared_prefix && is_eligible(entry))
            .chain(
                self.prompt_cache
                    .entries
                    .iter()
                    .enumerate()
                    .filter(|(_, entry)| {
                        !entry.is_pinned() && entry.shared_prefix && is_eligible(entry)
                    }),
            );
        for (index, entry) in candidates {
            let fits_limits = remaining_entries < self.prompt_cache.max_entries
                && remaining_bytes.saturating_add(new_bytes) <= self.prompt_cache.max_bytes;
            let fits_headroom = self.can_admit_additional_state_after_eviction(
                additional_attn,
                additional_fixed,
                evicted_attn,
                evicted_retained,
                evicted_fixed,
            );
            if fits_limits && fits_headroom {
                return Some(victims);
            }
            victims.push(index);
            remaining_entries -= 1;
            remaining_bytes = remaining_bytes.saturating_sub(entry.bytes);
            evicted_attn = evicted_attn.saturating_add(entry.state.kv_cache_allocation_tokens);
            evicted_retained = evicted_retained.saturating_add(entry.state.kv_cache_tokens);
            evicted_fixed = evicted_fixed
                .saturating_add(entry.state.fixed_cache_allocation_tokens)
                .saturating_add(entry.extra_allocation_slots);
        }
        let fits_limits = remaining_entries < self.prompt_cache.max_entries
            && remaining_bytes.saturating_add(new_bytes) <= self.prompt_cache.max_bytes;
        let fits_headroom = self.can_admit_additional_state_after_eviction(
            additional_attn,
            additional_fixed,
            evicted_attn,
            evicted_retained,
            evicted_fixed,
        );
        (fits_limits && fits_headroom).then_some(victims)
    }

    fn evict_planned_entries(&mut self, mut victims: Vec<usize>) {
        victims.sort_unstable_by(|a, b| b.cmp(a));
        for index in victims {
            self.prompt_cache.entries.remove(index);
        }
    }

    /// Expire published snapshots by idle TTL and pending snapshots when their
    /// request ticket dies. Reserved scope membership gates both lifetimes.
    pub fn prune_prompt_cache(&mut self) {
        let (ttl, reserved_ttl) = (self.prompt_cache.ttl, self.prompt_cache.reserved_ttl);
        let scopes = &self.prompt_cache.reserved_scopes;
        self.prompt_cache.entries.retain_mut(|entry| {
            entry.pins.retain(|pin| pin.strong_count() > 0);
            let ttl = if entry.scope.starts_with(RESERVED_PROMPT_SCOPE_PREFIX) {
                reserved_ttl
            } else {
                ttl
            };
            (!entry.scope.starts_with(RESERVED_PROMPT_SCOPE_PREFIX)
                || scopes.iter().any(|scope| scope == &entry.scope))
                && (entry.is_pinned()
                    || match &entry.pending {
                        Some(ticket) => ticket.strong_count() > 0,
                        None => entry.last_used.elapsed() < ttl,
                    })
        });
    }

    /// Bytes retained by prompt snapshots, including main, draft, and logits.
    pub fn prompt_cache_bytes(&self) -> usize {
        self.prompt_cache
            .entries
            .iter()
            .map(|entry| entry.bytes)
            .sum()
    }

    /// Free reusable state before it could force an active request to evict KV.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn release_prompt_cache_under_pressure(&mut self, additional_slots: usize) {
        self.release_prompt_cache_under_pressure_for(additional_slots, 0);
    }

    /// Free reusable state before admitting `additional_attn` attention slots
    /// and `additional_fixed` fixed-state slots would exceed KV headroom.
    pub(crate) fn release_prompt_cache_under_pressure_for(
        &mut self,
        additional_attn: usize,
        additional_fixed: usize,
    ) {
        self.prune_prompt_cache();
        if self.max_total_kv_tokens.is_none() {
            return;
        }
        while !self.prompt_cache.entries.is_empty()
            && !self.can_admit_additional_state(additional_attn, additional_fixed)
        {
            let Some(victim) = self.select_pressure_eviction_victim() else {
                break;
            };
            self.prompt_cache.entries.remove(victim);
        }
    }

    fn can_fork_prompt_state(&self, state: &PipelineStageSessionState) -> bool {
        self.can_fork_prompt_state_with_embedded(state, false)
    }

    fn can_fork_prompt_state_structurally(
        &self,
        state: &PipelineStageSessionState,
        allow_embedded: bool,
    ) -> bool {
        self.can_fork_prompt_state_structurally_with_options(state, allow_embedded, false)
    }

    fn can_fork_prompt_state_structurally_with_options(
        &self,
        state: &PipelineStageSessionState,
        allow_embedded: bool,
        allow_mrope: bool,
    ) -> bool {
        Arc::ptr_eq(&state.kv_token_budget, &self.kv_token_budget)
            && (allow_embedded || !state.has_embedded_prompt)
            && (allow_mrope || state.mrope_decode_delta.is_none())
            && state.next_position > 0
            && state.next_position == state.kv_cache_tokens
    }

    fn can_fork_prompt_state_with_embedded(
        &self,
        state: &PipelineStageSessionState,
        allow_embedded: bool,
    ) -> bool {
        self.can_fork_prompt_state_with_options(state, allow_embedded, false)
    }

    fn can_fork_additional_state(&self, additional_attn: usize, additional_fixed: usize) -> bool {
        self.can_fork_additional_state_after_eviction(additional_attn, additional_fixed, 0, 0, 0)
    }

    fn can_fork_additional_state_after_eviction(
        &self,
        additional_attn: usize,
        additional_fixed: usize,
        evicted_attn: usize,
        evicted_retained: usize,
        evicted_fixed: usize,
    ) -> bool {
        if self.fixed_state_uses_copy_reserve() {
            return self.max_total_kv_tokens.is_none_or(|max| {
                let allocated = self
                    .total_kv_cache_allocation_tokens()
                    .saturating_sub(evicted_attn.saturating_add(evicted_fixed));
                let retained = self
                    .total_kv_cache_tokens()
                    .saturating_sub(evicted_retained);
                allocated
                    .max(retained)
                    .checked_add(additional_attn)
                    .and_then(|tokens| tokens.checked_add(additional_fixed))
                    .is_some_and(|needed| needed <= max / 2)
            });
        }
        self.can_admit_additional_state_after_eviction(
            additional_attn,
            additional_fixed,
            evicted_attn,
            evicted_retained,
            evicted_fixed,
        )
    }

    fn can_fork_ram_entry_after_idle_eviction(&self, target_idx: usize) -> bool {
        let Some(target) = self.prompt_cache.entries.get(target_idx) else {
            return false;
        };
        let needed_attn = target.state.kv_cache_tokens;
        let needed_fixed = target.state.fixed_cache_allocation_tokens;
        if self.can_fork_additional_state(needed_attn, needed_fixed) {
            return true;
        }
        let (mut evict_attn, mut evict_retained, mut evict_fixed) = (0usize, 0usize, 0usize);
        for (idx, entry) in self.prompt_cache.entries.iter().enumerate() {
            if idx != target_idx && !entry.is_pinned() {
                evict_attn = evict_attn.saturating_add(entry.state.kv_cache_allocation_tokens);
                evict_retained = evict_retained.saturating_add(entry.state.kv_cache_tokens);
                evict_fixed = evict_fixed
                    .saturating_add(entry.state.fixed_cache_allocation_tokens)
                    .saturating_add(entry.extra_allocation_slots);
            }
        }
        self.can_fork_additional_state_after_eviction(
            needed_attn,
            needed_fixed,
            evict_attn,
            evict_retained,
            evict_fixed,
        )
    }

    /// Evict unpinned idle RAM snapshots (keeping `target_idx` pinned) until
    /// `target_idx` satisfies the prompt-fork gate. Non-destructive when even
    /// evicting every other unpinned snapshot cannot fit.
    fn prepare_kv_budget_for_ram_fork(&mut self, target_idx: usize) -> bool {
        if !self.can_fork_ram_entry_after_idle_eviction(target_idx) {
            return false;
        }
        let pin = Arc::new(());
        self.prompt_cache.entries[target_idx]
            .pins
            .push(Arc::downgrade(&pin));
        let needed_attn = self.prompt_cache.entries[target_idx].state.kv_cache_tokens;
        let needed_fixed = self.prompt_cache.entries[target_idx]
            .state
            .fixed_cache_allocation_tokens;
        let before = self.prompt_cache.entries.len();
        while !self.prompt_cache.entries.is_empty()
            && !self.can_fork_additional_state(needed_attn, needed_fixed)
        {
            let Some(victim) = self.select_pressure_eviction_victim() else {
                break;
            };
            self.prompt_cache.entries.remove(victim);
        }
        if self.prompt_cache.entries.len() < before && self.device.is_metal() {
            let _ = self.device.synchronize();
        }
        drop(pin);
        self.can_fork_additional_state(needed_attn, needed_fixed)
    }

    fn can_fork_prompt_state_with_options(
        &self,
        state: &PipelineStageSessionState,
        allow_embedded: bool,
        allow_mrope: bool,
    ) -> bool {
        if !self.can_fork_prompt_state_structurally_with_options(state, allow_embedded, allow_mrope)
        {
            return false;
        }
        self.can_fork_additional_state(state.kv_cache_tokens, state.fixed_cache_allocation_tokens)
    }

    #[cfg(test)]
    fn fork_prompt_state(
        &self,
        state: &PipelineStageSessionState,
    ) -> Result<PipelineStageSessionState> {
        self.fork_prompt_state_with_draft(state, true)
    }

    fn fork_prompt_state_with_draft(
        &self,
        state: &PipelineStageSessionState,
        include_draft: bool,
    ) -> Result<PipelineStageSessionState> {
        // Evicted snapshots and finished sessions can leave retired Metal
        // buffers in Candle's pool. Free them before copying another state;
        // waiting at the next forward pass comes after these allocations.
        if self.device.is_metal() {
            self.device.synchronize()?;
        }
        let mut fork = self.new_session_state();
        fork.cache = state
            .cache
            .iter()
            .map(|layer| {
                layer
                    .as_ref()
                    .map(architectures::fork_layer_cache)
                    .transpose()
            })
            .collect::<Result<_>>()?;
        fork.speculative_cache = if include_draft {
            state
                .speculative_cache
                .as_ref()
                .map(|cache| cache.fork())
                .transpose()?
        } else {
            None
        };
        let (capacity, allocated) = architectures::kv_cache_allocation_tokens(&fork.cache)?;
        // Charge only after every copy succeeds; Drop releases exactly this charge.
        fork.kv_token_budget.replace(0, state.kv_cache_tokens);
        fork.kv_token_budget.replace_allocated(0, allocated);
        fork.kv_token_budget
            .replace_fixed_allocated(0, state.fixed_cache_allocation_tokens);
        fork.next_position = state.next_position;
        fork.kv_cache_tokens = state.kv_cache_tokens;
        fork.kv_cache_lane_capacity_tokens = capacity;
        fork.kv_cache_allocation_tokens = allocated;
        fork.fixed_cache_allocation_tokens = state.fixed_cache_allocation_tokens;
        fork.mrope_decode_delta = state.mrope_decode_delta;
        fork.has_embedded_prompt = state.has_embedded_prompt;
        fork.text_arithmetic = state.text_arithmetic;
        Ok(fork)
    }

    pub(crate) fn reuse_prompt(
        &mut self,
        scope: &str,
        tokens: &[u32],
        draft: bool,
    ) -> Result<Option<(PipelineStageSessionState, Option<Tensor>, usize)>> {
        let draft = draft && self.speculative.is_some();
        self.prune_prompt_cache();
        if !self.prompt_scope_allowed(scope) {
            return Ok(None);
        }
        let Ok(context) = TextRequestContext::new(tokens.len()) else {
            return Ok(None);
        };
        let desired = self.desired_text_arithmetic(context);
        let matches_structurally = |stage: &Self, entry: &PromptEntry| {
            entry.pending.is_none()
                && entry.scope == scope
                && entry.image_keys.is_empty()
                && entry.mrope_positions.is_none()
                && entry.draft == draft
                && (!draft || stage.session_speculative_ready(&entry.state))
                && tokens.starts_with(&entry.tokens)
                && TextArithmeticPolicy::compatible(
                    entry.state.text_arithmetic,
                    desired,
                    entry.tokens.len(),
                )
                && (entry.logits.is_some() || tokens.len() > entry.tokens.len())
                && stage.can_fork_prompt_state_structurally(&entry.state, false)
        };
        let find_direct_ram_match = |stage: &Self| {
            stage
                .prompt_cache
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    matches_structurally(stage, entry)
                        && stage.can_fork_additional_state(
                            entry.state.kv_cache_tokens,
                            entry.state.fixed_cache_allocation_tokens,
                        )
                })
                .max_by_key(|(index, entry)| (entry.tokens.len(), *index))
                .map(|(index, _)| index)
        };
        // Evaluate all structurally matching RAM entries in descending token
        // length (preferring direct fits on ties) so a shorter directly
        // forkable prefix never shadows a longer snapshot that fits after
        // idle eviction, and an oversized longest entry never shadows a
        // shorter feasible one.
        let find_best_feasible_ram_match = |stage: &Self| -> Option<(usize, usize, bool)> {
            let mut candidates: Vec<(usize, usize, bool)> = stage
                .prompt_cache
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| matches_structurally(stage, entry))
                .map(|(index, entry)| {
                    let direct = stage.can_fork_additional_state(
                        entry.state.kv_cache_tokens,
                        entry.state.fixed_cache_allocation_tokens,
                    );
                    (index, entry.tokens.len(), direct)
                })
                .collect();
            candidates.sort_by_key(|&(index, len, direct)| {
                (
                    std::cmp::Reverse(len),
                    std::cmp::Reverse(direct),
                    std::cmp::Reverse(index),
                )
            });
            candidates.into_iter().find(|&(index, _, direct)| {
                direct || stage.can_fork_ram_entry_after_idle_eviction(index)
            })
        };
        let best_ram_tokens = find_best_feasible_ram_match(self).map_or(0, |(_, len, _)| len);
        let min_disk_tokens = if best_ram_tokens == 0 {
            1
        } else {
            best_ram_tokens.saturating_add(DISK_OVER_RAM_MIN_TOKEN_GAIN)
        };
        if tokens.len() >= min_disk_tokens
            && let Some(restored) =
                self.try_restore_from_disk(scope, tokens, &[], None, draft, true, min_disk_tokens)?
        {
            return Ok(Some(restored));
        }
        let mut index = find_direct_ram_match(self);
        let direct_tokens = index.map_or(0, |idx| self.prompt_cache.entries[idx].tokens.len());
        if let Some((feasible_idx, feasible_tokens, direct)) = find_best_feasible_ram_match(self)
            && !direct
            && feasible_tokens > direct_tokens
            && self.prepare_kv_budget_for_ram_fork(feasible_idx)
        {
            index = find_direct_ram_match(self);
        }
        let Some(index) = index else {
            // A miss costs a full prefill. Report how close the best published
            // snapshot in this scope came, so a diverging prompt can be told
            // apart from an evicted or expired one.
            let published = self.prompt_cache.entries.iter().filter(|entry| {
                entry.pending.is_none() && entry.scope == scope && entry.draft == draft
            });
            let (snapshots, shared_tokens, snapshot_tokens) =
                published.fold((0usize, 0usize, 0usize), |(count, shared, len), entry| {
                    let common = entry
                        .tokens
                        .iter()
                        .zip(tokens)
                        .take_while(|(cached, wanted)| cached == wanted)
                        .count();
                    if count == 0 || common > shared {
                        (count + 1, common, entry.tokens.len())
                    } else {
                        (count + 1, shared, len)
                    }
                });
            tracing::info!(
                prompt_tokens = tokens.len(),
                draft_decoding = draft,
                snapshots,
                shared_tokens,
                snapshot_tokens,
                "Continuous prompt cache miss"
            );
            return Ok(None);
        };
        let entry = &self.prompt_cache.entries[index];
        let state = self.fork_prompt_state_with_draft(&entry.state, draft)?;
        let logits = entry.logits.clone();
        let reused = entry.tokens.len();
        let mut entry = self
            .prompt_cache
            .entries
            .remove(index)
            .expect("entry exists");
        entry.last_used = Instant::now();
        self.prompt_cache.entries.push_back(entry);
        tracing::info!(
            reused_prompt_tokens = reused,
            draft_decoding = draft,
            "Continuous prompt cache hit"
        );
        Ok(Some((state, logits, reused)))
    }

    /// Reuse the longest cached plain-text prefix strictly before the first
    /// image of a multimodal prompt. When `draft` is true, require a cached
    /// entry with a position-aligned speculative draft cache so post-image
    /// text decode can keep drafting; when `draft` is false, any matching
    /// prefix is eligible and any forked draft cache is dropped.
    pub(crate) fn reuse_prompt_prefix(
        &mut self,
        scope: &str,
        tokens: &[u32],
        draft: bool,
    ) -> Result<Option<(PipelineStageSessionState, usize)>> {
        let draft = draft && self.speculative.is_some();
        self.prune_prompt_cache();
        if !self.prompt_scope_allowed(scope) || tokens.is_empty() {
            return Ok(None);
        }
        let Ok(context) = TextRequestContext::new(tokens.len()) else {
            return Ok(None);
        };
        if self.desired_text_arithmetic(context).is_some() {
            return Ok(None);
        }
        let find_ram_match = |stage: &Self| {
            stage
                .prompt_cache
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    entry.pending.is_none()
                        && entry.scope == scope
                        && entry.image_keys.is_empty()
                        && entry.mrope_positions.is_none()
                        && entry.state.text_arithmetic.is_none()
                        && tokens.starts_with(&entry.tokens)
                        && stage.can_fork_prompt_state_with_embedded(&entry.state, false)
                        && (!draft
                            || (entry.draft
                                && entry.state.speculative_cache.as_ref().is_some_and(|cache| {
                                    cache.next_position() == entry.tokens.len()
                                })))
                })
                .max_by_key(|(_, entry)| (entry.tokens.len(), !entry.draft))
                .map(|(index, _)| index)
        };
        let best_ram_tokens =
            find_ram_match(self).map_or(0, |index| self.prompt_cache.entries[index].tokens.len());
        let min_disk_tokens = if best_ram_tokens == 0 {
            1
        } else {
            best_ram_tokens.saturating_add(DISK_OVER_RAM_MIN_TOKEN_GAIN)
        };
        if tokens.len() >= min_disk_tokens
            && let Some((state, _logits, reused)) =
                self.try_restore_from_disk(scope, tokens, &[], None, draft, false, min_disk_tokens)?
        {
            return Ok(Some((state, reused)));
        }
        let Some(index) = find_ram_match(self) else {
            return Ok(None);
        };
        let entry = &self.prompt_cache.entries[index];
        let state = self.fork_prompt_state_with_draft(&entry.state, draft)?;
        let reused = entry.tokens.len();
        let mut entry = self
            .prompt_cache
            .entries
            .remove(index)
            .expect("entry exists");
        entry.last_used = Instant::now();
        self.prompt_cache.entries.push_back(entry);
        tracing::info!(
            reused_prompt_tokens = reused,
            draft_decoding = draft,
            "Continuous prompt cache hit (multimodal text prefix)"
        );
        Ok(Some((state, reused)))
    }

    /// Reuse the longest cached prefix (plain-text or image-keyed) matching a
    /// multimodal prompt's token IDs, exact image span digests, and (when present)
    /// 3-axis M-RoPE coordinate schedule.
    pub(crate) fn reuse_multimodal_prompt(
        &mut self,
        scope: &str,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        mrope_positions: Option<&MropePositionIds>,
        draft: bool,
    ) -> Result<Option<(PipelineStageSessionState, Option<Tensor>, usize)>> {
        let draft = draft && self.speculative.is_some();
        self.prune_prompt_cache();
        if !self.prompt_scope_allowed(scope) || tokens.is_empty() {
            return Ok(None);
        }
        let Ok(context) = TextRequestContext::new(tokens.len()) else {
            return Ok(None);
        };
        if self.desired_text_arithmetic(context).is_some() {
            return Ok(None);
        }
        let mrope_prefix_matches = |entry: &PromptEntry| -> bool {
            let prefix_len = entry.tokens.len();
            match (mrope_positions, entry.mrope_positions.as_ref()) {
                (None, None) => true,
                (None, Some(_)) => false,
                (Some(query), Some(cached)) => {
                    cached.len() == prefix_len
                        && query.len() >= prefix_len
                        && query.temporal()[..prefix_len] == cached.temporal()[..]
                        && query.height()[..prefix_len] == cached.height()[..]
                        && query.width()[..prefix_len] == cached.width()[..]
                }
                (Some(query), None) => {
                    entry.image_keys.is_empty() && query.is_identity_prefix(prefix_len)
                }
            }
        };
        let find_ram_match = |stage: &Self| {
            stage
                .prompt_cache
                .entries
                .iter()
                .enumerate()
                .filter(|(_, entry)| {
                    entry.pending.is_none()
                        && entry.scope == scope
                        && entry.state.text_arithmetic.is_none()
                        && tokens.starts_with(&entry.tokens)
                        && prefix_image_keys_match(
                            image_keys,
                            &entry.image_keys,
                            entry.tokens.len(),
                        )
                        && mrope_prefix_matches(entry)
                        && (entry.logits.is_some() || tokens.len() > entry.tokens.len())
                        && stage.can_fork_prompt_state_with_options(
                            &entry.state,
                            !entry.image_keys.is_empty(),
                            entry.mrope_positions.is_some(),
                        )
                        && (!draft
                            || (entry.draft
                                && entry.state.speculative_cache.as_ref().is_some_and(|cache| {
                                    cache.next_position() == entry.tokens.len()
                                })))
                })
                .max_by_key(|(_, entry)| (entry.tokens.len(), !entry.draft))
                .map(|(index, _)| index)
        };
        let best_ram_tokens =
            find_ram_match(self).map_or(0, |index| self.prompt_cache.entries[index].tokens.len());
        let min_disk_tokens = if best_ram_tokens == 0 {
            1
        } else {
            best_ram_tokens.saturating_add(DISK_OVER_RAM_MIN_TOKEN_GAIN)
        };
        if tokens.len() >= min_disk_tokens
            && let Some(restored) = self.try_restore_from_disk(
                scope,
                tokens,
                image_keys,
                mrope_positions,
                draft,
                true,
                min_disk_tokens,
            )?
        {
            return Ok(Some(restored));
        }
        let Some(index) = find_ram_match(self) else {
            if tokens.len() >= 1024 {
                let (snapshots, shared_tokens, snapshot_tokens, image_match) = self
                    .prompt_cache
                    .entries
                    .iter()
                    .filter(|entry| entry.pending.is_none() && entry.scope == scope)
                    .fold(
                        (0usize, 0usize, 0usize, false),
                        |(count, best_shared, best_len, best_img), entry| {
                            let common = entry
                                .tokens
                                .iter()
                                .zip(tokens)
                                .take_while(|(a, b)| a == b)
                                .count();
                            let img_ok = prefix_image_keys_match(
                                image_keys,
                                &entry.image_keys,
                                entry.tokens.len(),
                            );
                            if count == 0 || common > best_shared {
                                (count + 1, common, entry.tokens.len(), img_ok)
                            } else {
                                (count + 1, best_shared, best_len, best_img)
                            }
                        },
                    );
                tracing::info!(
                    prompt_tokens = tokens.len(),
                    prompt_images = image_keys.len(),
                    draft_decoding = draft,
                    snapshots,
                    shared_tokens,
                    snapshot_tokens,
                    image_match,
                    "Continuous prompt cache miss (multimodal)"
                );
            }
            return Ok(None);
        };
        let entry = &self.prompt_cache.entries[index];
        let state = self.fork_prompt_state_with_draft(&entry.state, draft)?;
        let logits = entry.logits.clone();
        let reused = entry.tokens.len();
        let reused_images = entry.image_keys.len();
        let mut entry = self
            .prompt_cache
            .entries
            .remove(index)
            .expect("entry exists");
        entry.last_used = Instant::now();
        self.prompt_cache.entries.push_back(entry);
        tracing::info!(
            reused_prompt_tokens = reused,
            reused_images,
            draft_decoding = draft,
            "Continuous prompt cache hit (multimodal)"
        );
        Ok(Some((state, logits, reused)))
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg(test)]
    pub(crate) fn capture_prompt(
        &mut self,
        scope: &str,
        tokens: &[u32],
        draft: bool,
        state: &PipelineStageSessionState,
        logits: &Tensor,
        shared_prefix: bool,
    ) -> Result<Option<Arc<()>>> {
        self.capture_prompt_with_images(
            scope,
            tokens,
            &[],
            draft,
            state,
            logits,
            shared_prefix,
            &[],
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_prompt_with_images(
        &mut self,
        scope: &str,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        draft: bool,
        state: &PipelineStageSessionState,
        logits: &Tensor,
        shared_prefix: bool,
        prefix_tags: &[StoredPrefixTag],
    ) -> Result<Option<Arc<()>>> {
        self.capture_prompt_with_images_and_mrope(
            scope,
            tokens,
            image_keys,
            None,
            draft,
            state,
            logits,
            shared_prefix,
            prefix_tags,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_prompt_with_images_and_mrope(
        &mut self,
        scope: &str,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        mrope_positions: Option<MropePositionIds>,
        draft: bool,
        state: &PipelineStageSessionState,
        logits: &Tensor,
        shared_prefix: bool,
        prefix_tags: &[StoredPrefixTag],
    ) -> Result<Option<Arc<()>>> {
        let draft = draft && self.speculative.is_some();
        self.prune_prompt_cache();
        // Multimodal lookup (`reuse_multimodal_prompt`) requires no prompt-length
        // text arithmetic policy; avoid capturing unusable multimodal snapshots.
        if (!image_keys.is_empty() || mrope_positions.is_some())
            && TextRequestContext::new(tokens.len())
                .is_ok_and(|context| self.desired_text_arithmetic(context).is_some())
        {
            return Ok(None);
        }
        if let Some(positions) = mrope_positions.as_ref()
            && positions.len() != tokens.len()
        {
            return Ok(None);
        }
        // The disk copy is taken from the live state, so it does not depend
        // on this snapshot also fitting in memory. When an M-RoPE coordinate
        // schedule is present, blocks and checkpoints bind the 3-axis positions
        // and store the resulting decode delta in checkpoint metadata.
        self.persist_state_to_disk(
            scope,
            tokens,
            image_keys,
            mrope_positions.as_ref(),
            draft,
            state,
            prefix_tags,
            Some(logits),
            if shared_prefix {
                crate::disk_kv_cache::CheckpointKind::Shared
            } else {
                crate::disk_kv_cache::CheckpointKind::Turn
            },
        );
        let allow_embedded = !image_keys.is_empty();
        let allow_mrope = mrope_positions.is_some();
        let refusal = if !self.prompt_scope_allowed(scope) {
            Some("scope not allowed")
        } else if self.prompt_cache.max_entries == 0 || self.prompt_cache.max_bytes == 0 {
            Some("prompt cache disabled (zero entries or bytes)")
        } else if !self.can_fork_prompt_state_structurally_with_options(
            state,
            allow_embedded,
            allow_mrope,
        ) {
            Some("session state cannot be forked")
        } else if state.next_position != tokens.len() {
            Some("cache position does not match prompt length")
        } else if draft && !self.session_speculative_ready(state) {
            Some("draft cache position does not match target")
        } else {
            None
        };
        if let Some(reason) = refusal {
            tracing::info!(
                prompt_tokens = tokens.len(),
                next_position = state.next_position,
                kv_cache_tokens = state.kv_cache_tokens,
                fixed_cache_allocation_tokens = state.fixed_cache_allocation_tokens,
                same_budget = Arc::ptr_eq(&state.kv_token_budget, &self.kv_token_budget),
                embedded_prompt = state.has_embedded_prompt,
                mrope = state.mrope_decode_delta.is_some(),
                stage_allocated_tokens = self.total_kv_cache_allocation_tokens(),
                stage_kv_tokens = self.total_kv_cache_tokens(),
                max_total_kv_tokens = self.max_total_kv_tokens.unwrap_or(0),
                max_bytes = self.prompt_cache.max_bytes,
                max_entries = self.prompt_cache.max_entries,
                reason,
                "Prompt snapshot not captured"
            );
            return Ok(None);
        }
        let draft_bytes = if draft {
            state
                .speculative_cache
                .as_ref()
                .map_or(0, |cache| cache.live_bytes())
        } else {
            0
        };
        let mrope_bytes = mrope_positions
            .as_ref()
            .map_or(0, |p| p.len().saturating_mul(3 * size_of::<u32>()));
        let mut bytes = tokens
            .len()
            .saturating_mul(size_of::<u32>())
            .saturating_add(mrope_bytes)
            .saturating_add(scope.len())
            .saturating_add(
                logits
                    .elem_count()
                    .saturating_mul(logits.dtype().size_in_bytes()),
            )
            .saturating_add(draft_bytes);
        let mut attention_bytes = 0usize;
        let mut fixed_state_bytes = draft_bytes;
        for layer in state.cache.iter().flatten() {
            // Unsupported cache formats remain a cold prefill, not a request error.
            let Ok(layer_bytes) = architectures::live_layer_cache_bytes(layer) else {
                return Ok(None);
            };
            bytes = bytes.saturating_add(layer_bytes);
            if matches!(layer, architectures::LayerCache::Attention(_)) {
                attention_bytes = attention_bytes.saturating_add(layer_bytes);
            } else {
                fixed_state_bytes = fixed_state_bytes.saturating_add(layer_bytes);
            }
        }
        if bytes > self.prompt_cache.max_bytes {
            if tokens.len() >= 1024 {
                tracing::info!(
                    prompt_tokens = tokens.len(),
                    bytes,
                    max_bytes = self.prompt_cache.max_bytes,
                    "Prompt snapshot rejected: exceeds cache byte limit"
                );
            }
            return Ok(None);
        }
        let extra_allocation_slots = bytes
            .saturating_sub(attention_bytes)
            .saturating_sub(fixed_state_bytes)
            .div_ceil(
                usize::try_from(self.kv_budget_bytes_per_token)
                    .unwrap_or(usize::MAX)
                    .max(1),
            );
        // Do not let a one-off question evict its shared system/tool prefix.
        // Plan evictions before mutating so an un-admittable snapshot never
        // drops existing cached entries.
        let Some(victims) = self.plan_capture_evictions(
            bytes,
            state.kv_cache_tokens,
            state
                .fixed_cache_allocation_tokens
                .saturating_add(extra_allocation_slots),
            |entry| {
                shared_prefix
                    || !entry.shared_prefix
                    || entry.scope != scope
                    || entry.draft != draft
                    || !tokens.starts_with(&entry.tokens)
            },
        ) else {
            if tokens.len() >= 1024 {
                tracing::info!(
                    prompt_tokens = tokens.len(),
                    bytes,
                    max_bytes = self.prompt_cache.max_bytes,
                    allocated = self.total_kv_cache_allocation_tokens(),
                    kv_cache_tokens = state.kv_cache_tokens,
                    max_total_kv_tokens = self.max_total_kv_tokens.unwrap_or(0),
                    "Prompt snapshot rejected: exceeds cache or KV headroom"
                );
            }
            return Ok(None);
        };
        self.evict_planned_entries(victims);
        let snapshot = self.fork_prompt_state_with_draft(state, draft)?;
        let logits = architectures::copy_persistent_tensor(logits)?;
        // Control cannot interleave with this exclusive stage borrow. Keep the
        // fence at the actual insert as well as at capture admission.
        if !self.prompt_scope_allowed(scope) {
            return Ok(None);
        }
        let ticket = Arc::new(());
        self.kv_token_budget
            .replace_fixed_allocated(0, extra_allocation_slots);
        self.prompt_cache.entries.push_back(PromptEntry {
            scope: scope.to_owned(),
            tokens: tokens.to_vec(),
            image_keys: image_keys.to_vec(),
            mrope_positions,
            draft,
            shared_prefix,
            prefix_tags: prefix_tags.to_vec(),
            state: snapshot,
            logits: Some(logits),
            bytes,
            last_used: Instant::now(),
            pending: Some(Arc::downgrade(&ticket)),
            pins: Vec::new(),
            extra_allocation_slots,
            budget: self.kv_token_budget.clone(),
        });
        Ok(Some(ticket))
    }

    /// Whether this stage's KV format is supported by the disk-backed KV store.
    ///
    /// Quantized KV stages keep snapshots in RAM only: the on-disk block format
    /// stores dense F16 K/V rows, and restoring large dense caches on tight
    /// unified-memory hosts would defeat the memory savings of quantized KV.
    pub fn supports_disk_kv_cache(&self) -> bool {
        self.quant_config.is_none() && self.arch.family() != "deepseek4"
    }

    fn disk_cache_model_key(&self) -> String {
        let mut key = format!(
            "{}_l{}_h{}_v{}_d{}",
            self.family(),
            self.cache.len(),
            self.hidden_dim,
            self.vocab_size,
            usize::from(self.speculative.is_some()),
        );
        if let Some(config) = &self.quant_config {
            key.push_str(&format!("_q{}", config.bits));
        }
        if let Some(fp) = &self.disk_model_fingerprint {
            key.push_str("_m");
            key.push_str(fp);
        }
        if let Some(fp) = &self.disk_draft_fingerprint {
            key.push_str("_s");
            key.push_str(fp);
        }
        // A stage that holds part of a model caches state for its own layers
        // only. The whole-model key is left as it was.
        if !self.layer_range.is_solo() {
            key.push_str(&format!(
                "_r{}_{}",
                self.layer_range.start, self.layer_range.end
            ));
        }
        key
    }

    fn disk_kv_cache_identity_ready(&self) -> bool {
        #[cfg(test)]
        if self.disk_cache_dir_override.is_some() {
            return true;
        }
        self.disk_model_fingerprint.is_some()
            && (self.speculative.is_none() || self.disk_draft_fingerprint.is_some())
    }

    fn disk_prompt_cache_purge_dir(&self) -> Option<std::path::PathBuf> {
        if !self.supports_disk_kv_cache() || !self.disk_kv_cache_identity_ready() {
            return None;
        }
        #[cfg(test)]
        if let Some(dir) = &self.disk_cache_dir_override {
            return Some(dir.clone());
        }
        crate::disk_kv_cache::cache_dir(&self.disk_cache_model_key())
    }

    /// The folder this stage's prompt state is saved to, when prompt caching
    /// is enabled, saving to disk is on, and the stage's KV format supports it.
    pub fn disk_prompt_cache_dir(&self) -> Option<std::path::PathBuf> {
        if self.prompt_cache.max_entries == 0 || self.prompt_cache.max_bytes == 0 {
            return None;
        }
        self.disk_prompt_cache_purge_dir()
    }

    fn disk_prompt_cache_max_bytes(&self) -> u64 {
        #[cfg(test)]
        if self.disk_cache_dir_override.is_some() {
            return 1024 * 1024 * 1024;
        }
        crate::disk_kv_cache::max_disk_bytes()
    }

    fn listed_prompt_entries(&self) -> impl Iterator<Item = &PromptEntry> {
        self.prompt_cache.entries.iter().rev().filter(|entry| {
            entry.pending.is_none()
                && !entry.prefix_tags.is_empty()
                && entry.last_used.elapsed() < self.prompt_cache.ttl_for(&entry.scope)
                && self.prompt_scope_allowed(&entry.scope)
        })
    }

    /// Prefix tags of the published prompt snapshots held in memory, most
    /// recently used first.
    pub fn prompt_cache_memory_inventory(&self) -> Vec<PromptCacheInventoryEntry> {
        self.listed_prompt_entries()
            .flat_map(|entry| {
                let has_draft = entry.draft && entry.state.speculative_cache.is_some();
                entry
                    .prefix_tags
                    .iter()
                    .map(move |tag| PromptCacheInventoryEntry {
                        scope: entry.scope.clone(),
                        tag: tag.tag,
                        tokens: tag.tokens,
                        on_disk: false,
                        has_draft,
                    })
            })
            .collect()
    }

    /// Every tagged prefix a later prompt can resume from, newest first and
    /// at most `max_entries`: what is held in memory, then what is on disk.
    /// Reads checkpoint descriptions from disk, so call
    /// [`Self::prompt_cache_memory_inventory`] and
    /// [`crate::disk_prompt_cache_inventory`] separately to keep that read
    /// off the thread that runs the model.
    pub fn prompt_cache_inventory(&self, max_entries: usize) -> Vec<PromptCacheInventoryEntry> {
        let disk = self
            .disk_prompt_cache_dir()
            .map(|dir| crate::disk_kv_cache::disk_prompt_cache_inventory(&dir, max_entries))
            .unwrap_or_default();
        merge_prompt_cache_inventory(self.prompt_cache_memory_inventory(), disk, max_entries)
    }

    /// A number that changes whenever [`Self::prompt_cache_inventory`] may
    /// return something else: a snapshot is published, used, evicted or
    /// expires, or a checkpoint is written or removed. Cheap enough to
    /// compare on every scheduling step.
    pub fn prompt_cache_revision(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        // Another model, draft or range of layers lists other prefixes.
        self.family().hash(&mut hasher);
        self.quant_config.as_ref().map(|c| c.bits).hash(&mut hasher);
        self.disk_model_fingerprint.hash(&mut hasher);
        self.disk_draft_fingerprint.hash(&mut hasher);
        (self.layer_range.start, self.layer_range.end).hash(&mut hasher);
        for entry in self.listed_prompt_entries() {
            entry.scope.hash(&mut hasher);
            (entry.draft && entry.state.speculative_cache.is_some()).hash(&mut hasher);
            entry.prefix_tags.hash(&mut hasher);
        }
        let cache_enabled = self.prompt_cache.max_entries > 0 && self.prompt_cache.max_bytes > 0;
        cache_enabled.hash(&mut hasher);
        if cache_enabled && self.supports_disk_kv_cache() && self.disk_kv_cache_identity_ready() {
            crate::disk_kv_cache::store_revision().hash(&mut hasher);
        }
        hasher.finish()
    }

    /// Where the next disk checkpoint falls after `start` prompt tokens, if
    /// the disk cache is on. Prompt processing stops there to save its state.
    pub(crate) fn next_disk_checkpoint(&self, start: usize) -> Option<usize> {
        let dir = self.disk_prompt_cache_dir()?;
        let interval = crate::disk_kv_cache::checkpoint_interval(&dir, self.speculative.is_some());
        let next = (start / interval + 1).checked_mul(interval)?;
        (next >= crate::disk_kv_cache::min_tokens()).then_some(next)
    }

    /// Save the state reached part-way through a prompt, so a later prompt
    /// that shares only this much can resume here. Nothing is kept in memory.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn persist_disk_checkpoint(
        &self,
        scope: &str,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        mrope_positions: Option<&MropePositionIds>,
        draft: bool,
        state: &PipelineStageSessionState,
        prefix_tags: &[StoredPrefixTag],
    ) {
        self.persist_state_to_disk(
            scope,
            tokens,
            image_keys,
            mrope_positions,
            draft,
            state,
            prefix_tags,
            None,
            crate::disk_kv_cache::CheckpointKind::Grid,
        );
    }

    /// Save a state positioned right after `tokens` to the disk cache, if it
    /// is on and the state is one a later prompt could resume from.
    #[allow(clippy::too_many_arguments)]
    fn persist_state_to_disk(
        &self,
        scope: &str,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        mrope_positions: Option<&MropePositionIds>,
        draft: bool,
        state: &PipelineStageSessionState,
        prefix_tags: &[StoredPrefixTag],
        logits: Option<&Tensor>,
        kind: crate::disk_kv_cache::CheckpointKind,
    ) {
        let draft = draft && self.speculative.is_some();
        if tokens.len() < crate::disk_kv_cache::min_tokens() {
            return;
        }
        let Some(dir) = self.disk_prompt_cache_dir() else {
            return;
        };
        if !self.prompt_scope_allowed(scope)
            || scope.starts_with(RESERVED_PROMPT_SCOPE_PREFIX)
            || self.prompt_cache.max_entries == 0
            || self.prompt_cache.max_bytes == 0
            || !Arc::ptr_eq(&state.kv_token_budget, &self.kv_token_budget)
            || (state.has_embedded_prompt && image_keys.is_empty())
            || (state.mrope_decode_delta.is_some() && mrope_positions.is_none())
            || mrope_positions.is_some_and(|positions| positions.len() != tokens.len())
            || image_keys
                .iter()
                .any(|key| key.start < tokens.len() && tokens.len() < key.start.saturating_add(key.len))
            // Rows computed under a prompt-length-dependent arithmetic rule
            // are not a prefix of any other prompt's rows.
            || state.text_arithmetic.is_some()
            || TextRequestContext::new(tokens.len())
                .is_ok_and(|context| self.desired_text_arithmetic(context).is_some())
            || state.next_position != tokens.len()
            || state.next_position != state.kv_cache_tokens
            || (draft && !self.session_speculative_ready(state))
        {
            return;
        }
        let sliding_layers = self.arch.rolling_evicted_kv_mask();
        let sliding_draft_layers = self
            .speculative
            .as_ref()
            .map_or_else(Vec::new, |draft| draft.rolling_evicted_kv_mask());
        if let Err(error) = crate::disk_kv_cache::save_snapshot(
            &dir,
            self.disk_prompt_cache_max_bytes(),
            crate::disk_kv_cache::SnapshotSource {
                scope,
                draft,
                tokens,
                image_keys,
                mrope_positions,
                mrope_decode_delta: state.mrope_decode_delta,
                cache: &state.cache,
                speculative: draft.then_some(state.speculative_cache.as_ref()).flatten(),
                sliding_layers: &sliding_layers,
                sliding_draft_layers: &sliding_draft_layers,
                prefix_tags,
                logits,
                has_embedded_prompt: state.has_embedded_prompt,
                fixed_cache_allocation_tokens: state.fixed_cache_allocation_tokens,
                kind,
            },
        ) {
            tracing::warn!(%error, "Could not save a disk KV snapshot");
        }
    }

    /// Publish a previously captured split-stage prompt snapshot.
    pub fn publish_split_prompt(&mut self, ticket: &Arc<()>) {
        self.publish_prompt(ticket);
    }

    /// Next disk checkpoint boundary for a split stage during prefill.
    pub fn split_next_disk_checkpoint(&self, start: usize, prompt_len: usize) -> Option<usize> {
        let context = TextRequestContext::new(prompt_len).ok()?;
        if self.desired_text_arithmetic(context).is_some() {
            return None;
        }
        let boundary = self.next_disk_checkpoint(start)?;
        (boundary < prompt_len).then_some(boundary)
    }

    /// Sorted ascending prompt positions this split stage can restore for
    /// `(scope, tokens)` from RAM or disk. Tail stages require logits when
    /// resuming at `tokens.len()`; non-tail stages never hold logits.
    pub fn split_cache_positions(&self, scope: &str, tokens: &[u32]) -> Vec<usize> {
        if !self.prompt_scope_allowed(scope) || tokens.is_empty() {
            return Vec::new();
        }
        let Ok(context) = TextRequestContext::new(tokens.len()) else {
            return Vec::new();
        };
        if self.desired_text_arithmetic(context).is_some() {
            return Vec::new();
        }
        let is_tail = self.position == crate::StagePosition::Tail;
        let mut positions = std::collections::BTreeSet::new();
        for entry in &self.prompt_cache.entries {
            if entry.pending.is_none()
                && entry.last_used.elapsed() < self.prompt_cache.ttl_for(scope)
                && entry.scope == scope
                && !entry.draft
                && entry.image_keys.is_empty()
                && entry.state.text_arithmetic.is_none()
                && tokens.starts_with(&entry.tokens)
                && self.can_fork_prompt_state_with_embedded(&entry.state, false)
            {
                let pos = entry.tokens.len();
                if pos > 0 && (!is_tail || pos < tokens.len() || entry.logits.is_some()) {
                    positions.insert(pos);
                }
            }
        }
        if tokens.len() >= crate::disk_kv_cache::min_tokens()
            && let Some(dir) = self.disk_prompt_cache_dir()
        {
            let stage_fixed = self.fixed_cache_budget_tokens();
            for (pos, _disk_fixed) in crate::disk_kv_cache::available_resume_candidates(
                &dir,
                scope,
                tokens,
                &[],
                None,
                false,
                is_tail,
            ) {
                if self.can_admit_disk_restore_after_idle_eviction(pos, stage_fixed) {
                    positions.insert(pos);
                }
            }
        }
        positions.into_iter().collect()
    }

    /// Like [`Self::split_cache_positions`], and pins every matched RAM entry
    /// for the lifetime of the returned lease so concurrent traffic cannot
    /// evict a proposed prefix between `CACHE_PROPOSE` and `CACHE_COMMIT`.
    pub fn pin_split_cache_positions(
        &mut self,
        scope: &str,
        tokens: &[u32],
    ) -> (Vec<usize>, Arc<()>) {
        let lease = Arc::new(());
        if !self.prompt_scope_allowed(scope) || tokens.is_empty() {
            return (Vec::new(), lease);
        }
        let Ok(context) = TextRequestContext::new(tokens.len()) else {
            return (Vec::new(), lease);
        };
        if self.desired_text_arithmetic(context).is_some() {
            return (Vec::new(), lease);
        }
        let is_tail = self.position == crate::StagePosition::Tail;
        let ttl = self.prompt_cache.ttl_for(scope);
        let mut positions = std::collections::BTreeSet::new();
        let mut matched_indices = Vec::new();
        for (index, entry) in self.prompt_cache.entries.iter().enumerate() {
            if entry.pending.is_none()
                && entry.last_used.elapsed() < ttl
                && entry.scope == scope
                && !entry.draft
                && entry.image_keys.is_empty()
                && entry.state.text_arithmetic.is_none()
                && tokens.starts_with(&entry.tokens)
                && self.can_fork_prompt_state_with_embedded(&entry.state, false)
            {
                let pos = entry.tokens.len();
                if pos > 0 && (!is_tail || pos < tokens.len() || entry.logits.is_some()) {
                    positions.insert(pos);
                    matched_indices.push(index);
                }
            }
        }
        let weak = Arc::downgrade(&lease);
        for index in matched_indices {
            let entry = &mut self.prompt_cache.entries[index];
            entry.pins.retain(|pin| pin.strong_count() > 0);
            entry.pins.push(weak.clone());
        }
        if tokens.len() >= crate::disk_kv_cache::min_tokens()
            && let Some(dir) = self.disk_prompt_cache_dir()
        {
            let stage_fixed = self.fixed_cache_budget_tokens();
            for (pos, _disk_fixed) in crate::disk_kv_cache::available_resume_candidates(
                &dir,
                scope,
                tokens,
                &[],
                None,
                false,
                is_tail,
            ) {
                if self.can_admit_disk_restore_after_idle_eviction(pos, stage_fixed) {
                    positions.insert(pos);
                }
            }
        }
        (positions.into_iter().collect(), lease)
    }

    /// Restore this split stage's session state at the exact agreed position
    /// `target_position`, checking RAM first and falling back to disk.
    pub fn restore_split_session(
        &mut self,
        scope: &str,
        tokens: &[u32],
        target_position: usize,
    ) -> Result<Option<(PipelineStageSessionState, Option<Tensor>)>> {
        self.prune_prompt_cache();
        if !self.prompt_scope_allowed(scope)
            || target_position == 0
            || target_position > tokens.len()
        {
            return Ok(None);
        }
        let Ok(context) = TextRequestContext::new(tokens.len()) else {
            return Ok(None);
        };
        if self.desired_text_arithmetic(context).is_some() {
            return Ok(None);
        }
        let is_tail = self.position == crate::StagePosition::Tail;
        let find_ram_match = |stage: &Self, check_budget: bool| {
            stage
                .prompt_cache
                .entries
                .iter()
                .enumerate()
                .find(|(_, entry)| {
                    entry.pending.is_none()
                        && entry.scope == scope
                        && !entry.draft
                        && entry.image_keys.is_empty()
                        && entry.state.text_arithmetic.is_none()
                        && entry.tokens.len() == target_position
                        && tokens.starts_with(&entry.tokens)
                        && (!is_tail || target_position < tokens.len() || entry.logits.is_some())
                        && if check_budget {
                            stage.can_fork_prompt_state_with_embedded(&entry.state, false)
                        } else {
                            stage.can_fork_prompt_state_structurally(&entry.state, false)
                        }
                })
                .map(|(index, _)| index)
        };
        let mut ram_idx = find_ram_match(self, true);
        if ram_idx.is_none()
            && let Some(structural_idx) = find_ram_match(self, false)
            && self.prepare_kv_budget_for_ram_fork(structural_idx)
        {
            ram_idx = find_ram_match(self, true);
        }
        if let Some(index) = ram_idx {
            let entry = &self.prompt_cache.entries[index];
            let state = self.fork_prompt_state_with_draft(&entry.state, false)?;
            let logits = entry.logits.clone();
            let mut entry = self
                .prompt_cache
                .entries
                .remove(index)
                .expect("entry exists");
            entry.last_used = Instant::now();
            self.prompt_cache.entries.push_back(entry);
            tracing::info!(
                reused_prompt_tokens = target_position,
                stage_position = ?self.position,
                "Split stage prompt cache hit (RAM)"
            );
            return Ok(Some((state, logits)));
        }
        if tokens.len() < crate::disk_kv_cache::min_tokens() {
            return Ok(None);
        }
        let Some(dir) = self.disk_prompt_cache_dir() else {
            return Ok(None);
        };
        let device = self.device.clone();
        let charged_fixed = self.fixed_cache_budget_tokens();
        let restored = match crate::disk_kv_cache::load_snapshot_at_admitted(
            &dir,
            scope,
            tokens,
            &[],
            None,
            false,
            target_position,
            is_tail,
            &device,
            |reused, _disk_fixed, phase| match phase {
                crate::disk_kv_cache::RestoreAdmitPhase::Check => {
                    self.can_admit_disk_restore_after_idle_eviction(reused, charged_fixed)
                }
                crate::disk_kv_cache::RestoreAdmitPhase::Commit => {
                    self.prepare_kv_budget_for_restore(reused, charged_fixed)
                }
            },
        ) {
            Ok(Some(restored)) => restored,
            Ok(None) => return Ok(None),
            Err(error) => {
                tracing::warn!(%error, "Could not restore split stage disk KV snapshot");
                return Ok(None);
            }
        };
        let reused = restored.reused;
        let (capacity, allocated) = architectures::kv_cache_allocation_tokens(&restored.cache)?;
        let mut state = self.new_session_state();
        self.kv_token_budget.replace(0, reused);
        self.kv_token_budget.replace_allocated(0, allocated);
        self.kv_token_budget
            .replace_fixed_allocated(0, charged_fixed);
        state.cache = restored.cache;
        state.speculative_cache = restored.speculative_cache;
        state.next_position = reused;
        state.kv_cache_tokens = reused;
        state.kv_cache_lane_capacity_tokens = capacity;
        state.kv_cache_allocation_tokens = allocated;
        state.fixed_cache_allocation_tokens = charged_fixed;
        state.has_embedded_prompt = restored.has_embedded_prompt;
        state.mrope_decode_delta = restored.mrope_decode_delta;
        Ok(Some((state, restored.logits)))
    }

    /// Persist a split stage's layer slice at `tokens` (to disk, and to RAM
    /// when `is_turn_end`). Non-tail stages pass `logits = None`.
    #[allow(clippy::too_many_arguments)]
    pub fn capture_split_prompt(
        &mut self,
        scope: &str,
        tokens: &[u32],
        full_prompt_tokens: usize,
        state: &PipelineStageSessionState,
        logits: Option<&Tensor>,
        prefix_tags: &[PromptPrefixTag],
        is_turn_end: bool,
    ) -> Result<Option<Arc<()>>> {
        self.prune_prompt_cache();
        // Split cache lookup rejects prompt-length-dependent arithmetic rules;
        // skip capture so unusable snapshots never occupy RAM/disk or inventory.
        let Ok(context) = TextRequestContext::new(full_prompt_tokens) else {
            return Ok(None);
        };
        if state.text_arithmetic.is_some() || self.desired_text_arithmetic(context).is_some() {
            return Ok(None);
        }
        let stored_tags: Vec<StoredPrefixTag> = prefix_tags
            .iter()
            .map(|tag| StoredPrefixTag {
                tag: tag.tag,
                tokens: tag.estimated_tokens(full_prompt_tokens),
            })
            .filter(|tag| tag.tokens > 0 && tag.tokens <= tokens.len())
            .collect();
        self.persist_state_to_disk(
            scope,
            tokens,
            &[],
            None,
            false,
            state,
            &stored_tags,
            logits,
            if is_turn_end {
                crate::disk_kv_cache::CheckpointKind::Turn
            } else {
                crate::disk_kv_cache::CheckpointKind::Grid
            },
        );
        if !is_turn_end {
            return Ok(None);
        }
        if !self.prompt_scope_allowed(scope)
            || self.prompt_cache.max_entries == 0
            || self.prompt_cache.max_bytes == 0
            || !self.can_fork_prompt_state_structurally(state, false)
            || state.next_position != tokens.len()
        {
            return Ok(None);
        }
        let logits_bytes = logits.map_or(0, |l| {
            l.elem_count().saturating_mul(l.dtype().size_in_bytes())
        });
        let mut bytes = tokens
            .len()
            .saturating_mul(size_of::<u32>())
            .saturating_add(scope.len())
            .saturating_add(logits_bytes);
        let mut attention_bytes = 0usize;
        let mut fixed_state_bytes = 0usize;
        for layer in state.cache.iter().flatten() {
            let Ok(layer_bytes) = architectures::live_layer_cache_bytes(layer) else {
                return Ok(None);
            };
            bytes = bytes.saturating_add(layer_bytes);
            if matches!(layer, architectures::LayerCache::Attention(_)) {
                attention_bytes = attention_bytes.saturating_add(layer_bytes);
            } else {
                fixed_state_bytes = fixed_state_bytes.saturating_add(layer_bytes);
            }
        }
        if bytes > self.prompt_cache.max_bytes {
            return Ok(None);
        }
        let extra_allocation_slots = bytes
            .saturating_sub(attention_bytes)
            .saturating_sub(fixed_state_bytes)
            .div_ceil(
                usize::try_from(self.kv_budget_bytes_per_token)
                    .unwrap_or(usize::MAX)
                    .max(1),
            );
        let Some(victims) = self.plan_capture_evictions(
            bytes,
            state.kv_cache_tokens,
            state
                .fixed_cache_allocation_tokens
                .saturating_add(extra_allocation_slots),
            |_| true,
        ) else {
            return Ok(None);
        };
        self.evict_planned_entries(victims);
        let snapshot = self.fork_prompt_state_with_draft(state, false)?;
        let copied_logits = logits
            .map(architectures::copy_persistent_tensor)
            .transpose()?;
        if !self.prompt_scope_allowed(scope) {
            return Ok(None);
        }
        let ticket = Arc::new(());
        self.kv_token_budget
            .replace_fixed_allocated(0, extra_allocation_slots);
        self.prompt_cache.entries.push_back(PromptEntry {
            scope: scope.to_owned(),
            tokens: tokens.to_vec(),
            image_keys: Vec::new(),
            mrope_positions: None,
            draft: false,
            shared_prefix: false,
            prefix_tags: stored_tags,
            state: snapshot,
            logits: copied_logits,
            bytes,
            last_used: Instant::now(),
            pending: Some(Arc::downgrade(&ticket)),
            pins: Vec::new(),
            extra_allocation_slots,
            budget: self.kv_token_budget.clone(),
        });
        Ok(Some(ticket))
    }

    /// Non-destructive check of whether restoring `restored_tokens` + `fixed_slots`
    /// fits within the stage's KV budget now or after evicting unpinned idle RAM
    /// prompt snapshots.
    fn can_admit_disk_restore_after_idle_eviction(
        &self,
        restored_tokens: usize,
        fixed_slots: usize,
    ) -> bool {
        let Ok(needed_attn) =
            self.predicted_allocation_for_cache(restored_tokens.max(1), true, 0, 0)
        else {
            return false;
        };
        let needed_fixed = fixed_slots.max(self.fixed_cache_budget_tokens());
        if self.can_admit_additional_state(needed_attn, needed_fixed) {
            return true;
        }
        let (mut evict_attn, mut evict_retained, mut evict_fixed) = (0usize, 0usize, 0usize);
        for entry in &self.prompt_cache.entries {
            if !entry.is_pinned() {
                evict_attn = evict_attn.saturating_add(entry.state.kv_cache_allocation_tokens);
                evict_retained = evict_retained.saturating_add(entry.state.kv_cache_tokens);
                evict_fixed = evict_fixed
                    .saturating_add(entry.state.fixed_cache_allocation_tokens)
                    .saturating_add(entry.extra_allocation_slots);
            }
        }
        self.can_admit_additional_state_after_eviction(
            needed_attn,
            needed_fixed,
            evict_attn,
            evict_retained,
            evict_fixed,
        )
    }

    /// Check whether restoring `restored_tokens` + `fixed_slots` from disk
    /// fits within the stage's KV budget, evicting idle RAM prompt snapshots
    /// (and flushing Metal buffers) if needed before any disk I/O starts.
    fn prepare_kv_budget_for_restore(
        &mut self,
        restored_tokens: usize,
        fixed_slots: usize,
    ) -> bool {
        if !self.can_admit_disk_restore_after_idle_eviction(restored_tokens, fixed_slots) {
            return false;
        }
        let Ok(needed_attn) =
            self.predicted_allocation_for_cache(restored_tokens.max(1), true, 0, 0)
        else {
            return false;
        };
        let needed_fixed = fixed_slots.max(self.fixed_cache_budget_tokens());
        if !self.can_admit_additional_state(needed_attn, needed_fixed) {
            let before = self.prompt_cache.entries.len();
            self.release_prompt_cache_under_pressure_for(needed_attn, needed_fixed);
            if self.prompt_cache.entries.len() < before && self.device.is_metal() {
                let _ = self.device.synchronize();
            }
        }
        self.can_admit_additional_state(needed_attn, needed_fixed)
    }

    /// Restore the longest stored prefix of `tokens` covering at least
    /// `min_reused_tokens`. Returns the state, the logits when the whole prompt
    /// was stored, and how many tokens it covers.
    #[allow(clippy::too_many_arguments)]
    fn try_restore_from_disk(
        &mut self,
        scope: &str,
        tokens: &[u32],
        image_keys: &[ImageSpanKey],
        mrope_positions: Option<&MropePositionIds>,
        draft: bool,
        require_logits_at_end: bool,
        min_reused_tokens: usize,
    ) -> Result<Option<(PipelineStageSessionState, Option<Tensor>, usize)>> {
        let draft = draft && self.speculative.is_some();
        if !self.prompt_scope_allowed(scope)
            || tokens.len() < crate::disk_kv_cache::min_tokens()
            || mrope_positions.is_some_and(|positions| positions.len() < tokens.len())
        {
            return Ok(None);
        }
        if TextRequestContext::new(tokens.len())
            .is_ok_and(|context| self.desired_text_arithmetic(context).is_some())
        {
            return Ok(None);
        }
        let Some(dir) = self.disk_prompt_cache_dir() else {
            return Ok(None);
        };
        let device = self.device.clone();
        let charged_fixed = self.fixed_cache_budget_tokens();
        let restored = match crate::disk_kv_cache::load_best_snapshot_admitted(
            &dir,
            scope,
            tokens,
            image_keys,
            mrope_positions,
            draft,
            min_reused_tokens,
            require_logits_at_end,
            &device,
            |reused, _disk_fixed, phase| match phase {
                crate::disk_kv_cache::RestoreAdmitPhase::Check => {
                    self.can_admit_disk_restore_after_idle_eviction(reused, charged_fixed)
                }
                crate::disk_kv_cache::RestoreAdmitPhase::Commit => {
                    self.prepare_kv_budget_for_restore(reused, charged_fixed)
                }
            },
        ) {
            Ok(Some(restored)) => restored,
            Ok(None) => return Ok(None),
            Err(error) => {
                // A damaged cache file costs a cold prefill, not the request.
                tracing::warn!(%error, "Could not restore a disk KV snapshot");
                return Ok(None);
            }
        };
        let reused = restored.reused;
        let (capacity, allocated) = architectures::kv_cache_allocation_tokens(&restored.cache)?;
        let mut state = self.new_session_state();
        self.kv_token_budget.replace(0, reused);
        self.kv_token_budget.replace_allocated(0, allocated);
        self.kv_token_budget
            .replace_fixed_allocated(0, charged_fixed);
        state.cache = restored.cache;
        state.speculative_cache = restored.speculative_cache;
        state.next_position = reused;
        state.kv_cache_tokens = reused;
        state.kv_cache_lane_capacity_tokens = capacity;
        state.kv_cache_allocation_tokens = allocated;
        state.fixed_cache_allocation_tokens = charged_fixed;
        state.has_embedded_prompt = restored.has_embedded_prompt;
        state.mrope_decode_delta = restored.mrope_decode_delta;
        Ok(Some((state, restored.logits, reused)))
    }

    /// Transfer a fenced input boundary for an explicit caller cancellation in
    /// a reserved scope, never a generated tail. The session validates
    /// provenance; this layer rechecks registration, admission and charges.
    pub(crate) fn retain_cancelled_input(
        &mut self,
        scope: &str,
        tokens: &[u32],
        draft: bool,
        state: &mut PipelineStageSessionState,
    ) -> bool {
        let draft = draft && self.speculative.is_some();
        self.prune_prompt_cache();
        if !self.reserved_prompt_scope_registered(scope)
            || draft
            || self.prompt_cache.max_entries == 0
            || self.prompt_cache.max_bytes == 0
            || state.resume_invalidated
            || state.speculative_cache.is_some()
            || !self.can_fork_prompt_state_structurally(state, false)
            || state.next_position != tokens.len()
        {
            return false;
        }
        let metadata_bytes = tokens
            .len()
            .saturating_mul(size_of::<u32>())
            .saturating_add(scope.len());
        let mut bytes = metadata_bytes;
        for layer in state.cache.iter().flatten() {
            let Ok(live) = architectures::live_layer_cache_bytes(layer) else {
                return false;
            };
            bytes = bytes.saturating_add(live);
        }
        if bytes > self.prompt_cache.max_bytes {
            return false;
        }
        let extra_allocation_slots = metadata_bytes.div_ceil(
            usize::try_from(self.kv_budget_bytes_per_token)
                .unwrap_or(usize::MAX)
                .max(1),
        );
        // KV and fixed-state charges move with the state. Only identity is new.
        let Some(victims) =
            self.plan_capture_evictions(bytes, 0, extra_allocation_slots, |entry| {
                !entry.shared_prefix
                    || entry.scope != scope
                    || entry.draft != draft
                    || !tokens.starts_with(&entry.tokens)
            })
        else {
            return false;
        };
        if !self.reserved_prompt_scope_registered(scope) {
            return false;
        }
        self.evict_planned_entries(victims);
        let snapshot = std::mem::replace(state, self.new_session_state());
        self.kv_token_budget
            .replace_fixed_allocated(0, extra_allocation_slots);
        self.prompt_cache.entries.push_back(PromptEntry {
            scope: scope.to_owned(),
            tokens: tokens.to_vec(),
            image_keys: Vec::new(),
            mrope_positions: None,
            draft,
            shared_prefix: false,
            prefix_tags: Vec::new(),
            state: snapshot,
            logits: None,
            bytes,
            last_used: Instant::now(),
            pending: None,
            pins: Vec::new(),
            extra_allocation_slots,
            budget: self.kv_token_budget.clone(),
        });
        true
    }

    pub(crate) fn publish_prompt(&mut self, ticket: &Arc<()>) -> bool {
        self.prune_prompt_cache();
        let index = self.prompt_cache.entries.iter().position(|entry| {
            entry
                .pending
                .as_ref()
                .is_some_and(|pending| pending.ptr_eq(&Arc::downgrade(ticket)))
        });
        if let Some(index) = index {
            let mut entry = self
                .prompt_cache
                .entries
                .remove(index)
                .expect("entry exists");
            entry.pending = None;
            entry.last_used = Instant::now();
            tracing::info!(
                prompt_tokens = entry.tokens.len(),
                bytes = entry.bytes,
                "Retained continuous prompt cache"
            );
            // Move the newly published snapshot to the MRU back so LRU eviction
            // tracks actual publication/use order rather than capture order.
            self.prompt_cache.entries.push_back(entry);
            return true;
        }
        tracing::info!(
            entries = self.prompt_cache.entries.len(),
            "Prompt snapshot not retained: its pending entry was already pruned"
        );
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::architectures::{KvCache, LayerCache, StageInput, StageOutput};
    use crate::continuous::GenerationSession;
    use crate::sampling::SamplingParams;
    use crate::session_state_tests::{preallocated_test_stage, test_stage};

    include!("prompt_cache_model_audit_tests.rs");

    #[test]
    fn a_stage_holding_part_of_a_model_has_its_own_disk_cache_key() {
        let mut stage = test_stage();
        let whole = stage.disk_cache_model_key();
        stage.layer_range = crate::LayerRange::new(0, 20, 40);
        let head = stage.disk_cache_model_key();
        stage.layer_range = crate::LayerRange::new(20, 40, 40);
        let tail = stage.disk_cache_model_key();
        assert_eq!(head, format!("{whole}_r0_20"));
        assert_eq!(tail, format!("{whole}_r20_40"));
        // Another whole model keeps the key it always had.
        stage.layer_range = crate::LayerRange::solo(40);
        assert_eq!(stage.disk_cache_model_key(), whole);
    }

    #[test]
    fn quantized_kv_stage_disables_disk_cache_and_isolates_model_key() -> Result<()> {
        let mut stage = test_stage();
        let f16_key = stage.disk_cache_model_key();
        assert!(stage.supports_disk_kv_cache());

        stage.quant_config = Some(Arc::new(crate::turboquant::TurboQuantConfig::try_new(
            8, 64, 42,
        )?));
        let q8_key = stage.disk_cache_model_key();
        assert_ne!(q8_key, f16_key);
        assert!(q8_key.contains("_q8"), "expected _q8 in key: {q8_key}");
        assert!(!stage.supports_disk_kv_cache());
        assert!(stage.disk_prompt_cache_dir().is_none());
        assert!(stage.next_disk_checkpoint(0).is_none());
        let tokens = vec![1u32; crate::disk_kv_cache::min_tokens() + 64];
        assert!(
            stage
                .try_restore_from_disk("owner", &tokens, &[], None, false, true, 1)?
                .is_none()
        );
        assert!(
            stage
                .restore_split_session("owner", &tokens, tokens.len())?
                .is_none()
        );
        Ok(())
    }

    #[test]
    fn tagged_snapshots_are_listed_once_published_and_change_the_revision() -> Result<()> {
        use candle_core::{DType, Device};
        let mut stage = test_stage();
        stage.kv_budget_bytes_per_token = 1;
        stage.vocab_size = 256;
        stage.set_max_total_kv_tokens(32768)?;
        let mut state = stage.new_session_state();
        let row = Tensor::ones((1, 1, 1, 1), DType::F16, &Device::Cpu)?;
        state.cache[0] = Some(LayerCache::Attention(KvCache::F16 {
            k: row.clone(),
            v: row,
        }));
        state.next_position = 1;
        state.kv_cache_tokens = 1;
        state.kv_cache_lane_capacity_tokens = 1;
        state.kv_cache_allocation_tokens = 1;
        state.kv_token_budget.add(1);
        state.kv_token_budget.replace_allocated(0, 1);
        let logits = Tensor::zeros(256, DType::F32, &Device::Cpu)?;

        let empty = stage.prompt_cache_revision();
        let tags = [StoredPrefixTag { tag: 9, tokens: 1 }];
        let ticket = stage
            .capture_prompt_with_images("owner", &[0], &[], false, &state, &logits, false, &tags)?
            .expect("the snapshot fits");
        // A snapshot cannot be resumed from until its request has finished.
        assert!(stage.prompt_cache_memory_inventory().is_empty());
        stage.publish_prompt(&ticket);
        assert_eq!(
            stage.prompt_cache_memory_inventory(),
            [PromptCacheInventoryEntry {
                scope: "owner".into(),
                tag: 9,
                tokens: 1,
                on_disk: false,
                has_draft: false,
            }]
        );
        let published = stage.prompt_cache_revision();
        assert_ne!(published, empty);
        stage.clear_prompt_cache();
        assert!(stage.prompt_cache_memory_inventory().is_empty());
        assert_ne!(stage.prompt_cache_revision(), published);
        Ok(())
    }

    #[test]
    fn merged_inventory_lists_each_prefix_once_as_held_in_memory() {
        let entry = |tag, tokens, on_disk| PromptCacheInventoryEntry {
            scope: "s".into(),
            tag,
            tokens,
            on_disk,
            has_draft: false,
        };
        let merged = merge_prompt_cache_inventory(
            vec![entry(1, 100, false)],
            vec![entry(1, 120, true), entry(2, 50, true), entry(3, 10, true)],
            2,
        );
        assert_eq!(merged, [entry(1, 120, false), entry(2, 50, true)]);

        let plain = PromptCacheInventoryEntry {
            scope: "s".into(),
            tag: 9,
            tokens: 80,
            on_disk: false,
            has_draft: false,
        };
        let draft = PromptCacheInventoryEntry {
            has_draft: true,
            tokens: 150,
            ..plain.clone()
        };
        let distinct = merge_prompt_cache_inventory(vec![plain.clone()], vec![draft.clone()], 8);
        assert_eq!(distinct, [plain, draft]);
    }

    #[test]
    fn automatic_snapshot_admission_tracks_bounded_headroom_and_explicit_disable() -> Result<()> {
        use candle_core::{DType, Device};
        let mut stage = test_stage();
        stage.kv_budget_bytes_per_token = 1;
        stage.vocab_size = 256;
        stage.set_max_total_kv_tokens(8192)?;
        let mut state = stage.new_session_state();
        let row = Tensor::ones((1, 1, 1, 1), DType::F16, &Device::Cpu)?;
        state.cache[0] = Some(LayerCache::Attention(KvCache::F16 {
            k: row.clone(),
            v: row,
        }));
        state.next_position = 1;
        state.kv_cache_tokens = 1;
        state.kv_cache_lane_capacity_tokens = 1;
        state.kv_cache_allocation_tokens = 1;
        state.kv_token_budget.add(1);
        state.kv_token_budget.replace_allocated(0, 1);
        let logits = Tensor::zeros(256, DType::F32, &Device::Cpu)?;
        // Slot headroom alone fits this snapshot. Its bytes exceed the share
        // reserved for optional snapshots on the smaller admitted stage.
        assert!(stage.can_fork_prompt_state(&state));
        assert!(
            stage
                .capture_prompt("owner", &[0], false, &state, &logits, false)?
                .is_none()
        );
        stage.set_max_total_kv_tokens(32768)?;
        let ticket = stage
            .capture_prompt("owner", &[0], false, &state, &logits, false)?
            .expect("larger admitted headroom permits the same snapshot");
        stage.publish_prompt(&ticket);
        assert_eq!(stage.prompt_cache_match_tokens("owner", &[0]), (1, 0));
        assert!(stage.prompt_cache_bytes() <= stage.prompt_cache_max_bytes());
        stage.set_prompt_cache_limits(0, 4, Duration::from_secs(60));
        stage.set_max_total_kv_tokens(65536)?;
        assert!(
            stage
                .capture_prompt("owner", &[0], false, &state, &logits, false)?
                .is_none()
        );
        stage.clear_session_state(&mut state);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn audit_prompt_snapshot_logits_use_exact_private_storage() -> Result<()> {
        use candle_core::{DType, Tensor};
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let mut stage = test_stage();
        stage.device = device.clone();
        stage.vocab_size = 3;
        stage.set_prompt_cache_limits(25, 1, Duration::from_secs(60));
        let mut state = stage.new_session_state();
        let row = Tensor::ones((1, 1, 1, 1), DType::F16, &device)?;
        state.cache[0] = Some(LayerCache::Attention(KvCache::F16 {
            k: row.clone(),
            v: row,
        }));
        state.next_position = 1;
        state.kv_cache_tokens = 1;
        state.kv_cache_lane_capacity_tokens = 1;
        state.kv_cache_allocation_tokens = 1;
        state.kv_token_budget.add(1);
        state.kv_token_budget.replace_allocated(0, 1);
        let logits = Tensor::new(&[0.0f32, 1.0, -1.0], &device)?;
        let ticket = stage
            .capture_prompt("owner", &[0], false, &state, &logits, false)?
            .expect("small snapshot fits its byte limit");
        {
            let entry = stage.prompt_cache.entries.back().unwrap();
            let (storage, _) = entry.logits.as_ref().unwrap().storage_and_layout();
            let candle_core::Storage::Metal(storage) = &*storage else {
                panic!("expected Metal logits");
            };
            assert_eq!(
                storage.buffer().length(),
                12,
                "snapshot must not retain pooled padding"
            );
            assert!(entry.bytes >= storage.buffer().length() + 4 + "owner".len());
            assert!(entry.bytes <= 25);
            assert_eq!(
                entry.logits.as_ref().unwrap().to_vec1::<f32>()?,
                [0.0, 1.0, -1.0]
            );
        }
        stage.publish_prompt(&ticket);
        stage.clear_prompt_cache();
        stage.clear_session_state(&mut state);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        device.synchronize()?;
        Ok(())
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn prompt_fork_releases_retired_metal_buffers_before_copying() -> Result<()> {
        let Some(device) = crate::test_metal_device() else {
            return Ok(());
        };
        let mut stage = test_stage();
        stage.device = device;
        // No model forward is needed: this isolates allocation ordering at
        // the cache-copy boundary, including an empty state.
        let state = stage.new_session_state();
        let buffer = stage
            .device
            .as_metal_device()?
            .new_buffer_with_data(&[0u8; 4096])?;
        let retired = Arc::downgrade(&buffer);
        drop(buffer);
        assert!(retired.upgrade().is_some());
        let fork = stage.fork_prompt_state(&state)?;
        assert!(retired.upgrade().is_none());
        assert_eq!(fork.next_position, state.next_position);
        Ok(())
    }

    #[test]
    fn automatic_byte_limit_scales_with_admitted_kv_and_honors_a_chosen_ceiling() -> Result<()> {
        const GIB: usize = 1024 * 1024 * 1024;
        let mut stage = test_stage();
        stage.kv_budget_bytes_per_token = 1024 * 1024;
        // 8 GiB resident: a quarter of it.
        stage.set_max_total_kv_tokens(2 * 8 * 1024)?;
        assert_eq!(stage.prompt_cache_max_bytes(), 2 * GIB);
        assert_eq!(stage.prompt_cache.max_entries, 4);
        // 128 GiB resident: the automatic ceiling binds and entry count scales up.
        stage.set_max_total_kv_tokens(2 * 128 * 1024)?;
        assert_eq!(stage.prompt_cache_max_bytes(), 16 * GIB);
        assert_eq!(stage.prompt_cache.max_entries, 16);
        // A chosen ceiling replaces it, up to half of resident memory.
        stage.set_prompt_cache_byte_ceiling(Some(GIB));
        assert_eq!(stage.prompt_cache_max_bytes(), GIB);
        assert_eq!(stage.prompt_cache.max_entries, 4);
        stage.set_prompt_cache_byte_ceiling(Some(1024 * GIB));
        assert_eq!(stage.prompt_cache_max_bytes(), 64 * GIB);
        assert_eq!(stage.prompt_cache.max_entries, 16);
        stage.set_max_total_kv_tokens(2 * 8 * 1024)?;
        assert_eq!(stage.prompt_cache_max_bytes(), 4 * GIB);
        assert_eq!(stage.prompt_cache.max_entries, 4);
        stage.set_prompt_cache_byte_ceiling(None);
        assert_eq!(stage.prompt_cache_max_bytes(), 2 * GIB);
        assert_eq!(stage.prompt_cache.max_entries, 4);
        // Explicit limits are not automatic and stay as set.
        stage.set_prompt_cache_limits(7, 4, Duration::from_secs(60));
        stage.set_prompt_cache_byte_ceiling(Some(GIB));
        assert_eq!(stage.prompt_cache_max_bytes(), 7);
        assert_eq!(stage.prompt_cache.max_entries, 4);
        Ok(())
    }

    #[test]
    fn reserved_scope_snapshots_outlive_the_shared_idle_ttl() -> Result<()> {
        let mut stage = test_stage();
        let owned = "reserved:owned";
        assert!(stage.register_reserved_prompt_scope(owned.into()));
        for scope in [owned, "pool"] {
            let mut cold = generation(&stage, scope, &[0, 1]);
            finish(&mut stage, &mut cold)?;
        }
        let idle = |stage: &mut PipelineStage, by: Duration| {
            for entry in &mut stage.prompt_cache.entries {
                entry.last_used = Instant::now() - by;
            }
        };
        // A pause longer than the shared TTL keeps the owned conversation warm.
        let shared_ttl = stage.prompt_cache.ttl;
        idle(&mut stage, shared_ttl + Duration::from_secs(1));
        assert_eq!(stage.prompt_cache_match_tokens("pool", &[0, 1, 1]), (0, 0));
        assert_eq!(stage.prompt_cache_match_tokens(owned, &[0, 1, 1]), (2, 0));
        assert!(stage.reuse_prompt("pool", &[0, 1, 1], true)?.is_none());
        assert!(stage.reuse_prompt(owned, &[0, 1, 1], true)?.is_some());
        let reserved_ttl = stage.prompt_cache.reserved_ttl;
        idle(&mut stage, reserved_ttl + Duration::from_secs(1));
        assert_eq!(stage.prompt_cache_match_tokens(owned, &[0, 1, 1]), (0, 0));
        assert!(stage.reuse_prompt(owned, &[0, 1, 1], true)?.is_none());
        assert_eq!(stage.prompt_cache_bytes(), 0);
        Ok(())
    }

    fn generation(stage: &PipelineStage, scope: &str, tokens: &[u32]) -> GenerationSession {
        let mut generation = GenerationSession::new(
            stage,
            tokens.to_vec(),
            SamplingParams {
                temperature: 0.0,
                max_tokens: 3,
                seed: Some(42),
                ..SamplingParams::default()
            },
            vec![],
        );
        generation.enable_prompt_cache(scope.into());
        generation
    }

    fn finish(stage: &mut PipelineStage, generation: &mut GenerationSession) -> Result<()> {
        while !generation.is_finished() {
            generation.step(stage)?;
        }
        generation.publish_prompt_cache(stage);
        generation.discard_cache(stage);
        Ok(())
    }

    #[test]
    fn prompt_lookup_falls_back_to_longest_prefix_that_fits_fork_headroom() -> Result<()> {
        let mut stage = crate::session_state_tests::recurrent_stage(false);
        for prompt in [&[0, 1][..], &[0, 1, 0, 1][..]] {
            let mut session = generation(&stage, "alice", prompt);
            finish(&mut stage, &mut session)?;
        }
        assert_eq!(stage.prompt_cache.entries.len(), 2);
        let short = &stage.prompt_cache.entries[0].state;
        let available = stage
            .total_kv_cache_allocation_tokens()
            .max(stage.total_kv_cache_tokens())
            + short.kv_cache_tokens
            + short.fixed_cache_allocation_tokens;
        stage.max_total_kv_tokens = Some(available);
        // Pin the shorter snapshot so idle eviction cannot discard it to make
        // room for the 4-token snapshot; lookup must then fall back to 2 tokens.
        let pin = Arc::new(());
        stage.prompt_cache.entries[0]
            .pins
            .push(Arc::downgrade(&pin));
        assert!(stage.can_fork_prompt_state(&stage.prompt_cache.entries[0].state));
        assert!(!stage.can_fork_prompt_state(&stage.prompt_cache.entries[1].state));
        let prompt = [0, 1, 0, 1, 0];
        assert_eq!(stage.prompt_cache_match_tokens("alice", &prompt), (2, 0));
        let (mut warm, _, reused) = stage
            .reuse_prompt("alice", &prompt, true)?
            .expect("a smaller matching snapshot fits the existing budget");
        assert_eq!(reused, 2);
        drop(pin);
        // Remove the artificial headroom boundary before comparing actual
        // continuation logits; lookup must not change recurrence or RNG state.
        stage.max_total_kv_tokens = None;
        let StageOutput::Logits(warm_logits) = stage.prefill_with_session(
            &mut warm,
            StageInput::Tokens(prompt[reused..].to_vec()),
            prompt.len() - reused,
            reused,
        )?
        else {
            unreachable!()
        };
        let mut cold = stage.new_session_state();
        let StageOutput::Logits(cold_logits) = stage.prefill_with_session(
            &mut cold,
            StageInput::Tokens(prompt.to_vec()),
            prompt.len(),
            0,
        )?
        else {
            unreachable!()
        };
        assert_eq!(warm_logits.to_vec1::<f32>()?, cold_logits.to_vec1::<f32>()?);
        eprintln!(
            "headroom fallback proof: cached=2,4 reused={reused} new_prefill=3 logits={:?}",
            warm_logits.to_vec1::<f32>()?
        );
        drop((warm, cold));
        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn reserved_prompt_revoke_purges_pending_and_published_without_republication() -> Result<()> {
        let mut stage = test_stage();
        let alice = "reserved:alice";
        let bob = "reserved:bob";
        assert!(stage.register_reserved_prompt_scope(alice.into()));
        assert!(stage.register_reserved_prompt_scope(bob.into()));
        let mut cold = generation(&stage, alice, &[0, 1]);
        finish(&mut stage, &mut cold)?;
        let mut warm = generation(&stage, alice, &[0, 1]);
        finish(&mut stage, &mut warm)?;
        assert_eq!(warm.reused_prompt_tokens(), 2);
        assert_eq!(warm.generated(), cold.generated());
        for (scope, tokens, draft) in [
            (bob, vec![0, 1], false),
            (alice, vec![1, 1], false),
            (alice, vec![0], false),
        ] {
            assert!(stage.reuse_prompt(scope, &tokens, draft)?.is_none());
        }
        assert!(test_stage().reuse_prompt(alice, &[0, 1], true)?.is_none());
        let mut unrelated = generation(&stage, bob, &[0, 0]);
        finish(&mut stage, &mut unrelated)?;
        // One active request has a pending snapshot; another was queued before
        // revocation and will only reach its first capture after acknowledgment.
        let mut active = generation(&stage, alice, &[1, 0]);
        active.step(&mut stage)?;
        let mut queued = generation(&stage, alice, &[1, 1]);
        let expired = Instant::now() - stage.prompt_cache.ttl - Duration::from_secs(1);
        for entry in &mut stage.prompt_cache.entries {
            if entry.scope == alice && entry.pending.is_some() {
                entry.last_used = expired;
            }
        }
        stage.prune_prompt_cache();
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .any(|entry| entry.scope == alice && entry.pending.is_some())
        );
        let bob_bytes: usize = stage
            .prompt_cache
            .entries
            .iter()
            .filter(|entry| entry.scope == bob)
            .map(|entry| entry.bytes)
            .sum();
        assert!(bob_bytes > 0);
        let allocated = stage.total_kv_cache_allocation_tokens();
        stage.revoke_reserved_prompt_scope(alice);
        assert!(!stage.reserved_prompt_scope_registered(alice));
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .all(|entry| entry.scope != alice)
        );
        assert_eq!(stage.prompt_cache_bytes(), bob_bytes);
        assert!(stage.total_kv_cache_allocation_tokens() < allocated);
        assert!(stage.reuse_prompt(bob, &[0, 0], true)?.is_some());
        finish(&mut stage, &mut active)?;
        finish(&mut stage, &mut queued)?;
        assert_eq!(queued.reused_prompt_tokens(), 0);
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .all(|entry| entry.scope != alice)
        );
        assert_eq!(stage.prompt_cache_bytes(), bob_bytes);
        stage.revoke_reserved_prompt_scope(bob);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn reserved_prompt_drain_releases_owned_kv_tickets_and_preserves_active_peer() -> Result<()> {
        let mut stage = test_stage();
        let alice = "reserved:alice";
        let bob = "reserved:bob";
        assert!(stage.register_reserved_prompt_scope(alice.into()));
        assert!(stage.register_reserved_prompt_scope(bob.into()));
        let mut peer = generation(&stage, bob, &[0, 0]);
        peer.step(&mut stage)?;
        let peer_allocation = stage.total_kv_cache_allocation_tokens();
        let peer_bytes = stage.prompt_cache_bytes();
        let peer_position = peer.next_position(&stage);
        let peer_output = peer.generated().to_vec();
        let mut completed = generation(&stage, alice, &[0, 1]);
        finish(&mut stage, &mut completed)?;
        let mut active = generation(&stage, alice, &[1, 0]);
        active.step(&mut stage)?;
        let mut waiting = generation(&stage, alice, &[1, 1]);
        waiting.step(&mut stage)?;
        assert!(stage.total_kv_cache_allocation_tokens() > peer_allocation);
        // Runtime revoke drains prepared lanes/tickets before removing scope
        // snapshots. This order must not prune another active owner's ticket.
        active.discard_cache(&mut stage);
        waiting.discard_cache(&mut stage);
        stage.revoke_reserved_prompt_scope(alice);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), peer_allocation);
        assert_eq!(stage.prompt_cache_bytes(), peer_bytes);
        assert_eq!(peer.next_position(&stage), peer_position);
        assert_eq!(peer.generated(), peer_output.as_slice());
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .all(|entry| entry.scope == bob)
        );
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .any(|entry| entry.pending.is_some())
        );
        active.publish_prompt_cache(&mut stage);
        waiting.publish_prompt_cache(&mut stage);
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .all(|entry| entry.scope == bob)
        );
        finish(&mut stage, &mut peer)?;
        assert!(stage.reuse_prompt(bob, &[0, 0], true)?.is_some());
        stage.revoke_reserved_prompt_scope(bob);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn reserved_prompt_scopes_are_bounded_and_do_not_outlive_revocation() {
        let mut stage = test_stage();
        for index in 0..4 {
            assert!(stage.register_reserved_prompt_scope(format!("reserved:{index}")));
        }
        assert!(!stage.register_reserved_prompt_scope("reserved:overflow".into()));
        stage.revoke_reserved_prompt_scope("reserved:1");
        assert!(!stage.reserved_prompt_scope_registered("reserved:1"));
        assert!(stage.register_reserved_prompt_scope("reserved:fresh".into()));
        assert!(!stage.reserved_prompt_scope_registered("reserved:1"));
        assert!(stage.reserved_prompt_scope_registered("reserved:0"));
    }

    #[test]
    fn prompt_cache_requires_success_and_trusted_scope() -> Result<()> {
        let mut stage = test_stage();
        let mut first = generation(&stage, "alice", &[0, 1]);
        first.step(&mut stage)?;
        assert!(stage.reuse_prompt("alice", &[0, 1], true)?.is_none());
        first.publish_prompt_cache(&mut stage); // unfinished: no publication
        assert!(stage.reuse_prompt("alice", &[0, 1], true)?.is_none());
        finish(&mut stage, &mut first)?;
        for (scope, tokens, draft) in [
            ("bob", vec![0, 1], false),
            ("alice", vec![1, 1], false),
            ("alice", vec![0], false),
        ] {
            assert!(stage.reuse_prompt(scope, &tokens, draft)?.is_none());
        }
        let mut repeat = generation(&stage, "alice", &[0, 1]);
        repeat.step(&mut stage)?;
        assert_eq!(repeat.reused_prompt_tokens(), 2);
        assert_eq!(repeat.generated(), &first.generated()[..1]);
        finish(&mut stage, &mut repeat)?;
        assert_eq!(first.generated(), repeat.generated());
        assert!(test_stage().reuse_prompt("alice", &[0, 1], true)?.is_none());
        stage.clear_cache();
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn cache_probe_only_reads_live_published_owner_and_mode_matches() -> Result<()> {
        let mut stage = test_stage();
        let mut first = generation(&stage, "alice", &[0, 1]);
        first.step(&mut stage)?;
        assert_eq!(stage.prompt_cache_match_tokens("alice", &[0, 1]), (0, 0));
        finish(&mut stage, &mut first)?;
        let before_bytes = stage.prompt_cache_bytes();
        let before_allocation = stage.total_kv_cache_allocation_tokens();
        let before_use = stage.prompt_cache.entries.back().unwrap().last_used;
        assert_eq!(stage.prompt_cache_match_tokens("alice", &[0, 1, 1]), (2, 0));
        for (scope, tokens) in [
            ("bob", vec![0, 1]),
            ("alice", vec![1, 1]),
            ("alice", vec![0]),
        ] {
            assert_eq!(stage.prompt_cache_match_tokens(scope, &tokens), (0, 0));
        }
        assert_eq!(stage.prompt_cache_bytes(), before_bytes);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), before_allocation);
        assert_eq!(
            stage.prompt_cache.entries.back().unwrap().last_used,
            before_use
        );
        let max = stage.max_total_kv_tokens;
        stage.max_total_kv_tokens = Some(1);
        assert_eq!(stage.prompt_cache_match_tokens("alice", &[0, 1]), (0, 0));
        stage.max_total_kv_tokens = max;
        stage.prompt_cache.entries.back_mut().unwrap().last_used =
            Instant::now() - stage.prompt_cache.ttl;
        assert_eq!(stage.prompt_cache_match_tokens("alice", &[0, 1]), (0, 0));
        stage.clear_prompt_cache();
        assert_eq!(stage.prompt_cache_match_tokens("alice", &[0, 1]), (0, 0));
        Ok(())
    }

    #[test]
    fn prompt_cache_carries_arithmetic_and_rejects_a_wrong_policy() -> Result<()> {
        let mut stage = test_stage();
        let prompt = [0, 1, 0, 1, 0, 1, 0, 1];
        let mut first = generation(&stage, "alice", &prompt);
        finish(&mut stage, &mut first)?;
        let mut warm = generation(&stage, "alice", &prompt);
        finish(&mut stage, &mut warm)?;
        assert_eq!(warm.reused_prompt_tokens(), prompt.len());
        assert_eq!(warm.generated(), first.generated());

        // The toy stage uses the ordinary policy. A snapshot from a Phi
        // arithmetic context cannot become an ordinary-policy cache hit.
        let policy = Some(TextArithmeticPolicy::phi_k(TextRequestContext::new(8)?));
        stage
            .prompt_cache
            .entries
            .back_mut()
            .unwrap()
            .state
            .text_arithmetic = policy;
        let fork = stage.fork_prompt_state(&stage.prompt_cache.entries.back().unwrap().state)?;
        assert_eq!(fork.text_arithmetic, policy);
        drop(fork);
        let bytes = stage.prompt_cache_bytes();
        let allocation = stage.total_kv_cache_allocation_tokens();
        assert_eq!(stage.prompt_cache_match_tokens("alice", &prompt), (0, 0));
        assert!(stage.reuse_prompt("alice", &prompt, true)?.is_none());
        assert_eq!(stage.prompt_cache_bytes(), bytes);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), allocation);

        let mut cold = generation(&stage, "alice", &prompt);
        finish(&mut stage, &mut cold)?;
        assert_eq!(cold.reused_prompt_tokens(), 0);
        assert_eq!(cold.generated(), first.generated());
        stage.clear_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn prompt_cache_reuses_only_rows_with_compatible_request_arithmetic() -> Result<()> {
        let mut stage = crate::session_state_tests::arithmetic_test_stage();
        let prompt = vec![0; 137];
        let mut first = generation(&stage, "alice", &prompt);
        first.set_shared_prompt_prefix(113);
        finish(&mut stage, &mut first)?;
        let mut warm = generation(&stage, "alice", &prompt);
        finish(&mut stage, &mut warm)?;
        assert_eq!(warm.reused_prompt_tokens(), 137);
        assert_eq!(warm.generated(), first.generated());

        // Row 136 used M1 under the old request. Only the shorter snapshot
        // remains valid when the new request moves that row into the M4 span.
        let longer = vec![0; 140];
        assert_eq!(stage.prompt_cache_match_tokens("alice", &longer), (113, 0));
        let mut partial = generation(&stage, "alice", &longer);
        assert!(partial.step_with_prefill_budget(&mut stage, 1)?.is_none());
        assert_eq!(partial.reused_prompt_tokens(), 113);
        assert_eq!(partial.next_position(&stage), 114);
        let mut state = partial.into_cache();
        assert_eq!(keys(&state)?, vec![0.; 114]);
        assert_eq!(
            state.text_arithmetic,
            Some(TextArithmeticPolicy::phi_k(TextRequestContext::new(140)?))
        );
        stage.clear_session_state(&mut state);
        stage.clear_prompt_cache();

        // A decoded suffix also belongs to the old request's arithmetic.
        // Matching token IDs do not permit skipping those incompatible rows.
        let old = TextRequestContext::new(137)?;
        let mut decoded = stage.new_session_state();
        stage.prefill_text_with_session(&mut decoded, StageInput::Tokens(prompt), 137, 0, old)?;
        stage.forward_text_with_session(&mut decoded, StageInput::Tokens(vec![0]), 1, 137, old)?;
        assert_eq!(keys(&decoded)?, [vec![0.; 136], vec![1.; 2]].concat());
        let mut cold = GenerationSession::with_cache(
            decoded,
            longer,
            SamplingParams {
                temperature: 0.0,
                max_tokens: 3,
                seed: Some(42),
                ..SamplingParams::default()
            },
            vec![],
            138,
        );
        cold.enable_prompt_cache("alice".into());
        assert!(cold.step_with_prefill_budget(&mut stage, 1)?.is_none());
        assert_eq!(cold.reused_prompt_tokens(), 0);
        assert_eq!(cold.next_position(&stage), 1);
        let mut rebuilt = cold.into_cache();
        assert_eq!(keys(&rebuilt)?, vec![0.]);
        assert_eq!(
            rebuilt.text_arithmetic,
            Some(TextArithmeticPolicy::phi_k(TextRequestContext::new(140)?))
        );
        stage.clear_session_state(&mut rebuilt);
        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn prompt_cache_cancel_error_and_drop_release_pending_state() -> Result<()> {
        let mut stage = test_stage();
        let mut cancelled = generation(&stage, "alice", &[0, 1]);
        cancelled.step(&mut stage)?;
        assert!(stage.prompt_cache_bytes() > 0);
        stage.prompt_cache.entries.back_mut().unwrap().last_used =
            Instant::now() - stage.prompt_cache.ttl - Duration::from_secs(1);
        cancelled.discard_cache(&mut stage);
        cancelled.publish_prompt_cache(&mut stage);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        assert_eq!(stage.prompt_cache_match_tokens("alice", &[0, 1]), (0, 0));
        let mut dropped = generation(&stage, "alice", &[0, 1]);
        dropped.step(&mut stage)?;
        stage.prompt_cache.entries.back_mut().unwrap().last_used =
            Instant::now() - stage.prompt_cache.ttl - Duration::from_secs(1);
        drop(dropped);
        stage.prune_prompt_cache();
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        let mut invalid = vec![0; 64];
        invalid.push(255); // Valid token that triggers the fixture's forward error.
        let mut failed = generation(&stage, "alice", &invalid);
        failed.set_shared_prompt_prefix(64);
        assert!(failed.step_with_prefill_budget(&mut stage, 64)?.is_none());
        assert!(stage.prompt_cache_bytes() > 0);
        stage.prompt_cache.entries.back_mut().unwrap().last_used =
            Instant::now() - stage.prompt_cache.ttl - Duration::from_secs(1);
        assert!(failed.step(&mut stage).is_err());
        failed.publish_prompt_cache(&mut stage);
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .all(|entry| entry.pending.is_some())
        );
        assert_eq!(stage.prompt_cache_match_tokens("alice", &invalid), (0, 0));
        assert!(stage.reuse_prompt("alice", &invalid, true)?.is_none());
        failed.discard_cache(&mut stage);
        failed.publish_prompt_cache(&mut stage);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn prompt_cache_preserves_request_sampling_rules() -> Result<()> {
        let mut stage = test_stage();
        let mut original = generation(&stage, "alice", &[1, 1]);
        finish(&mut stage, &mut original)?;
        let params = SamplingParams {
            max_tokens: 8,
            seed: Some(7),
            temperature: 0.9,
            top_p: 1.0,
            top_k: 0,
            frequency_penalty: 1.0,
            presence_penalty: 0.5,
            logit_bias: [(0, 1.0)].into_iter().collect(),
            ..SamplingParams::default()
        };
        let mut warm = GenerationSession::new(&stage, vec![1, 1], params.clone(), vec![]);
        warm.enable_prompt_cache("alice".into());
        let mut cold = GenerationSession::new(&stage, vec![1, 1], params, vec![]);
        finish(&mut stage, &mut warm)?;
        finish(&mut stage, &mut cold)?;
        assert_eq!(warm.reused_prompt_tokens(), 2);
        assert_eq!(warm.generated(), cold.generated());
        Ok(())
    }

    fn keys(state: &PipelineStageSessionState) -> Result<Vec<f32>> {
        let k = match state.cache[0].as_ref().unwrap() {
            LayerCache::Attention(KvCache::F16 { k, .. }) => k.clone(),
            LayerCache::Attention(KvCache::PreallocatedF16(cache)) => cache.active_f16()?.0,
            _ => unreachable!(),
        };
        Ok(k.flatten_all()?
            .to_dtype(candle_core::DType::F32)?
            .to_vec1()?)
    }

    #[test]
    fn prompt_cache_forks_private_preallocated_storage_for_concurrent_appends() -> Result<()> {
        let mut stage = preallocated_test_stage();
        let mut state = stage.new_session_state();
        let StageOutput::Logits(logits) =
            stage.forward_with_session(&mut state, StageInput::Tokens(vec![2, 3]), 2, 0)?
        else {
            unreachable!()
        };
        let ticket = stage
            .capture_prompt("alice", &[2, 3], false, &state, &logits, false)?
            .unwrap();
        stage.publish_prompt(&ticket);
        let (mut a, _, _) = stage.reuse_prompt("alice", &[2, 3, 4], false)?.unwrap();
        let (mut b, _, _) = stage.reuse_prompt("alice", &[2, 3, 5], false)?.unwrap();
        stage.forward_with_session(&mut a, StageInput::Tokens(vec![4]), 1, 2)?;
        stage.forward_with_session(&mut b, StageInput::Tokens(vec![5]), 1, 2)?;
        stage.forward_with_session(&mut state, StageInput::Tokens(vec![6]), 1, 2)?;
        assert_eq!(keys(&a)?, vec![2., 3., 4.]);
        assert_eq!(keys(&b)?, vec![2., 3., 5.]);
        assert_eq!(keys(&state)?, vec![2., 3., 6.]);
        let (cached, _, _) = stage.reuse_prompt("alice", &[2, 3], false)?.unwrap();
        assert_eq!(keys(&cached)?, vec![2., 3.]);
        drop((a, b, cached, state));
        stage.clear_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn prompt_hits_keep_compact_batch_storage_and_mix_with_cold_lanes() -> Result<()> {
        for len in [2, 64, 65] {
            for warm_peer in [false, true] {
                let mut stage = preallocated_test_stage();
                stage.set_max_total_kv_tokens(4096)?;
                let prompt = vec![2; len];
                let mut cold = stage.new_session_state();
                let StageOutput::Logits(logits) = stage.forward_with_session(
                    &mut cold,
                    StageInput::Tokens(prompt.clone()),
                    len,
                    0,
                )?
                else {
                    unreachable!()
                };
                let ticket = stage
                    .capture_prompt("alice", &prompt, false, &cold, &logits, false)?
                    .unwrap();
                stage.publish_prompt(&ticket);
                let (mut a, _, _) = stage.reuse_prompt("alice", &prompt, false)?.unwrap();
                let mut b = if warm_peer {
                    drop(cold);
                    stage.reuse_prompt("alice", &prompt, false)?.unwrap().0
                } else {
                    cold
                };
                let Some(LayerCache::Attention(KvCache::PreallocatedF16(cache))) = &a.cache[0]
                else {
                    panic!("prompt hit lost the batch-compatible cache format");
                };
                assert_eq!(
                    (cache.len, cache.capacity, cache.allocation_lanes),
                    (len, len, 1)
                );
                assert_eq!(a.kv_cache_allocation_tokens, len);
                stage.forward_decode_batch_with_sessions(&mut [&mut a, &mut b], &[3, 4])?;
                assert_eq!(a.next_position, len + 1);
                assert_eq!(b.next_position, len + 1);
                assert_eq!(keys(&a)?, [vec![2.; len], vec![3.]].concat());
                assert_eq!(keys(&b)?, [vec![2.; len], vec![4.]].concat());
                // Capturing a packed lane must not retain the peer allocation.
                let compact = stage.fork_prompt_state(&a)?;
                assert_eq!(compact.kv_cache_allocation_tokens, len + 1);
                stage.forward_with_session(&mut a, StageInput::Tokens(vec![5]), 1, len + 1)?;
                assert_eq!(keys(&compact)?, [vec![2.; len], vec![3.]].concat());
                let (original, _, _) = stage.reuse_prompt("alice", &prompt, false)?.unwrap();
                assert_eq!(keys(&original)?, vec![2.; len]);
                drop((a, b, compact, original));
                stage.clear_cache();
                assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
            }
        }
        Ok(())
    }

    #[test]
    fn prompt_cache_extension_and_batch_reuse() -> Result<()> {
        let mut stage = test_stage();
        let mut first = generation(&stage, "alice", &[0, 1]);
        first.set_speculative_decoding_enabled(&stage, false);
        finish(&mut stage, &mut first)?;
        let mut a = generation(&stage, "alice", &[0, 1, 0]);
        let mut b = generation(&stage, "alice", &[0, 1, 1]);
        for g in [&mut a, &mut b] {
            g.set_speculative_decoding_enabled(&stage, false);
            g.step(&mut stage)?;
            assert_eq!(g.reused_prompt_tokens(), 2);
        }
        GenerationSession::step_decode_batch(&mut stage, &mut [&mut a, &mut b])?;
        let ca = a.into_cache();
        let cb = b.into_cache();
        assert_eq!(&keys(&ca)?[..3], &[0., 1., 0.]);
        assert_eq!(&keys(&cb)?[..3], &[0., 1., 1.]);
        drop((ca, cb));
        stage.prune_prompt_cache();
        stage.clear_cache();
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        Ok(())
    }

    #[test]
    fn prompt_cache_enforces_lru_bytes_ttl_and_pressure() -> Result<()> {
        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024, 2, Duration::from_secs(60));
        for tokens in [&[0, 0][..], &[0, 1]] {
            let mut g = generation(&stage, "alice", tokens);
            finish(&mut stage, &mut g)?;
        }
        drop(stage.reuse_prompt("alice", &[0, 0], true)?);
        let mut g = generation(&stage, "alice", &[1, 1]);
        finish(&mut stage, &mut g)?;
        assert!(stage.reuse_prompt("alice", &[0, 1], true)?.is_none());
        assert!(stage.reuse_prompt("alice", &[0, 0], true)?.is_some());
        assert!(stage.prompt_cache_bytes() > 0);
        assert!(stage.total_kv_cache_allocation_tokens() > 0);
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .all(|entry| entry.pending.is_none())
        );
        for entry in &mut stage.prompt_cache.entries {
            entry.last_used -= Duration::from_secs(61);
        }
        stage.prune_prompt_cache();
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        stage.set_prompt_cache_limits(1, 2, Duration::from_secs(60));
        let mut g = generation(&stage, "alice", &[0, 0]);
        finish(&mut stage, &mut g)?;
        assert_eq!(stage.prompt_cache_bytes(), 0);
        stage.set_prompt_cache_limits(1024, 2, Duration::from_secs(60));
        stage.set_max_total_kv_tokens(128)?;
        let mut g = generation(&stage, "alice", &[0, 0]);
        finish(&mut stage, &mut g)?;
        assert!(stage.prompt_cache_bytes() > 0);
        stage.release_prompt_cache_under_pressure(64);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        Ok(())
    }

    #[test]
    fn prompt_cache_handoff_clear_keeps_active_state_and_releases_snapshot_charge() -> Result<()> {
        let mut stage = test_stage();
        let mut first = generation(&stage, "alice", &[0, 1]);
        finish(&mut stage, &mut first)?;
        let mut active = generation(&stage, "alice", &[0, 1]);
        active.step(&mut stage)?;
        let before = stage.total_kv_cache_allocation_tokens();
        stage.clear_prompt_cache();
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert!(stage.total_kv_cache_allocation_tokens() < before);
        assert_eq!(
            stage.total_kv_cache_tokens(),
            active.kv_cache_tokens(&stage)
        );
        finish(&mut stage, &mut active)?;
        assert_eq!(active.generated(), first.generated());
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        let mut next = generation(&stage, "alice", &[0, 1]);
        finish(&mut stage, &mut next)?;
        assert!(stage.prompt_cache_bytes() > 0);
        stage.set_max_kv_tokens(1);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn shared_prefix_serves_different_questions_without_tail_pollution() -> Result<()> {
        let mut stage = preallocated_test_stage();
        stage.set_prompt_cache_limits(1000, 4, Duration::from_secs(60));
        let mut prompt = vec![0; 64];
        prompt.push(1);
        let mut first = generation(&stage, "alice", &prompt);
        first.set_shared_prompt_prefix(64);
        finish(&mut stage, &mut first)?;
        // The full prompt would exceed the shared byte budget. Keep the shared
        // checkpoint, not the question or any generated token.
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        assert_eq!(stage.prompt_cache.entries[0].tokens, vec![0; 64]);
        prompt[64] = 0;
        let mut next = generation(&stage, "alice", &prompt);
        next.set_shared_prompt_prefix(64);
        next.step(&mut stage)?;
        assert_eq!(next.reused_prompt_tokens(), 64);
        let state = next.into_cache();
        assert_eq!(keys(&state)?, vec![0.; 65]);
        drop(state);
        stage.prune_prompt_cache();
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        let mut changed_system = prompt;
        changed_system[63] = 1;
        assert!(
            stage
                .reuse_prompt("alice", &changed_system, true)?
                .is_none()
        );
        assert!(stage.reuse_prompt("bob", &vec![0; 65], true)?.is_none());
        stage.clear_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn shared_prefix_live_pending_outlives_ttl_until_successful_publication() -> Result<()> {
        let mut stage = test_stage();
        let prompt = vec![0; 80];
        let mut session = generation(&stage, "alice", &prompt);
        session.set_shared_prompt_prefix(64);
        for _ in 0..2 {
            assert!(session.step_with_prefill_budget(&mut stage, 32)?.is_none());
        }
        assert!(!session.is_finished());
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        let expired = Instant::now() - stage.prompt_cache.ttl - Duration::from_secs(1);
        stage.prompt_cache.entries[0].last_used = expired;
        let bytes = stage.prompt_cache_bytes();
        let allocated = stage.total_kv_cache_allocation_tokens();
        assert!(bytes > 0);
        stage.prune_prompt_cache();
        assert_eq!(stage.prompt_cache_bytes(), bytes);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), allocated);
        session.publish_prompt_cache(&mut stage);
        assert_eq!(stage.prompt_cache.entries[0].last_used, expired);
        assert!(stage.prompt_cache.entries[0].pending.is_some());
        assert!(stage.reuse_prompt("alice", &prompt, true)?.is_none());
        assert_eq!(stage.prompt_cache_match_tokens("alice", &prompt), (0, 0));

        while !session.is_finished() {
            session.step_with_prefill_budget(&mut stage, 17)?;
        }
        let before_publication = Instant::now();
        session.publish_prompt_cache(&mut stage);
        let shared = stage
            .prompt_cache
            .entries
            .iter()
            .find(|entry| entry.shared_prefix)
            .expect("shared snapshot survives");
        assert!(shared.pending.is_none());
        assert!(shared.last_used >= before_publication);
        assert!(shared.last_used.elapsed() < stage.prompt_cache.ttl);
        session.discard_cache(&mut stage);

        let mut changed = vec![0; 81];
        changed[64] = 1;
        assert_eq!(stage.prompt_cache_match_tokens("alice", &changed), (64, 0));
        let mut next = generation(&stage, "alice", &changed);
        next.set_shared_prompt_prefix(64);
        assert!(next.step_with_prefill_budget(&mut stage, 8)?.is_none());
        assert_eq!(next.reused_prompt_tokens(), 64);
        assert_eq!(next.kv_cache_tokens(&stage), 72);
        let state = next.into_cache();
        let mut expected = vec![0.; 72];
        expected[64] = 1.;
        assert_eq!(keys(&state)?, expected);
        drop(state);
        stage.clear_prompt_cache();
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn shared_prefix_cancellation_does_not_publish_either_snapshot() -> Result<()> {
        let mut stage = test_stage();
        let mut session = generation(&stage, "alice", &vec![0; 70]);
        session.set_shared_prompt_prefix(64);
        session.step(&mut stage)?;
        assert_eq!(stage.prompt_cache.entries.len(), 2);
        assert!(stage.reuse_prompt("alice", &vec![0; 70], true)?.is_none());
        session.discard_cache(&mut stage);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn chunked_shared_prefix_stays_pending_until_success() -> Result<()> {
        let mut stage = test_stage();
        let mut session = generation(&stage, "alice", &vec![0; 80]);
        session.set_shared_prompt_prefix(64);
        for processed in [32, 64] {
            assert!(session.step_with_prefill_budget(&mut stage, 32)?.is_none());
            assert_eq!(session.kv_cache_tokens(&stage), processed);
            assert!(session.generated().is_empty());
            session.publish_prompt_cache(&mut stage);
            assert!(stage.reuse_prompt("alice", &vec![0; 80], true)?.is_none());
        }
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        session.discard_cache(&mut stage);
        assert_eq!(stage.prompt_cache_bytes(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);

        let mut completed = generation(&stage, "alice", &vec![0; 80]);
        completed.set_shared_prompt_prefix(64);
        while !completed.is_finished() {
            completed.step_with_prefill_budget(&mut stage, 17)?;
        }
        completed.publish_prompt_cache(&mut stage);
        completed.discard_cache(&mut stage);
        let mut changed = vec![0; 81];
        changed[64] = 1;
        let mut next = generation(&stage, "alice", &changed);
        next.set_shared_prompt_prefix(64);
        assert!(next.step_with_prefill_budget(&mut stage, 8)?.is_none());
        assert_eq!(next.reused_prompt_tokens(), 64);
        assert_eq!(next.kv_cache_tokens(&stage), 72);
        next.discard_cache(&mut stage);
        stage.clear_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn cancelled_input_resumes_strict_extension_with_cold_logits_and_seed_parity() -> Result<()> {
        let mut stage = crate::session_state_tests::recurrent_stage(false);
        let scope = "reserved:synthetic";
        assert!(stage.register_reserved_prompt_scope(scope.into()));
        let prompt: Vec<u32> = (0..137).map(|i| i % 2).collect();
        let mut stopped = generation(&stage, scope, &prompt);
        for _ in 0..3 {
            assert!(stopped.step_with_prefill_budget(&mut stage, 32)?.is_none());
        }
        let before = stage.total_kv_cache_allocation_tokens();
        assert!(stopped.retain_cancelled_input_prefix(&mut stage, scope));
        assert!(!stopped.is_finished());
        assert_eq!(stopped.next_position(&stage), 0);
        let entry = stage.prompt_cache.entries.back().unwrap();
        assert!(entry.logits.is_none());
        assert_eq!(entry.tokens, prompt[..96]);
        assert_eq!(
            stage.total_kv_cache_allocation_tokens(),
            before + entry.extra_allocation_slots
        );
        assert_eq!(
            stage.prompt_cache_match_tokens(scope, &prompt[..96]),
            (0, 0)
        );
        assert!(stage.reuse_prompt(scope, &prompt[..96], false)?.is_none());
        assert_eq!(stage.prompt_cache_match_tokens(scope, &prompt), (96, 0));
        for (owner, tokens, draft) in [
            (scope, vec![1; 137], false),
            ("reserved:other", prompt.clone(), false),
        ] {
            assert!(stage.reuse_prompt(owner, &tokens, draft)?.is_none());
        }
        assert!(test_stage().reuse_prompt(scope, &prompt, true)?.is_none());
        let (mut resumed, logits, skipped) = stage.reuse_prompt(scope, &prompt, true)?.unwrap();
        assert!(logits.is_none());
        assert_eq!(skipped, 96);
        let StageOutput::Logits(warm) = stage.prefill_with_session(
            &mut resumed,
            StageInput::Tokens(prompt[skipped..].to_vec()),
            41,
            skipped,
        )?
        else {
            unreachable!()
        };
        let mut cold = stage.new_session_state();
        let StageOutput::Logits(reference) = stage.prefill_with_session(
            &mut cold,
            StageInput::Tokens(prompt.clone()),
            prompt.len(),
            0,
        )?
        else {
            unreachable!()
        };
        let warm = warm.flatten_all()?.to_vec1::<f32>()?;
        assert!(warm.iter().all(|x| x.is_finite()));
        assert_eq!(warm, reference.flatten_all()?.to_vec1::<f32>()?);
        drop((resumed, cold));
        let params = SamplingParams {
            temperature: 100.0,
            seed: Some(42),
            max_tokens: 8,
            repetition_penalty: 1.2,
            ..SamplingParams::default()
        };
        let mut resumed = GenerationSession::new(&stage, prompt.clone(), params.clone(), vec![]);
        resumed.enable_prompt_cache(scope.into());
        let mut cold = GenerationSession::new(&stage, prompt, params, vec![]);
        while !resumed.is_finished() {
            resumed.step_with_prefill_budget(&mut stage, 17)?;
        }
        while !cold.is_finished() {
            cold.step(&mut stage)?;
        }
        assert_eq!(resumed.reused_prompt_tokens(), 96);
        assert_eq!(resumed.generated().len(), 8);
        assert_eq!(resumed.generated(), cold.generated());
        eprintln!(
            "cancelled input proof: cursor=96 prompt=137 finite_logits={} max_abs_diff=0 seed=42 tokens={:?}",
            warm.len(),
            resumed.generated()
        );
        resumed.discard_cache(&mut stage);
        cold.discard_cache(&mut stage);
        stage.revoke_reserved_prompt_scope(scope);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn cancelled_input_repeated_stop_retains_longest_authoritative_reuse_with_seed_parity()
    -> Result<()> {
        let mut stage = crate::session_state_tests::recurrent_stage(false);
        let scope = "reserved:repeated-stop";
        assert!(stage.register_reserved_prompt_scope(scope.into()));
        let prompt: Vec<u32> = (0..137).map(|i| i % 2).collect();
        let mut first = generation(&stage, scope, &prompt);
        for _ in 0..3 {
            assert!(first.step_with_prefill_budget(&mut stage, 32)?.is_none());
        }
        assert!(first.retain_cancelled_input_prefix(&mut stage, scope));
        assert_eq!(stage.prompt_cache_match_tokens(scope, &prompt), (96, 0));

        let mut second = generation(&stage, scope, &prompt);
        assert!(second.step_with_prefill_budget(&mut stage, 17)?.is_none());
        assert_eq!(second.reused_prompt_tokens(), 96);
        assert_eq!(second.next_position(&stage), 113);
        assert!(second.generated().is_empty());
        assert!(second.retain_cancelled_input_prefix(&mut stage, scope));
        assert_eq!(stage.prompt_cache_match_tokens(scope, &prompt), (113, 0));
        let entry = stage.prompt_cache.entries.back().unwrap();
        assert_eq!(entry.tokens, prompt[..113]);
        assert!(entry.logits.is_none());
        assert!(entry.pending.is_none());

        let params = SamplingParams {
            temperature: 100.0,
            seed: Some(42),
            max_tokens: 8,
            repetition_penalty: 1.2,
            ..SamplingParams::default()
        };
        let mut resumed = GenerationSession::new(&stage, prompt.clone(), params.clone(), vec![]);
        resumed.enable_prompt_cache(scope.into());
        let mut cold = GenerationSession::new(&stage, prompt, params, vec![]);
        while !resumed.is_finished() {
            resumed.step_with_prefill_budget(&mut stage, 17)?;
        }
        while !cold.is_finished() {
            cold.step(&mut stage)?;
        }
        assert_eq!(resumed.reused_prompt_tokens(), 113);
        assert_eq!(resumed.generated().len(), 8);
        assert_eq!(resumed.generated(), cold.generated());
        eprintln!(
            "cancelled input repeated cancel proof: first=96 new_chunk=17 longest=113 prompt=137 seed=42 tokens={:?}",
            resumed.generated()
        );
        resumed.discard_cache(&mut stage);
        cold.discard_cache(&mut stage);
        stage.revoke_reserved_prompt_scope(scope);
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn cancelled_input_revocation_races_purge_tickets_and_preserve_peer() -> Result<()> {
        for revoke_first in [false, true] {
            let mut stage = test_stage();
            let alice = "reserved:alice";
            let bob = "reserved:bob";
            assert!(stage.register_reserved_prompt_scope(alice.into()));
            assert!(stage.register_reserved_prompt_scope(bob.into()));
            let mut peer = generation(&stage, bob, &[1, 0]);
            finish(&mut stage, &mut peer)?;
            let peer_bytes = stage.prompt_cache_bytes();
            let peer_charge = stage.total_kv_cache_allocation_tokens();
            let mut stopped = generation(&stage, alice, &vec![0; 100]);
            stopped.set_shared_prompt_prefix(64);
            assert!(stopped.step_with_prefill_budget(&mut stage, 72)?.is_none());
            assert!(
                stage
                    .prompt_cache
                    .entries
                    .iter()
                    .any(|e| e.scope == alice && e.pending.is_some())
            );
            if revoke_first {
                stage.revoke_reserved_prompt_scope(alice);
            }
            assert_eq!(
                stopped.retain_cancelled_input_prefix(&mut stage, alice),
                !revoke_first
            );
            stopped.publish_prompt_cache(&mut stage);
            assert!(
                stage
                    .prompt_cache
                    .entries
                    .iter()
                    .all(|e| e.pending.is_none())
            );
            stage.revoke_reserved_prompt_scope(alice);
            assert!(!stopped.retain_cancelled_input_prefix(&mut stage, alice));
            assert_eq!(stage.prompt_cache_bytes(), peer_bytes);
            assert_eq!(stage.total_kv_cache_allocation_tokens(), peer_charge);
            assert!(stage.reuse_prompt(bob, &[1, 0], true)?.is_some());
            assert_eq!(
                stage.prompt_cache_match_tokens(alice, &vec![0; 101]),
                (0, 0)
            );
            stage.revoke_reserved_prompt_scope(bob);
            assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        }
        Ok(())
    }

    #[test]
    fn cancelled_input_forks_own_preallocated_tails_and_release_once() -> Result<()> {
        let mut stage = preallocated_test_stage();
        let scope = "reserved:forks";
        assert!(stage.register_reserved_prompt_scope(scope.into()));
        let mut stopped = generation(&stage, scope, &[2, 3, 4]);
        assert!(stopped.step_with_prefill_budget(&mut stage, 2)?.is_none());
        assert!(stopped.retain_cancelled_input_prefix(&mut stage, scope));
        let (mut a, _, _) = stage.reuse_prompt(scope, &[2, 3, 4], true)?.unwrap();
        let (mut b, _, _) = stage.reuse_prompt(scope, &[2, 3, 5], true)?.unwrap();
        stage.forward_with_session(&mut a, StageInput::Tokens(vec![4]), 1, 2)?;
        stage.forward_with_session(&mut b, StageInput::Tokens(vec![5]), 1, 2)?;
        assert_eq!(keys(&a)?, [2., 3., 4.]);
        assert_eq!(keys(&b)?, [2., 3., 5.]);
        assert_eq!(keys(&stage.prompt_cache.entries[0].state)?, [2., 3.]);
        stage.revoke_reserved_prompt_scope(scope);
        assert_eq!(keys(&a)?, [2., 3., 4.]);
        drop((a, b, stopped));
        assert_eq!(stage.total_kv_cache_tokens(), 0);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn cancelled_input_limits_ttl_pressure_and_shared_prefix_protection() -> Result<()> {
        let mut stage = test_stage();
        let scope = "reserved:limits";
        assert!(stage.register_reserved_prompt_scope(scope.into()));
        stage.set_prompt_cache_limits(4096, 2, Duration::from_secs(300));
        for first in [0, 1, 2] {
            let mut stopped = generation(&stage, scope, &[first, 0, 0]);
            assert!(stopped.step_with_prefill_budget(&mut stage, 2)?.is_none());
            assert!(stopped.retain_cancelled_input_prefix(&mut stage, scope));
        }
        assert_eq!(stage.prompt_cache.entries.len(), 2);
        assert!(stage.reuse_prompt(scope, &[0, 0, 0], true)?.is_none());
        stage.prompt_cache.entries[0].last_used = Instant::now() - Duration::from_secs(301);
        stage.prune_prompt_cache();
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        let mut rejected = generation(&stage, scope, &[0, 0, 0]);
        assert!(rejected.step_with_prefill_budget(&mut stage, 2)?.is_none());
        stage.max_total_kv_tokens = Some(1);
        assert!(!rejected.retain_cancelled_input_prefix(&mut stage, scope));
        stage.release_prompt_cache_under_pressure(1);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        stage.max_total_kv_tokens = None;
        stage.set_prompt_cache_limits(4096, 1, Duration::from_secs(300));
        let mut shared = generation(&stage, scope, &vec![0; 80]);
        shared.set_shared_prompt_prefix(64);
        finish(&mut stage, &mut shared)?;
        assert!(stage.prompt_cache.entries[0].shared_prefix);
        let baseline = stage.total_kv_cache_allocation_tokens();
        let mut stopped = generation(&stage, scope, &vec![0; 81]);
        assert!(stopped.step_with_prefill_budget(&mut stage, 8)?.is_none());
        assert_eq!(stopped.reused_prompt_tokens(), 64);
        assert!(!stopped.retain_cancelled_input_prefix(&mut stage, scope));
        assert_eq!(stage.total_kv_cache_allocation_tokens(), baseline);
        stage.set_prompt_cache_limits(1, 4, Duration::from_secs(300));
        let mut oversized = generation(&stage, scope, &[0, 1, 0]);
        assert!(oversized.step_with_prefill_budget(&mut stage, 2)?.is_none());
        assert!(!oversized.retain_cancelled_input_prefix(&mut stage, scope));
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn high_fixed_state_prompt_cache_captures_evicts_and_reuses_without_half_lockout() -> Result<()>
    {
        let mut stage = crate::session_state_tests::recurrent_stage(false);
        // Simulate a high-fixed-state hybrid stage: 64 KiB/tok, 192 MiB fixed
        // per session (3,072 slots), 16,384 headroom slots (8,192 resident on CPU).
        // Under the legacy max/2 gate (4,096 slots), two copies of fixed state
        // (6,144 slots) locked out even a 1-token prompt snapshot.
        stage.kv_budget_bytes_per_token = 65_536;
        stage.fixed_cache_bytes = 3_072 * 65_536;
        stage.set_max_total_kv_tokens(16_384)?;
        // Automatic byte limit accounts for one fixed-state footprint while
        // staying capped at half of resident bytes.
        let resident_bytes = stage.max_resident_kv_allocation_tokens().unwrap() * 65_536;
        assert!(stage.prompt_cache_max_bytes() > stage.fixed_cache_bytes);
        assert!(stage.prompt_cache_max_bytes() <= resident_bytes / 2);

        let mut first = generation(&stage, "owner", &[0, 1, 0, 1]);
        finish(&mut stage, &mut first)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        assert_eq!(
            stage.prompt_cache_match_tokens("owner", &[0, 1, 0, 1, 0]),
            (4, 0)
        );

        let mut warm = generation(&stage, "owner", &[0, 1, 0, 1, 0]);
        finish(&mut stage, &mut warm)?;
        assert_eq!(warm.reused_prompt_tokens(), 4);

        // Tight headroom that fits 1 live session + 1 snapshot (2 * 3,072 fixed
        // + 2 * 4 attn) but NOT 1 live session + 2 snapshots (3 * 3,072 fixed)
        // must evict the older LRU snapshot to capture the newer prompt cleanly.
        stage.clear_prompt_cache();
        stage.set_max_total_kv_tokens(9_000)?;
        let mut a = generation(&stage, "owner", &[0, 0, 0, 0]);
        finish(&mut stage, &mut a)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        let mut b = generation(&stage, "owner", &[1, 1, 1, 1]);
        finish(&mut stage, &mut b)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        assert_eq!(stage.prompt_cache.entries[0].tokens, vec![1, 1, 1, 1]);
        assert!(stage.reuse_prompt("owner", &[1, 1, 1, 1], true)?.is_some());

        // An un-admittable capture (both by byte ceiling and by KV headroom)
        // must not evict the existing good snapshot.
        stage.set_prompt_cache_byte_ceiling(Some(stage.prompt_cache.entries[0].bytes));
        let mut too_many_bytes = generation(&stage, "owner", &[0; 16]);
        finish(&mut stage, &mut too_many_bytes)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        assert_eq!(stage.prompt_cache.entries[0].tokens, vec![1, 1, 1, 1]);

        stage.set_prompt_cache_byte_ceiling(None);
        stage.set_max_total_kv_tokens(6_300)?;
        let mut too_much_kv = generation(&stage, "owner", &[0; 64]);
        finish(&mut stage, &mut too_much_kv)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        assert_eq!(stage.prompt_cache.entries[0].tokens, vec![1, 1, 1, 1]);

        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn publish_prompt_updates_lru_order_and_pressure_prefers_non_shared_victims() -> Result<()> {
        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024 * 1024, 2, Duration::from_secs(300));
        // Request A captures first, then Request B captures and publishes first,
        // then Request A publishes last -> Request A must become MRU so a third
        // capture evicts Request B rather than Request A.
        let mut req_a = generation(&stage, "owner", &[0, 0]);
        req_a.step(&mut stage)?;
        let mut req_b = generation(&stage, "owner", &[0, 1]);
        finish(&mut stage, &mut req_b)?;
        finish(&mut stage, &mut req_a)?;

        let mut req_c = generation(&stage, "owner", &[1, 1]);
        finish(&mut stage, &mut req_c)?;
        assert!(stage.reuse_prompt("owner", &[0, 1], true)?.is_none());
        assert!(stage.reuse_prompt("owner", &[0, 0], true)?.is_some());
        assert!(stage.reuse_prompt("owner", &[1, 1], true)?.is_some());

        // Under KV pressure, non-shared turn entries evict before shared prefixes
        // even when the shared prefix was captured earlier.
        stage.clear_prompt_cache();
        stage.set_prompt_cache_limits(1024 * 1024, 4, Duration::from_secs(300));
        let mut shared = generation(&stage, "owner", &vec![0; 70]);
        shared.set_shared_prompt_prefix(64);
        finish(&mut stage, &mut shared)?;
        assert_eq!(stage.prompt_cache.entries.len(), 2);
        assert!(stage.prompt_cache.entries[0].shared_prefix);
        assert!(!stage.prompt_cache.entries[1].shared_prefix);

        let shared_attn = stage.prompt_cache.entries[0]
            .state
            .kv_cache_allocation_tokens;
        let shared_extra = stage.prompt_cache.entries[0].extra_allocation_slots;
        let turn_attn = stage.prompt_cache.entries[1]
            .state
            .kv_cache_allocation_tokens;
        let turn_extra = stage.prompt_cache.entries[1].extra_allocation_slots;
        // Pick headroom that fits the shared prefix + 1 new slot, requiring
        // eviction of only one entry: the non-shared turn must go first.
        let headroom = 2 * (shared_attn + turn_attn) + shared_extra + turn_extra;
        stage.set_max_total_kv_tokens(headroom)?;
        stage.release_prompt_cache_under_pressure_for(1, 0);
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        assert!(stage.prompt_cache.entries[0].shared_prefix);

        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn multimodal_shared_prompt_prefix_captures_covered_images_and_reuses_next_turn() -> Result<()>
    {
        use crate::architectures::ImageEmbeddingSpan;
        use candle_core::{DType, Device};

        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024 * 1024, 4, Duration::from_secs(300));
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 1,
            ..Default::default()
        };
        let prompt = vec![0u32; 80];
        let img1 = ImageEmbeddingSpan {
            start: 10,
            embeddings: Tensor::ones((4, stage.hidden_dim), DType::F32, &Device::Cpu)?,
            bidirectional: false,
            digest: Some([1u8; 32]),
        };
        let img2 = ImageEmbeddingSpan {
            start: 70,
            embeddings: Tensor::ones((4, stage.hidden_dim), DType::F32, &Device::Cpu)?,
            bidirectional: false,
            digest: Some([2u8; 32]),
        };

        let mut first = GenerationSession::new_with_image_spans(
            &stage,
            prompt.clone(),
            vec![img1.clone(), img2],
            params.clone(),
            Vec::new(),
        )?;
        first.enable_prompt_cache("owner".to_string());
        // Mid-image boundary (inside 10..14) must be ignored.
        first.set_shared_prompt_prefix(12);
        // Valid boundary at 64 covers img1 (10..14) and excludes img2 (70..74).
        first.set_shared_prompt_prefix(64);
        finish(&mut stage, &mut first)?;

        assert_eq!(
            stage.prompt_cache.entries.len(),
            2,
            "multimodal session should publish both the shared prefix and full prompt"
        );
        let shared_entry = stage
            .prompt_cache
            .entries
            .iter()
            .find(|entry| entry.shared_prefix)
            .expect("shared multimodal prefix snapshot should be captured");
        assert_eq!(shared_entry.tokens.len(), 64);
        assert_eq!(shared_entry.image_keys.len(), 1);
        assert_eq!(shared_entry.image_keys[0].digest, [1u8; 32]);

        // Next turn keeps the same 64-token prefix + img1 and changes the suffix.
        let mut next_prompt = vec![0u32; 64];
        next_prompt.extend(vec![1u32; 10]);
        let mut second = GenerationSession::new_with_image_spans(
            &stage,
            next_prompt,
            vec![img1],
            params,
            Vec::new(),
        )?;
        second.enable_prompt_cache("owner".to_string());
        finish(&mut stage, &mut second)?;
        assert_eq!(second.reused_prompt_tokens(), 64);

        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn clear_active_cache_and_sequential_generate_preserve_published_prompt_cache() -> Result<()> {
        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024 * 1024, 4, Duration::from_secs(300));
        let mut first = generation(&stage, "owner", &[0, 1, 0, 1]);
        finish(&mut stage, &mut first)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);

        // Simulate a same-model solo side-request running on the sequential
        // path (`stage.generate`) followed by re-entering continuous runtime
        // (`stage.clear_active_cache`).
        let params = SamplingParams {
            temperature: 0.0,
            max_tokens: 2,
            ..Default::default()
        };
        stage.clear_active_cache();
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        let _ = stage.generate(vec![1, 0], &params, &[], 0, |_| true)?;
        assert!(stage.kv_cache_tokens() > 0);
        assert_eq!(stage.prompt_cache.entries.len(), 1);

        stage.clear_active_cache();
        assert_eq!(stage.kv_cache_tokens(), 0);
        assert_eq!(stage.prompt_cache.entries.len(), 1);

        // Follow-up continuous session still hits the preserved RAM snapshot.
        let mut warm = generation(&stage, "owner", &[0, 1, 0, 1, 0]);
        finish(&mut stage, &mut warm)?;
        assert_eq!(warm.reused_prompt_tokens(), 4);

        // Explicit `clear_cache` still clears both active cache and prompt cache.
        stage.clear_cache();
        assert!(stage.prompt_cache.entries.is_empty());
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn turn_prompt_prefix_captures_non_shared_separately_from_shared_prefix() -> Result<()> {
        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024 * 1024, 4, Duration::from_secs(300));
        let prompt: Vec<u32> = (0..192).map(|i| (i % 2) as u32).collect();
        let mut session = generation(&stage, "owner", &prompt);
        session.set_shared_prompt_prefix(64);
        session.set_turn_prompt_prefix(128);
        finish(&mut stage, &mut session)?;

        // Shared prefix (len 64) is protected as shared_prefix=true; the
        // pre-reminder turn boundary (len 128) and full prompt (len 192) are
        // captured with shared_prefix=false so they evict before shared prefixes.
        let shared = stage
            .prompt_cache
            .entries
            .iter()
            .find(|entry| entry.tokens.len() == 64)
            .expect("shared prefix snapshot");
        assert!(shared.shared_prefix);
        let turn = stage
            .prompt_cache
            .entries
            .iter()
            .find(|entry| entry.tokens.len() == 128)
            .expect("turn pre-reminder snapshot");
        assert!(!turn.shared_prefix);
        assert!(
            stage
                .prompt_cache
                .entries
                .iter()
                .any(|entry| entry.tokens.len() == 192 && !entry.shared_prefix)
        );
        Ok(())
    }

    #[test]
    fn merge_prompt_cache_inventory_preserves_plain_disk_entry_when_draft_ram_merges() {
        let memory = vec![PromptCacheInventoryEntry {
            scope: "owner".into(),
            tag: 42,
            tokens: 4_096,
            on_disk: false,
            has_draft: true,
        }];
        let disk = vec![PromptCacheInventoryEntry {
            scope: "owner".into(),
            tag: 42,
            tokens: 4_096,
            on_disk: true,
            has_draft: true,
        }];
        let merged = merge_prompt_cache_inventory(memory, disk, 16);
        assert!(merged.iter().any(|entry| {
            entry.tag == 42 && entry.has_draft && !entry.on_disk && entry.tokens == 4_096
        }));
        assert!(merged.iter().any(|entry| {
            entry.tag == 42 && !entry.has_draft && entry.on_disk && entry.tokens == 4_096
        }));
    }

    #[test]
    fn pin_split_cache_positions_protects_ram_entry_until_lease_drops() -> Result<()> {
        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024 * 1024, 2, Duration::from_secs(300));
        let mut first = generation(&stage, "owner", &[0, 1, 0, 1]);
        first.set_speculative_decoding_enabled(&stage, false);
        finish(&mut stage, &mut first)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);

        let (positions, lease) = stage.pin_split_cache_positions("owner", &[0, 1, 0, 1, 0]);
        assert_eq!(positions, vec![4]);

        // Under extreme KV pressure, the pinned entry must not be evicted.
        stage.set_max_total_kv_tokens(stage.fixed_cache_budget_tokens() + 16)?;
        stage.release_prompt_cache_under_pressure_for(100, 0);
        assert_eq!(stage.prompt_cache.entries.len(), 1);

        // Once the negotiation lease drops, normal pressure eviction resumes.
        drop(lease);
        stage.release_prompt_cache_under_pressure_for(100, 0);
        assert!(stage.prompt_cache.entries.is_empty());
        Ok(())
    }

    #[test]
    fn prepare_kv_budget_for_restore_evicts_idle_ram_and_declines_when_active_exhausts_budget()
    -> Result<()> {
        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024 * 1024, 4, Duration::from_secs(300));
        let mut first = generation(&stage, "owner", &[0, 1, 0, 1]);
        first.set_speculative_decoding_enabled(&stage, false);
        finish(&mut stage, &mut first)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);

        // Pick a restore size and resident ceiling where the restore fits only
        // after evicting the idle RAM snapshot.
        let one_restore = stage.predicted_allocation_for_cache(64, true, 0, 0)?;
        let fixed = stage.fixed_cache_budget_tokens();
        let tight_total = one_restore * 2 + fixed;
        stage.set_max_total_kv_tokens(tight_total)?;
        assert!(!stage.can_admit_additional_state(one_restore, fixed));
        assert!(stage.prepare_kv_budget_for_restore(64, 0));
        assert!(stage.prompt_cache.entries.is_empty());

        // When requested restore exceeds the entire resident budget even with
        // an empty prompt cache, admission must decline before any disk read.
        assert!(!stage.prepare_kv_budget_for_restore(one_restore * 4 + 64, 0));
        Ok(())
    }

    #[test]
    fn batched_decode_with_spare_lane_capacity_preserves_ram_prompt_cache() -> Result<()> {
        // Test an independent-lane architecture (`decode_batch_uses_packed_cache == false`,
        // matching Qwen3.5 / DeepSeek / GLM5) where lanes with spare capacity
        // should charge 0 incremental slots and never evict RAM prompt cache.
        let mut stage = test_stage();
        stage.arch = Box::new(crate::session_state_tests::independent_batch_test_architecture());
        stage.preallocated_kv_cache = true;
        stage.set_prompt_cache_limits(1024 * 1024, 4, Duration::from_secs(300));
        let mut cached = generation(&stage, "owner", &[0, 1, 0, 1]);
        cached.set_speculative_decoding_enabled(&stage, false);
        finish(&mut stage, &mut cached)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);

        let mut sessions = (0..4)
            .map(|_| stage.new_session_state())
            .collect::<Vec<_>>();
        for state in &mut sessions {
            let _ = stage.forward_with_session(
                state,
                crate::architectures::StageInput::Tokens(vec![0, 1]),
                2,
                0,
            )?;
        }
        let used = stage.total_kv_cache_allocation_tokens();
        // Set resident budget tightly above current allocation (far below the
        // old quadratic `lanes * sum(cap + 64)` over-charge of >1,000 slots).
        stage.set_max_total_kv_tokens((used + 16) * 2)?;

        let mut refs = sessions.iter_mut().collect::<Vec<_>>();
        let _ = stage.forward_batch_with_sessions(
            &mut refs,
            crate::DecodeBatchInputs::Solo(&[0, 1, 0, 1]),
        )?;
        assert_eq!(
            stage.prompt_cache.entries.len(),
            1,
            "batched decode on independent lanes with spare capacity must not evict RAM prompt cache"
        );
        for state in &mut sessions {
            stage.clear_session_state(state);
        }
        stage.clear_prompt_cache();
        Ok(())
    }

    #[test]
    fn non_draft_stage_shares_prompt_cache_across_sampled_and_greedy_turns() -> Result<()> {
        let mut stage = test_stage();
        let prompt = vec![0u32, 1, 0, 1, 0, 1];
        let sampled_params = SamplingParams {
            temperature: 0.7,
            seed: None,
            max_tokens: 3,
            ..SamplingParams::default()
        };
        let greedy_params = SamplingParams {
            temperature: 0.0,
            seed: Some(42),
            max_tokens: 3,
            ..SamplingParams::default()
        };

        // Sampled turn on a non-draft stage with caller requesting draft decoding
        // must normalize draft=false, not report a fallback, and store in plain bucket.
        let mut sampled =
            GenerationSession::new(&stage, prompt.clone(), sampled_params.clone(), vec![]);
        sampled.set_speculative_decoding_enabled(&stage, true);
        sampled.enable_prompt_cache("shared-user".into());
        assert!(!sampled.speculative_stats().fell_back);
        finish(&mut stage, &mut sampled)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        assert!(!stage.prompt_cache.entries[0].draft);
        assert_eq!(
            stage.prompt_cache_match_tokens("shared-user", &prompt),
            (prompt.len(), 0)
        );

        // Greedy turn must hit the sampled turn's cached prompt directly.
        let mut greedy =
            GenerationSession::new(&stage, prompt.clone(), greedy_params.clone(), vec![]);
        greedy.set_speculative_decoding_enabled(&stage, true);
        greedy.enable_prompt_cache("shared-user".into());
        assert!(!greedy.speculative_stats().fell_back);
        greedy.step(&mut stage)?;
        assert_eq!(greedy.reused_prompt_tokens(), prompt.len());
        greedy.discard_cache(&mut stage);

        // Conversely, warming with a greedy turn must be hit by a sampled turn.
        stage.clear_prompt_cache();
        let mut greedy_warm = GenerationSession::new(&stage, prompt.clone(), greedy_params, vec![]);
        greedy_warm.set_speculative_decoding_enabled(&stage, true);
        greedy_warm.enable_prompt_cache("shared-user".into());
        finish(&mut stage, &mut greedy_warm)?;

        let mut sampled_warm =
            GenerationSession::new(&stage, prompt.clone(), sampled_params, vec![]);
        sampled_warm.set_speculative_decoding_enabled(&stage, true);
        sampled_warm.enable_prompt_cache("shared-user".into());
        sampled_warm.step(&mut stage)?;
        assert_eq!(sampled_warm.reused_prompt_tokens(), prompt.len());
        sampled_warm.discard_cache(&mut stage);
        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn drafted_stage_separates_modes_and_strips_draft_on_plain_fallback_capture() -> Result<()> {
        // Target context 32, draft context 16: prompts > 16 fall back mid-prefill.
        let (mut stage, _) = crate::session_state_tests::speculative_boundary_stage(32, Some(16))?;
        stage.set_prompt_cache_limits(1 << 20, 8, Duration::from_secs(60));
        let sampled = SamplingParams {
            temperature: 0.7,
            seed: None,
            max_tokens: 3,
            ..SamplingParams::default()
        };

        // Short prompt fits draft context: captured under draft mode only.
        let short = vec![0u32, 1, 0, 1];
        let mut draft_session =
            GenerationSession::new(&stage, short.clone(), sampled.clone(), vec![]);
        draft_session.set_speculative_decoding_enabled(&stage, true);
        draft_session.enable_prompt_cache("alice".into());
        finish(&mut stage, &mut draft_session)?;
        assert_eq!(stage.prompt_cache_match_tokens("alice", &short), (0, 4));
        assert!(stage.reuse_prompt("alice", &short, false)?.is_none());
        assert!(stage.reuse_prompt("alice", &short, true)?.is_some());

        // Long prompt exceeds draft context (20 > 16): falls back to target-only
        // during prefill and must capture cleanly as a plain entry with no stale
        // speculative_cache attached.
        let long = vec![1u32; 20];
        let mut fallback = GenerationSession::new(&stage, long.clone(), sampled.clone(), vec![]);
        fallback.set_speculative_decoding_enabled(&stage, true);
        fallback.enable_prompt_cache("alice".into());
        finish(&mut stage, &mut fallback)?;
        assert!(fallback.speculative_stats().fell_back);
        assert_eq!(stage.prompt_cache_match_tokens("alice", &long), (20, 0));
        let plain_entry = stage
            .prompt_cache
            .entries
            .iter()
            .find(|entry| entry.tokens == long)
            .expect("fallback prompt captured as plain entry");
        assert!(!plain_entry.draft);
        assert!(
            plain_entry.state.speculative_cache.is_none(),
            "plain prompt snapshot must not retain stale draft cache"
        );
        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn reuse_prompt_prefers_longer_disk_snapshot_above_threshold_and_preserves_ram_on_reject()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut stage = preallocated_test_stage();
        stage.context_length = 16_384;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.set_max_total_kv_tokens(32_768)?;
        stage.set_prompt_cache_limits(1 << 24, 16, Duration::from_secs(60));

        let full_prompt: Vec<u32> = (0..4_200).map(|i| (i % 2) as u32).collect();
        let disk_len = 4_096usize;
        let short_ram_len = 512usize;
        let near_ram_len = 3_840usize; // 4096 - 3840 = 256 < DISK_OVER_RAM_MIN_TOKEN_GAIN (512)

        // Persist a 4096-token disk snapshot (with logits so exact end works too).
        let mut disk_state = stage.new_session_state();
        let out = stage.forward_with_session(
            &mut disk_state,
            StageInput::Tokens(full_prompt[..disk_len].to_vec()),
            disk_len,
            0,
        )?;
        let StageOutput::Logits(logits) = out else {
            panic!("expected logits");
        };
        let ticket = stage
            .capture_prompt(
                "alice",
                &full_prompt[..disk_len],
                false,
                &disk_state,
                &logits,
                false,
            )?
            .expect("disk snapshot ticket");
        stage.publish_prompt(&ticket);
        stage.clear_session_state(&mut disk_state);
        crate::disk_kv_cache::flush_disk_kv_cache();

        // Clear RAM and keep only a short 512-token shared prefix in RAM.
        stage.clear_prompt_cache();
        let mut short_state = stage.new_session_state();
        let StageOutput::Logits(short_logits) = stage.forward_with_session(
            &mut short_state,
            StageInput::Tokens(full_prompt[..short_ram_len].to_vec()),
            short_ram_len,
            0,
        )?
        else {
            panic!("expected logits");
        };
        let short_ticket = stage
            .capture_prompt(
                "alice",
                &full_prompt[..short_ram_len],
                false,
                &short_state,
                &short_logits,
                true,
            )?
            .expect("short RAM ticket");
        stage.publish_prompt(&short_ticket);
        stage.clear_session_state(&mut short_state);

        // 1. Disk snapshot (4096) beats short RAM hit (512) by 3584 >= 512 tokens.
        let (mut restored, _, reused) = stage
            .reuse_prompt("alice", &full_prompt, false)?
            .expect("disk snapshot should be preferred over short RAM hit");
        assert_eq!(reused, disk_len);
        stage.clear_session_state(&mut restored);

        // 2. When RAM already matches 3840 tokens (disk gain 256 < 512), keep RAM.
        let mut near_state = stage.new_session_state();
        let StageOutput::Logits(near_logits) = stage.forward_with_session(
            &mut near_state,
            StageInput::Tokens(full_prompt[..near_ram_len].to_vec()),
            near_ram_len,
            0,
        )?
        else {
            panic!("expected logits");
        };
        let near_ticket = stage
            .capture_prompt(
                "alice",
                &full_prompt[..near_ram_len],
                false,
                &near_state,
                &near_logits,
                false,
            )?
            .expect("near RAM ticket");
        stage.publish_prompt(&near_ticket);
        stage.clear_session_state(&mut near_state);

        let (mut ram_hit, _, reused) = stage
            .reuse_prompt("alice", &full_prompt, false)?
            .expect("near RAM hit should be reused");
        assert_eq!(reused, near_ram_len);
        stage.clear_session_state(&mut ram_hit);

        // 3. When budget cannot admit the 4096-token disk checkpoint (resident
        // cap 3000), disk restore falls back to the fitting 2048-token block
        // boundary (still beating the 512-token RAM prefix by >= 512 tokens).
        stage.clear_prompt_cache();
        stage.set_max_total_kv_tokens(6_000)?;
        let mut kept_state = stage.new_session_state();
        let StageOutput::Logits(kept_logits) = stage.forward_with_session(
            &mut kept_state,
            StageInput::Tokens(full_prompt[..short_ram_len].to_vec()),
            short_ram_len,
            0,
        )?
        else {
            panic!("expected logits");
        };
        let kept_ticket = stage
            .capture_prompt(
                "alice",
                &full_prompt[..short_ram_len],
                false,
                &kept_state,
                &kept_logits,
                true,
            )?
            .expect("kept RAM ticket");
        stage.publish_prompt(&kept_ticket);
        stage.clear_session_state(&mut kept_state);

        let (mut fallback_block, _, reused_block) = stage
            .reuse_prompt("alice", &full_prompt, false)?
            .expect("disk restore should fall back to fitting 2048-token block boundary");
        assert_eq!(reused_block, 2_048);
        stage.clear_session_state(&mut fallback_block);

        // 4. When budget cannot admit ANY qualifying disk candidate (with a
        // 768-token RAM prefix -> min_disk_tokens = 1280, smallest qualifying
        // disk block is 2048 > resident cap ~1800), disk must NOT evict the RAM
        // entry and reuse_prompt must still return the intact RAM hit.
        stage.clear_prompt_cache();
        let mid_ram_len = 768usize;
        stage.kv_budget_bytes_per_token = 1_024;
        stage.set_max_total_kv_tokens(3_600)?;
        let mut mid_state = stage.new_session_state();
        let StageOutput::Logits(mid_logits) = stage.forward_with_session(
            &mut mid_state,
            StageInput::Tokens(full_prompt[..mid_ram_len].to_vec()),
            mid_ram_len,
            0,
        )?
        else {
            panic!("expected logits");
        };
        let mid_ticket = stage
            .capture_prompt(
                "alice",
                &full_prompt[..mid_ram_len],
                false,
                &mid_state,
                &mid_logits,
                true,
            )?
            .expect("mid RAM ticket");
        stage.publish_prompt(&mid_ticket);
        stage.clear_session_state(&mut mid_state);

        let (mut fallback_ram, _, reused) = stage
            .reuse_prompt("alice", &full_prompt, false)?
            .expect("unadmittable disk snapshot must preserve and return RAM hit");
        assert_eq!(reused, mid_ram_len);
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        stage.clear_session_state(&mut fallback_ram);
        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn split_cache_positions_filters_unadmittable_disk_candidates() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut stage = preallocated_test_stage();
        stage.layer_range = crate::LayerRange::new(0, 1, 2);
        stage.context_length = 16_384;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.set_max_total_kv_tokens(16_384)?;
        stage.set_prompt_cache_limits(1 << 24, 16, Duration::from_secs(60));

        let tokens: Vec<u32> = (0..8_192).map(|i| (i % 2) as u32).collect();
        let mut state = stage.new_session_state();
        stage.forward_with_session(
            &mut state,
            StageInput::Tokens(tokens[..4_096].to_vec()),
            4_096,
            0,
        )?;
        if let Some(t1) = stage.capture_split_prompt(
            "alice",
            &tokens[..4_096],
            tokens.len(),
            &state,
            None,
            &[],
            true,
        )? {
            stage.publish_split_prompt(&t1);
        }
        stage.forward_with_session(
            &mut state,
            StageInput::Tokens(tokens[4_096..8_192].to_vec()),
            4_096,
            4_096,
        )?;
        if let Some(t2) = stage.capture_split_prompt(
            "alice",
            &tokens[..8_192],
            tokens.len(),
            &state,
            None,
            &[],
            true,
        )? {
            stage.publish_split_prompt(&t2);
        }
        stage.clear_session_state(&mut state);
        crate::disk_kv_cache::flush_disk_kv_cache();
        stage.clear_prompt_cache();

        // Tighten local KV headroom to 12,000 tokens (resident cap 6,000 with 1/2 copy
        // reserve): 4096 fits, 8192 does not.
        stage.set_max_total_kv_tokens(12_000)?;
        let proposed = stage.split_cache_positions("alice", &tokens);
        assert!(
            proposed.contains(&4_096),
            "admittable 4096 disk position should be proposed: {proposed:?}"
        );
        assert!(
            !proposed.contains(&8_192),
            "unadmittable 8192 disk position must be filtered out: {proposed:?}"
        );

        let (pinned, _) = stage.pin_split_cache_positions("alice", &tokens);
        assert!(pinned.contains(&4_096), "pinned: {pinned:?}");
        assert!(
            !pinned.contains(&8_192),
            "unadmittable 8192 disk position must be filtered from pin_split_cache_positions: {pinned:?}"
        );
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn arithmetic_stage_skips_split_and_multimodal_prompt_cache_capture() -> Result<()> {
        use candle_core::{DType, Device};
        let dir = tempfile::tempdir()?;
        let mut stage = crate::session_state_tests::arithmetic_test_stage();
        stage.layer_range = crate::LayerRange::new(0, 1, 2);
        stage.context_length = 16_384;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.set_max_total_kv_tokens(16_384)?;
        stage.set_prompt_cache_limits(1 << 24, 16, Duration::from_secs(60));

        // 1. split_next_disk_checkpoint returns None when request arithmetic is active.
        assert_eq!(stage.split_next_disk_checkpoint(0, 4_096), None);

        // 2. capture_split_prompt skips both RAM and disk capture.
        let tokens = vec![0u32; 4_096];
        let mut state = stage.new_session_state();
        let context = TextRequestContext::new(tokens.len())?;
        stage.prefill_text_with_session(
            &mut state,
            StageInput::Tokens(tokens.clone()),
            tokens.len(),
            0,
            context,
        )?;
        assert!(
            stage
                .capture_split_prompt("alice", &tokens, tokens.len(), &state, None, &[], true)?
                .is_none()
        );
        crate::disk_kv_cache::flush_disk_kv_cache();
        assert!(
            stage.prompt_cache.entries.is_empty(),
            "split capture on arithmetic stage must skip RAM"
        );
        assert!(
            std::fs::read_dir(dir.path())?.next().is_none(),
            "split capture on arithmetic stage must skip disk"
        );

        // 3. capture_prompt_with_images (non-empty image_keys) also skips RAM and disk.
        let logits = Tensor::zeros(2, DType::F32, &Device::Cpu)?;
        let image_keys = [ImageSpanKey {
            start: 0,
            len: 4,
            digest: [7u8; 32],
        }];
        assert!(
            stage
                .capture_prompt_with_images(
                    "alice",
                    &tokens,
                    &image_keys,
                    false,
                    &state,
                    &logits,
                    false,
                    &[],
                )?
                .is_none()
        );
        crate::disk_kv_cache::flush_disk_kv_cache();
        assert!(
            stage.prompt_cache.entries.is_empty(),
            "multimodal capture on arithmetic stage must skip RAM"
        );
        assert!(
            std::fs::read_dir(dir.path())?.next().is_none(),
            "multimodal capture on arithmetic stage must skip disk"
        );

        stage.clear_session_state(&mut state);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn prepare_kv_budget_for_restore_preserves_ram_snapshots_when_restore_cannot_fit() -> Result<()>
    {
        let mut stage = test_stage();
        stage.set_prompt_cache_limits(1024 * 1024, 4, Duration::from_secs(300));
        let mut shared = generation(&stage, "owner", &[0, 1, 0, 1]);
        shared.set_speculative_decoding_enabled(&stage, false);
        finish(&mut stage, &mut shared)?;
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        stage.prompt_cache.entries[0].shared_prefix = true;

        let mut regular = generation(&stage, "owner", &[1, 0, 1, 0]);
        regular.set_speculative_decoding_enabled(&stage, false);
        finish(&mut stage, &mut regular)?;
        assert_eq!(stage.prompt_cache.entries.len(), 2);

        // Request a restore larger than the stage's entire KV budget even if
        // RAM cache were completely empty. It must return false WITHOUT
        // evicting any existing RAM snapshots (including shared_prefix).
        stage.set_max_total_kv_tokens(2_048)?;
        let huge_restore = 8_192;
        assert!(!stage.prepare_kv_budget_for_restore(huge_restore, 0));
        assert_eq!(
            stage.prompt_cache.entries.len(),
            2,
            "unadmittable disk restore must not evict existing RAM prompt snapshots"
        );
        assert!(stage.prompt_cache.entries[0].shared_prefix);
        Ok(())
    }

    #[test]
    fn reuse_prompt_prefix_restores_disk_checkpoint_without_logits_at_slice_end() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut stage = preallocated_test_stage();
        stage.context_length = 8_192;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.set_max_total_kv_tokens(16_384)?;
        stage.set_prompt_cache_limits(1 << 24, 8, Duration::from_secs(300));

        // Persist a Grid checkpoint (no logits!) at 4096 tokens, simulating a
        // pre-image prefix slice matching an exact disk block / grid boundary.
        let prefix_len = 4_096usize;
        let tokens: Vec<u32> = (0..prefix_len).map(|i| (i % 2) as u32).collect();
        let mut state = stage.new_session_state();
        stage.forward_with_session(
            &mut state,
            StageInput::Tokens(tokens.clone()),
            prefix_len,
            0,
        )?;
        stage.persist_state_to_disk(
            "alice",
            &tokens,
            &[],
            None,
            false,
            &state,
            &[],
            None,
            crate::disk_kv_cache::CheckpointKind::Grid,
        );
        stage.clear_session_state(&mut state);
        crate::disk_kv_cache::flush_disk_kv_cache();
        stage.clear_prompt_cache();

        // Exact-end `reuse_prompt` requires logits, so it cannot use the
        // logit-less 4096 Grid checkpoint and falls back to the 3072 block...
        let (mut exact_fallback, _, exact_reused) = stage
            .reuse_prompt("alice", &tokens, false)?
            .expect("reuse_prompt falls back to shorter block boundary");
        assert!(
            exact_reused < prefix_len,
            "exact-end reuse_prompt must not restore logit-less endpoint {prefix_len}: got {exact_reused}"
        );
        stage.clear_session_state(&mut exact_fallback);
        // ...whereas `reuse_prompt_prefix` (for pre-image prefix slices) discards
        // logits and MUST restore the full logit-less disk checkpoint at `prefix_len`.
        let (mut restored, reused) = stage
            .reuse_prompt_prefix("alice", &tokens, false)?
            .expect("reuse_prompt_prefix must restore disk checkpoint without logits");
        assert_eq!(reused, prefix_len);
        assert_eq!(restored.next_position, prefix_len);
        stage.clear_session_state(&mut restored);
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn zero_prompt_cache_limits_disables_disk_restore_and_checkpoints_while_allowing_purge()
    -> Result<()> {
        let dir = tempfile::tempdir()?;
        let mut stage = preallocated_test_stage();
        stage.context_length = 8_192;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.set_max_total_kv_tokens(16_384)?;
        stage.set_prompt_cache_limits(1 << 24, 8, Duration::from_secs(300));

        let tokens: Vec<u32> = (0..4_096).map(|i| (i % 2) as u32).collect();
        let mut state = stage.new_session_state();
        let StageOutput::Logits(logits) = stage.forward_with_session(
            &mut state,
            StageInput::Tokens(tokens.clone()),
            tokens.len(),
            0,
        )?
        else {
            anyhow::bail!("expected logits");
        };
        let tag = StoredPrefixTag {
            tag: 0x4242,
            tokens: tokens.len(),
        };
        stage.persist_state_to_disk(
            "alice",
            &tokens,
            &[],
            None,
            false,
            &state,
            &[tag],
            Some(&logits),
            crate::disk_kv_cache::CheckpointKind::Turn,
        );
        stage.clear_session_state(&mut state);
        crate::disk_kv_cache::flush_disk_kv_cache();
        stage.clear_prompt_cache();

        assert!(stage.disk_prompt_cache_dir().is_some());
        assert!(!stage.prompt_cache_inventory(16).is_empty());

        // Explicitly disable prompt caching with (0, 0).
        let rev_before = stage.prompt_cache_revision();
        stage.set_prompt_cache_limits(0, 0, Duration::from_secs(300));
        assert_ne!(stage.prompt_cache_revision(), rev_before);
        assert!(stage.disk_prompt_cache_dir().is_none());
        assert!(stage.next_disk_checkpoint(0).is_none());
        assert!(stage.prompt_cache_inventory(16).is_empty());
        assert!(stage.reuse_prompt("alice", &tokens, false)?.is_none());
        assert!(
            stage
                .reuse_prompt_prefix("alice", &tokens, false)?
                .is_none()
        );
        // Purge path still knows the disk directory so revocation works.
        assert_eq!(
            stage.disk_prompt_cache_purge_dir(),
            Some(dir.path().to_path_buf())
        );
        Ok(())
    }

    #[test]
    fn disk_restore_charges_stage_fixed_budget_consistently_across_admit_and_session() -> Result<()>
    {
        let dir = tempfile::tempdir()?;
        let mut stage = preallocated_test_stage();
        stage.context_length = 8_192;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.kv_budget_bytes_per_token = 1_024;
        // Configure non-zero fixed cache budget (e.g., hybrid recurrent state: 16 slots).
        stage.fixed_cache_bytes = 16 * 1_024;
        assert_eq!(stage.fixed_cache_budget_tokens(), 16);
        stage.set_max_total_kv_tokens(16_384)?;
        stage.set_prompt_cache_limits(1 << 24, 8, Duration::from_secs(300));

        let tokens: Vec<u32> = (0..4_096).map(|i| (i % 2) as u32).collect();
        let mut state = stage.new_session_state();
        let StageOutput::Logits(logits) = stage.forward_with_session(
            &mut state,
            StageInput::Tokens(tokens.clone()),
            tokens.len(),
            0,
        )?
        else {
            anyhow::bail!("expected logits");
        };
        // Save with state's fixed allocation = 0 on disk to verify restore
        // charges stage.fixed_cache_budget_tokens() consistently anyway.
        let saved_fixed = state.fixed_cache_allocation_tokens;
        state.fixed_cache_allocation_tokens = 0;
        stage.persist_state_to_disk(
            "alice",
            &tokens,
            &[],
            None,
            false,
            &state,
            &[],
            Some(&logits),
            crate::disk_kv_cache::CheckpointKind::Turn,
        );
        state.fixed_cache_allocation_tokens = saved_fixed;
        stage.clear_session_state(&mut state);
        crate::disk_kv_cache::flush_disk_kv_cache();
        stage.clear_prompt_cache();

        let (mut restored, _, reused) = stage
            .reuse_prompt("alice", &tokens, false)?
            .expect("solo disk restore succeeds");
        assert_eq!(reused, tokens.len());
        assert_eq!(restored.fixed_cache_allocation_tokens, 16);
        assert_eq!(stage.kv_token_budget.fixed_allocated(), 16);
        stage.clear_session_state(&mut restored);
        assert_eq!(stage.kv_token_budget.fixed_allocated(), 0);

        let (mut split_restored, _) = stage
            .restore_split_session("alice", &tokens, tokens.len())?
            .expect("split disk restore succeeds");
        assert_eq!(split_restored.fixed_cache_allocation_tokens, 16);
        assert_eq!(stage.kv_token_budget.fixed_allocated(), 16);
        stage.clear_session_state(&mut split_restored);
        assert_eq!(stage.kv_token_budget.fixed_allocated(), 0);
        Ok(())
    }

    #[test]
    fn mrope_multimodal_prompt_persists_to_disk_and_resumes_after_ram_clear() -> Result<()> {
        use crate::architectures::{ImageEmbeddingSpan, MropePositionIds};
        use candle_core::{DType, Device};

        struct MropeDiskTestArch;
        impl crate::architectures::ModelArchitecture for MropeDiskTestArch {
            fn forward(
                &self,
                input: StageInput,
                cache: &mut [Option<LayerCache>],
                seq_len: usize,
                start_pos: usize,
            ) -> Result<StageOutput> {
                let values: Vec<f32> = match input {
                    StageInput::Tokens(tokens) => {
                        anyhow::ensure!(tokens.len() == seq_len, "token length mismatch");
                        tokens.into_iter().map(|token| token as f32).collect()
                    }
                    StageInput::Activations { tensor, .. } => {
                        tensor.flatten_all()?.to_vec1::<f32>()?
                    }
                };
                let incoming = Tensor::from_vec(values, (1, 1, seq_len, 1), &Device::Cpu)?;
                let mut kv = match cache[0].take() {
                    Some(LayerCache::Attention(kv)) => Some(kv),
                    None => None,
                    Some(_) => anyhow::bail!("unexpected cache type"),
                };
                crate::architectures::kv_cache_update_native(
                    &mut kv,
                    incoming.clone(),
                    incoming,
                    None,
                )?;
                cache[0] = kv.map(LayerCache::Attention);
                Ok(StageOutput::Logits(Tensor::new(
                    &[start_pos as f32, (start_pos + seq_len) as f32],
                    &Device::Cpu,
                )?))
            }

            fn embed_tokens(&self, tokens: &[u32]) -> Result<Tensor> {
                Tensor::from_vec(
                    tokens.iter().map(|token| *token as f32).collect::<Vec<_>>(),
                    (tokens.len(), 1),
                    &Device::Cpu,
                )
                .map_err(Into::into)
            }

            fn family(&self) -> &str {
                "mrope-disk-test"
            }

            fn hidden_dim(&self) -> usize {
                1
            }

            fn layer_count(&self) -> usize {
                1
            }

            fn vocab_size(&self) -> usize {
                2
            }
        }

        let dir = tempfile::tempdir()?;
        let mut stage = preallocated_test_stage();
        stage.arch = Box::new(MropeDiskTestArch);
        stage.context_length = 16_384;
        stage.vocab_size = 2;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.set_max_total_kv_tokens(32_768)?;
        stage.set_prompt_cache_limits(1 << 24, 8, Duration::from_secs(300));

        // 1. Seed a pre-image pure-text disk checkpoint at 4096 tokens (standard v4 format).
        let base_prompt: Vec<u32> = (0..4_200).map(|i| (i % 2) as u32).collect();
        let pre_image_len = 4_096usize;
        let mut pre_state = stage.new_session_state();
        stage.forward_with_session(
            &mut pre_state,
            StageInput::Tokens(base_prompt[..pre_image_len].to_vec()),
            pre_image_len,
            0,
        )?;
        stage.persist_state_to_disk(
            "alice",
            &base_prompt[..pre_image_len],
            &[],
            None,
            false,
            &pre_state,
            &[StoredPrefixTag {
                tag: 0x1001,
                tokens: pre_image_len,
            }],
            None,
            crate::disk_kv_cache::CheckpointKind::Grid,
        );
        stage.clear_session_state(&mut pre_state);
        crate::disk_kv_cache::flush_disk_kv_cache();
        stage.clear_prompt_cache();

        // 2. Run Turn 1 M-RoPE multimodal prompt: [4096 identity text] + [4-token 2x2 image] + [100 text] = 4200 tokens.
        let mut t = Vec::with_capacity(4_200);
        let mut h = Vec::with_capacity(4_200);
        let mut w = Vec::with_capacity(4_200);
        for i in 0..4_096u32 {
            t.push(i);
            h.push(i);
            w.push(i);
        }
        t.extend_from_slice(&[4_096, 4_096, 4_096, 4_096]);
        h.extend_from_slice(&[4_096, 4_096, 4_097, 4_097]);
        w.extend_from_slice(&[4_096, 4_097, 4_096, 4_097]);
        for offset in 0..100u32 {
            let c = 4_098 + offset;
            t.push(c);
            h.push(c);
            w.push(c);
        }
        let turn1_pos = MropePositionIds::new(t.clone(), h.clone(), w.clone())?;
        let img = ImageEmbeddingSpan {
            start: 4_096,
            embeddings: Tensor::ones((4, stage.hidden_dim), DType::F32, &Device::Cpu)?,
            bidirectional: false,
            digest: Some([0x33u8; 32]),
        };
        let params = SamplingParams {
            temperature: 0.0,
            seed: Some(7),
            max_tokens: 1,
            ..Default::default()
        };

        let mut turn1 = GenerationSession::new_with_positioned_image_spans(
            &stage,
            base_prompt.clone(),
            vec![img.clone()],
            turn1_pos.clone(),
            params.clone(),
            Vec::new(),
        )?;
        turn1.enable_prompt_cache("alice".to_string());
        turn1.set_prompt_prefix_tags(vec![crate::PromptPrefixTag {
            tag: 0x2002,
            weight_ppm: 1_000_000,
        }]);
        finish(&mut stage, &mut turn1)?;
        assert_eq!(
            turn1.reused_prompt_tokens(),
            4_096,
            "Turn 1 M-RoPE prompt must resume from existing v4 pre-image disk checkpoint"
        );
        crate::disk_kv_cache::flush_disk_kv_cache();

        // 3. Simulate worker restart by clearing all RAM prompt cache entries.
        stage.clear_prompt_cache();
        assert!(stage.prompt_cache.entries.is_empty());
        let inventory = stage.prompt_cache_inventory(16);
        assert!(
            inventory
                .iter()
                .any(|entry| entry.tag == 0x2002 && entry.tokens == 4_200 && entry.on_disk),
            "post-image M-RoPE turn tag must appear in disk inventory: {inventory:?}"
        );

        // 4. Exact repeat of Turn 1 after RAM clear resumes all 4,200 tokens from disk.
        let mut exact_repeat = GenerationSession::new_with_positioned_image_spans(
            &stage,
            base_prompt.clone(),
            vec![img.clone()],
            turn1_pos.clone(),
            params.clone(),
            Vec::new(),
        )?;
        exact_repeat.enable_prompt_cache("alice".to_string());
        finish(&mut stage, &mut exact_repeat)?;
        assert_eq!(exact_repeat.reused_prompt_tokens(), 4_200);

        // 5. Turn 2 extending Turn 1 with more tokens after RAM clear resumes 4,200 tokens from disk.
        stage.clear_prompt_cache();
        let mut turn2_tokens = base_prompt.clone();
        turn2_tokens.extend_from_slice(&[1u32; 32]);
        let mut t2 = t.clone();
        let mut h2 = h.clone();
        let mut w2 = w.clone();
        for offset in 0..32u32 {
            let c = 4_198 + offset;
            t2.push(c);
            h2.push(c);
            w2.push(c);
        }
        let turn2_pos = MropePositionIds::new(t2, h2, w2)?;
        let mut turn2 = GenerationSession::new_with_positioned_image_spans(
            &stage,
            turn2_tokens,
            vec![img.clone()],
            turn2_pos,
            params.clone(),
            Vec::new(),
        )?;
        turn2.enable_prompt_cache("alice".to_string());
        finish(&mut stage, &mut turn2)?;
        assert_eq!(turn2.reused_prompt_tokens(), 4_200);

        // 6. Mutated M-RoPE coordinates must NOT reuse past the image; falls back to pre-image 4096.
        stage.clear_prompt_cache();
        let mut bad_w = w;
        bad_w[4_097] = 9_999;
        let bad_pos = MropePositionIds::new(t, h, bad_w)?;
        let mut mismatched = GenerationSession::new_with_positioned_image_spans(
            &stage,
            base_prompt,
            vec![img],
            bad_pos,
            params,
            Vec::new(),
        )?;
        mismatched.enable_prompt_cache("alice".to_string());
        finish(&mut stage, &mut mismatched)?;
        assert_eq!(mismatched.reused_prompt_tokens(), 4_096);

        stage.clear_prompt_cache();
        assert_eq!(stage.total_kv_cache_allocation_tokens(), 0);
        Ok(())
    }

    #[test]
    fn unfingerprinted_stage_disables_disk_kv_cache_and_distinct_fingerprints_isolate_keys() {
        let mut stage_a = test_stage();
        let mut stage_b = test_stage();
        assert!(stage_a.supports_disk_kv_cache());
        assert!(
            !stage_a.disk_kv_cache_identity_ready(),
            "stage without disk_model_fingerprint must not use shared disk KV directory"
        );
        assert!(stage_a.disk_prompt_cache_dir().is_none());

        stage_a.disk_model_fingerprint = Some("1111222233334444".to_string());
        stage_b.disk_model_fingerprint = Some("5555666677778888".to_string());
        assert!(stage_a.disk_kv_cache_identity_ready());
        assert!(stage_b.disk_kv_cache_identity_ready());
        let key_a = stage_a.disk_cache_model_key();
        let key_b = stage_b.disk_cache_model_key();
        assert_ne!(key_a, key_b);
        assert!(key_a.contains("_m1111222233334444"));
        assert!(key_b.contains("_m5555666677778888"));
    }

    #[test]
    fn split_middle_and_tail_stages_cache_activations_in_ram_and_disk() -> Result<()> {
        use candle_core::{DType, Device};
        let head_dir = tempfile::tempdir()?;
        let mid_dir = tempfile::tempdir()?;
        let tail_dir = tempfile::tempdir()?;

        let make_split = |pos: crate::StagePosition,
                          range: crate::LayerRange,
                          dir: &std::path::Path|
         -> Result<PipelineStage> {
            let mut s = preallocated_test_stage();
            s.position = pos;
            s.layer_range = range;
            s.context_length = 8_192;
            s.disk_cache_dir_override = Some(dir.to_path_buf());
            s.set_max_total_kv_tokens(32_768)?;
            s.set_prompt_cache_limits(1 << 24, 8, Duration::from_secs(300));
            Ok(s)
        };

        let mut head = make_split(
            crate::StagePosition::Head,
            crate::LayerRange::new(0, 1, 3),
            head_dir.path(),
        )?;
        let mut middle = make_split(
            crate::StagePosition::Middle,
            crate::LayerRange::new(1, 2, 3),
            mid_dir.path(),
        )?;
        let mut tail = make_split(
            crate::StagePosition::Tail,
            crate::LayerRange::new(2, 3, 3),
            tail_dir.path(),
        )?;

        let prompt_len = crate::disk_kv_cache::min_tokens() + 16;
        let tokens: Vec<u32> = (0..prompt_len).map(|i| (i % 7) as u32).collect();
        let act = Tensor::ones((prompt_len, 1), DType::F32, &Device::Cpu)?;
        let logits = Tensor::new(&[0.25f32, 0.75], &Device::Cpu)?;

        // Head processes Tokens; Middle and Tail process inter-stage Activations.
        let mut head_st = head.new_session_state();
        let mut mid_st = middle.new_session_state();
        let mut tail_st = tail.new_session_state();
        head.prefill_with_session(
            &mut head_st,
            StageInput::Tokens(tokens.clone()),
            prompt_len,
            0,
        )?;
        middle.prefill_with_session(
            &mut mid_st,
            StageInput::activations(act.clone()),
            prompt_len,
            0,
        )?;
        tail.prefill_with_session(
            &mut tail_st,
            StageInput::activations(act.clone()),
            prompt_len,
            0,
        )?;
        assert!(
            !mid_st.has_embedded_prompt && !tail_st.has_embedded_prompt,
            "inter-stage Activations on Middle/Tail must not mark has_embedded_prompt"
        );

        // Head receiving Activations (multimodal embeddings) MUST still mark has_embedded_prompt.
        let mut head_mm_st = head.new_session_state();
        head.prefill_with_session(&mut head_mm_st, StageInput::activations(act), prompt_len, 0)?;
        assert!(head_mm_st.has_embedded_prompt);
        head.clear_session_state(&mut head_mm_st);

        // Capture split snapshots on all 3 stages and publish them.
        let t_head = head
            .capture_split_prompt("alice", &tokens, prompt_len, &head_st, None, &[], true)?
            .expect("head RAM capture must succeed");
        let t_mid = middle
            .capture_split_prompt("alice", &tokens, prompt_len, &mid_st, None, &[], true)?
            .expect("middle RAM capture must succeed");
        let t_tail = tail
            .capture_split_prompt(
                "alice",
                &tokens,
                prompt_len,
                &tail_st,
                Some(&logits),
                &[],
                true,
            )?
            .expect("tail RAM capture must succeed");
        head.publish_prompt(&t_head);
        middle.publish_prompt(&t_mid);
        tail.publish_prompt(&t_tail);
        head.clear_session_state(&mut head_st);
        middle.clear_session_state(&mut mid_st);
        tail.clear_session_state(&mut tail_st);
        crate::disk_kv_cache::flush_disk_kv_cache();

        // 1. RAM split cache hit across Head, Middle, and Tail.
        let p_head = head.split_cache_positions("alice", &tokens);
        let p_mid = middle.split_cache_positions("alice", &tokens);
        let p_tail = tail.split_cache_positions("alice", &tokens);
        assert!(p_head.contains(&prompt_len), "head positions: {p_head:?}");
        assert!(p_mid.contains(&prompt_len), "middle positions: {p_mid:?}");
        assert!(p_tail.contains(&prompt_len), "tail positions: {p_tail:?}");
        assert!(
            head.restore_split_session("alice", &tokens, prompt_len)?
                .is_some()
        );
        assert!(
            middle
                .restore_split_session("alice", &tokens, prompt_len)?
                .is_some()
        );
        let (tail_ram, tail_ram_logits) = tail
            .restore_split_session("alice", &tokens, prompt_len)?
            .expect("tail RAM restore must hit");
        assert_eq!(tail_ram.next_position, prompt_len);
        assert!(tail_ram_logits.is_some());

        // 2. Disk split cache hit across Head, Middle, and Tail after clearing RAM.
        head.clear_prompt_cache();
        middle.clear_prompt_cache();
        tail.clear_prompt_cache();
        let dp_head = head.split_cache_positions("alice", &tokens);
        let dp_mid = middle.split_cache_positions("alice", &tokens);
        let dp_tail = tail.split_cache_positions("alice", &tokens);
        assert!(dp_head.contains(&prompt_len), "head disk: {dp_head:?}");
        assert!(dp_mid.contains(&prompt_len), "middle disk: {dp_mid:?}");
        assert!(dp_tail.contains(&prompt_len), "tail disk: {dp_tail:?}");
        assert!(
            head.restore_split_session("alice", &tokens, prompt_len)?
                .is_some()
        );
        assert!(
            middle
                .restore_split_session("alice", &tokens, prompt_len)?
                .is_some()
        );
        let (tail_disk, tail_disk_logits) = tail
            .restore_split_session("alice", &tokens, prompt_len)?
            .expect("tail disk restore must hit");
        assert_eq!(tail_disk.next_position, prompt_len);
        assert!(tail_disk_logits.is_some());
        Ok(())
    }

    #[test]
    fn reuse_prompt_evicts_idle_entries_for_longer_ram_match_past_short_direct_prefix() -> Result<()>
    {
        use candle_core::Device;
        let mut stage = test_stage();
        stage.kv_budget_bytes_per_token = 1_024;
        stage.set_max_total_kv_tokens(256)?;
        stage.set_prompt_cache_limits(1 << 20, 8, Duration::from_secs(300));
        let logits = Tensor::new(&[0.0f32, 1.0], &Device::Cpu)?;

        let full_prompt: Vec<u32> = (0..40).map(|i| (i % 13) as u32).collect();
        let short_prefix = &full_prompt[..4];
        let long_turn = &full_prompt[..24];
        let idle_other: Vec<u32> = (100..124).collect();

        let seed = |stage: &mut PipelineStage, toks: &[u32], shared: bool| -> Result<()> {
            let mut st = stage.new_session_state();
            stage.forward_with_session(
                &mut st,
                StageInput::Tokens(toks.to_vec()),
                toks.len(),
                0,
            )?;
            let ticket = stage
                .capture_prompt("alice", toks, false, &st, &logits, shared)?
                .expect("capture fits");
            stage.publish_prompt(&ticket);
            stage.clear_session_state(&mut st);
            Ok(())
        };

        seed(&mut stage, short_prefix, true)?;
        seed(&mut stage, &idle_other, false)?;
        seed(&mut stage, long_turn, false)?;
        assert_eq!(stage.prompt_cache.entries.len(), 3);

        // Tighten budget via the public API so:
        // - short_prefix (4) fits DIRECTLY without eviction
        // - long_turn (24) does NOT fit directly,
        //   but DOES fit after evicting idle_other (24).
        let fixed_alloc = stage.kv_token_budget.fixed_allocated();
        let attn_alloc = stage.kv_token_budget.attention_allocated();
        stage.set_max_total_kv_tokens(fixed_alloc + 2 * (attn_alloc + short_prefix.len()))?;
        assert!(stage.can_fork_prompt_state(&stage.prompt_cache.entries[0].state));
        assert!(!stage.can_fork_prompt_state(&stage.prompt_cache.entries[2].state));

        let (_reused_state, _reused_logits, reused_tokens) = stage
            .reuse_prompt("alice", &full_prompt, false)?
            .expect("reuse_prompt must hit");
        assert_eq!(
            reused_tokens,
            long_turn.len(),
            "reuse_prompt must evict idle entries to fork the 24-token RAM match instead of short-circuiting on the 4-token direct prefix"
        );
        Ok(())
    }

    #[test]
    fn reuse_prompt_skips_unfit_longest_ram_entry_to_fork_shorter_evictable_ram_match() -> Result<()>
    {
        use candle_core::Device;
        let mut stage = test_stage();
        stage.kv_budget_bytes_per_token = 1_024;
        stage.set_max_total_kv_tokens(256)?;
        stage.set_prompt_cache_limits(1 << 20, 8, Duration::from_secs(300));
        let logits = Tensor::new(&[0.0f32, 1.0], &Device::Cpu)?;

        let full_prompt: Vec<u32> = (0..40).map(|i| (i % 17) as u32).collect();
        let tiny = &full_prompt[..2];
        let mid = &full_prompt[..20];
        let huge = &full_prompt[..30];

        for (toks, shared) in [(tiny, true), (mid, false), (huge, false)] {
            let mut st = stage.new_session_state();
            stage.forward_with_session(
                &mut st,
                StageInput::Tokens(toks.to_vec()),
                toks.len(),
                0,
            )?;
            let ticket = stage
                .capture_prompt("alice", toks, false, &st, &logits, shared)?
                .expect("capture fits");
            stage.publish_prompt(&ticket);
            stage.clear_session_state(&mut st);
        }
        assert_eq!(stage.prompt_cache.entries.len(), 3);

        // Set budget so resident attention cap = attn_alloc + tiny.len() (= 54):
        // - tiny (2) fits directly (52 + 2 <= 54)
        // - huge (30) CANNOT fit even if all other entries are evicted (30 + 30 = 60 > 55)
        // - mid (20) does NOT fit directly (52 + 20 = 72 > 54),
        //   but DOES fit after evicting huge (22 + 20 = 42 <= 54).
        let fixed_alloc = stage.kv_token_budget.fixed_allocated();
        let attn_alloc = stage.kv_token_budget.attention_allocated();
        stage.set_max_total_kv_tokens(fixed_alloc + 2 * (attn_alloc + tiny.len()))?;
        assert!(stage.can_fork_prompt_state(&stage.prompt_cache.entries[0].state));
        assert!(!stage.can_fork_ram_entry_after_idle_eviction(2));
        assert!(stage.can_fork_ram_entry_after_idle_eviction(1));

        let (_state, _logits, reused_tokens) = stage
            .reuse_prompt("alice", &full_prompt, false)?
            .expect("reuse_prompt must hit");
        assert_eq!(
            reused_tokens,
            mid.len(),
            "reuse_prompt must skip unfittable 30-token entry and evict it to fork the 20-token match"
        );
        Ok(())
    }

    #[test]
    fn corrupt_disk_checkpoint_preserves_ram_prompt_cache_for_fallback() -> Result<()> {
        use candle_core::Device;
        let dir = tempfile::tempdir()?;
        let mut stage = preallocated_test_stage();
        stage.context_length = 8_192;
        stage.kv_budget_bytes_per_token = 1_024;
        stage.disk_cache_dir_override = Some(dir.path().to_path_buf());
        stage.set_prompt_cache_limits(1 << 24, 8, Duration::from_secs(300));

        let min_disk = crate::disk_kv_cache::min_tokens();
        let long_len = min_disk + 1_024;
        let short_len = min_disk - 512;
        let full_prompt: Vec<u32> = (0..long_len).map(|i| (i % 5) as u32).collect();
        let logits = Tensor::new(&[0.1f32, 0.9], &Device::Cpu)?;

        // First persist the long prompt on disk, then clear RAM.
        stage.set_max_total_kv_tokens(32_768)?;
        let mut long_st = stage.new_session_state();
        stage.forward_with_session(
            &mut long_st,
            StageInput::Tokens(full_prompt.clone()),
            long_len,
            0,
        )?;
        stage.persist_state_to_disk(
            "alice",
            &full_prompt,
            &[],
            None,
            false,
            &long_st,
            &[],
            Some(&logits),
            crate::disk_kv_cache::CheckpointKind::Turn,
        );
        stage.clear_session_state(&mut long_st);
        crate::disk_kv_cache::flush_disk_kv_cache();
        stage.clear_prompt_cache();

        // Corrupt the disk checkpoint `.bin` payload so CRC32 fails on restore.
        let ckp_bin = std::fs::read_dir(dir.path())?
            .filter_map(|entry| entry.ok())
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with("ckp_") && n.ends_with(".bin"))
            })
            .expect("disk checkpoint bin exists");
        let mut bytes = std::fs::read(&ckp_bin)?;
        bytes[0] ^= 0xFF;
        std::fs::write(&ckp_bin, bytes)?;

        // Seed RAM with a shorter matching prefix (short_len = 3584) and tighten
        // resident cap to 8000 (via set_max_total_kv_tokens(16_000)):
        // - RAM short_len (3584) + fork (3584) <= 8000 (fits!)
        // - RAM short_len (3584) + disk long_len (5120) = 8704 > 8000 (disk Commit WOULD evict RAM!)
        // - disk long_len alone (5120) <= 8000 (disk Check passes!)
        let mut short_st = stage.new_session_state();
        stage.forward_with_session(
            &mut short_st,
            StageInput::Tokens(full_prompt[..short_len].to_vec()),
            short_len,
            0,
        )?;
        let ticket = stage
            .capture_prompt(
                "alice",
                &full_prompt[..short_len],
                false,
                &short_st,
                &logits,
                false,
            )?
            .expect("short RAM capture fits");
        stage.publish_prompt(&ticket);
        stage.clear_session_state(&mut short_st);
        stage.set_max_total_kv_tokens(16_000)?;

        let (_state, _logits, reused) = stage
            .reuse_prompt("alice", &full_prompt, false)?
            .expect("must fall back to intact RAM snapshot after corrupt disk CRC");
        assert_eq!(
            reused, short_len,
            "corrupt disk checkpoint must not destroy RAM prompt cache before CRC validation"
        );
        assert_eq!(stage.prompt_cache.entries.len(), 1);
        Ok(())
    }
}

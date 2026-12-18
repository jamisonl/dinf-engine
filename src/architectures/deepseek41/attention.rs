//! Maya raw-window + shared compressed/index attention. See NOTICE and LICENSE-MIT.
use std::sync::Arc;

use anyhow::{Context, Result};
use candle_core::{D, Device, Tensor};

use super::super::deepseek4_qmatmul::DeepSeek4QMatMul;
use super::cache::{self, Compressed, DeepSeek41Cache, Prefix};
use super::math::{self, CacheFormat, RMS_EPS, Rope};
use super::ops;
use super::weights::{self, Weights};
use crate::deepseek4_gguf::DeepSeek4DType;

type Linear = DeepSeek4QMatMul;

struct Compressor {
    kv: Linear,
    gate: Option<Linear>,
    norm: Tensor,
    index: Linear,
    index_norm: Tensor,
}

struct Indexer {
    q: Linear,
    weights: Linear,
}

pub(crate) struct Attention {
    qa: Linear,
    qa_norm: Tensor,
    qb: Linear,
    kv: Linear,
    kv_norm: Tensor,
    sinks: Tensor,
    output_a: Linear,
    output_b: Linear,
    compressor: Option<Compressor>,
    indexer: Option<Indexer>,
    rope: Rope,
}

/// Selections and candidate masks have current-token lifetime, never session
/// lifetime. Non-refresh layers reuse their owner's most recent selection.
pub(crate) struct Selection {
    pub(super) selected: [Option<Tensor>; 4],
    pub(super) candidate_mask: Option<Tensor>,
}

impl Default for Selection {
    fn default() -> Self {
        Self {
            selected: std::array::from_fn(|_| None),
            candidate_mask: None,
        }
    }
}

impl Selection {
    /// Tile-only retention boundary, before advancing to another row/layer.
    pub(super) fn retain_bounded(&mut self) -> Result<()> {
        for value in self
            .selected
            .iter_mut()
            .chain(std::iter::once(&mut self.candidate_mask))
            .flatten()
        {
            *value = cache::retain_bounded(value.clone())?;
        }
        Ok(())
    }

    pub(super) fn tensors(&self) -> impl Iterator<Item = &Tensor> {
        self.selected
            .iter()
            .filter_map(Option::as_ref)
            .chain(self.candidate_mask.iter())
    }
}

impl Attention {
    pub(crate) fn load(w: &Weights, l: usize, d: &Device) -> Result<Self> {
        let p = format!("blk.{l}.");
        let linear = |n: &str| weights::linear(w, &format!("{p}{n}.weight"), d);
        let dense = |n: &str| weights::dense(w, &format!("{p}{n}.weight"), d);
        let output_a = Linear::new_v41_on_device(
            Arc::clone(weights::raw(w, &format!("{p}attn_output_a.weight"))?),
            d,
        )?;
        Ok(Self {
            qa: linear("attn_q_a")?,
            qa_norm: dense("attn_q_a_norm")?,
            qb: linear("attn_q_b")?,
            kv: linear("attn_kv")?,
            kv_norm: dense("attn_kv_a_norm")?,
            sinks: dense("attn_sinks")?,
            output_a,
            output_b: linear("attn_output_b")?,
            compressor: if cache::OWNERS.contains(&l) {
                Some(Compressor {
                    kv: linear("attn_compressor_kv")?,
                    gate: if l == 20 {
                        None
                    } else {
                        Some(linear("attn_compressor_gate")?)
                    },
                    norm: dense("attn_compressor_norm")?,
                    index: linear("indexer.attn_k")?,
                    index_norm: dense("indexer.k_norm")?,
                })
            } else {
                None
            },
            indexer: if cache::refresh(l) {
                Some(Indexer {
                    q: linear("indexer.attn_q_b")?,
                    weights: linear("indexer.proj")?,
                })
            } else {
                None
            },
            rope: Rope::for_layer(l)?,
        })
    }

    pub(crate) fn forward(
        &self,
        x: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
    ) -> Result<Tensor> {
        self.forward_inner(x, layer, pos, cache, selection, false)
    }

    pub(crate) fn forward_tiled(
        &self,
        x: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
    ) -> Result<Tensor> {
        self.forward_inner(x, layer, pos, cache, selection, true)
    }

    fn forward_inner(
        &self,
        x: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
        tiled: bool,
    ) -> Result<Tensor> {
        let (qa, kv) = if let Some(qakv) =
            DeepSeek4QMatMul::forward_v41_q8_pair_bf16(&self.qa, &self.kv, x)?
        {
            math::rms_norm_pair(&qakv, &self.qa_norm, &self.kv_norm, RMS_EPS)?
        } else {
            let qa = math::rms_norm(&math::bf16(&self.qa.forward(x)?)?, &self.qa_norm, RMS_EPS)?;
            let kv = math::rms_norm(&math::bf16(&self.kv.forward(x)?)?, &self.kv_norm, RMS_EPS)?;
            (qa, kv)
        };
        super::super::profiling::mark_region(x.device(), "attn_qa_kv");
        let q = self.qb.forward_v41_decode(&qa, true)?.reshape((64, 512))?;
        super::super::profiling::mark_region(x.device(), "attn_qb");
        super::flush_gpu_pipeline(x.device());
        let low = self.attend_prepared(x, &qa, &kv, &q, layer, pos, cache, selection, tiled)?;
        let out = self
            .output_b
            .forward_v41_decode(&low, true)?
            .reshape(5120)?;
        super::super::profiling::mark_region(x.device(), "attn_out_b");
        super::flush_gpu_pipeline(x.device());
        Ok(out)
    }

    /// Independent projections only. The caller pins every returned carrier
    /// before enqueueing another phase; publication remains strictly row ordered.
    pub(super) fn prepare_qa(&self, x: &Tensor) -> Result<Tensor> {
        Ok(math::rms_norm(
            &math::bf16(&self.qa.forward_attention_prefill(x)?)?,
            &self.qa_norm,
            RMS_EPS,
        )?)
    }

    pub(super) fn prepare_kv(&self, x: &Tensor) -> Result<Tensor> {
        Ok(math::rms_norm(
            &math::bf16(&self.kv.forward_attention_prefill(x)?)?,
            &self.kv_norm,
            RMS_EPS,
        )?)
    }

    pub(super) fn prepare_q(&self, qa: &Tensor) -> Result<Tensor> {
        Ok(math::bf16(&self.qb.forward_attention_prefill(qa)?)?)
    }

    pub(super) fn project_output(&self, low: &Tensor) -> Result<Tensor> {
        Ok(math::bf16(&self.output_b.forward_attention_prefill(low)?)?)
    }

    pub(super) fn prepare_qa_tile(&self, x: &Tensor) -> Result<Tensor> {
        let qa = match self.qa.forward_prefill_rows_bf16(x)? {
            Some(qa) => qa,
            None => math::bf16(&self.qa.forward_prefill_rows(x)?)?,
        };
        Ok(math::rms_norm(&qa, &self.qa_norm, RMS_EPS)?)
    }

    pub(super) fn prepare_kv_tile(&self, x: &Tensor) -> Result<Tensor> {
        let kv = match self.kv.forward_prefill_rows_bf16(x)? {
            Some(kv) => kv,
            None => math::bf16(&self.kv.forward_prefill_rows(x)?)?,
        };
        Ok(math::rms_norm(&kv, &self.kv_norm, RMS_EPS)?)
    }

    /// Cast `x` to F16 once and project both `qa` and `kv` over the shared F16 buffer.
    pub(super) fn prepare_qa_kv_tile(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        #[cfg(target_os = "macos")]
        if self.qa.dtype() == DeepSeek4DType::Q8_0
            && self.kv.dtype() == DeepSeek4DType::Q8_0
            && self.qa.in_dim().is_multiple_of(64)
            && self.kv.in_dim().is_multiple_of(64)
            && let Some(x_f16) = super::super::deepseek4_qmatmul::prefill_mm::cast_f32_to_f16(x)?
            && let (Some(qa), Some(kv)) = (
                self.qa.forward_prefill_rows_bf16(&x_f16)?,
                self.kv.forward_prefill_rows_bf16(&x_f16)?,
            )
        {
            return Ok((
                math::rms_norm(&qa, &self.qa_norm, RMS_EPS)?,
                math::rms_norm(&kv, &self.kv_norm, RMS_EPS)?,
            ));
        }
        let qa = self.prepare_qa_tile(x)?;
        let kv = self.prepare_kv_tile(x)?;
        Ok((qa, kv))
    }

    pub(super) fn prepare_q_tile(&self, qa: &Tensor) -> Result<Tensor> {
        if let Some(q) = self.qb.forward_prefill_rows_bf16(qa)? {
            return Ok(q);
        }
        Ok(math::bf16(&self.qb.forward_prefill_rows(qa)?)?)
    }

    pub(super) fn project_output_tile(&self, low: &Tensor) -> Result<Tensor> {
        if let Some(out) = self.output_b.forward_prefill_rows_bf16(low)? {
            return Ok(out);
        }
        Ok(math::bf16(&self.output_b.forward_prefill_rows(low)?)?)
    }

    /// Few-token (`2..=8`) weight-reusing decode batch projections.
    pub(super) fn prepare_qa_kv_decode_batch(&self, x: &Tensor) -> Result<(Tensor, Tensor)> {
        if let Some(qakv) = DeepSeek4QMatMul::forward_v41_q8_pair_bf16(&self.qa, &self.kv, x)? {
            return Ok(math::rms_norm_pair(
                &qakv,
                &self.qa_norm,
                &self.kv_norm,
                RMS_EPS,
            )?);
        }
        Ok((self.prepare_qa(x)?, self.prepare_kv(x)?))
    }

    pub(super) fn prepare_q_decode_batch(&self, qa: &Tensor) -> Result<Tensor> {
        if qa.dim(0)? >= 5 && self.qb.dtype() != DeepSeek4DType::Q8_0 {
            return self.prepare_q_tile(qa);
        }
        self.qb.forward_v41_decode(qa, true)
    }

    pub(super) fn project_heads_decode_batch(
        &self,
        heads: &Tensor,
        tokens: usize,
    ) -> Result<Tensor> {
        if (tokens <= 4 || self.output_a.dtype() == DeepSeek4DType::Q8_0)
            && let Some(low) = self
                .output_a
                .forward_v41_grouped_decode_batch_bf16(heads, 8, tokens)?
        {
            return Ok(low);
        }
        if let Some(low) = self.project_heads(heads, tokens)? {
            return Ok(low);
        }
        let lows = (0..tokens)
            .map(|t| self.project_heads_row(&heads.narrow(0, t * 8, 8)?))
            .collect::<Result<Vec<_>>>()?;
        Ok(Tensor::cat(&lows, 0)?)
    }

    pub(super) fn project_output_decode_batch(&self, low: &Tensor) -> Result<Tensor> {
        if low.dim(0)? >= 5 && self.output_b.dtype() != DeepSeek4DType::Q8_0 {
            return self.project_output_tile(low);
        }
        self.output_b.forward_v41_decode(low, true)
    }

    /// Candidate tile preparation publishes ONLY compressed state, once. Raw
    /// windows still advance row-by-row. The caller's cache is already private.
    /// Page owners are dynamic KV (not tile scratch); all transient/copy owners
    /// are kept separately in `pins` through the existing router/error fence.
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep tensor borrows and each GPU owner pool explicit across dispatch."
    )]
    pub(super) fn prepare_index_tile(
        &self,
        x: &Tensor,
        qa: &Tensor,
        layer: usize,
        base: usize,
        cache: &mut DeepSeek41Cache,
        pages: &mut Vec<Tensor>,
        cache_owners: &mut Vec<Tensor>,
        pins: &mut Vec<Tensor>,
    ) -> Result<Option<Tensor>> {
        let Some(owner) = cache::owner(layer) else {
            return Ok(None);
        };
        let count = x.dim(0)?;
        anyhow::ensure!(
            count > 0 && count <= super::profile::ATTENTION_V2_MAX_ROWS && qa.dim(0)? == count,
            "Maya candidate tile shape"
        );
        let compressed = &mut cache.compressed[owner];
        if let Some(compressor) = &self.compressor {
            anyhow::ensure!(
                compressed.kv.len() == base / if owner == 3 { 1 } else { 2 },
                "Maya candidate duplicate publication"
            );
            compressor.publish_many(x, base, &self.rope, compressed, pins)?;
        }
        cache_owners.extend(compressed.kv.chunks.iter().cloned());
        cache_owners.extend(compressed.index.chunks.iter().cloned());
        if let Some((kv, gate)) = &compressed.pending {
            cache_owners.push(kv.clone());
            cache_owners.push(gate.clone());
        }
        let Some(indexer) = &self.indexer else {
            return Ok(None);
        };
        let visible: Vec<usize> = (0..count)
            .map(|r| cache::visible_rows(owner, base + r))
            .collect();
        let last = *visible.last().unwrap();
        if last == 0 {
            return Ok(None);
        }
        // Publish owners before any scoring enqueue. Pages may include future
        // rows; the shader checks each query's bound BEFORE loading its key.
        *pages = compressed
            .index
            .prefix(last)?
            .chunks()
            .collect::<candle_core::Result<_>>()?;
        let q = pin(pins, indexer.q.forward_prefill_matrix(qa)?)?;
        let q = pin(pins, math::bf16(&q)?)?;
        let weights = pin(pins, indexer.weights.forward_prefill_matrix(x)?)?;
        let weights = pin(pins, math::bf16(&weights)?.reshape((count, 32))?)?;
        let mut queries = Vec::with_capacity(count);
        for r in 0..count {
            let row = q.narrow(0, r, 1)?.reshape((32, 128))?;
            let row = pin(
                pins,
                self.rope.apply(&row, (base + r) as u32, false, false)?,
            )?;
            queries.push(
                pin(
                    pins,
                    math::quantize_dequantize(&row, CacheFormat::IndexQkFp4E8M0)?,
                )?
                .reshape((1, 32, 128))?,
            );
        }
        let q = cache::cat_rows(&queries, pins)?;
        Ok(Some(ops::index_scores_many(
            &q, &weights, pages, &visible, pins,
        )?))
    }

    /// Explicit no-publication mode: never call Compressor::publish here.
    /// A score row is clipped BEFORE candidate blocks/topk/masks are formed.
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep borrowed projections, cache, and selection explicit at the publication boundary."
    )]
    pub(super) fn attend_published(
        &self,
        x: &Tensor,
        qa: &Tensor,
        kv: &Tensor,
        q: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
        scores: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.attend_prepared_mode(
            x, qa, kv, q, layer, pos, cache, selection, true, true, scores,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Keep borrowed projections and their live cache separate across attention dispatch."
    )]
    pub(super) fn attend_prepared(
        &self,
        x: &Tensor,
        qa: &Tensor,
        kv: &Tensor,
        q: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
        tiled: bool,
    ) -> Result<Tensor> {
        self.attend_prepared_mode(
            x, qa, kv, q, layer, pos, cache, selection, tiled, false, None,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Keep the borrowed GPU inputs and independent publication controls explicit."
    )]
    fn attend_prepared_mode(
        &self,
        x: &Tensor,
        qa: &Tensor,
        kv: &Tensor,
        q: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
        tiled: bool,
        published: bool,
        scores: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.attend_mode(
            x, qa, kv, q, layer, pos, cache, selection, tiled, published, scores, true,
        )
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "Keep the borrowed GPU inputs and independent publication controls explicit."
    )]
    fn attend_mode(
        &self,
        x: &Tensor,
        qa: &Tensor,
        kv: &Tensor,
        q: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
        tiled: bool,
        published: bool,
        scores: Option<&Tensor>,
        project: bool,
    ) -> Result<Tensor> {
        let q = if q.device().is_metal() {
            q.reshape((64, 512))?
        } else {
            self.rope
                .apply(&q.reshape((64, 512))?, pos as u32, false, false)?
        };
        #[cfg(target_os = "macos")]
        let fused_raw = kv.device().is_metal();
        #[cfg(not(target_os = "macos"))]
        let fused_raw = false;
        if fused_raw {
            #[cfg(target_os = "macos")]
            cache.append_raw_rope_qdq(layer, kv, &self.rope, pos as u32)?;
        } else {
            let raw = math::quantize_dequantize(
                &self.rope.apply(kv, pos as u32, false, false)?,
                CacheFormat::RawKvFp8E8M0,
            )?;
            cache.append_raw(layer, raw)?;
        }
        let mut values = cache.raw[layer].as_ref().unwrap().clone();
        #[cfg(target_os = "macos")]
        let mut direct_compressed: Option<(Tensor, Vec<Tensor>, usize)> = None;
        if let Some(owner) = cache::owner(layer) {
            let compressed = &mut cache.compressed[owner];
            if !published && let Some(compressor) = &self.compressor {
                compressor.publish(x, pos, &self.rope, compressed)?;
            }
            let visible = if tiled {
                cache::visible_rows(owner, pos)
            } else {
                compressed.kv.len()
            };
            let kv_prefix = compressed.kv.prefix(visible)?;
            let index_prefix = compressed.index.prefix(visible)?;
            if visible > 0 {
                if let Some(indexer) = &self.indexer {
                    let ids = if published {
                        let scores = scores.context("Maya prepared index scores missing")?;
                        select_scores(
                            &scores.flatten_all()?.narrow(0, 0, visible)?,
                            layer,
                            selection,
                        )?
                    } else {
                        indexer.select(x, qa, layer, pos, &self.rope, &index_prefix, selection)?
                    };
                    selection.selected[owner] = Some(ids);
                }
                let ids = selection.selected[owner]
                    .as_ref()
                    .context("Maya owner selection missing")?;
                #[cfg(target_os = "macos")]
                let used_direct = if q.device().is_metal() {
                    let chunks = kv_prefix
                        .chunks()
                        .collect::<candle_core::Result<Vec<_>>>()?;
                    if chunks.len() <= 24
                        && chunks[..chunks.len().saturating_sub(1)]
                            .iter()
                            .all(|c| c.dims()[0] == cache::CHUNK_ROWS)
                    {
                        direct_compressed = Some((ids.clone(), chunks, visible));
                        true
                    } else {
                        false
                    }
                } else {
                    false
                };
                #[cfg(not(target_os = "macos"))]
                let used_direct = false;
                if !used_direct {
                    values = kv_prefix.gather_with_raw(&values, ids, 512)?;
                }
            }
        }
        let heads = if q.device().is_metal() {
            #[cfg(target_os = "macos")]
            {
                if let Some((ids, pages, visible)) = direct_compressed {
                    math::decode_heads_direct_rope_bf16(
                        &q,
                        &values,
                        Some(&ids),
                        &pages,
                        visible,
                        &self.sinks,
                        &self.rope,
                        pos as u32,
                    )?
                } else {
                    math::decode_heads_direct_rope_bf16(
                        &q,
                        &values,
                        None,
                        &[],
                        0,
                        &self.sinks,
                        &self.rope,
                        pos as u32,
                    )?
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                let heads = heads(&q, &values, &self.sinks)?;
                self.rope.apply(&heads, pos as u32, true, true)?
            }
        } else {
            let heads = heads(&q, &values, &self.sinks)?;
            self.rope.apply(&heads, pos as u32, true, true)?
        };
        super::super::profiling::mark_region(x.device(), "attn_core");
        if !project {
            return Ok(heads.reshape((8, 4096))?);
        }
        let low = self
            .output_a
            .forward_grouped_packed_bf16(&heads.reshape((8, 4096))?, 8)?;
        super::super::profiling::mark_region(x.device(), "attn_out_a");
        Ok(low)
    }

    /// Unprojected `[8, 4096]` heads of one tile row, for `project_heads`.
    #[allow(
        clippy::too_many_arguments,
        reason = "Same borrowed inputs and publication controls as attend_prepared_mode."
    )]
    pub(super) fn attend_heads(
        &self,
        x: &Tensor,
        qa: &Tensor,
        kv: &Tensor,
        q: &Tensor,
        layer: usize,
        pos: usize,
        cache: &mut DeepSeek41Cache,
        selection: &mut Selection,
        scores: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.attend_mode(
            x,
            qa,
            kv,
            q,
            layer,
            pos,
            cache,
            selection,
            true,
            scores.is_some(),
            scores,
            false,
        )
    }

    /// Whole-tile attention for rows at positions `base..base + T`, returning
    /// unprojected heads `[T * 8, 4096]` for `project_heads`. Publishes the
    /// tile's raw rows and compressed pairs, then lets each row see exactly
    /// what the row loop would: the 128 raw rows ending at its position and
    /// the compressed prefix visible at its position. Refresh layers select
    /// each row's compressed rows and store them in `tile_selection[owner]`
    /// for the owner's later layers in this tile.
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep tile inputs, cache and per-row selections borrowed across dispatch."
    )]
    pub(super) fn attend_tile(
        &self,
        x: &Tensor,
        qa: &Tensor,
        kv: &Tensor,
        q: &Tensor,
        layer: usize,
        base: usize,
        cache: &mut DeepSeek41Cache,
        selections: &mut [&mut Selection],
        tile_selection: &mut [Option<super::tile_attention::TileSelection>; 4],
        pins: &mut Vec<Tensor>,
    ) -> Result<Tensor> {
        use super::tile_attention::{self, MAX_SELECTED, RAW_WINDOW, TileSelection};
        let t = x.dim(0)?;
        anyhow::ensure!(
            t > 0 && selections.len() == t && kv.dims() == [t, 512],
            "Maya tile attention shape"
        );
        let first = u32::try_from(base).context("Maya tile position")?;
        let q = q.reshape((t * 64, 512))?;
        let raw_new = math::quantize_dequantize(
            &self.rope.apply_rows(kv, first, 1, 1, false, false)?,
            CacheFormat::RawKvFp8E8M0,
        )?;
        // Extended window: up to 127 earlier rows, then the tile's rows.
        let (window, raw_prev) = match &cache.raw[layer] {
            None => (raw_new, 0),
            Some(previous) => {
                let n = previous.dim(0)?;
                let keep = n.min(RAW_WINDOW - 1);
                let tail = previous.narrow(0, n - keep, keep)?;
                (Tensor::cat(&[&tail, &raw_new], 0)?, keep)
            }
        };
        let len = window.dim(0)?;
        let ring = window.narrow(0, len - len.min(RAW_WINDOW), len.min(RAW_WINDOW))?;
        cache.raw[layer] = Some(cache::retain_cached(ring.contiguous()?)?);
        let mut compressed_rows = None;
        let mut selection = None;
        if let Some(owner) = cache::owner(layer) {
            let ratio = if owner == 3 { 1 } else { 2 };
            if let Some(compressor) = &self.compressor {
                let published = &mut cache.compressed[owner];
                anyhow::ensure!(
                    published.kv.len() == base / ratio,
                    "Maya tile duplicate publication"
                );
                compressor.publish_many(x, base, &self.rope, published, pins)?;
            }
            let visible: Vec<usize> = (0..t)
                .map(|r| cache::visible_rows(owner, base + r))
                .collect();
            let last = visible[t - 1];
            if last > 0 {
                let compressed = &cache.compressed[owner];
                if let Some(indexer) = &self.indexer {
                    let iq = keep(pins, math::bf16(&indexer.q.forward_prefill_matrix(qa)?)?)?;
                    let iq = self.rope.apply_rows(
                        &iq.reshape((t * 32, 128))?,
                        first,
                        32,
                        1,
                        false,
                        false,
                    )?;
                    let iq = pin(
                        pins,
                        math::quantize_dequantize(&iq, CacheFormat::IndexQkFp4E8M0)?
                            .reshape((t, 32, 128))?,
                    )?;
                    let weights = keep(pins, indexer.weights.forward_prefill_matrix(x)?)?;
                    let weights = keep(pins, math::bf16(&weights)?.reshape((t, 32))?)?;
                    let pages = compressed
                        .index
                        .prefix(last)?
                        .chunks()
                        .collect::<candle_core::Result<Vec<_>>>()?;
                    #[cfg(target_os = "macos")]
                    let batched = if last <= 16384
                        && let Some(scores) =
                            ops::index_scores_tile(&iq, &weights, &pages, &visible, pins)?
                    {
                        let (ids, rows) = ops::topk_rows(&scores, &visible, MAX_SELECTED)?;
                        let ids = ids.map(|t| keep(pins, t)).transpose()?;
                        Some(TileSelection { ids, rows })
                    } else {
                        None
                    };
                    #[cfg(not(target_os = "macos"))]
                    let batched: Option<TileSelection> = None;
                    if let Some(sel) = batched {
                        tile_selection[owner] = Some(sel);
                    } else {
                        let mut ids = Vec::with_capacity(t);
                        let mut rows = Vec::with_capacity(2 * t);
                        let mut offset = 0u32;
                        let step = super::profile::ATTENTION_V2_MAX_ROWS;
                        for start in (0..t).step_by(step) {
                            let n = step.min(t - start);
                            let scores = ops::index_scores_many(
                                &iq.narrow(0, start, n)?,
                                &weights.narrow(0, start, n)?,
                                &pages,
                                &visible[start..start + n],
                                pins,
                            )?;
                            for r in 0..n {
                                let v = visible[start + r];
                                if v == 0 {
                                    rows.extend([offset, 0]);
                                    continue;
                                }
                                let row = scores.narrow(0, r, 1)?.narrow(1, 0, v)?.contiguous()?;
                                let id = select_scores(
                                    &row.flatten_all()?,
                                    layer,
                                    selections[start + r],
                                )?;
                                let count = v.min(MAX_SELECTED) as u32;
                                anyhow::ensure!(
                                    id.elem_count() == count as usize,
                                    "Maya tile topk count"
                                );
                                rows.extend([offset, count]);
                                offset += count;
                                ids.push(id);
                            }
                        }
                        let ids = if ids.is_empty() {
                            None
                        } else {
                            Some(keep(pins, Tensor::cat(&ids, 0)?)?)
                        };
                        tile_selection[owner] = Some(TileSelection { ids, rows });
                    }
                }
                selection = Some(
                    tile_selection[owner]
                        .clone()
                        .context("Maya tile owner selection missing")?,
                );
                let chunks = compressed
                    .kv
                    .prefix(last)?
                    .chunks()
                    .collect::<candle_core::Result<Vec<_>>>()?;
                compressed_rows = Some(keep(pins, Tensor::cat(&chunks, 0)?.contiguous()?)?);
            }
        }
        let window = keep(pins, window.contiguous()?)?;
        super::super::profiling::mark_region(x.device(), "tile_attend_prep");
        let heads = tile_attention::forward_with_rope(
            &q,
            &window,
            raw_prev,
            compressed_rows.as_ref(),
            selection.as_ref(),
            &self.sinks,
            &self.rope,
            first,
        )?;
        super::super::profiling::mark_region(x.device(), "tile_attend_kern");
        Ok(heads.reshape((t * 8, 4096))?)
    }

    /// Row-path output-A projection of one row's `[8, 4096]` heads, `[1, 8192]`.
    pub(super) fn project_heads_row(&self, heads: &Tensor) -> Result<Tensor> {
        Ok(self
            .output_a
            .forward_grouped_packed_bf16(heads, 8)?
            .reshape((1, 8192))?)
    }

    /// Output-A projection of a tile's stacked heads `[T * 8, 4096]` (row
    /// `t * 8 + g` is group `g` of row `t`), as `[T, 8192]` with the same BF16
    /// rounding as the row path. `None` when the tiled kernel is unavailable.
    pub(super) fn project_heads(&self, heads: &Tensor, tokens: usize) -> Result<Option<Tensor>> {
        if let Some(low) = self
            .output_a
            .forward_grouped_prefill_bf16(heads, 8, tokens)?
        {
            return Ok(Some(low));
        }
        let Some(low) = self.output_a.forward_grouped_prefill(heads, 8, tokens)? else {
            return Ok(None);
        };
        Ok(Some(math::bf16(&low)?))
    }

    /// Output-A projection returning BF16-rounded `DType::F16` `[T, 8192]` directly
    /// for `project_output_tile` (halves bandwidth and skips F32->F16 cast).
    pub(super) fn project_heads_f16(
        &self,
        heads: &Tensor,
        tokens: usize,
    ) -> Result<Option<Tensor>> {
        if self.output_b.dtype() == DeepSeek4DType::Q8_0
            && self.output_b.in_dim().is_multiple_of(64)
            && let Some(low) = self
                .output_a
                .forward_grouped_prefill_bf16_f16out(heads, 8, tokens)?
        {
            return Ok(Some(low));
        }
        self.project_heads(heads, tokens)
    }
}

/// Two-row channelwise pooling. No projection rounding before the softmax;
/// pending rows stay F32 and survive an odd prefill boundary.
pub(crate) fn pool_pair(a: &Tensor, sa: &Tensor, b: &Tensor, sb: &Tensor) -> Result<Tensor> {
    let peak = sa.maximum(sb)?;
    let ea = sa.sub(&peak)?.exp()?;
    let eb = sb.sub(&peak)?.exp()?;
    Ok(math::bf16(
        &a.mul(&ea)?.add(&b.mul(&eb)?)?.div(&ea.add(&eb)?)?,
    )?)
}

/// Publish only complete pairs; RoPE uses the first token's position. Keeping
/// this transition separate from the projections lets small fixtures exercise
/// chunk/fork/error behavior without allocating production weight matrices.
pub(crate) fn pool_projected(
    cache: &mut Compressed,
    kv: Tensor,
    score: Option<Tensor>,
    pos: usize,
) -> Result<Option<(Tensor, usize)>> {
    let Some(score) = score else {
        return Ok(Some((math::bf16(&kv)?, pos)));
    };
    if pos.is_multiple_of(2) {
        cache.pending = Some((cache::retain_cached(kv)?, cache::retain_cached(score)?));
        return Ok(None);
    }
    let (previous, previous_score) = cache
        .pending
        .take()
        .context("missing Maya odd-pair carry")?;
    Ok(Some((
        pool_pair(&previous, &previous_score, &kv, &score)?,
        pos - 1,
    )))
}

/// Own a tile transient until the caller's fence, without a loan-size check.
fn keep(pins: &mut Vec<Tensor>, tensor: Tensor) -> Result<Tensor> {
    pins.push(tensor.clone());
    Ok(tensor)
}

#[track_caller]
fn pin(pins: &mut Vec<Tensor>, tensor: Tensor) -> Result<Tensor> {
    // Own even rejected pooled sources until the caller's existing error fence.
    pins.push(tensor.clone());
    cache::require_bounded_loan(&tensor)?;
    Ok(tensor)
}

/// Ordered pooling transition shared by candidate publication and small fixtures.
/// Missing carry/shape errors cannot consume the incoming pending pair.
#[cfg(test)]
pub(crate) fn pool_projected_tile(
    cache: &mut Compressed,
    kv: &Tensor,
    gate: Option<&Tensor>,
    base: usize,
    pins: &mut Vec<Tensor>,
) -> Result<(Vec<Tensor>, Vec<usize>)> {
    anyhow::ensure!(
        kv.rank() == 2
            && kv.dtype() == candle_core::DType::F32
            && kv.dim(0)? > 0
            && base.checked_add(kv.dim(0)?).is_some(),
        "invalid Maya pooling tile"
    );
    if let Some(gate) = gate {
        anyhow::ensure!(
            gate.dims() == kv.dims()
                && gate.dtype() == kv.dtype()
                && gate.device().same_device(kv.device()),
            "Maya pooling gate mismatch"
        );
    }
    anyhow::ensure!(
        cache.pending.is_some() == (gate.is_some() && base % 2 == 1),
        "Maya pooling incoming carry mismatch"
    );
    pins.push(kv.clone());
    if let Some(gate) = gate {
        pins.push(gate.clone());
    }
    let mut next = cache.clone();
    if let Some((kv, gate)) = &next.pending {
        pins.push(kv.clone());
        pins.push(gate.clone());
    }
    let mut latents = Vec::with_capacity(kv.dim(0)?);
    let mut positions = Vec::with_capacity(kv.dim(0)?);
    for r in 0..kv.dim(0)? {
        let score = gate.map(|g| g.narrow(0, r, 1)).transpose()?;
        if let Some((latent, pos)) =
            pool_projected(&mut next, kv.narrow(0, r, 1)?, score, base + r)?
        {
            latents.push(pin(pins, latent)?);
            positions.push(pos);
        }
        if let Some((kv, gate)) = &next.pending {
            pins.push(kv.clone());
            pins.push(gate.clone());
        }
    }
    cache.pending = next.pending;
    Ok((latents, positions))
}

impl Compressor {
    fn publish_many(
        &self,
        x: &Tensor,
        base: usize,
        rope: &Rope,
        cache: &mut Compressed,
        pins: &mut Vec<Tensor>,
    ) -> Result<()> {
        let mut next = cache.clone();
        let kv = pin(pins, self.kv.forward_prefill_matrix(x)?)?;
        let gate = self
            .gate
            .as_ref()
            .map(|g| -> Result<Tensor> { pin(pins, g.forward_prefill_matrix(x)?) })
            .transpose()?;
        let count = kv.dim(0)?;
        let (latent, first_pos, step) = if let Some(gate) = &gate {
            anyhow::ensure!(
                next.pending.is_some() == (base % 2 == 1),
                "Maya pooling incoming carry mismatch"
            );
            let mut parts: Vec<Tensor> = Vec::with_capacity(2);
            let mut start = 0usize;
            let mut first = base;
            if let Some((prev_kv, prev_gate)) = next.pending.take() {
                pins.push(prev_kv.clone());
                pins.push(prev_gate.clone());
                let first_pair = pool_pair(
                    &prev_kv,
                    &prev_gate,
                    &kv.narrow(0, 0, 1)?,
                    &gate.narrow(0, 0, 1)?,
                )?;
                parts.push(pin(pins, first_pair)?);
                start = 1;
                first = base - 1;
            }
            let rem = count - start;
            let even = (rem / 2) * 2;
            if even > 0 {
                let kv_even = kv.narrow(0, start, even)?;
                let gate_even = gate.narrow(0, start, even)?;
                parts.push(pin(pins, math::pool_pairs(&kv_even, &gate_even)?)?);
            }
            if rem % 2 == 1 {
                let last_kv = cache::retain_cached(kv.narrow(0, count - 1, 1)?.contiguous()?)?;
                let last_gate = cache::retain_cached(gate.narrow(0, count - 1, 1)?.contiguous()?)?;
                pins.push(last_kv.clone());
                pins.push(last_gate.clone());
                next.pending = Some((last_kv, last_gate));
            }
            let latent = match parts.len() {
                0 => None,
                1 => Some(parts.pop().unwrap()),
                _ => Some(cache::cat_rows(&parts, pins)?),
            };
            (latent, first, 2u32)
        } else {
            anyhow::ensure!(
                next.pending.is_none(),
                "Maya pooling incoming carry mismatch"
            );
            (Some(pin(pins, math::bf16(&kv)?)?), base, 1u32)
        };
        if let Some(latent) = latent {
            let latent = pin(pins, math::rms_norm(&latent, &self.norm, RMS_EPS)?)?;
            let keys = pin(pins, self.index.forward_prefill_matrix(&latent)?)?;
            let keys = pin(pins, math::bf16(&keys)?)?;
            let keys = pin(pins, math::rms_norm(&keys, &self.index_norm, RMS_EPS)?)?;
            let first = u32::try_from(first_pos).context("Maya publish position overflow")?;
            let keys = pin(pins, rope.apply_rows(&keys, first, 1, step, false, false)?)?;
            let indices = pin(
                pins,
                math::quantize_dequantize(&keys, CacheFormat::IndexQkFp4E8M0)?,
            )?;
            let values = pin(
                pins,
                rope.apply_rows(&latent, first, 1, step, false, false)?,
            )?;
            let values = pin(
                pins,
                math::quantize_dequantize(&values, CacheFormat::CompressedKvFp4E4M3)?,
            )?;
            next.kv.append_many(values, pins)?;
            next.index.append_many(indices, pins)?;
        }
        // No half-published KV/index pair on any projection/allocation error.
        *cache = next;
        Ok(())
    }

    fn publish(&self, x: &Tensor, pos: usize, rope: &Rope, cache: &mut Compressed) -> Result<()> {
        let kv = self.kv.forward_v41_decode(x, false)?;
        let score = self
            .gate
            .as_ref()
            .map(|gate| gate.forward_v41_decode(x, false))
            .transpose()?;
        let Some((latent, position)) = pool_projected(cache, kv, score, pos)? else {
            return Ok(());
        };
        let latent = math::rms_norm(&latent, &self.norm, RMS_EPS)?;
        let key = math::bf16(&self.index.forward(&latent)?)?;
        let key = math::rms_norm(&key, &self.index_norm, RMS_EPS)?;
        let key = math::quantize_dequantize(
            &rope.apply(&key, position as u32, false, false)?,
            CacheFormat::IndexQkFp4E8M0,
        )?;
        let kv = math::quantize_dequantize(
            &rope.apply(&latent, position as u32, false, false)?,
            CacheFormat::CompressedKvFp4E4M3,
        )?;
        cache.kv.append(kv)?;
        cache.index.append(key)?;
        Ok(())
    }
}

impl Indexer {
    #[allow(
        clippy::too_many_arguments,
        reason = "Keep query inputs and the cache prefix borrowed across GPU dispatch."
    )]
    fn select(
        &self,
        x: &Tensor,
        qa: &Tensor,
        layer: usize,
        pos: usize,
        rope: &Rope,
        keys: &Prefix<'_>,
        selection: &mut Selection,
    ) -> Result<Tensor> {
        let q = self.q.forward_v41_decode(qa, true)?.reshape((32, 128))?;
        #[cfg(target_os = "macos")]
        let q = if q.device().is_metal() {
            math::rope_qdq_index_q(&q, rope, pos as u32)?
        } else {
            math::quantize_dequantize(
                &rope.apply(&q, pos as u32, false, false)?,
                CacheFormat::IndexQkFp4E8M0,
            )?
        };
        #[cfg(not(target_os = "macos"))]
        let q = math::quantize_dequantize(
            &rope.apply(&q, pos as u32, false, false)?,
            CacheFormat::IndexQkFp4E8M0,
        )?;
        let weights = math::bf16(&self.weights.forward(x)?)?.reshape((32, 1))?;
        let scores = if x.device().is_metal() {
            let pages = keys.chunks().collect::<candle_core::Result<Vec<_>>>()?;
            let mut pins = Vec::new();
            ops::index_scores_many(
                &q.unsqueeze(0)?,
                &weights.reshape((1, 32))?,
                &pages,
                &[keys.len()],
                &mut pins,
            )?
            .reshape(keys.len())?
        } else {
            score_prefix(&q, &weights, keys)?
        };
        select_scores(&scores, layer, selection)
    }
}

/// Shared CPU-fixture/production path: iteration is prefix-clipped before
/// scores/topk/mask exist. Preserve the original singleton GEMV boundary:
/// Candle's N=1 GEMV and N>1 GEMM need not produce identical F32 bits.
pub(crate) fn score_prefix(q: &Tensor, weights: &Tensor, keys: &Prefix<'_>) -> Result<Tensor> {
    let mut chunks = Vec::with_capacity(keys.len().div_ceil(cache::CHUNK_ROWS));
    let score = |chunk: &Tensor| -> Result<Tensor> {
        let dot = q.matmul(&chunk.t()?)?.relu()?;
        Ok(dot
            .broadcast_mul(weights)?
            .sum(0)?
            .affine(1.0 / 64.0, 0.0)?)
    };
    for chunk in keys.chunks() {
        let chunk = chunk?;
        let n = chunk.dim(0)?;
        if n > 1 && n % cache::CHUNK_ROWS == 1 {
            chunks.push(score(&chunk.narrow(0, 0, n - 1)?)?);
            chunks.push(score(&chunk.narrow(0, n - 1, 1)?)?);
        } else {
            chunks.push(score(&chunk)?);
        }
    }
    Ok(Tensor::cat(&chunks, 0)?)
}

pub(crate) fn select_scores(
    scores: &Tensor,
    layer: usize,
    selection: &mut Selection,
) -> Result<Tensor> {
    let n = scores.elem_count();
    let mut filtered = scores.clone();
    if n > 16384 {
        if layer == 20 {
            let blocks = ops::blocks(scores)?;
            let ids = ops::topk(&blocks, 2048)?;
            selection.candidate_mask = Some(ops::mask(&ids, blocks.elem_count())?);
            // Layer20 selects globally. Only later refreshes restrict candidates.
        } else if layer > 20 {
            filtered = ops::filter(
                scores,
                selection
                    .candidate_mask
                    .as_ref()
                    .context("missing layer20 candidate mask")?,
            )?;
        }
    }
    Ok(ops::topk(&filtered, n.min(512))?)
}

pub(crate) fn heads(q: &Tensor, values: &Tensor, sinks: &Tensor) -> Result<Tensor> {
    let scores = q.matmul(&values.t()?)?;
    if q.device().is_metal() {
        let probs = math::sink_softmax(&scores, sinks, (1.0 / (512.0f64).sqrt()) as f32)?;
        return Ok(math::bf16(&probs.matmul(values)?)?);
    }
    let scores = scores.affine(1.0 / (512.0f64).sqrt(), 0.0)?;
    let scores = Tensor::cat(&[&scores, &sinks.reshape((64, 1))?], 1)?;
    let probs = candle_nn::ops::softmax_last_dim(&scores)?;
    let probs = probs.narrow(D::Minus1, 0, values.dim(0)?)?.contiguous()?;
    Ok(math::bf16(&probs.matmul(values)?)?)
}

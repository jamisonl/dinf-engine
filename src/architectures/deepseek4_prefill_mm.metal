// Adapted from ggml-org/llama.cpp de5122d879d00d2895c36be7e0cee94105aeeabd,
// ggml/src/ggml-metal/kernels/mul_mm.metal kernel_mul_mm/kernel_mul_mm_id.
// 64x32 output tile, K32, four SIMDgroups, half operands/F32 accumulators.
// Raw per-expert bindings replace upstream GPU-address tables. Canonical IDs
// remain GPU-generated; no four-occurrence packets or F32 operand fragments.
// MIT License
// Copyright (c) 2023-2026 The ggml authors
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include <metal_simdgroup_matrix>
#ifdef DINF_PREFILL_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#endif
struct dinf_mm_args { uint k, m, n, row_bytes, mode, expert, kind, stride; };
struct dinf_mm_binding {uint expert, kind, count, pad;};
template<bool IQ1>
kernel void dinf_prefill_mm(device const uchar *w0 [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    device const uint *map [[buffer(3)]], constant dinf_mm_args &base [[buffer(4)]],
    constant dinf_mm_binding *bindings [[buffer(5)]],
    device const uchar *w1 [[buffer(6)]], device const uchar *w2 [[buffer(7)]],
    device const uchar *w3 [[buffer(8)]], device const uchar *w4 [[buffer(9)]],
    device const uchar *w5 [[buffer(10)]], device const uchar *w6 [[buffer(11)]],
    device const uchar *w7 [[buffer(12)]], device const uchar *w8 [[buffer(13)]],
    device const uchar *w9 [[buffer(14)]], device const uchar *w10 [[buffer(15)]],
    device const uchar *w11 [[buffer(16)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    dinf_mm_args a=base;
    device const uchar *weights=w0;
    if (IQ1 && a.mode!=0) {
        const dinf_mm_binding b=bindings[group.z];
        a.expert=b.expert; a.kind=b.kind;
        if(a.expert>=384 || b.count>6*a.n || map[a.expert*a.stride]!=b.count) return;
        switch(group.z) {
            case 1:weights=w1;break;case 2:weights=w2;break;case 3:weights=w3;break;
            case 4:weights=w4;break;case 5:weights=w5;break;case 6:weights=w6;break;
            case 7:weights=w7;break;case 8:weights=w8;break;case 9:weights=w9;break;
            case 10:weights=w10;break;case 11:weights=w11;break;
        }
    }
    threadgroup half sa[2048];
    threadgroup half sb[1024];
    threadgroup float result[2048];
    const uint r0 = group.x*64, r1 = group.y*32;
    const uint count = a.mode == 0 ? a.n : map[a.expert*a.stride];
    // Uniform group exit before barriers and before unsigned tail subtraction.
    if(r0>=a.m || r1>=count) return;
    const uint nr0 = min(64u,a.m-r0), nr1 = min(32u,count-r1);
    const uint lr0 = min(uint(tid)/2,nr0-1), il0 = tid%2;
    const uint lr1 = min(uint(tid)/4,nr1-1), iy = 8*(tid%4);
    const uint canonical = a.mode == 0 ? r1+lr1 : map[a.expert*a.stride+1+r1+lr1];
    const uint source = a.mode == 1 ? canonical/6 : canonical;
#ifdef DINF_PREFILL_TENSOR
    auto tA=tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>(sa,dextents<int32_t,2>(32,64));
    auto tB0=tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>(sb,dextents<int32_t,2>(32,16));
    auto tB1=tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>(sb+16*32,dextents<int32_t,2>(32,16));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16,64,32,false,true,false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT0=mm.get_destination_cooperative_tensor<decltype(tA),decltype(tB0),float>();
    auto cT1=mm.get_destination_cooperative_tensor<decltype(tA),decltype(tB1),float>();
#else
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    for (ushort i=0;i<8;++i) mc[i]=make_filled_simdgroup_matrix<float,8>(0.0f);
#endif
    for (uint kk=0;kk<a.k;kk+=32) {
        half4x4 decoded;
        if (IQ1) {
            device const block_iq1_s *w=(device const block_iq1_s *)(weights+size_t(r0+lr0)*a.row_bytes);
            dequantize_iq1_s(w+(kk+16*il0)/256,short(((kk+16*il0)/16)%16),decoded);
        } else {
            device const block_q8_0 *w=(device const block_q8_0 *)(weights+size_t(r0+lr0)*a.row_bytes);
            dequantize_q8_0(w+kk/32,short(il0),decoded);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (ushort i=0;i<16;++i) {
#ifdef DINF_PREFILL_TENSOR
            sa[(tid/2)*32+16*il0+i]=decoded[i/4][i%4];
#else
            const ushort sx=2*il0+i/8, sy=(tid/2)/8, lx=(tid/2)%8, ly=i%8;
            sa[64*(8*sx+sy)+8*ly+lx]=decoded[i/4][i%4];
#endif
        }
        for (ushort i=0;i<8;++i) {
            const ushort sx=tid%4, sy=(tid/4)/8, ly=(tid/4)%8;
            // IEEE conversion deliberately preserves NaN/Inf and overflows to
            // infinity, never clamps. Model-range qualification is mandatory.
#ifdef DINF_PREFILL_TENSOR
            sb[(tid/4)*32+iy+i]=half(input[size_t(source)*a.k+kk+iy+i]);
#else
            sb[64*(4*sx+sy)+8*ly+i]=half(input[size_t(source)*a.k+kk+iy+i]);
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        auto sA=tA.slice(0,0);
        auto sB0=tB0.slice(0,0);
        mm.run(sB0,sA,cT0);
        if(nr1>16) {
            auto sB1=tB1.slice(0,0);
            mm.run(sB1,sA,cT1);
        }
#else
        threadgroup const half *la=sa+4*64*(sg%2), *lb=sb+2*64*(sg/2);
        for (ushort ik=0;ik<4;++ik) {
            for (ushort i=0;i<4;++i) simdgroup_load(ma[i],la+64*i,8,0,false);
            for (ushort i=0;i<2;++i) simdgroup_load(mb[i],lb+64*i,8,0,false);
            for (ushort i=0;i<8;++i) simdgroup_multiply_accumulate(mc[i],mb[i/4],ma[i%4],mc[i]);
            la+=8*64; lb+=4*64;
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
    auto tC0=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(result,dextents<int32_t,2>(64,16));
    cT0.store(tC0);
    if(nr1>16) {
        auto tC1=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(result+16*64,dextents<int32_t,2>(64,16));
        cT1.store(tC1);
    }
#else
    threadgroup float *dest=result+32*(sg&1)+16*(sg>>1)*64;
    for (ushort i=0;i<8;++i) simdgroup_store(mc[i],dest+8*(i%4)+8*64*(i/4),64,0,false);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid;i<nr1*64;i+=128) {
        const uint j=i/64,col=i%64;
        if (col>=nr0) continue;
        const uint id=a.mode==0?r1+j:map[a.expert*a.stride+1+r1+j];
        const uint row=a.mode==1?12*(id/6)+2*(id%6)+a.kind:id;
        output[size_t(row)*a.m+r0+col]=result[j*64+col];
    }
}
typedef decltype(dinf_prefill_mm<true>) dinf_prefill_mm_fn;
template [[host_name("dinf_prefill_iq1_mm")]] kernel dinf_prefill_mm_fn dinf_prefill_mm<true>;
template [[host_name("dinf_prefill_q8_mm")]] kernel dinf_prefill_mm_fn dinf_prefill_mm<false>;

// Maya sqrt-softplus route oracle: strict bitonic comparisons preserve the
// existing network's ties/order; unbiased probabilities supply weights.
kernel void dinf_prefill_route(device const float *logits [[buffer(0)]],
    constant float *bias [[buffer(1)]], device uint *compact [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float p[512], score[512];
    threadgroup uint ids[512], bad[512];
    uint i=tid;
    float x=i<384?logits[row*384+i]:0, b=i<384?bias[i]:0;
    float ex=exp(x);
    float sp=x>20?x:(ex<0.03125f?ex*(1-ex*(0.5f-ex*(1.0f/3.0f-0.25f*ex))):log(1+ex));
    p[i]=sqrt(sp); score[i]=p[i]+b; ids[i]=i;
    bad[i]=i<384 && (!isfinite(x)||!isfinite(b)||!isfinite(score[i]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint k=2;k<=512;k*=2) for (uint j=k/2;j>0;j/=2) {
        uint other=i^j;
        if (other>i) {
            uint a=ids[i],b=ids[other];
            bool swap=(i&k)==0?(a>=384||(b<384&&score[a]<score[b])):(b>=384||(a<384&&score[a]>score[b]));
            if (swap) {ids[i]=b;ids[other]=a;}
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    // Explicit same F32 SIMD tree as CPU oracle, not a reassociated reduction.
    if (tid==0) {
        float lanes[32]; for(uint j=0;j<32;++j) lanes[j]=j<6?p[ids[j]]:0;
        for(uint s=16;s>0;s/=2) for(uint j=0;j<s;++j) lanes[j]+=lanes[j+s];
        uint error=0; for(uint j=0;j<384;++j) error|=bad[j];
        float total=max(lanes[0],6.1035156e-5f);
        for(uint j=0;j<6;++j) {compact[row*13+j]=ids[j];float q=p[ids[j]]/total;compact[row*13+6+j]=as_type<uint>(q*1.5f);}
        compact[row*13+12]=error;
    }
}
kernel void dinf_prefill_map(device const uint *compact [[buffer(0)]], device uint *map [[buffer(1)]],
    constant uint &tokens [[buffer(2)]], uint expert [[thread_position_in_grid]]) {
    if(expert>=384) return;
    uint stride=1+6*tokens, count=0;
    for(uint t=0;t<tokens;++t) for(uint s=0;s<6;++s)
        if(compact[t*13+s]==expert) map[expert*stride+1+count++]=6*t+s;
    map[expert*stride]=count;
}

#pragma clang fp contract(off)
#pragma clang fp reassociate(off)
kernel void dinf_prefill_combine(device const float *down [[buffer(0)]],
    device const uint *compact [[buffer(1)]], device float *output [[buffer(2)]],
    uint2 id [[thread_position_in_grid]]) {
    if(id.x>=5120) return;
    volatile float sum=0.0f;
    for(uint s=0;s<6;++s) {
        volatile float weighted=fma(down[(6*id.y+s)*5120+id.x],as_type<float>(compact[id.y*13+6+s]),0.0f);
        sum=sum+weighted;
    }
    output[id.y*5120+id.x]=sum;
}

// Fast vectorized dequantizers for Coder prefill tiles (bit-exact to quantized.metal).
void dinf_dequant_q5_K(device const block_q5_K *xb, short il, thread half4x4 &reg) {
    device const uint8_t *q = xb->qs + 32 * (il / 4) + 16 * (il & 1);
    device const uint8_t *qh = xb->qh + 16 * (il & 1);
    const short is = (il / 4) * 2;
    const uint8_t ul = 1u << (il / 2);
    il = il & 3;
    const uchar2 sc = get_scale_min_k4_just2(is, il / 2, xb->scales);
    const float d = il < 2 ? float(xb->d) : float(xb->d) * (1.0f / 16.0f);
    const float dl = d * float(sc[0]);
    const float ml = float(xb->dmin) * float(sc[1]);
    const uchar mask = il < 2 ? 0x0Fu : 0xF0u;
    const float4 vdl = float4(dl), vml = float4(ml);
    const float4 vqh = float4(il < 2 ? 16.0f : 256.0f);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const uchar4 q4 = *(device const packed_uchar4 *)(q + 4 * c);
        const uchar4 h4 = *(device const packed_uchar4 *)(qh + 4 * c);
        const float4 qf = float4(q4 & mask) + select(float4(0.0f), vqh, (h4 & ul) != uchar4(0));
        reg[c] = half4(vdl * qf - vml);
    }
}

void dinf_dequant_iq1_m(device const block_iq1_m *xb, short il, thread half4x4 &reg) {
    const int ib32 = il / 2;
    il = il & 1;
    device const uint16_t *sc = (device const uint16_t *)xb->scales;
    iq1m_scale_t scale;
    scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = float(scale.f16);
    device const uint8_t *qs = xb->qs + 4 * ib32 + 2 * il;
    const uint8_t h = xb->qh[2 * ib32 + il];
    const float dl = d * float(2 * ((sc[ib32 / 2] >> (6 * (ib32 & 1) + 3 * il)) & 7) + 1);
    const float ml1 = dl * ((h & 0x08u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    const float ml2 = dl * ((h & 0x80u) ? (-1.0f - IQ1M_DELTA) : (-1.0f + IQ1M_DELTA));
    const uchar4 g1 = as_type<uchar4>(iq1s_grid_gpu[qs[0] | ((uint(h) << 8) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(iq1s_grid_gpu[qs[1] | ((uint(h) << 4) & 0x700u)]);
    const float4 vdl = float4(dl);
    reg[0] = half4(vdl * float4(g1 & 0x0Fu) + float4(ml1));
    reg[1] = half4(vdl * float4(g1 >> 4u)   + float4(ml1));
    reg[2] = half4(vdl * float4(g2 & 0x0Fu) + float4(ml2));
    reg[3] = half4(vdl * float4(g2 >> 4u)   + float4(ml2));
}

void dinf_dequant_iq2_xxs(device const block_iq2_xxs *xb, short il, thread half4x4 &reg) {
    const float d = float(xb->d);
    const int ib32 = il / 2;
    il = il & 1;
    device const uint16_t *q2 = xb->qs + 4 * ib32;
    const uint32_t aux32_g = uint32_t(q2[0]) | (uint32_t(q2[1]) << 16);
    const uint32_t aux32_s = uint32_t(q2[2]) | (uint32_t(q2[3]) << 16);
    const float dl = d * (0.5f + float(aux32_s >> 28)) * 0.25f;
    const uint8_t idx0 = (aux32_g >> (16 * il)) & 0xffu;
    const uint8_t idx1 = (aux32_g >> (16 * il + 8)) & 0xffu;
    const uint64_t g0 = iq2xxs_grid[idx0];
    const uint64_t g1 = iq2xxs_grid[idx1];
    const uint8_t s0 = ksigns_iq2xs[(aux32_s >> (14 * il)) & 127u];
    const uint8_t s1 = ksigns_iq2xs[(aux32_s >> (14 * il + 7)) & 127u];
    const float4 pdl = float4(dl), ndl = float4(-dl);
    reg[0] = half4(float4(as_type<uchar4>(uint(g0)))       * select(pdl, ndl, (uchar4(s0) & uchar4(1, 2, 4, 8)) != uchar4(0)));
    reg[1] = half4(float4(as_type<uchar4>(uint(g0 >> 32))) * select(pdl, ndl, (uchar4(s0) & uchar4(16, 32, 64, 128)) != uchar4(0)));
    reg[2] = half4(float4(as_type<uchar4>(uint(g1)))       * select(pdl, ndl, (uchar4(s1) & uchar4(1, 2, 4, 8)) != uchar4(0)));
    reg[3] = half4(float4(as_type<uchar4>(uint(g1 >> 32))) * select(pdl, ndl, (uchar4(s1) & uchar4(16, 32, 64, 128)) != uchar4(0)));
}

void dinf_dequant_iq2_xs(device const block_iq2_xs *xb, short il, thread half4x4 &reg) {
    const float d = float(xb->d);
    const int ib32 = il / 2;
    il = il & 1;
    device const uint16_t *q2 = xb->qs + 4 * ib32 + 2 * il;
    const float dl = d * (0.5f + float((xb->scales[ib32] >> (4 * il)) & 0xfu)) * 0.25f;
    const uint16_t q0 = q2[0], q1 = q2[1];
    const uint64_t g0 = iq2xs_grid[q0 & 511u];
    const uint64_t g1 = iq2xs_grid[q1 & 511u];
    const uint8_t s0 = ksigns_iq2xs[q0 >> 9];
    const uint8_t s1 = ksigns_iq2xs[q1 >> 9];
    const float4 pdl = float4(dl), ndl = float4(-dl);
    reg[0] = half4(float4(as_type<uchar4>(uint(g0)))       * select(pdl, ndl, (uchar4(s0) & uchar4(1, 2, 4, 8)) != uchar4(0)));
    reg[1] = half4(float4(as_type<uchar4>(uint(g0 >> 32))) * select(pdl, ndl, (uchar4(s0) & uchar4(16, 32, 64, 128)) != uchar4(0)));
    reg[2] = half4(float4(as_type<uchar4>(uint(g1)))       * select(pdl, ndl, (uchar4(s1) & uchar4(1, 2, 4, 8)) != uchar4(0)));
    reg[3] = half4(float4(as_type<uchar4>(uint(g1 >> 32))) * select(pdl, ndl, (uchar4(s1) & uchar4(16, 32, 64, 128)) != uchar4(0)));
}

void dinf_dequant_iq1_s(device const block_iq1_s *xb, short il, thread half4x4 &reg) {
    const int ib32 = il / 2;
    il = il & 1;
    const float d = float(xb->d);
    const uint16_t qh = xb->qh[ib32];
    const float dl = d * float(2 * ((qh >> 12) & 7) + 1);
    const float ml = dl * ((qh & 0x8000u) ? (-1.0f - IQ1S_DELTA) : (-1.0f + IQ1S_DELTA));
    const uint16_t h = qh >> (6 * il);
    device const uint8_t *qs = xb->qs + 4 * ib32 + 2 * il;
    const uchar4 g1 = as_type<uchar4>(iq1s_grid_gpu[qs[0] | ((uint(h) << 8) & 0x700u)]);
    const uchar4 g2 = as_type<uchar4>(iq1s_grid_gpu[qs[1] | ((uint(h) << 5) & 0x700u)]);
    const float4 vdl = float4(dl), vml = float4(ml);
    reg[0] = half4(vdl * float4(g1 & 0x0Fu) + vml);
    reg[1] = half4(vdl * float4(g1 >> 4u)   + vml);
    reg[2] = half4(vdl * float4(g2 & 0x0Fu) + vml);
    reg[3] = half4(vdl * float4(g2 >> 4u)   + vml);
}

void dinf_dequant_q8_0(device const block_q8_0 *xb, short il, thread half4x4 &reg) {
    device const char *qs = (device const char *)xb->qs + 16 * il;
    const half4 d = half4(xb->d);
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        const char4 q4 = *(device const packed_char4 *)(qs + 4 * c);
        reg[c] = half4(q4) * d;
    }
}

void dinf_dequant_q2_K(device const block_q2_K *xb, short il, thread half4x4 &reg) {
    const uint8_t sc = xb->scales[il];
    const half4 vdl = half4(float(xb->d) * float(sc & 0x0Fu));
    const half4 vml = half4(-(float(xb->dmin) * float(sc >> 4u)));
    device const uint8_t *q = xb->qs + 32 * (il >> 3) + 16 * (il & 1);
    const uint shift = uint(2 * ((il >> 1) & 3));
    const uint4 qw = *(device const packed_uint4 *)q;
    const uint4 qs = (qw >> shift) & uint4(0x03030303u);
    reg[0] = fma(half4(as_type<uchar4>(qs.x)), vdl, vml);
    reg[1] = fma(half4(as_type<uchar4>(qs.y)), vdl, vml);
    reg[2] = fma(half4(as_type<uchar4>(qs.z)), vdl, vml);
    reg[3] = fma(half4(as_type<uchar4>(qs.w)), vdl, vml);
}

static inline float dinf_prefill_bf16(float x) {
    if (isnan(x)) return x;
    uint bits = as_type<uint>(x);
    if ((bits & 0x7f800000u) != 0x7f800000u)
        bits += 0x7fffu + ((bits >> 16u) & 1u);
    return as_type<float>(bits & 0xffff0000u);
}

static inline float dinf_prefill_swiglu(float g, float u) {
    const float gc = g > 10.0f ? 10.0f : g;
    const float uc = u < -10.0f ? -10.0f : (u > 10.0f ? 10.0f : u);
    return (gc / (1.0f + exp(-gc))) * uc;
}

static inline float dinf_prefill_swiglu_bf16(float g, float u) {
    const float gb = dinf_prefill_bf16(g);
    const float ub = dinf_prefill_bf16(u);
    return dinf_prefill_bf16(dinf_prefill_swiglu(gb, ub));
}

union dinf_packed_smem {
    struct {
        half sa[2048];
        half sb[1024];
    } ab;
    float result[2048];
};

union dinf_gu_smem {
    struct {
        half sa_g[2048];
        half sa_u[2048];
        half sb[1024];
    } ab;
    float result[2048];
};

// Packed V4.1 Coder prompt projections. Same 64x32 tile, K32 steps, half
// operands and F32 accumulators as dinf_prefill_mm. Every output element sums
// K in one fixed order for any row count or expert grouping, so a prompt gives
// identical rows however it is chunked.
struct dinf_expert_ptr { device const uchar *w; };
struct dinf_expert_tile { uint expert, offset, count, r1; };
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    bool INDEXED, bool BF16_OUT = false>
inline void dinf_packed_tile(device const uchar *weights, device const float *input,
    device float *output, device const uint *rows, constant dinf_mm_args &a,
    uint offset, uint count, uint r0, uint r1, ushort tid, ushort sg,
    threadgroup dinf_packed_smem &smem) {
    if(r0>=a.m || r1>=count) return;
    const uint nr0 = min(64u,a.m-r0), nr1 = min(32u,count-r1);
    const uint lr0 = min(uint(tid)/2,nr0-1), il0 = tid%2;
    const uint row_b = uint(tid)/4u, iy = 8u*(uint(tid)%4u);
    const bool valid_b = row_b < nr1;
    const uint source = valid_b ? (INDEXED ? rows[offset+r1+row_b] : r1+row_b) : 0u;
    device const block_q *w=(device const block_q *)(weights+size_t(r0+lr0)*a.row_bytes);
    device const float *inp_row = input + size_t(source) * a.k + iy;
#ifdef DINF_PREFILL_TENSOR
    auto tA=tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>(smem.ab.sa,dextents<int32_t,2>(32,64));
    auto tB0=tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>(smem.ab.sb,dextents<int32_t,2>(32,16));
    auto tB1=tensor<threadgroup half,dextents<int32_t,2>,tensor_inline>(smem.ab.sb+16*32,dextents<int32_t,2>(32,16));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16,64,32,false,true,false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT0=mm.get_destination_cooperative_tensor<decltype(tA),decltype(tB0),float>();
    auto cT1=mm.get_destination_cooperative_tensor<decltype(tA),decltype(tB1),float>();
#else
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    for (ushort i=0;i<8;++i) mc[i]=make_filled_simdgroup_matrix<float,8>(0.0f);
#endif
    for (uint kk=0;kk<a.k;kk+=32) {
        half4x4 decoded;
        const uint k16=(kk+16*il0)/16;
        dequantize(w+k16/uint(nl),short(k16%uint(nl)),decoded);
        half4 b0 = half4(0.0h), b1 = half4(0.0h);
        if (valid_b) {
            device const float *p = inp_row + kk;
            b0 = half4(*(device const float4 *)(p));
            b1 = half4(*(device const float4 *)(p + 4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        threadgroup half4 *sa4 = (threadgroup half4 *)(smem.ab.sa + (tid/2u)*32u + 16u*il0);
        sa4[0] = decoded[0];
        sa4[1] = decoded[1];
        sa4[2] = decoded[2];
        sa4[3] = decoded[3];
        threadgroup half4 *sb4 = (threadgroup half4 *)(smem.ab.sb + row_b*32u + iy);
        sb4[0] = b0;
        sb4[1] = b1;
#else
        for (ushort i=0;i<16;++i) {
            const ushort sx=2*il0+i/8, sy=(tid/2)/8, lx=(tid/2)%8, ly=i%8;
            smem.ab.sa[64*(8*sx+sy)+8*ly+lx]=decoded[i/4][i%4];
        }
        const ushort sx=tid%4, sy=(tid/4)/8, ly=(tid/4)%8;
        for (ushort i=0;i<4;++i) {
            smem.ab.sb[64*(4*sx+sy)+8*ly+i]=b0[i];
            smem.ab.sb[64*(4*sx+sy)+8*ly+4+i]=b1[i];
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        auto sA=tA.slice(0,0);
        auto sB0=tB0.slice(0,0);
        mm.run(sB0,sA,cT0);
        if(nr1>16) {
            auto sB1=tB1.slice(0,0);
            mm.run(sB1,sA,cT1);
        }
#else
        threadgroup const half *la=smem.ab.sa+4*64*(sg%2), *lb=smem.ab.sb+2*64*(sg/2);
        for (ushort ik=0;ik<4;++ik) {
            for (ushort i=0;i<4;++i) simdgroup_load(ma[i],la+64*i,8,0,false);
            for (ushort i=0;i<2;++i) simdgroup_load(mb[i],lb+64*i,8,0,false);
            for (ushort i=0;i<8;++i) simdgroup_multiply_accumulate(mc[i],mb[i/4],ma[i%4],mc[i]);
            la+=8*64; lb+=4*64;
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
    auto tC0=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(smem.result,dextents<int32_t,2>(64,16));
    cT0.store(tC0);
    if(nr1>16) {
        auto tC1=tensor<threadgroup float,dextents<int32_t,2>,tensor_inline>(smem.result+16*64,dextents<int32_t,2>(64,16));
        cT1.store(tC1);
    }
#else
    threadgroup float *dest=smem.result+32*(sg&1)+16*(sg>>1)*64;
    for (ushort i=0;i<8;++i) simdgroup_store(mc[i],dest+8*(i%4)+8*64*(i/4),64,0,false);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nr0 == 64u && (a.m & 3u) == 0u) {
        for (uint i = tid; i < nr1 * 16u; i += 128u) {
            const uint j = i >> 4u, col = (i & 15u) << 2u;
            float4 v = *(threadgroup const float4 *)(smem.result + j * 64u + col);
            if (BF16_OUT) {
                v = float4(
                    dinf_prefill_bf16(v.x), dinf_prefill_bf16(v.y),
                    dinf_prefill_bf16(v.z), dinf_prefill_bf16(v.w));
            }
            *(device float4 *)(output + size_t(offset + r1 + j) * a.m + r0 + col) = v;
        }
    } else {
        for (uint i = tid; i < nr1 * 64u; i += 128u) {
            const uint j = i >> 6u, col = i & 63u;
            if (col >= nr0) continue;
            const float v = smem.result[j * 64u + col];
            output[size_t(offset + r1 + j) * a.m + r0 + col] =
                BF16_OUT ? dinf_prefill_bf16(v) : v;
        }
    }
}

// 16-row half-tile specialization for expert prefill when count <= 16:
// halves cooperative accumulator register usage and lets all 128 threads load
// 16x32 activations in a single coalesced float4 load per thread.
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &)>
inline void dinf_packed_tile_16(device const uchar *weights, device const float *input,
    device float *output, device const uint *rows, constant dinf_mm_args &a,
    uint offset, uint count, uint r0, uint r1, ushort tid, ushort sg,
    threadgroup dinf_packed_smem &smem) {
    if (r0 >= a.m || r1 >= count) return;
    const uint nr0 = min(64u, a.m - r0), nr1 = min(16u, count - r1);
    const uint lr0 = min(uint(tid) >> 1u, nr0 - 1u), il0 = tid & 1u;
    const uint row_b = uint(tid) >> 3u, iy = 4u * (uint(tid) & 7u);
    const bool valid_b = row_b < nr1;
    const uint source = valid_b ? rows[offset + r1 + row_b] : 0u;
    device const block_q *w = (device const block_q *)(weights + size_t(r0 + lr0) * a.row_bytes);
    device const float *inp_row = input + size_t(source) * a.k + iy;
#ifdef DINF_PREFILL_TENSOR
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sa, dextents<int32_t, 2>(32, 64));
    auto tB0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sb, dextents<int32_t, 2>(32, 16));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
#else
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    for (ushort i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
#endif
    for (uint kk = 0; kk < a.k; kk += 32u) {
        half4x4 decoded;
        const uint k16 = (kk + 16u * il0) >> 4u;
        dequantize(w + k16 / uint(nl), short(k16 % uint(nl)), decoded);
        half4 b0 = half4(0.0h);
        if (valid_b) {
            b0 = half4(*(device const float4 *)(inp_row + kk));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        threadgroup half4 *sa4 = (threadgroup half4 *)(smem.ab.sa + (tid >> 1u) * 32u + 16u * il0);
        sa4[0] = decoded[0];
        sa4[1] = decoded[1];
        sa4[2] = decoded[2];
        sa4[3] = decoded[3];
        *(threadgroup half4 *)(smem.ab.sb + row_b * 32u + iy) = b0;
#else
        for (ushort i = 0; i < 16; ++i) {
            const ushort sx = 2 * il0 + i / 8, sy = (tid / 2) / 8, lx = (tid / 2) % 8, ly = i % 8;
            smem.ab.sa[64 * (8 * sx + sy) + 8 * ly + lx] = decoded[i / 4][i % 4];
        }
        const ushort sx = (tid & 7u) >> 1u, sy = row_b >> 3u, ly = row_b & 7u, lx_base = iy & 7u;
        for (ushort i = 0; i < 4; ++i) {
            smem.ab.sb[64 * (4 * sx + sy) + 8 * ly + lx_base + i] = b0[i];
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        auto sA = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        mm.run(sB0, sA, cT0);
#else
        if (sg < 2u) {
            threadgroup const half *la = smem.ab.sa + 4 * 64 * (sg & 1u), *lb = smem.ab.sb;
            for (ushort ik = 0; ik < 4; ++ik) {
                for (ushort i = 0; i < 4; ++i) simdgroup_load(ma[i], la + 64 * i, 8, 0, false);
                for (ushort i = 0; i < 2; ++i) simdgroup_load(mb[i], lb + 64 * i, 8, 0, false);
                for (ushort i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
                la += 8 * 64; lb += 4 * 64;
            }
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(smem.result, dextents<int32_t, 2>(64, 16));
    cT0.store(tC0);
#else
    if (sg < 2u) {
        threadgroup float *dest = smem.result + 32 * (sg & 1u);
        for (ushort i = 0; i < 8; ++i) simdgroup_store(mc[i], dest + 8 * (i % 4) + 8 * 64 * (i / 4), 64, 0, false);
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (nr0 == 64u && (a.m & 3u) == 0u) {
        for (uint i = tid; i < nr1 * 16u; i += 128u) {
            const uint j = i >> 4u, col = (i & 15u) << 2u;
            *(device float4 *)(output + size_t(offset + r1 + j) * a.m + r0 + col) =
                *(threadgroup const float4 *)(smem.result + j * 64u + col);
        }
    } else {
        for (uint i = tid; i < nr1 * 64u; i += 128u) {
            const uint j = i >> 6u, col = i & 63u;
            if (col >= nr0) continue;
            output[size_t(offset + r1 + j) * a.m + r0 + col] = smem.result[j * 64u + col];
        }
    }
}

template<bool BF16_IO>
inline void dinf_gu_emit_rows(device float *output, threadgroup const float *res,
    uint out_row_base, uint rows_n, uint nr0, uint m, uint r0, ushort tid) {
    if (nr0 == 64u && (m & 3u) == 0u) {
        for (uint i = tid; i < rows_n * 16u; i += 128u) {
            const uint j = i >> 4u, col = (i & 15u) << 2u;
            const float4 gv = *(threadgroup const float4 *)(res + j * 64u + col);
            const float4 uv = *(threadgroup const float4 *)(res + 1024u + j * 64u + col);
            float4 outv;
            if (BF16_IO) {
                outv = float4(
                    dinf_prefill_swiglu_bf16(gv.x, uv.x),
                    dinf_prefill_swiglu_bf16(gv.y, uv.y),
                    dinf_prefill_swiglu_bf16(gv.z, uv.z),
                    dinf_prefill_swiglu_bf16(gv.w, uv.w));
            } else {
                outv = float4(
                    dinf_prefill_swiglu(gv.x, uv.x),
                    dinf_prefill_swiglu(gv.y, uv.y),
                    dinf_prefill_swiglu(gv.z, uv.z),
                    dinf_prefill_swiglu(gv.w, uv.w));
            }
            *(device float4 *)(output + size_t(out_row_base + j) * m + r0 + col) = outv;
        }
    } else {
        for (uint i = tid; i < rows_n * 64u; i += 128u) {
            const uint j = i >> 6u, col = i & 63u;
            if (col >= nr0) continue;
            const float g = res[j * 64u + col];
            const float u = res[1024u + j * 64u + col];
            output[size_t(out_row_base + j) * m + r0 + col] =
                BF16_IO ? dinf_prefill_swiglu_bf16(g, u) : dinf_prefill_swiglu(g, u);
        }
    }
}

// Fused gate + up + clamped SwiGLU prefill tile (32 rows x 64 cols, 10 KiB SMEM).
// Uses Apple10's native 16x64x32 tensor ops + in-register SwiGLU epilogue.
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    bool INDEXED, bool BF16_IO>
inline void dinf_packed_gu_swiglu_tile_32(device const uchar *w_gate, device const uchar *w_up,
    device const float *input, device float *output, device const uint *rows,
    constant dinf_mm_args &a, uint offset, uint count, uint r0, uint r1,
    ushort tid, ushort sg, threadgroup dinf_gu_smem &smem) {
    if (r0 >= a.m || r1 >= count) return;
    const uint nr0 = min(64u, a.m - r0), nr1 = min(32u, count - r1);
    const uint lr0 = min(uint(tid) >> 1u, nr0 - 1u), il0 = tid & 1u;
    const uint row_b = uint(tid) >> 2u, iy = 8u * (uint(tid) & 3u);
    const bool valid_b = row_b < nr1;
    const uint source = valid_b ? (INDEXED ? rows[offset + r1 + row_b] : r1 + row_b) : 0u;
    device const block_q *wg = (device const block_q *)(w_gate + size_t(r0 + lr0) * a.row_bytes);
    device const block_q *wu = (device const block_q *)(w_up + size_t(r0 + lr0) * a.row_bytes);
    device const float *inp_row = input + size_t(source) * a.k + iy;
#ifdef DINF_PREFILL_TENSOR
    auto tAg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sa_g, dextents<int32_t, 2>(32, 64));
    auto tAu = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sa_u, dextents<int32_t, 2>(32, 64));
    auto tB0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sb, dextents<int32_t, 2>(32, 16));
    auto tB1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sb + 16 * 32, dextents<int32_t, 2>(32, 16));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto gT0 = mm.get_destination_cooperative_tensor<decltype(tAg), decltype(tB0), float>();
    auto uT0 = mm.get_destination_cooperative_tensor<decltype(tAu), decltype(tB0), float>();
    auto gT1 = mm.get_destination_cooperative_tensor<decltype(tAg), decltype(tB1), float>();
    auto uT1 = mm.get_destination_cooperative_tensor<decltype(tAu), decltype(tB1), float>();
#else
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc_g[8], mc_u[8];
    for (ushort i = 0; i < 8; ++i) {
        mc_g[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        mc_u[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
#endif
    for (uint kk = 0; kk < a.k; kk += 32u) {
        half4x4 dg, du;
        const uint k16 = (kk + 16u * il0) >> 4u;
        const uint blk = k16 / uint(nl);
        const short il = short(k16 % uint(nl));
        dequantize(wg + blk, il, dg);
        dequantize(wu + blk, il, du);
        half4 b0 = half4(0.0h), b1 = half4(0.0h);
        if (valid_b) {
            device const float *p = inp_row + kk;
            b0 = half4(*(device const float4 *)(p));
            b1 = half4(*(device const float4 *)(p + 4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        threadgroup half4 *sag4 = (threadgroup half4 *)(smem.ab.sa_g + (tid >> 1u) * 32u + 16u * il0);
        sag4[0] = dg[0]; sag4[1] = dg[1]; sag4[2] = dg[2]; sag4[3] = dg[3];
        threadgroup half4 *sau4 = (threadgroup half4 *)(smem.ab.sa_u + (tid >> 1u) * 32u + 16u * il0);
        sau4[0] = du[0]; sau4[1] = du[1]; sau4[2] = du[2]; sau4[3] = du[3];
        threadgroup half4 *sb4 = (threadgroup half4 *)(smem.ab.sb + row_b * 32u + iy);
        sb4[0] = b0;
        sb4[1] = b1;
#else
        for (ushort i = 0; i < 16; ++i) {
            const ushort sx = 2 * il0 + i / 8, sy = (tid / 2) / 8, lx = (tid / 2) % 8, ly = i % 8;
            const uint idx = 64 * (8 * sx + sy) + 8 * ly + lx;
            smem.ab.sa_g[idx] = dg[i / 4][i % 4];
            smem.ab.sa_u[idx] = du[i / 4][i % 4];
        }
        const ushort sx = tid % 4, sy = (tid / 4) / 8, ly = (tid / 4) % 8;
        for (ushort i = 0; i < 4; ++i) {
            smem.ab.sb[64 * (4 * sx + sy) + 8 * ly + i] = b0[i];
            smem.ab.sb[64 * (4 * sx + sy) + 8 * ly + 4 + i] = b1[i];
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        auto sAg = tAg.slice(0, 0);
        auto sAu = tAu.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        mm.run(sB0, sAg, gT0);
        mm.run(sB0, sAu, uT0);
        if (nr1 > 16u) {
            auto sB1 = tB1.slice(0, 0);
            mm.run(sB1, sAg, gT1);
            mm.run(sB1, sAu, uT1);
        }
#else
        threadgroup const half *lag = smem.ab.sa_g + 4 * 64 * (sg % 2);
        threadgroup const half *lau = smem.ab.sa_u + 4 * 64 * (sg % 2);
        threadgroup const half *lb = smem.ab.sb + 2 * 64 * (sg / 2);
        for (ushort ik = 0; ik < 4; ++ik) {
            for (ushort i = 0; i < 2; ++i) simdgroup_load(mb[i], lb + 64 * i, 8, 0, false);
            for (ushort i = 0; i < 4; ++i) simdgroup_load(ma[i], lag + 64 * i, 8, 0, false);
            for (ushort i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc_g[i], mb[i / 4], ma[i % 4], mc_g[i]);
            for (ushort i = 0; i < 4; ++i) simdgroup_load(ma[i], lau + 64 * i, 8, 0, false);
            for (ushort i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc_u[i], mb[i / 4], ma[i % 4], mc_u[i]);
            lag += 8 * 64; lau += 8 * 64; lb += 4 * 64;
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(smem.result, dextents<int32_t, 2>(64, 16));
    auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(smem.result + 1024, dextents<int32_t, 2>(64, 16));
    gT0.store(tC0);
    uT0.store(tC1);
#else
    if (sg < 2u) {
        threadgroup float *dg = smem.result + 32u * (sg & 1u);
        threadgroup float *du = smem.result + 1024u + 32u * (sg & 1u);
        for (ushort i = 0; i < 8; ++i) {
            simdgroup_store(mc_g[i], dg + 8u * (i & 3u) + 8u * 64u * (i >> 2u), 64, 0, false);
            simdgroup_store(mc_u[i], du + 8u * (i & 3u) + 8u * 64u * (i >> 2u), 64, 0, false);
        }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dinf_gu_emit_rows<BF16_IO>(output, smem.result, offset + r1, min(16u, nr1), nr0, a.m, r0, tid);
    if (nr1 > 16u) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        gT1.store(tC0);
        uT1.store(tC1);
#else
        if (sg >= 2u) {
            threadgroup float *dg = smem.result + 32u * (sg & 1u);
            threadgroup float *du = smem.result + 1024u + 32u * (sg & 1u);
            for (ushort i = 0; i < 8; ++i) {
                simdgroup_store(mc_g[i], dg + 8u * (i & 3u) + 8u * 64u * (i >> 2u), 64, 0, false);
                simdgroup_store(mc_u[i], du + 8u * (i & 3u) + 8u * 64u * (i >> 2u), 64, 0, false);
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dinf_gu_emit_rows<BF16_IO>(output, smem.result, offset + r1 + 16u, nr1 - 16u, nr0, a.m, r0, tid);
    }
}

// 16-row half-tile fused gate + up + clamped SwiGLU (for count <= 16).
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    bool INDEXED, bool BF16_IO>
inline void dinf_packed_gu_swiglu_tile_16(device const uchar *w_gate, device const uchar *w_up,
    device const float *input, device float *output, device const uint *rows,
    constant dinf_mm_args &a, uint offset, uint count, uint r0, uint r1,
    ushort tid, ushort sg, threadgroup dinf_gu_smem &smem) {
    if (r0 >= a.m || r1 >= count) return;
    const uint nr0 = min(64u, a.m - r0), nr1 = min(16u, count - r1);
    const uint lr0 = min(uint(tid) >> 1u, nr0 - 1u), il0 = tid & 1u;
    const uint row_b = uint(tid) >> 3u, iy = 4u * (uint(tid) & 7u);
    const bool valid_b = row_b < nr1;
    const uint source = valid_b ? (INDEXED ? rows[offset + r1 + row_b] : r1 + row_b) : 0u;
    device const block_q *wg = (device const block_q *)(w_gate + size_t(r0 + lr0) * a.row_bytes);
    device const block_q *wu = (device const block_q *)(w_up + size_t(r0 + lr0) * a.row_bytes);
    device const float *inp_row = input + size_t(source) * a.k + iy;
#ifdef DINF_PREFILL_TENSOR
    auto tAg = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sa_g, dextents<int32_t, 2>(32, 64));
    auto tAu = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sa_u, dextents<int32_t, 2>(32, 64));
    auto tB0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sb, dextents<int32_t, 2>(32, 16));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto gT0 = mm.get_destination_cooperative_tensor<decltype(tAg), decltype(tB0), float>();
    auto uT0 = mm.get_destination_cooperative_tensor<decltype(tAu), decltype(tB0), float>();
#else
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc_g[8], mc_u[8];
    for (ushort i = 0; i < 8; ++i) {
        mc_g[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        mc_u[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }
#endif
    for (uint kk = 0; kk < a.k; kk += 32u) {
        half4x4 dg, du;
        const uint k16 = (kk + 16u * il0) >> 4u;
        const uint blk = k16 / uint(nl);
        const short il = short(k16 % uint(nl));
        dequantize(wg + blk, il, dg);
        dequantize(wu + blk, il, du);
        half4 b0 = half4(0.0h);
        if (valid_b) {
            b0 = half4(*(device const float4 *)(inp_row + kk));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        threadgroup half4 *sag4 = (threadgroup half4 *)(smem.ab.sa_g + (tid >> 1u) * 32u + 16u * il0);
        sag4[0] = dg[0]; sag4[1] = dg[1]; sag4[2] = dg[2]; sag4[3] = dg[3];
        threadgroup half4 *sau4 = (threadgroup half4 *)(smem.ab.sa_u + (tid >> 1u) * 32u + 16u * il0);
        sau4[0] = du[0]; sau4[1] = du[1]; sau4[2] = du[2]; sau4[3] = du[3];
        *(threadgroup half4 *)(smem.ab.sb + row_b * 32u + iy) = b0;
#else
        for (ushort i = 0; i < 16; ++i) {
            const ushort sx = 2 * il0 + i / 8, sy = (tid / 2) / 8, lx = (tid / 2) % 8, ly = i % 8;
            const uint idx = 64 * (8 * sx + sy) + 8 * ly + lx;
            smem.ab.sa_g[idx] = dg[i / 4][i % 4];
            smem.ab.sa_u[idx] = du[i / 4][i % 4];
        }
        const ushort sx = (tid & 7u) >> 1u, sy = row_b >> 3u, ly = row_b & 7u, lx_base = iy & 7u;
        for (ushort i = 0; i < 4; ++i) {
            smem.ab.sb[64 * (4 * sx + sy) + 8 * ly + lx_base + i] = b0[i];
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        auto sAg = tAg.slice(0, 0);
        auto sAu = tAu.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        mm.run(sB0, sAg, gT0);
        mm.run(sB0, sAu, uT0);
#else
        if (sg < 2u) {
            threadgroup const half *lag = smem.ab.sa_g + 4 * 64 * (sg & 1u);
            threadgroup const half *lau = smem.ab.sa_u + 4 * 64 * (sg & 1u);
            threadgroup const half *lb = smem.ab.sb;
            for (ushort ik = 0; ik < 4; ++ik) {
                for (ushort i = 0; i < 2; ++i) simdgroup_load(mb[i], lb + 64 * i, 8, 0, false);
                for (ushort i = 0; i < 4; ++i) simdgroup_load(ma[i], lag + 64 * i, 8, 0, false);
                for (ushort i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc_g[i], mb[i / 4], ma[i % 4], mc_g[i]);
                for (ushort i = 0; i < 4; ++i) simdgroup_load(ma[i], lau + 64 * i, 8, 0, false);
                for (ushort i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc_u[i], mb[i / 4], ma[i % 4], mc_u[i]);
                lag += 8 * 64; lau += 8 * 64; lb += 4 * 64;
            }
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(smem.result, dextents<int32_t, 2>(64, 16));
    auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(smem.result + 1024, dextents<int32_t, 2>(64, 16));
    gT0.store(tC0);
    uT0.store(tC1);
#else
    if (sg < 2u) {
        threadgroup float *dg = smem.result + 32u * (sg & 1u);
        threadgroup float *du = smem.result + 1024u + 32u * (sg & 1u);
        for (ushort i = 0; i < 8; ++i) {
            simdgroup_store(mc_g[i], dg + 8u * (i & 3u) + 8u * 64u * (i >> 2u), 64, 0, false);
            simdgroup_store(mc_u[i], du + 8u * (i & 3u) + 8u * 64u * (i >> 2u), 64, 0, false);
        }
    }
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dinf_gu_emit_rows<BF16_IO>(output, smem.result, offset + r1, nr1, nr0, a.m, r0, tid);
}

// Grouped Q8_0 prefill projection with direct token-major output and fused BF16
// rounding (e.g. attention output_a: [T*8, 4096] -> [T, 8192]).
kernel void dinf_prefill_q8_grouped_bf16(device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    constant dinf_mm_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup dinf_packed_smem smem;
    const uint g = group.z;
    const uint groups = a.stride;
    const uint total_out = a.mode;
    const uint r0 = group.x * 64u, r1 = group.y * 32u;
    if (g >= groups || r0 >= a.m || r1 >= a.n) return;
    const uint nr0 = min(64u, a.m - r0), nr1 = min(32u, a.n - r1);
    const uint lr0 = min(uint(tid) >> 1u, nr0 - 1u), il0 = tid & 1u;
    const uint row_b = uint(tid) >> 2u, iy = 8u * (uint(tid) & 3u);
    const bool valid_b = row_b < nr1;
    const uint source = valid_b ? ((r1 + row_b) * groups + g) : 0u;
    device const block_q8_0 *w = (device const block_q8_0 *)(
        weights + size_t(g * a.m + r0 + lr0) * a.row_bytes);
    device const float *inp_row = input + size_t(source) * a.k + iy;
#ifdef DINF_PREFILL_TENSOR
    auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sa, dextents<int32_t, 2>(32, 64));
    auto tB0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sb, dextents<int32_t, 2>(32, 16));
    auto tB1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(smem.ab.sb + 16 * 32, dextents<int32_t, 2>(32, 16));
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 64, 32, false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
#else
    simdgroup_half8x8 ma[4], mb[2];
    simdgroup_float8x8 mc[8];
    for (ushort i = 0; i < 8; ++i) mc[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
#endif
    for (uint kk = 0; kk < a.k; kk += 32u) {
        half4x4 decoded;
        dinf_dequant_q8_0(w + (kk >> 5u), short(il0), decoded);
        half4 b0 = half4(0.0h), b1 = half4(0.0h);
        if (valid_b) {
            device const float *p = inp_row + kk;
            b0 = half4(*(device const float4 *)(p));
            b1 = half4(*(device const float4 *)(p + 4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        threadgroup half4 *sa4 = (threadgroup half4 *)(smem.ab.sa + (tid >> 1u) * 32u + 16u * il0);
        sa4[0] = decoded[0]; sa4[1] = decoded[1]; sa4[2] = decoded[2]; sa4[3] = decoded[3];
        threadgroup half4 *sb4 = (threadgroup half4 *)(smem.ab.sb + row_b * 32u + iy);
        sb4[0] = b0; sb4[1] = b1;
#else
        for (ushort i = 0; i < 16; ++i) {
            const ushort sx = 2 * il0 + i / 8, sy = (tid / 2) / 8, lx = (tid / 2) % 8, ly = i % 8;
            smem.ab.sa[64 * (8 * sx + sy) + 8 * ly + lx] = decoded[i / 4][i % 4];
        }
        const ushort sx = tid % 4, sy = (tid / 4) / 8, ly = (tid / 4) % 8;
        for (ushort i = 0; i < 4; ++i) {
            smem.ab.sb[64 * (4 * sx + sy) + 8 * ly + i] = b0[i];
            smem.ab.sb[64 * (4 * sx + sy) + 8 * ly + 4 + i] = b1[i];
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
        auto sA = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);
        mm.run(sB0, sA, cT0);
        if (nr1 > 16u) {
            auto sB1 = tB1.slice(0, 0);
            mm.run(sB1, sA, cT1);
        }
#else
        threadgroup const half *la = smem.ab.sa + 4 * 64 * (sg % 2), *lb = smem.ab.sb + 2 * 64 * (sg / 2);
        for (ushort ik = 0; ik < 4; ++ik) {
            for (ushort i = 0; i < 4; ++i) simdgroup_load(ma[i], la + 64 * i, 8, 0, false);
            for (ushort i = 0; i < 2; ++i) simdgroup_load(mb[i], lb + 64 * i, 8, 0, false);
            for (ushort i = 0; i < 8; ++i) simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            la += 8 * 64; lb += 4 * 64;
        }
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#ifdef DINF_PREFILL_TENSOR
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(smem.result, dextents<int32_t, 2>(64, 16));
    cT0.store(tC0);
    if (nr1 > 16u) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(smem.result + 16 * 64, dextents<int32_t, 2>(64, 16));
        cT1.store(tC1);
    }
#else
    threadgroup float *dest = smem.result + 32 * (sg & 1) + 16 * (sg >> 1) * 64;
    for (ushort i = 0; i < 8; ++i) simdgroup_store(mc[i], dest + 8 * (i % 4) + 8 * 64 * (i / 4), 64, 0, false);
#endif
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint out_col_base = g * a.m + r0;
    if (nr0 == 64u && (a.m & 3u) == 0u && (total_out & 3u) == 0u) {
        for (uint i = tid; i < nr1 * 16u; i += 128u) {
            const uint j = i >> 4u, col = (i & 15u) << 2u;
            const float4 v = *(threadgroup const float4 *)(smem.result + j * 64u + col);
            *(device float4 *)(output + size_t(r1 + j) * total_out + out_col_base + col) = float4(
                dinf_prefill_bf16(v.x), dinf_prefill_bf16(v.y),
                dinf_prefill_bf16(v.z), dinf_prefill_bf16(v.w));
        }
    } else {
        for (uint i = tid; i < nr1 * 64u; i += 128u) {
            const uint j = i >> 6u, col = i & 63u;
            if (col >= nr0) continue;
            output[size_t(r1 + j) * total_out + out_col_base + col] =
                dinf_prefill_bf16(smem.result[j * 64u + col]);
        }
    }
}

template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    bool BF16_OUT = false>
kernel void dinf_prefill_dense_mm(device const uchar *weights [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    constant dinf_mm_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup dinf_packed_smem smem;
    dinf_packed_tile<block_q, nl, dequantize, false, BF16_OUT>(weights, input, output, nullptr, a,
        0, a.n, group.x*64, group.y*32, tid, sg, smem);
}
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &)>
kernel void dinf_prefill_dense_pair_swiglu_bf16(device const uchar *w_gate [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    device const uchar *w_up [[buffer(3)]], constant dinf_mm_args &a [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup dinf_gu_smem smem;
    dinf_packed_gu_swiglu_tile_32<block_q, nl, dequantize, false, true>(
        w_gate, w_up, input, output, nullptr, a,
        0, a.n, group.x * 64u, group.y * 32u, tid, sg, smem);
}
// grid.y selects one non-empty (expert, r1) tile directly: zero wasted groups.
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &)>
kernel void dinf_prefill_experts_mm(device const dinf_expert_ptr *ptrs [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    device const uint *rows [[buffer(3)]], constant dinf_mm_args &a [[buffer(4)]],
    device const dinf_expert_tile *tiles [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup dinf_packed_smem smem;
    const dinf_expert_tile tile = tiles[group.y];
    dinf_packed_tile<block_q, nl, dequantize, true>(ptrs[tile.expert].w, input, output, rows, a,
        tile.offset, tile.count, group.x*64, tile.r1, tid, sg, smem);
}
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &)>
kernel void dinf_prefill_experts_mm_16(device const dinf_expert_ptr *ptrs [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    device const uint *rows [[buffer(3)]], constant dinf_mm_args &a [[buffer(4)]],
    device const dinf_expert_tile *tiles [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup dinf_packed_smem smem;
    const dinf_expert_tile tile = tiles[group.y];
    dinf_packed_tile_16<block_q, nl, dequantize>(ptrs[tile.expert].w, input, output, rows, a,
        tile.offset, tile.count, group.x*64, tile.r1, tid, sg, smem);
}
template<typename block_q, short nl,
    void (*dequantize)(device const block_q *, short, thread half4x4 &),
    bool HALF_TILE>
kernel void dinf_prefill_experts_gu_swiglu_mm(device const dinf_expert_ptr *ptrs [[buffer(0)]],
    device const float *input [[buffer(1)]], device float *output [[buffer(2)]],
    device const uint *rows [[buffer(3)]], constant dinf_mm_args &a [[buffer(4)]],
    device const dinf_expert_tile *tiles [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
    ushort sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup dinf_gu_smem smem;
    const dinf_expert_tile tile = tiles[group.y];
    device const uchar *w_gate = ptrs[2u * tile.expert].w;
    device const uchar *w_up = ptrs[2u * tile.expert + 1u].w;
    if (HALF_TILE) {
        dinf_packed_gu_swiglu_tile_16<block_q, nl, dequantize, true, false>(
            w_gate, w_up, input, output, rows, a,
            tile.offset, tile.count, group.x * 64u, tile.r1, tid, sg, smem);
    } else {
        dinf_packed_gu_swiglu_tile_32<block_q, nl, dequantize, true, false>(
            w_gate, w_up, input, output, rows, a,
            tile.offset, tile.count, group.x * 64u, tile.r1, tid, sg, smem);
    }
}
typedef decltype(dinf_prefill_dense_mm<block_q5_K, 16, dinf_dequant_q5_K>) dinf_prefill_dense_fn;
typedef decltype(dinf_prefill_dense_pair_swiglu_bf16<block_q8_0, 2, dinf_dequant_q8_0>) dinf_prefill_dense_pair_fn;
typedef decltype(dinf_prefill_experts_mm<block_q5_K, 16, dinf_dequant_q5_K>) dinf_prefill_experts_fn;
typedef decltype(dinf_prefill_experts_mm_16<block_q2_K, 16, dinf_dequant_q2_K>) dinf_prefill_experts_16_fn;
typedef decltype(dinf_prefill_experts_gu_swiglu_mm<block_q2_K, 16, dinf_dequant_q2_K, false>) dinf_prefill_experts_gu_fn;
template [[host_name("dinf_prefill_q5k_dense")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_q5_K, 16, dinf_dequant_q5_K>;
template [[host_name("dinf_prefill_q5k_experts")]] kernel dinf_prefill_experts_fn
    dinf_prefill_experts_mm<block_q5_K, 16, dinf_dequant_q5_K>;
template [[host_name("dinf_prefill_iq1m_dense")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_iq1_m, 16, dinf_dequant_iq1_m>;
template [[host_name("dinf_prefill_iq1m_experts")]] kernel dinf_prefill_experts_fn
    dinf_prefill_experts_mm<block_iq1_m, 16, dinf_dequant_iq1_m>;
template [[host_name("dinf_prefill_iq2xxs_dense")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_iq2_xxs, 16, dinf_dequant_iq2_xxs>;
template [[host_name("dinf_prefill_iq2xxs_experts")]] kernel dinf_prefill_experts_fn
    dinf_prefill_experts_mm<block_iq2_xxs, 16, dinf_dequant_iq2_xxs>;
template [[host_name("dinf_prefill_iq2xs_dense")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_iq2_xs, 16, dinf_dequant_iq2_xs>;
template [[host_name("dinf_prefill_iq2xs_experts")]] kernel dinf_prefill_experts_fn
    dinf_prefill_experts_mm<block_iq2_xs, 16, dinf_dequant_iq2_xs>;
template [[host_name("dinf_prefill_iq1s_dense")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_iq1_s, 16, dinf_dequant_iq1_s>;
template [[host_name("dinf_prefill_iq1s_experts")]] kernel dinf_prefill_experts_fn
    dinf_prefill_experts_mm<block_iq1_s, 16, dinf_dequant_iq1_s>;
template [[host_name("dinf_prefill_q8_dense")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_q8_0, 2, dinf_dequant_q8_0>;
template [[host_name("dinf_prefill_q8_dense_bf16")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_q8_0, 2, dinf_dequant_q8_0, true>;
template [[host_name("dinf_prefill_q8_dense_pair_swiglu_bf16")]] kernel dinf_prefill_dense_pair_fn
    dinf_prefill_dense_pair_swiglu_bf16<block_q8_0, 2, dinf_dequant_q8_0>;
template [[host_name("dinf_prefill_q8_experts")]] kernel dinf_prefill_experts_fn
    dinf_prefill_experts_mm<block_q8_0, 2, dinf_dequant_q8_0>;
template [[host_name("dinf_prefill_q2k_dense")]] kernel dinf_prefill_dense_fn
    dinf_prefill_dense_mm<block_q2_K, 16, dinf_dequant_q2_K>;
template [[host_name("dinf_prefill_q2k_experts")]] kernel dinf_prefill_experts_fn
    dinf_prefill_experts_mm<block_q2_K, 16, dinf_dequant_q2_K>;
template [[host_name("dinf_prefill_q2k_experts_16")]] kernel dinf_prefill_experts_16_fn
    dinf_prefill_experts_mm_16<block_q2_K, 16, dinf_dequant_q2_K>;
template [[host_name("dinf_prefill_q2k_experts_gu_swiglu")]] kernel dinf_prefill_experts_gu_fn
    dinf_prefill_experts_gu_swiglu_mm<block_q2_K, 16, dinf_dequant_q2_K, false>;
template [[host_name("dinf_prefill_q2k_experts_gu_swiglu_16")]] kernel dinf_prefill_experts_gu_fn
    dinf_prefill_experts_gu_swiglu_mm<block_q2_K, 16, dinf_dequant_q2_K, true>;

#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

// Native BF16 operands and F32 accumulation. No FP16 conversion or quantization.
kernel void diffusion_dense_bf16(
    device bfloat *input [[buffer(0)]],
    device bfloat *weight [[buffer(1)]],
    device bfloat *output [[buffer(2)]],
    constant uint &rows [[buffer(3)]],
    constant uint &columns [[buffer(4)]],
    constant uint &inner [[buffer(5)]],
    uint3 group [[threadgroup_position_in_grid]]) {
    constexpr int bm = 128, bn = 64;
    const uint row0 = group.x * uint(bm);
    const uint col0 = group.y * uint(bn);
    if (row0 >= rows || col0 >= columns) return;
    const int tile_rows = int(min(uint(bm), rows - row0));
    const int tile_cols = int(min(uint(bn), columns - col0));
    // Advance per-tile base pointers in 64-bit rather than using tensor::slice,
    // whose internal byte offset is signed int32_t and wraps negative past 2 GiB.
    device bfloat *tile_input = input + ulong(row0) * ulong(inner);
    device bfloat *tile_weight = weight + ulong(col0) * ulong(inner);
    auto a = tensor(tile_input, dextents<int32_t, 2>(int(inner), tile_rows),
        array<int, 2>({1, int(inner)}));
    auto b = tensor(tile_weight, dextents<int32_t, 2>(int(inner), tile_cols),
        array<int, 2>({1, int(inner)}));
    mpp::tensor_ops::matmul2d<
        // Last flag disables relaxed precision, even on newer GPU hardware.
        mpp::tensor_ops::matmul2d_descriptor(bm, bn, int(dynamic_extent), false, true, false,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> op;
    auto accum = op.template get_destination_cooperative_tensor<decltype(a), decltype(b), float>();
    op.run(a, b, accum);
    for (uint i = 0; i < accum.get_capacity(); ++i) {
        if (accum.is_valid_element(i)) {
            const auto index = accum.get_multidimensional_index(i);
            const uint column = col0 + index[0];
            const uint row = row0 + index[1];
            if (row < rows && column < columns) {
                output[ulong(row) * ulong(columns) + ulong(column)] = bfloat(accum[i]);
            }
        }
    }
}

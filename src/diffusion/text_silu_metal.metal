#include <metal_stdlib>
using namespace metal;
kernel void silu_precise(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]], constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
 if (i < n) {
  float v = float(x[i]);
  y[i] = bfloat(v / (1.0f + precise::exp(-v)));
 }
}

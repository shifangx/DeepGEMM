#pragma once

#include <cuda_bf16.h>
#include <deep_gemm/common/math.cuh>

namespace deep_gemm {

// M2 rounds each FC1 projection once at the BF16 boundary, before activation.
// Routing weight and output quantization stay in the original epilogue.
template <float kBeta, float kLinearBeta, bool kFastMath>
__device__ __forceinline__ float sm90_situ(float gate, float up) {
    const float g = __bfloat162float(__float2bfloat16_rn(gate));
    const float u = __bfloat162float(__float2bfloat16_rn(up));
    const float sigmoid = kFastMath ? math::fast_rcp(1.f + __expf(-g)) : 1.f / (1.f + expf(-g));
    return sigmoid * (kBeta * tanhf(g / kBeta)) * (kLinearBeta * tanhf(u / kLinearBeta));
}

} // namespace deep_gemm

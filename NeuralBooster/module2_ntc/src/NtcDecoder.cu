#include "NtcDecoder.hpp"

#include <cstdio>
#include <cuda_fp16.h>
#include <math_constants.h>

namespace neural::ntc {

namespace {

inline bool CheckCudaLocal(cudaError_t err, const char* where) noexcept {
    if (err == cudaSuccess) {
        return true;
    }
    std::fprintf(stderr, "[NeuralBooster NTC CUDA] %s : %s (%s)\n", where, cudaGetErrorName(err), cudaGetErrorString(err));
    return false;
}

__device__ __forceinline__ float Clamp01(float v) {
    return fminf(fmaxf(v, 0.0f), 1.0f);
}

__device__ __forceinline__ float Sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// Interpolation bilineaire dans la grille latente INT8 dequantifiee
__device__ __forceinline__ void SampleLatentBilinear(
    const int8_t* __restrict__ latents,
    uint32_t lw,
    uint32_t lh,
    float scale,
    float u,
    float v,
    float outLatent[kNtcLatentChannels]
) {
    const float gx = fminf(fmaxf(u * static_cast<float>(lw) - 0.5f, 0.0f), static_cast<float>(lw - 1));
    const float gy = fminf(fmaxf(v * static_cast<float>(lh) - 0.5f, 0.0f), static_cast<float>(lh - 1));

    const uint32_t x0 = static_cast<uint32_t>(floorf(gx));
    const uint32_t y0 = static_cast<uint32_t>(floorf(gy));
    const uint32_t x1 = (x0 + 1 < lw) ? (x0 + 1) : x0;
    const uint32_t y1 = (y0 + 1 < lh) ? (y0 + 1) : y0;

    const float fx = gx - static_cast<float>(x0);
    const float fy = gy - static_cast<float>(y0);

    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const size_t i00 = (static_cast<size_t>(y0) * lw + x0) * kNtcLatentChannels;
    const size_t i10 = (static_cast<size_t>(y0) * lw + x1) * kNtcLatentChannels;
    const size_t i01 = (static_cast<size_t>(y1) * lw + x0) * kNtcLatentChannels;
    const size_t i11 = (static_cast<size_t>(y1) * lw + x1) * kNtcLatentChannels;

    #pragma unroll
    for (uint32_t c = 0; c < kNtcLatentChannels; ++c) {
        const float val =
            w00 * static_cast<float>(latents[i00 + c]) +
            w10 * static_cast<float>(latents[i10 + c]) +
            w01 * static_cast<float>(latents[i01 + c]) +
            w11 * static_cast<float>(latents[i11 + c]);
        outLatent[c] = val * scale;
    }
}

// Evaluation ultra-rapide du MLP (12 -> 32 -> 32 -> 4) avec poids residant en memoire partagee (__shared__)
__device__ __forceinline__ uchar4 EvalNtcMlp(
    const float* __restrict__ sharedWeights,
    const int8_t* __restrict__ latents,
    uint32_t lw,
    uint32_t lh,
    uint32_t downscale,
    float latentScale,
    uint32_t px,
    uint32_t py,
    uint32_t texW,
    uint32_t texH
) {
    float input[kNtcInputDim];
    const float u = (static_cast<float>(px) + 0.5f) / static_cast<float>(texW);
    const float v = (static_cast<float>(py) + 0.5f) / static_cast<float>(texH);
    SampleLatentBilinear(latents, lw, lh, latentScale, u, v, input);

    // Encodage positionnel intra-bloc (sin/cos de la phase sub-bloc)
    const float fx = static_cast<float>(px % downscale) / static_cast<float>(downscale);
    const float fy = static_cast<float>(py % downscale) / static_cast<float>(downscale);
    const float angleX = 2.0f * CUDART_PI_F * fx;
    const float angleY = 2.0f * CUDART_PI_F * fy;
    input[8]  = __sinf(angleX);
    input[9]  = __cosf(angleX);
    input[10] = __sinf(angleY);
    input[11] = __cosf(angleY);

    const float* W1 = sharedWeights + kNtcW1Offset;
    const float* b1 = sharedWeights + kNtcB1Offset;
    const float* W2 = sharedWeights + kNtcW2Offset;
    const float* b2 = sharedWeights + kNtcB2Offset;
    const float* W3 = sharedWeights + kNtcW3Offset;
    const float* b3 = sharedWeights + kNtcB3Offset;

    float h1[kNtcHiddenDim];
    #pragma unroll
    for (uint32_t o = 0; o < kNtcHiddenDim; ++o) {
        float acc = b1[o];
        const uint32_t row = o * kNtcInputDim;
        #pragma unroll
        for (uint32_t i = 0; i < kNtcInputDim; ++i) {
            acc = fmaf(W1[row + i], input[i], acc);
        }
        h1[o] = fmaxf(acc, 0.0f); // ReLU
    }

    float h2[kNtcHiddenDim];
    #pragma unroll
    for (uint32_t o = 0; o < kNtcHiddenDim; ++o) {
        float acc = b2[o];
        const uint32_t row = o * kNtcHiddenDim;
        #pragma unroll
        for (uint32_t i = 0; i < kNtcHiddenDim; ++i) {
            acc = fmaf(W2[row + i], h1[i], acc);
        }
        h2[o] = fmaxf(acc, 0.0f); // ReLU
    }

    float out[kNtcOutputDim];
    #pragma unroll
    for (uint32_t o = 0; o < kNtcOutputDim; ++o) {
        float acc = b3[o];
        const uint32_t row = o * kNtcHiddenDim;
        #pragma unroll
        for (uint32_t i = 0; i < kNtcHiddenDim; ++i) {
            acc = fmaf(W3[row + i], h2[i], acc);
        }
        out[o] = Clamp01(Sigmoid(acc));
    }

    return make_uchar4(
        static_cast<unsigned char>(out[0] * 255.0f + 0.5f),
        static_cast<unsigned char>(out[1] * 255.0f + 0.5f),
        static_cast<unsigned char>(out[2] * 255.0f + 0.5f),
        static_cast<unsigned char>(out[3] * 255.0f + 0.5f)
    );
}

__global__ void NtcDecodeRgba8Kernel(
    const __half* __restrict__ weightsFp16,
    const int8_t* __restrict__ latents,
    uchar4* __restrict__ outRgba8,
    const uint8_t* __restrict__ visibilityMask,
    uint32_t width,
    uint32_t height,
    uint32_t latentWidth,
    uint32_t latentHeight,
    uint32_t downscale,
    float latentScale
) {
    // Chargement collaboratif des 1604 poids FP16 -> float en memoire partagee (~6.4 Ko)
    __shared__ float sWeights[kNtcTotalWeightsFp16];
    const uint32_t tid   = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t bSize = blockDim.x * blockDim.y;
    for (uint32_t i = tid; i < kNtcTotalWeightsFp16; i += bSize) {
        sWeights[i] = __half2float(weightsFp16[i]);
    }
    __syncthreads();

    const uint32_t px = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= width || py >= height) {
        return;
    }

    const size_t idx = static_cast<size_t>(py) * width + px;
    if (visibilityMask != nullptr && visibilityMask[idx] == 0u) {
        return; // Decompression a la volee : texel invisible ignore
    }

    outRgba8[idx] = EvalNtcMlp(
        sWeights, latents,
        latentWidth, latentHeight, downscale, latentScale,
        px, py, width, height
    );
}

__global__ void NtcDecodeVisibleSurfaceKernel(
    const __half* __restrict__ weightsFp16,
    const int8_t* __restrict__ latents,
    cudaSurfaceObject_t outSurface,
    cudaTextureObject_t depthTex,
    float farThreshold,
    int invertedZ,
    uint32_t texW,
    uint32_t texH,
    uint32_t latentWidth,
    uint32_t latentHeight,
    uint32_t downscale,
    float latentScale,
    uint32_t targetW,
    uint32_t targetH
) {
    __shared__ float sWeights[kNtcTotalWeightsFp16];
    const uint32_t tid   = threadIdx.y * blockDim.x + threadIdx.x;
    const uint32_t bSize = blockDim.x * blockDim.y;
    for (uint32_t i = tid; i < kNtcTotalWeightsFp16; i += bSize) {
        sWeights[i] = __half2float(weightsFp16[i]);
    }
    __syncthreads();

    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= targetW || y >= targetH) {
        return;
    }

    // Rejet precoce des pixels situes au plan lointain (ciel / zone sans geometrie)
    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(targetW);
    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(targetH);
    const float rawDepth = tex2D<float>(depthTex, u, v);
    const float normDepth = invertedZ ? (1.0f - rawDepth) : rawDepth;
    if (normDepth >= farThreshold) {
        return;
    }

    const uint32_t tx = min(static_cast<uint32_t>(u * static_cast<float>(texW)), texW - 1);
    const uint32_t ty = min(static_cast<uint32_t>(v * static_cast<float>(texH)), texH - 1);

    const uchar4 rgba = EvalNtcMlp(
        sWeights, latents,
        latentWidth, latentHeight, downscale, latentScale,
        tx, ty, texW, texH
    );
    surf2Dwrite(rgba, outSurface, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
}

__global__ void BuildVisibilityMaskKernel(
    cudaTextureObject_t depthTex,
    uint8_t* __restrict__ outMask,
    uint32_t width,
    uint32_t height,
    float farThreshold,
    int invertedZ
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
    const float rawDepth = tex2D<float>(depthTex, u, v);
    const float normDepth = invertedZ ? (1.0f - rawDepth) : rawDepth;
    outMask[static_cast<size_t>(y) * width + x] = (normDepth < farThreshold) ? 1u : 0u;
}

} // namespace

bool NtcDecoder::DecodeToRgba8(
    const NtcGpuTexture& tex,
    uchar4* d_outRgba8,
    const uint8_t* d_visibilityMask,
    cudaStream_t stream
) {
    if (!tex.IsValid() || d_outRgba8 == nullptr) {
        return false;
    }
    const dim3 block(16, 16);
    const dim3 grid((tex.header.width + block.x - 1) / block.x, (tex.header.height + block.y - 1) / block.y);

    NtcDecodeRgba8Kernel<<<grid, block, 0, stream>>>(
        tex.d_weights,
        tex.d_latents,
        d_outRgba8,
        d_visibilityMask,
        tex.header.width,
        tex.header.height,
        tex.header.latentWidth,
        tex.header.latentHeight,
        tex.header.downscale,
        tex.header.latentScale
    );
    return CheckCudaLocal(cudaGetLastError(), "NtcDecodeRgba8Kernel");
}

bool NtcDecoder::DecodeVisibleTexelsToSurface(
    const NtcGpuTexture& tex,
    cudaSurfaceObject_t outSurface,
    cudaTextureObject_t visibilityDepthTex,
    float farPlaneThreshold,
    bool invertedZ,
    uint32_t targetWidth,
    uint32_t targetHeight,
    cudaStream_t stream
) {
    if (!tex.IsValid() || outSurface == 0 || visibilityDepthTex == 0 || targetWidth == 0 || targetHeight == 0) {
        return false;
    }
    const dim3 block(16, 16);
    const dim3 grid((targetWidth + block.x - 1) / block.x, (targetHeight + block.y - 1) / block.y);

    NtcDecodeVisibleSurfaceKernel<<<grid, block, 0, stream>>>(
        tex.d_weights,
        tex.d_latents,
        outSurface,
        visibilityDepthTex,
        farPlaneThreshold,
        invertedZ ? 1 : 0,
        tex.header.width,
        tex.header.height,
        tex.header.latentWidth,
        tex.header.latentHeight,
        tex.header.downscale,
        tex.header.latentScale,
        targetWidth,
        targetHeight
    );
    return CheckCudaLocal(cudaGetLastError(), "NtcDecodeVisibleSurfaceKernel");
}

bool NtcDecoder::BuildVisibilityMaskFromDepth(
    cudaTextureObject_t depthTex,
    uint8_t* d_outMask,
    uint32_t width,
    uint32_t height,
    float farThreshold,
    bool invertedZ,
    cudaStream_t stream
) {
    if (depthTex == 0 || d_outMask == nullptr || width == 0 || height == 0) {
        return false;
    }
    const dim3 block(16, 16);
    const dim3 grid((width + block.x - 1) / block.x, (height + block.y - 1) / block.y);

    BuildVisibilityMaskKernel<<<grid, block, 0, stream>>>(
        depthTex, d_outMask, width, height, farThreshold, invertedZ ? 1 : 0
    );
    return CheckCudaLocal(cudaGetLastError(), "BuildVisibilityMaskKernel");
}

} // namespace neural::ntc

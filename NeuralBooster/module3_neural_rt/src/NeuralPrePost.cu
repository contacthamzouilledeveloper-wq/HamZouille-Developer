#include "NeuralPrePost.hpp"

#include <cuda_fp16.h>
#include <math_functions.h>

namespace neural::rt {

namespace {

__device__ __forceinline__ float ClampF(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

// Decodage R11G11B10_FLOAT (IEEE non signe) sans extension materielle
__device__ __forceinline__ float DecodeF11(uint32_t bits) {
    const uint32_t exp  = (bits >> 6) & 0x1Fu;
    const uint32_t mant = bits & 0x3Fu;
    if (exp == 0u) {
        return (static_cast<float>(mant) / 64.0f) * exp2f(-14.0f);
    }
    if (exp == 31u) {
        return 65000.0f;
    }
    return (1.0f + static_cast<float>(mant) / 64.0f) * exp2f(static_cast<float>(exp) - 15.0f);
}

__device__ __forceinline__ float DecodeF10(uint32_t bits) {
    const uint32_t exp  = (bits >> 5) & 0x1Fu;
    const uint32_t mant = bits & 0x1Fu;
    if (exp == 0u) {
        return (static_cast<float>(mant) / 32.0f) * exp2f(-14.0f);
    }
    if (exp == 31u) {
        return 65000.0f;
    }
    return (1.0f + static_cast<float>(mant) / 32.0f) * exp2f(static_cast<float>(exp) - 15.0f);
}

// Lecture RGB normalisee [0, 1] depuis une cudaTextureObject_t selon le DXGI_FORMAT source
__device__ __forceinline__ float3 SampleColorNormalized(
    cudaTextureObject_t colorTex,
    float u,
    float v,
    uint32_t dxgiFmt,
    uint32_t srcW,
    uint32_t srcH
) {
    // BGRA8 / BGRX8 : inversion R <-> B
    if (dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
        const uchar4 px = tex2D<uchar4>(colorTex, u, v);
        return make_float3(px.z / 255.0f, px.y / 255.0f, px.x / 255.0f);
    }

    // R10G10B10A2_UNORM (packed uint32)
    if (dxgiFmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
        const uint32_t packed = tex2D<uint32_t>(colorTex, u, v);
        return make_float3(
            static_cast<float>(packed & 0x3FFu) / 1023.0f,
            static_cast<float>((packed >> 10) & 0x3FFu) / 1023.0f,
            static_cast<float>((packed >> 20) & 0x3FFu) / 1023.0f
        );
    }

    // R11G11B10_FLOAT (packed uint32)
    if (dxgiFmt == DXGI_FORMAT_R11G11B10_FLOAT) {
        const uint32_t packed = tex2D<uint32_t>(colorTex, u, v);
        return make_float3(
            ClampF(DecodeF11(packed & 0x7FFu), 0.0f, 1.0f),
            ClampF(DecodeF11((packed >> 11) & 0x7FFu), 0.0f, 1.0f),
            ClampF(DecodeF10((packed >> 22) & 0x3FFu), 0.0f, 1.0f)
        );
    }

    // R16G16B16A16_FLOAT (4x half -> ushort4 + __half2float + tone mapping Reinhard simple)
    if (dxgiFmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
        const ushort4 px = tex2D<ushort4>(colorTex, u, v);
        const float r = __half2float(__ushort_as_half(px.x));
        const float g = __half2float(__ushort_as_half(px.y));
        const float b = __half2float(__ushort_as_half(px.z));
        return make_float3(
            ClampF(r / (1.0f + fmaxf(r, 0.0f)), 0.0f, 1.0f),
            ClampF(g / (1.0f + fmaxf(g, 0.0f)), 0.0f, 1.0f),
            ClampF(b / (1.0f + fmaxf(b, 0.0f)), 0.0f, 1.0f)
        );
    }

    // Defaut : R8G8B8A8_UNORM
    const uchar4 px = tex2D<uchar4>(colorTex, u, v);
    (void)srcW;
    (void)srcH;
    return make_float3(px.x / 255.0f, px.y / 255.0f, px.z / 255.0f);
}

__device__ __forceinline__ void WriteColorSurface(
    cudaSurfaceObject_t surf,
    uint32_t x,
    uint32_t y,
    float3 rgb,
    uint32_t dxgiFmt
) {
    rgb.x = ClampF(rgb.x, 0.0f, 1.0f);
    rgb.y = ClampF(rgb.y, 0.0f, 1.0f);
    rgb.z = ClampF(rgb.z, 0.0f, 1.0f);

    if (dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
        const uchar4 out = make_uchar4(
            static_cast<unsigned char>(rgb.z * 255.0f + 0.5f),
            static_cast<unsigned char>(rgb.y * 255.0f + 0.5f),
            static_cast<unsigned char>(rgb.x * 255.0f + 0.5f),
            255u
        );
        surf2Dwrite(out, surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
        return;
    }

    if (dxgiFmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
        const uint32_t r = static_cast<uint32_t>(rgb.x * 1023.0f + 0.5f);
        const uint32_t g = static_cast<uint32_t>(rgb.y * 1023.0f + 0.5f);
        const uint32_t b = static_cast<uint32_t>(rgb.z * 1023.0f + 0.5f);
        const uint32_t packed = (3u << 30) | (b << 20) | (g << 10) | r;
        surf2Dwrite(packed, surf, static_cast<int>(x * sizeof(uint32_t)), static_cast<int>(y));
        return;
    }

    if (dxgiFmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
        const ushort4 out = make_ushort4(
            __half_as_ushort(__float2half(rgb.x)),
            __half_as_ushort(__float2half(rgb.y)),
            __half_as_ushort(__float2half(rgb.z)),
            __half_as_ushort(__float2half(1.0f))
        );
        surf2Dwrite(out, surf, static_cast<int>(x * sizeof(ushort4)), static_cast<int>(y));
        return;
    }

    const uchar4 out = make_uchar4(
        static_cast<unsigned char>(rgb.x * 255.0f + 0.5f),
        static_cast<unsigned char>(rgb.y * 255.0f + 0.5f),
        static_cast<unsigned char>(rgb.z * 255.0f + 0.5f),
        255u
    );
    surf2Dwrite(out, surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
}

__device__ __forceinline__ float LinearizeDepth(float d, int invertedZ, float zNear, float zFar) {
    const float z = invertedZ ? (1.0f - d) : d;
    const float lin = (zNear * zFar) / fmaxf(zFar - z * (zFar - zNear), 1e-5f);
    return ClampF((lin - zNear) / fmaxf(zFar - zNear, 1e-4f), 0.0f, 1.0f);
}

__device__ __forceinline__ float3 SampleNeuralBilinear(
    const __half* __restrict__ tensor,
    uint32_t w,
    uint32_t h,
    float u,
    float v
) {
    const float gx = ClampF(u * static_cast<float>(w) - 0.5f, 0.0f, static_cast<float>(w - 1));
    const float gy = ClampF(v * static_cast<float>(h) - 0.5f, 0.0f, static_cast<float>(h - 1));

    const uint32_t x0 = static_cast<uint32_t>(floorf(gx));
    const uint32_t y0 = static_cast<uint32_t>(floorf(gy));
    const uint32_t x1 = (x0 + 1 < w) ? (x0 + 1) : x0;
    const uint32_t y1 = (y0 + 1 < h) ? (y0 + 1) : y0;

    const float fx = gx - static_cast<float>(x0);
    const float fy = gy - static_cast<float>(y0);
    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    const size_t plane = static_cast<size_t>(w) * h;
    const size_t i00 = static_cast<size_t>(y0) * w + x0;
    const size_t i10 = static_cast<size_t>(y0) * w + x1;
    const size_t i01 = static_cast<size_t>(y1) * w + x0;
    const size_t i11 = static_cast<size_t>(y1) * w + x1;

    float3 out;
    out.x = w00 * __half2float(tensor[i00]) + w10 * __half2float(tensor[i10]) +
            w01 * __half2float(tensor[i01]) + w11 * __half2float(tensor[i11]);
    out.y = w00 * __half2float(tensor[plane + i00]) + w10 * __half2float(tensor[plane + i10]) +
            w01 * __half2float(tensor[plane + i01]) + w11 * __half2float(tensor[plane + i11]);
    out.z = w00 * __half2float(tensor[2 * plane + i00]) + w10 * __half2float(tensor[2 * plane + i10]) +
            w01 * __half2float(tensor[2 * plane + i01]) + w11 * __half2float(tensor[2 * plane + i11]);
    return out;
}

__global__ void PreprocessKernel(
    cudaTextureObject_t colorTex,
    cudaTextureObject_t depthTex,
    __half* __restrict__ outColor,
    __half* __restrict__ outDepthNormal,
    float* __restrict__ outLinearDepth,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t infW,
    uint32_t infH,
    uint32_t dxgiFmt,
    int depthValid,
    int invertedZ,
    float zNear,
    float zFar
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= infW || y >= infH) {
        return;
    }

    const float du = 1.0f / static_cast<float>(infW);
    const float dv = 1.0f / static_cast<float>(infH);
    const float u  = (static_cast<float>(x) + 0.5f) * du;
    const float v  = (static_cast<float>(y) + 0.5f) * dv;

    // 1. Color Buffer -> FP16 NCHW [-1, 1]
    const float3 rgb = SampleColorNormalized(colorTex, u, v, dxgiFmt, srcW, srcH);
    const size_t plane = static_cast<size_t>(infW) * infH;
    const size_t idx   = static_cast<size_t>(y) * infW + x;

    outColor[idx]             = __float2half(rgb.x * 2.0f - 1.0f);
    outColor[plane + idx]     = __float2half(rgb.y * 2.0f - 1.0f);
    outColor[2 * plane + idx] = __float2half(rgb.z * 2.0f - 1.0f);

    // 2. Depth linearise + reconstruction des normales 3D par differences finies (Sobel/centrees)
    float linC = 0.5f;
    float nx = 0.0f, ny = 0.0f, nz = 1.0f;

    if (depthValid && depthTex != 0) {
        const float rawC = tex2D<float>(depthTex, u, v);
        const float rawL = tex2D<float>(depthTex, fmaxf(u - du, 0.0f), v);
        const float rawR = tex2D<float>(depthTex, fminf(u + du, 1.0f), v);
        const float rawU = tex2D<float>(depthTex, u, fmaxf(v - dv, 0.0f));
        const float rawD = tex2D<float>(depthTex, u, fminf(v + dv, 1.0f));

        linC = LinearizeDepth(rawC, invertedZ, zNear, zFar);
        const float linL = LinearizeDepth(rawL, invertedZ, zNear, zFar);
        const float linR = LinearizeDepth(rawR, invertedZ, zNear, zFar);
        const float linU = LinearizeDepth(rawU, invertedZ, zNear, zFar);
        const float linD = LinearizeDepth(rawD, invertedZ, zNear, zFar);

        const float dzdx = (linR - linL) * 0.5f * 64.0f;
        const float dzdy = (linD - linU) * 0.5f * 64.0f;
        const float invLen = rsqrtf(dzdx * dzdx + dzdy * dzdy + 1.0f);
        nx = -dzdx * invLen;
        ny = -dzdy * invLen;
        nz = invLen;
    }

    outLinearDepth[idx]             = linC;
    outDepthNormal[idx]             = __float2half(linC);
    outDepthNormal[plane + idx]     = __float2half(nx);
    outDepthNormal[2 * plane + idx] = __float2half(ny);
    outDepthNormal[3 * plane + idx] = __float2half(nz);
}

// Passe 1 : Stabilisation temporelle a resolution d'inférence avec Neighborhood Clamping 3x3 + rejet Z
__global__ void TemporalStabilizeKernel(
    const __half* __restrict__ rawNeural,
    const __half* __restrict__ prevNeural,
    __half* __restrict__ outStabilized,
    const float* __restrict__ currDepth,
    const float* __restrict__ prevDepth,
    uint32_t infW,
    uint32_t infH,
    int resetHistory,
    float temporalAlpha,
    float depthRejectEps
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= infW || y >= infH) {
        return;
    }

    const size_t plane = static_cast<size_t>(infW) * infH;
    const size_t idx   = static_cast<size_t>(y) * infW + x;

    const float3 curr = make_float3(
        __half2float(rawNeural[idx]),
        __half2float(rawNeural[plane + idx]),
        __half2float(rawNeural[2 * plane + idx])
    );

    if (resetHistory) {
        outStabilized[idx]             = __float2half(curr.x);
        outStabilized[plane + idx]     = __float2half(curr.y);
        outStabilized[2 * plane + idx] = __float2half(curr.z);
        return;
    }

    // Boite min/max 3x3 (clamping anti-ghosting sur l'historique neuronal)
    float3 bMin = curr;
    float3 bMax = curr;
    for (int dy = -1; dy <= 1; ++dy) {
        const int sy = min(max(static_cast<int>(y) + dy, 0), static_cast<int>(infH) - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const int sx = min(max(static_cast<int>(x) + dx, 0), static_cast<int>(infW) - 1);
            const size_t sIdx = static_cast<size_t>(sy) * infW + static_cast<size_t>(sx);
            const float sr = __half2float(rawNeural[sIdx]);
            const float sg = __half2float(rawNeural[plane + sIdx]);
            const float sb = __half2float(rawNeural[2 * plane + sIdx]);
            bMin.x = fminf(bMin.x, sr); bMin.y = fminf(bMin.y, sg); bMin.z = fminf(bMin.z, sb);
            bMax.x = fmaxf(bMax.x, sr); bMax.y = fmaxf(bMax.y, sg); bMax.z = fmaxf(bMax.z, sb);
        }
    }

    float3 prev = make_float3(
        ClampF(__half2float(prevNeural[idx]), bMin.x, bMax.x),
        ClampF(__half2float(prevNeural[plane + idx]), bMin.y, bMax.y),
        ClampF(__half2float(prevNeural[2 * plane + idx]), bMin.z, bMax.z)
    );

    // Rejet adaptatif sur discontinuite de profondeur (apparition/disparition d'objets)
    const float zDiff = fabsf(currDepth[idx] - prevDepth[idx]);
    const float zWeight = ClampF(1.0f - zDiff / fmaxf(depthRejectEps, 1e-4f), 0.0f, 1.0f);
    const float alpha = temporalAlpha * zWeight;

    const float3 out = make_float3(
        curr.x * (1.0f - alpha) + prev.x * alpha,
        curr.y * (1.0f - alpha) + prev.y * alpha,
        curr.z * (1.0f - alpha) + prev.z * alpha
    );

    outStabilized[idx]             = __float2half(out.x);
    outStabilized[plane + idx]     = __float2half(out.y);
    outStabilized[2 * plane + idx] = __float2half(out.z);
}

__device__ __forceinline__ float3 ReadOriginalColorSurface(
    cudaSurfaceObject_t surf,
    uint32_t x,
    uint32_t y,
    uint32_t dxgiFmt
) {
    if (dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
        const uchar4 px = surf2Dread<uchar4>(surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
        return make_float3(px.z / 255.0f, px.y / 255.0f, px.x / 255.0f);
    }

    if (dxgiFmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
        const uint32_t packed = surf2Dread<uint32_t>(surf, static_cast<int>(x * sizeof(uint32_t)), static_cast<int>(y));
        return make_float3(
            static_cast<float>(packed & 0x3FFu) / 1023.0f,
            static_cast<float>((packed >> 10) & 0x3FFu) / 1023.0f,
            static_cast<float>((packed >> 20) & 0x3FFu) / 1023.0f
        );
    }

    if (dxgiFmt == DXGI_FORMAT_R11G11B10_FLOAT) {
        const uint32_t packed = surf2Dread<uint32_t>(surf, static_cast<int>(x * sizeof(uint32_t)), static_cast<int>(y));
        return make_float3(
            ClampF(DecodeF11(packed & 0x7FFu), 0.0f, 1.0f),
            ClampF(DecodeF11((packed >> 11) & 0x7FFu), 0.0f, 1.0f),
            ClampF(DecodeF10((packed >> 22) & 0x3FFu), 0.0f, 1.0f)
        );
    }

    if (dxgiFmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
        const ushort4 px = surf2Dread<ushort4>(surf, static_cast<int>(x * sizeof(ushort4)), static_cast<int>(y));
        const float r = __half2float(__ushort_as_half(px.x));
        const float g = __half2float(__ushort_as_half(px.y));
        const float b = __half2float(__ushort_as_half(px.z));
        return make_float3(
            ClampF(r / (1.0f + fmaxf(r, 0.0f)), 0.0f, 1.0f),
            ClampF(g / (1.0f + fmaxf(g, 0.0f)), 0.0f, 1.0f),
            ClampF(b / (1.0f + fmaxf(b, 0.0f)), 0.0f, 1.0f)
        );
    }

    const uchar4 px = surf2Dread<uchar4>(surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
    return make_float3(px.x / 255.0f, px.y / 255.0f, px.z / 255.0f);
}

// Passe 2 : Upscale bilineaire + mixage force photorealisme + ecran scinde avant/apres vers la Surface VRAM
__global__ void ComposeToSurfaceKernel(
    cudaSurfaceObject_t outColorSurface,
    const __half* __restrict__ stabilizedNeural,
    uint32_t dstW,
    uint32_t dstH,
    uint32_t infW,
    uint32_t infH,
    uint32_t dxgiFmt,
    float strength,
    int splitScreen,
    float splitPosition
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dstW || y >= dstH) {
        return;
    }

    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(dstW);
    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(dstH);

    // Lecture coherente in-place sur la surface CUDA (evite tout conflit texture-cache / surface-write)
    const float3 orig = ReadOriginalColorSurface(outColorSurface, x, y, dxgiFmt);

    if (splitScreen) {
        const uint32_t splitX = static_cast<uint32_t>(ClampF(splitPosition, 0.0f, 1.0f) * static_cast<float>(dstW));
        if (x == splitX || x == splitX + 1u) {
            WriteColorSurface(outColorSurface, x, y, make_float3(1.0f, 0.92f, 0.25f), dxgiFmt);
            return;
        }
        if (x < splitX) {
            return; // Cote gauche : image originale intacte
        }
    }

    const float3 neuralNeg1to1 = SampleNeuralBilinear(stabilizedNeural, infW, infH, u, v);
    const float3 neural01 = make_float3(
        ClampF(neuralNeg1to1.x * 0.5f + 0.5f, 0.0f, 1.0f),
        ClampF(neuralNeg1to1.y * 0.5f + 0.5f, 0.0f, 1.0f),
        ClampF(neuralNeg1to1.z * 0.5f + 0.5f, 0.0f, 1.0f)
    );

    const float k = ClampF(strength, 0.0f, 1.0f);
    const float3 finalRgb = make_float3(
        orig.x * (1.0f - k) + neural01.x * k,
        orig.y * (1.0f - k) + neural01.y * k,
        orig.z * (1.0f - k) + neural01.z * k
    );
    WriteColorSurface(outColorSurface, x, y, finalRgb, dxgiFmt);
}

} // namespace

cudaError_t LaunchPreprocessKernel(
    cudaTextureObject_t colorTex,
    cudaTextureObject_t depthTex,
    __half* d_currColor,
    __half* d_depthNormal,
    float* d_currLinearDepth,
    const PreprocessConfig& cfg,
    cudaStream_t stream
) {
    if (colorTex == 0 || d_currColor == nullptr || d_depthNormal == nullptr || d_currLinearDepth == nullptr) {
        return cudaErrorInvalidValue;
    }
    const dim3 block(16, 16);
    const dim3 grid((cfg.infWidth + block.x - 1) / block.x, (cfg.infHeight + block.y - 1) / block.y);
    PreprocessKernel<<<grid, block, 0, stream>>>(
        colorTex, depthTex,
        d_currColor, d_depthNormal, d_currLinearDepth,
        cfg.srcWidth, cfg.srcHeight,
        cfg.infWidth, cfg.infHeight,
        static_cast<uint32_t>(cfg.colorFormat),
        cfg.depthValid ? 1 : 0,
        cfg.invertedZ ? 1 : 0,
        cfg.zNear, cfg.zFar
    );
    return cudaGetLastError();
}

cudaError_t LaunchTemporalBlendAndComposeKernel(
    cudaTextureObject_t originalColorTex,
    cudaSurfaceObject_t outColorSurface,
    const __half* d_rawNeuralOut,
    const __half* d_prevNeural,
    __half* d_stabilizedOut,
    const float* d_currLinearDepth,
    const float* d_prevLinearDepth,
    const TemporalComposeConfig& cfg,
    cudaStream_t stream
) {
    if (originalColorTex == 0 || outColorSurface == 0 || d_rawNeuralOut == nullptr ||
        d_prevNeural == nullptr || d_stabilizedOut == nullptr) {
        return cudaErrorInvalidValue;
    }

    const dim3 block(16, 16);
    const dim3 infGrid((cfg.infWidth + block.x - 1) / block.x, (cfg.infHeight + block.y - 1) / block.y);
    TemporalStabilizeKernel<<<infGrid, block, 0, stream>>>(
        d_rawNeuralOut, d_prevNeural, d_stabilizedOut,
        d_currLinearDepth, d_prevLinearDepth,
        cfg.infWidth, cfg.infHeight,
        cfg.resetHistory ? 1 : 0,
        cfg.temporalAlpha,
        cfg.depthRejectEps
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        return err;
    }

    (void)originalColorTex;
    const dim3 dstGrid((cfg.dstWidth + block.x - 1) / block.x, (cfg.dstHeight + block.y - 1) / block.y);
    ComposeToSurfaceKernel<<<dstGrid, block, 0, stream>>>(
        outColorSurface,
        d_stabilizedOut,
        cfg.dstWidth, cfg.dstHeight,
        cfg.infWidth, cfg.infHeight,
        static_cast<uint32_t>(cfg.colorFormat),
        cfg.strength,
        cfg.splitScreen ? 1 : 0,
        cfg.splitPosition
    );
    return cudaGetLastError();
}

cudaError_t LaunchUpdateTemporalHistory(
    const __half* d_stabilizedOut,
    __half* d_prevNeural,
    const float* d_currLinearDepth,
    float* d_prevLinearDepth,
    uint32_t infWidth,
    uint32_t infHeight,
    cudaStream_t stream
) {
    const size_t pixels = static_cast<size_t>(infWidth) * infHeight;
    cudaError_t err = cudaMemcpyAsync(d_prevNeural, d_stabilizedOut, pixels * 3 * sizeof(__half), cudaMemcpyDeviceToDevice, stream);
    if (err != cudaSuccess) {
        return err;
    }
    return cudaMemcpyAsync(d_prevLinearDepth, d_currLinearDepth, pixels * sizeof(float), cudaMemcpyDeviceToDevice, stream);
}

} // namespace neural::rt

#include "OpticalFlowEngine.hpp"

#include <cuda_fp16.h>
#include <math_functions.h>

namespace neural::fg {

namespace {

__device__ __forceinline__ float ClampF(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ __forceinline__ int ClampI(int v, int lo, int hi) {
    return min(max(v, lo), hi);
}

__device__ __forceinline__ float Luma709(float4 c) {
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

__device__ __forceinline__ float DecodeF11(uint32_t bits) {
    const uint32_t exp  = (bits >> 6) & 0x1Fu;
    const uint32_t mant = bits & 0x3Fu;
    if (exp == 0u) return (static_cast<float>(mant) / 64.0f) * exp2f(-14.0f);
    if (exp == 31u) return 65000.0f;
    return (1.0f + static_cast<float>(mant) / 64.0f) * exp2f(static_cast<float>(exp) - 15.0f);
}

__device__ __forceinline__ float DecodeF10(uint32_t bits) {
    const uint32_t exp  = (bits >> 5) & 0x1Fu;
    const uint32_t mant = bits & 0x1Fu;
    if (exp == 0u) return (static_cast<float>(mant) / 32.0f) * exp2f(-14.0f);
    if (exp == 31u) return 65000.0f;
    return (1.0f + static_cast<float>(mant) / 32.0f) * exp2f(static_cast<float>(exp) - 15.0f);
}

__device__ __forceinline__ uint32_t EncodeF11(float v) {
    v = ClampF(v, 0.0f, 65000.0f);
    if (v <= 1e-6f) return 0u;
    const uint32_t f32 = __float_as_uint(v);
    const int exp32 = static_cast<int>((f32 >> 23) & 0xFFu) - 127 + 15;
    if (exp32 <= 0) return 0u;
    if (exp32 >= 31) return 0x7BFu;
    const uint32_t mant = (f32 >> 17) & 0x3Fu;
    return (static_cast<uint32_t>(exp32) << 6) | mant;
}

__device__ __forceinline__ uint32_t EncodeF10(float v) {
    v = ClampF(v, 0.0f, 65000.0f);
    if (v <= 1e-6f) return 0u;
    const uint32_t f32 = __float_as_uint(v);
    const int exp32 = static_cast<int>((f32 >> 23) & 0xFFu) - 127 + 15;
    if (exp32 <= 0) return 0u;
    if (exp32 >= 31) return 0x3DFu;
    const uint32_t mant = (f32 >> 18) & 0x1Fu;
    return (static_cast<uint32_t>(exp32) << 5) | mant;
}

__device__ __forceinline__ float4 ReadSurfaceRgba(
    cudaSurfaceObject_t surf,
    uint32_t x,
    uint32_t y,
    uint32_t dxgiFmt
) {
    if (dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
        const uchar4 p = surf2Dread<uchar4>(surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
        return make_float4(p.z / 255.0f, p.y / 255.0f, p.x / 255.0f, p.w / 255.0f);
    }
    if (dxgiFmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
        const uint32_t pk = surf2Dread<uint32_t>(surf, static_cast<int>(x * sizeof(uint32_t)), static_cast<int>(y));
        return make_float4(
            static_cast<float>(pk & 0x3FFu) / 1023.0f,
            static_cast<float>((pk >> 10) & 0x3FFu) / 1023.0f,
            static_cast<float>((pk >> 20) & 0x3FFu) / 1023.0f,
            static_cast<float>((pk >> 30) & 0x3u) / 3.0f
        );
    }
    if (dxgiFmt == DXGI_FORMAT_R11G11B10_FLOAT) {
        const uint32_t pk = surf2Dread<uint32_t>(surf, static_cast<int>(x * sizeof(uint32_t)), static_cast<int>(y));
        return make_float4(
            ClampF(DecodeF11(pk & 0x7FFu), 0.0f, 1.0f),
            ClampF(DecodeF11((pk >> 11) & 0x7FFu), 0.0f, 1.0f),
            ClampF(DecodeF10((pk >> 22) & 0x3FFu), 0.0f, 1.0f),
            1.0f
        );
    }
    if (dxgiFmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
        const ushort4 p = surf2Dread<ushort4>(surf, static_cast<int>(x * sizeof(ushort4)), static_cast<int>(y));
        return make_float4(
            __half2float(__ushort_as_half(p.x)),
            __half2float(__ushort_as_half(p.y)),
            __half2float(__ushort_as_half(p.z)),
            __half2float(__ushort_as_half(p.w))
        );
    }
    const uchar4 p = surf2Dread<uchar4>(surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
    return make_float4(p.x / 255.0f, p.y / 255.0f, p.z / 255.0f, p.w / 255.0f);
}

__device__ __forceinline__ void WriteSurfaceRgba(
    cudaSurfaceObject_t surf,
    uint32_t x,
    uint32_t y,
    float4 c,
    uint32_t dxgiFmt
) {
    if (dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8A8_UNORM_SRGB ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM ||
        dxgiFmt == DXGI_FORMAT_B8G8R8X8_UNORM_SRGB) {
        const uchar4 out = make_uchar4(
            static_cast<unsigned char>(ClampF(c.z, 0.0f, 1.0f) * 255.0f + 0.5f),
            static_cast<unsigned char>(ClampF(c.y, 0.0f, 1.0f) * 255.0f + 0.5f),
            static_cast<unsigned char>(ClampF(c.x, 0.0f, 1.0f) * 255.0f + 0.5f),
            255u
        );
        surf2Dwrite(out, surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
        return;
    }
    if (dxgiFmt == DXGI_FORMAT_R10G10B10A2_UNORM) {
        const uint32_t r = static_cast<uint32_t>(ClampF(c.x, 0.0f, 1.0f) * 1023.0f + 0.5f);
        const uint32_t g = static_cast<uint32_t>(ClampF(c.y, 0.0f, 1.0f) * 1023.0f + 0.5f);
        const uint32_t b = static_cast<uint32_t>(ClampF(c.z, 0.0f, 1.0f) * 1023.0f + 0.5f);
        const uint32_t pk = (3u << 30) | (b << 20) | (g << 10) | r;
        surf2Dwrite(pk, surf, static_cast<int>(x * sizeof(uint32_t)), static_cast<int>(y));
        return;
    }
    if (dxgiFmt == DXGI_FORMAT_R11G11B10_FLOAT) {
        const uint32_t pk = (EncodeF10(c.z) << 22) | (EncodeF11(c.y) << 11) | EncodeF11(c.x);
        surf2Dwrite(pk, surf, static_cast<int>(x * sizeof(uint32_t)), static_cast<int>(y));
        return;
    }
    if (dxgiFmt == DXGI_FORMAT_R16G16B16A16_FLOAT) {
        const ushort4 out = make_ushort4(
            __half_as_ushort(__float2half(c.x)),
            __half_as_ushort(__float2half(c.y)),
            __half_as_ushort(__float2half(c.z)),
            __half_as_ushort(__float2half(1.0f))
        );
        surf2Dwrite(out, surf, static_cast<int>(x * sizeof(ushort4)), static_cast<int>(y));
        return;
    }
    const uchar4 out = make_uchar4(
        static_cast<unsigned char>(ClampF(c.x, 0.0f, 1.0f) * 255.0f + 0.5f),
        static_cast<unsigned char>(ClampF(c.y, 0.0f, 1.0f) * 255.0f + 0.5f),
        static_cast<unsigned char>(ClampF(c.z, 0.0f, 1.0f) * 255.0f + 0.5f),
        255u
    );
    surf2Dwrite(out, surf, static_cast<int>(x * sizeof(uchar4)), static_cast<int>(y));
}

__device__ __forceinline__ float4 SampleBilinearFloat4(
    const float4* __restrict__ img,
    uint32_t w,
    uint32_t h,
    float x,
    float y
) {
    x = ClampF(x, 0.0f, static_cast<float>(w - 1));
    y = ClampF(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = min(x0 + 1, static_cast<int>(w) - 1);
    const int y1 = min(y0 + 1, static_cast<int>(h) - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    const float4 c00 = img[static_cast<size_t>(y0) * w + x0];
    const float4 c10 = img[static_cast<size_t>(y0) * w + x1];
    const float4 c01 = img[static_cast<size_t>(y1) * w + x0];
    const float4 c11 = img[static_cast<size_t>(y1) * w + x1];

    const float w00 = (1.0f - fx) * (1.0f - fy);
    const float w10 = fx * (1.0f - fy);
    const float w01 = (1.0f - fx) * fy;
    const float w11 = fx * fy;

    return make_float4(
        w00 * c00.x + w10 * c10.x + w01 * c01.x + w11 * c11.x,
        w00 * c00.y + w10 * c10.y + w01 * c01.y + w11 * c11.y,
        w00 * c00.z + w10 * c10.z + w01 * c01.z + w11 * c11.z,
        1.0f
    );
}

__device__ __forceinline__ float SampleBilinearFloat(
    const float* __restrict__ img,
    uint32_t w,
    uint32_t h,
    float x,
    float y
) {
    x = ClampF(x, 0.0f, static_cast<float>(w - 1));
    y = ClampF(y, 0.0f, static_cast<float>(h - 1));
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const int x1 = min(x0 + 1, static_cast<int>(w) - 1);
    const int y1 = min(y0 + 1, static_cast<int>(h) - 1);
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);
    return (1.0f - fx) * (1.0f - fy) * img[static_cast<size_t>(y0) * w + x0] +
           fx * (1.0f - fy)          * img[static_cast<size_t>(y0) * w + x1] +
           (1.0f - fx) * fy          * img[static_cast<size_t>(y1) * w + x0] +
           fx * fy                   * img[static_cast<size_t>(y1) * w + x1];
}

__device__ __forceinline__ float Median9(float v[9]) {
    #pragma unroll
    for (int i = 0; i < 9; ++i) {
        #pragma unroll
        for (int j = i + 1; j < 9; ++j) {
            if (v[j] < v[i]) {
                const float tmp = v[i];
                v[i] = v[j];
                v[j] = tmp;
            }
        }
    }
    return v[4];
}

__device__ __forceinline__ float3 ToLinearApprox(float4 c) {
    return make_float3(
        powf(fmaxf(c.x, 1e-6f), 2.2f),
        powf(fmaxf(c.y, 1e-6f), 2.2f),
        powf(fmaxf(c.z, 1e-6f), 2.2f)
    );
}

__device__ __forceinline__ float3 ToDisplayApprox(float3 c) {
    constexpr float kInvGamma = 1.0f / 2.2f;
    return make_float3(
        (c.x > 1e-7f) ? powf(c.x, kInvGamma) : 0.0f,
        (c.y > 1e-7f) ? powf(c.y, kInvGamma) : 0.0f,
        (c.z > 1e-7f) ? powf(c.z, kInvGamma) : 0.0f
    );
}

__device__ __forceinline__ float ToneMapAcesDisplay(float x) {
    x = fmaxf(x, 0.0f);
    const float v = x * 0.60f;
    const float mapped = (v * (2.51f * v + 0.03f)) / (v * (2.43f * v + 0.59f) + 0.14f);
    // Valeur de normalisation exacte pour v = 0.60 (conserve les blancs purs)
    constexpr float w = 0.60f;
    constexpr float whiteNorm = (w * (2.51f * w + 0.03f)) / (w * (2.43f * w + 0.59f) + 0.14f);
    return ClampF(mapped / whiteNorm, 0.0f, 1.0f);
}

__device__ __forceinline__ float ToneMapAgxSoft(float x) {
    x = fmaxf(x, 0.0f);
    const float t = x / (x + 0.55f);
    const float curved = t * t * (3.0f - 2.0f * t);
    constexpr float tW = 1.0f / 1.55f;
    constexpr float whiteNorm = tW * tW * (3.0f - 2.0f * tW);
    return ClampF(curved / whiteNorm, 0.0f, 1.0f);
}

__device__ __forceinline__ float ComputeSsaoFactor(
    const float* __restrict__ depthHalf,
    uint32_t halfW,
    uint32_t halfH,
    float hx,
    float hy,
    float strength
) {
    if (depthHalf == nullptr || strength <= 0.001f) {
        return 1.0f;
    }

    const float centerZ = SampleBilinearFloat(depthHalf, halfW, halfH, hx, hy);
    // Ignore le ciel / fond infini ou les plans invalides
    if (centerZ >= 0.9995f || centerZ <= 0.0001f) {
        return 1.0f;
    }

    // 8 points de Poisson en demi-resolution pour des ombres de contact nettes et rapides
    constexpr float kDirs[8][2] = {
        {  0.95f,  0.12f },
        { -0.92f, -0.18f },
        {  0.14f,  0.96f },
        { -0.19f, -0.93f },
        {  0.68f,  0.68f },
        { -0.66f,  0.69f },
        {  0.71f, -0.64f },
        { -0.69f, -0.67f }
    };

    const float radius = ClampF(6.5f - centerZ * 3.0f, 2.5f, 7.0f);
    const float bias   = 0.0008f + (1.0f - centerZ) * 0.0035f;
    const float maxRng = 0.015f + (1.0f - centerZ) * 0.085f;

    float occ = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float r = (i & 1) ? radius : (radius * 0.55f);
        const float sz = SampleBilinearFloat(depthHalf, halfW, halfH, hx + kDirs[i][0] * r, hy + kDirs[i][1] * r);
        const float delta = centerZ - sz;
        if (delta > bias) {
            // Rejette les silhouettes tres eloignees pour eviter tout halo noir
            const float rangeFade = ClampF(1.0f - (delta / maxRng), 0.0f, 1.0f);
            const float contrib = ClampF((delta - bias) / (maxRng * 0.45f), 0.0f, 1.0f);
            occ += contrib * rangeFade;
        }
    }
    occ = ClampF((occ / 8.0f) * 2.4f * strength, 0.0f, 0.78f);
    return 1.0f - occ;
}

__global__ void VisualEnhanceKernel(
    const float4* __restrict__ rawColor,
    const float* __restrict__ depthHalf,
    float4* __restrict__ dstColor,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    int depthValid,
    float enhanceStrength,
    uint32_t toneMapper,
    float exposureEv,
    float contrast,
    float vibrance,
    float bloomStrength,
    float clarityStrength,
    float ssaoStrength,
    int splitScreen,
    float splitPosition,
    uint32_t debugView
) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= static_cast<int>(width) || y >= static_cast<int>(height)) return;

    const size_t idx = static_cast<size_t>(y) * width + static_cast<size_t>(x);
    const float4 orig = rawColor[idx];

    if (splitScreen != 0) {
        const int splitPx = static_cast<int>(ClampF(splitPosition, 0.05f, 0.95f) * static_cast<float>(width));
        if (x < splitPx - 1) {
            dstColor[idx] = orig;
            return;
        }
        if (abs(x - splitPx) <= 1) {
            dstColor[idx] = make_float4(0.32f, 0.78f, 1.0f, 1.0f);
            return;
        }
    }

    const float hx = static_cast<float>(x) * 0.5f;
    const float hy = static_cast<float>(y) * 0.5f;

    // Mode inspection 1 : visualisation Z-Buffer lisible
    if (debugView == 1u) {
        if (depthValid != 0 && depthHalf != nullptr) {
            const float z = ClampF(SampleBilinearFloat(depthHalf, halfW, halfH, hx, hy), 0.0f, 1.0f);
            const float vis = ClampF(powf(fmaxf(1.0f - z, 0.0f), 0.25f), 0.0f, 1.0f);
            dstColor[idx] = make_float4(vis, vis, vis, 1.0f);
        } else {
            // Pas de Z-Buffer capture : affichage rouge sombre explicite
            dstColor[idx] = make_float4(0.28f, 0.06f, 0.06f, 1.0f);
        }
        return;
    }

    // Calcul SSAO reel si profondeur active
    const float ao = (depthValid != 0 && ssaoStrength > 0.001f)
        ? ComputeSsaoFactor(depthHalf, halfW, halfH, hx, hy, ssaoStrength)
        : 1.0f;

    // Mode inspection 2 : carte d'occlusion ambiante SSAO
    if (debugView == 2u) {
        if (depthValid != 0 && depthHalf != nullptr) {
            dstColor[idx] = make_float4(ao, ao, ao, 1.0f);
        } else {
            dstColor[idx] = make_float4(0.28f, 0.06f, 0.06f, 1.0f);
        }
        return;
    }

    const float strength = ClampF(enhanceStrength, 0.0f, 1.0f);
    if (strength <= 0.001f) {
        dstColor[idx] = orig;
        return;
    }

    const int maxW = static_cast<int>(width) - 1;
    const int maxH = static_cast<int>(height) - 1;

    float3 work = make_float3(orig.x, orig.y, orig.z);

    // 1. Clarte / micro-contraste local (8 taps rapides en 2 anneaux, anti-halo)
    if (clarityStrength > 0.001f) {
        constexpr int kClrOff[8][2] = {
            {  2,  0 }, { -2,  0 }, {  0,  2 }, {  0, -2 },
            {  4,  4 }, { -4,  4 }, {  4, -4 }, { -4, -4 }
        };
        float3 blur = make_float3(0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sx = ClampI(x + kClrOff[i][0], 0, maxW);
            const int sy = ClampI(y + kClrOff[i][1], 0, maxH);
            const float4 s = rawColor[static_cast<size_t>(sy) * width + static_cast<size_t>(sx)];
            blur.x += s.x;
            blur.y += s.y;
            blur.z += s.z;
        }
        blur.x *= 0.125f;
        blur.y *= 0.125f;
        blur.z *= 0.125f;

        const float gain = clarityStrength * 1.15f;
        work.x = ClampF(work.x + ClampF(work.x - blur.x, -0.22f, 0.22f) * gain, 0.0f, 1.0f);
        work.y = ClampF(work.y + ClampF(work.y - blur.y, -0.22f, 0.22f) * gain, 0.0f, 1.0f);
        work.z = ClampF(work.z + ClampF(work.z - blur.z, -0.22f, 0.22f) * gain, 0.0f, 1.0f);
    }

    // Conversion lineaire pour exposition, bloom, SSAO et tone mapping physiquement propres
    float3 lin = ToLinearApprox(make_float4(work.x, work.y, work.z, 1.0f));

    // 2. Application des ombres de contact SSAO (Z-Buffer)
    lin.x *= ao;
    lin.y *= ao;
    lin.z *= ao;

    // 3. Bloom doux sur hautes lumieres (8 taps radiaux)
    if (bloomStrength > 0.001f) {
        constexpr int kBlmOff[8][2] = {
            {   7,   0 }, {  -7,   0 }, {   0,   7 }, {   0,  -7 },
            {  13,  13 }, { -13,  13 }, {  13, -13 }, { -13, -13 }
        };
        float3 bSum = make_float3(0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int sx = ClampI(x + kBlmOff[i][0], 0, maxW);
            const int sy = ClampI(y + kBlmOff[i][1], 0, maxH);
            const float4 s = rawColor[static_cast<size_t>(sy) * width + static_cast<size_t>(sx)];
            const float l = Luma709(s);
            const float t = ClampF((l - 0.65f) / 0.35f, 0.0f, 1.0f);
            const float w = t * t;
            if (w > 0.0001f) {
                const float3 sl = ToLinearApprox(s);
                bSum.x += sl.x * w;
                bSum.y += sl.y * w;
                bSum.z += sl.z * w;
            }
        }
        const float bScale = (bloomStrength * 0.55f) / 8.0f;
        lin.x += bSum.x * bScale;
        lin.y += bSum.y * bScale;
        lin.z += bSum.z * bScale;
    }

    // 4. Exposition (EV)
    const float expMult = exp2f(ClampF(exposureEv, -1.5f, 1.5f));
    lin.x *= expMult;
    lin.y *= expMult;
    lin.z *= expMult;

    // 5. Tone Mapping selectable (0=Neutre, 1=ACES Filmic, 2=AgX Doux)
    if (toneMapper == 1u) {
        lin.x = ToneMapAcesDisplay(lin.x);
        lin.y = ToneMapAcesDisplay(lin.y);
        lin.z = ToneMapAcesDisplay(lin.z);
    } else if (toneMapper == 2u) {
        lin.x = ToneMapAgxSoft(lin.x);
        lin.y = ToneMapAgxSoft(lin.y);
        lin.z = ToneMapAgxSoft(lin.z);
    } else {
        lin.x = ClampF(lin.x, 0.0f, 1.0f);
        lin.y = ClampF(lin.y, 0.0f, 1.0f);
        lin.z = ClampF(lin.z, 0.0f, 1.0f);
    }

    // Retour en espace d'affichage sRGB pour contraste et vibrance perceptuels
    float3 out = ToDisplayApprox(lin);

    // 6. Contraste autour du gris moyen
    const float ctr = ClampF(contrast, 0.5f, 1.8f);
    out.x = ClampF((out.x - 0.5f) * ctr + 0.5f, 0.0f, 1.0f);
    out.y = ClampF((out.y - 0.5f) * ctr + 0.5f, 0.0f, 1.0f);
    out.z = ClampF((out.z - 0.5f) * ctr + 0.5f, 0.0f, 1.0f);

    // 7. Vibrance perceptuelle (renforce surtout les tons ternes sans saturer les peaux)
    const float vib = ClampF(vibrance, -1.0f, 1.0f);
    if (fabsf(vib) > 0.001f) {
        const float maxC = fmaxf(out.x, fmaxf(out.y, out.z));
        const float minC = fminf(out.x, fminf(out.y, out.z));
        const float sat  = maxC - minC;
        const float lum  = 0.2126f * out.x + 0.7152f * out.y + 0.0722f * out.z;
        const float amt  = vib * (1.0f - sat * 0.75f);
        out.x = ClampF(lum + (out.x - lum) * (1.0f + amt), 0.0f, 1.0f);
        out.y = ClampF(lum + (out.y - lum) * (1.0f + amt), 0.0f, 1.0f);
        out.z = ClampF(lum + (out.z - lum) * (1.0f + amt), 0.0f, 1.0f);
    }

    // 8. Melange global (Intensite 0% - 100%)
    dstColor[idx] = make_float4(
        orig.x + (out.x - orig.x) * strength,
        orig.y + (out.y - orig.y) * strength,
        orig.z + (out.z - orig.z) * strength,
        1.0f
    );
}

__global__ void ReadColorKernel(
    cudaSurfaceObject_t srcSurf,
    float4* __restrict__ dstColor,
    uint32_t width,
    uint32_t height,
    uint32_t dxgiFmt
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    dstColor[static_cast<size_t>(y) * width + x] = ReadSurfaceRgba(srcSurf, x, y, dxgiFmt);
}

__global__ void DownsampleLumaKernel(
    const float4* __restrict__ srcColor,
    float* __restrict__ dstHalf,
    uint32_t srcW,
    uint32_t srcH,
    uint32_t halfW,
    uint32_t halfH
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= halfW || y >= halfH) return;

    const uint32_t x0 = min(x * 2u, srcW - 1u);
    const uint32_t y0 = min(y * 2u, srcH - 1u);
    const uint32_t x1 = min(x0 + 1u, srcW - 1u);
    const uint32_t y1 = min(y0 + 1u, srcH - 1u);

    const float l =
        Luma709(srcColor[static_cast<size_t>(y0) * srcW + x0]) +
        Luma709(srcColor[static_cast<size_t>(y0) * srcW + x1]) +
        Luma709(srcColor[static_cast<size_t>(y1) * srcW + x0]) +
        Luma709(srcColor[static_cast<size_t>(y1) * srcW + x1]);
    dstHalf[static_cast<size_t>(y) * halfW + x] = l * 0.25f;
}

__global__ void DownsampleLumaQtrKernel(
    const float* __restrict__ srcHalf,
    float* __restrict__ dstQtr,
    uint32_t halfW,
    uint32_t halfH,
    uint32_t qtrW,
    uint32_t qtrH
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= qtrW || y >= qtrH) return;

    const uint32_t x0 = min(x * 2u, halfW - 1u);
    const uint32_t y0 = min(y * 2u, halfH - 1u);
    const uint32_t x1 = min(x0 + 1u, halfW - 1u);
    const uint32_t y1 = min(y0 + 1u, halfH - 1u);

    dstQtr[static_cast<size_t>(y) * qtrW + x] = 0.25f * (
        srcHalf[static_cast<size_t>(y0) * halfW + x0] +
        srcHalf[static_cast<size_t>(y0) * halfW + x1] +
        srcHalf[static_cast<size_t>(y1) * halfW + x0] +
        srcHalf[static_cast<size_t>(y1) * halfW + x1]
    );
}

__global__ void ExtractHalfDepthKernel(
    cudaTextureObject_t depthTex,
    float* __restrict__ outDepthHalf,
    uint32_t halfW,
    uint32_t halfH,
    int invertedZ
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= halfW || y >= halfH) return;
    const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(halfW);
    const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(halfH);
    const float raw = tex2D<float>(depthTex, u, v);
    outDepthHalf[static_cast<size_t>(y) * halfW + x] = invertedZ ? (1.0f - raw) : raw;
}

// Etape 1 Optical Flow : Block matching SAD rapide a resolution 1/4 (rayon +-4 px -> +-16 px plein ecran)
__global__ void CoarseBlockMatchKernel(
    const float* __restrict__ prevQtr,
    const float* __restrict__ currQtr,
    float2* __restrict__ outCoarse,
    uint32_t qtrW,
    uint32_t qtrH
) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= static_cast<int>(qtrW) || y >= static_cast<int>(qtrH)) return;

    const int maxW = static_cast<int>(qtrW) - 1;
    const int maxH = static_cast<int>(qtrH) - 1;

    float bestSad = 1e9f;
    float bestDx  = 0.0f;
    float bestDy  = 0.0f;

    for (int dy = -4; dy <= 4; ++dy) {
        for (int dx = -4; dx <= 4; ++dx) {
            float sad = 0.0f;
            #pragma unroll
            for (int py = -1; py <= 1; ++py) {
                const int cy = ClampI(y + py, 0, maxH);
                const int ry = ClampI(y + dy + py, 0, maxH);
                #pragma unroll
                for (int px = -1; px <= 1; ++px) {
                    const int cx = ClampI(x + px, 0, maxW);
                    const int rx = ClampI(x + dx + px, 0, maxW);
                    sad += fabsf(currQtr[static_cast<size_t>(cy) * qtrW + cx] - prevQtr[static_cast<size_t>(ry) * qtrW + rx]);
                }
            }
            // Legere penalite de regularisation pour favoriser le vecteur nul sur zones uniformes
            sad += 0.004f * (fabsf(static_cast<float>(dx)) + fabsf(static_cast<float>(dy)));
            if (sad < bestSad) {
                bestSad = sad;
                bestDx  = static_cast<float>(dx);
                bestDy  = static_cast<float>(dy);
            }
        }
    }

    outCoarse[static_cast<size_t>(y) * qtrW + x] = make_float2(bestDx, bestDy);
}

// Etape 2 Optical Flow : Raffinement Lucas-Kanade (1/2 res) guide par le vecteur coarse (1/4 res)
__global__ void FineLucasKanadeKernel(
    const float* __restrict__ prevHalf,
    const float* __restrict__ currHalf,
    const float2* __restrict__ coarseQtr,
    float2* __restrict__ outFine,
    uint32_t halfW,
    uint32_t halfH,
    uint32_t qtrW,
    uint32_t qtrH
) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= static_cast<int>(halfW) || y >= static_cast<int>(halfH)) return;

    const int qx = ClampI(x / 2, 0, static_cast<int>(qtrW) - 1);
    const int qy = ClampI(y / 2, 0, static_cast<int>(qtrH) - 1);
    const float2 initMv = coarseQtr[static_cast<size_t>(qy) * qtrW + qx];
    // Conversion coordonnees 1/4 -> 1/2
    const float baseDx = initMv.x * 2.0f;
    const float baseDy = initMv.y * 2.0f;

    float sxx = 0.0f, syy = 0.0f, sxy = 0.0f, sxt = 0.0f, syt = 0.0f;
    const int maxW = static_cast<int>(halfW) - 1;
    const int maxH = static_cast<int>(halfH) - 1;

    #pragma unroll
    for (int wy = -1; wy <= 1; ++wy) {
        const int cy = ClampI(y + wy, 0, maxH);
        const int cyU = ClampI(cy - 1, 0, maxH);
        const int cyD = ClampI(cy + 1, 0, maxH);
        #pragma unroll
        for (int wx = -1; wx <= 1; ++wx) {
            const int cx = ClampI(x + wx, 0, maxW);
            const int cxL = ClampI(cx - 1, 0, maxW);
            const int cxR = ClampI(cx + 1, 0, maxW);

            const float currC = currHalf[static_cast<size_t>(cy) * halfW + cx];
            const float prevW = SampleBilinearFloat(prevHalf, halfW, halfH, static_cast<float>(cx) + baseDx, static_cast<float>(cy) + baseDy);

            const float ix = 0.5f * (currHalf[static_cast<size_t>(cy) * halfW + cxR] - currHalf[static_cast<size_t>(cy) * halfW + cxL]);
            const float iy = 0.5f * (currHalf[static_cast<size_t>(cyD) * halfW + cx] - currHalf[static_cast<size_t>(cyU) * halfW + cx]);
            const float it = currC - prevW;

            sxx += ix * ix;
            syy += iy * iy;
            sxy += ix * iy;
            sxt += ix * it;
            syt += iy * it;
        }
    }

    // Regularisation Tikhonov pour eviter l'inversion singuliere dans les zones plates
    const float reg = 0.015f;
    sxx += reg;
    syy += reg;
    const float det = sxx * syy - sxy * sxy;

    float refDx = 0.0f;
    float refDy = 0.0f;
    if (det > 1e-4f) {
        refDx = ClampF((-syy * sxt + sxy * syt) / det, -2.5f, 2.5f);
        refDy = ClampF(( sxy * sxt - sxx * syt) / det, -2.5f, 2.5f);
    }

    // Vecteur final exprime en pixels pleins (resolution native = 2x half-res)
    outFine[static_cast<size_t>(y) * halfW + x] = make_float2(
        ClampF((baseDx + refDx) * 2.0f, -48.0f, 48.0f),
        ClampF((baseDy + refDy) * 2.0f, -48.0f, 48.0f)
    );
}

__global__ void FilterFlowMedian3x3Kernel(
    const float2* __restrict__ rawFlow,
    float2* __restrict__ cleanFlow,
    uint32_t halfW,
    uint32_t halfH
) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= static_cast<int>(halfW) || y >= static_cast<int>(halfH)) return;

    float xs[9];
    float ys[9];
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        const int sy = ClampI(y + dy, 0, static_cast<int>(halfH) - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            const int sx = ClampI(x + dx, 0, static_cast<int>(halfW) - 1);
            const float2 mv = rawFlow[static_cast<size_t>(sy) * halfW + sx];
            xs[k] = mv.x;
            ys[k] = mv.y;
            ++k;
        }
    }
    cleanFlow[static_cast<size_t>(y) * halfW + x] = make_float2(Median9(xs), Median9(ys));
}

// Robust Contrast-Adaptive Sharpening (RCAS) inspire FSR pour un piqué 1440p/4K net sans halo
__global__ void RcasSharpenKernel(
    const float4* __restrict__ srcColor,
    float4* __restrict__ dstColor,
    uint32_t width,
    uint32_t height,
    float sharpness,
    int splitScreen,
    float splitPosition
) {
    const int x = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    const int y = static_cast<int>(blockIdx.y * blockDim.y + threadIdx.y);
    if (x >= static_cast<int>(width) || y >= static_cast<int>(height)) return;

    const float4 c = srcColor[static_cast<size_t>(y) * width + x];
    if (splitScreen != 0) {
        const int splitPx = static_cast<int>(ClampF(splitPosition, 0.05f, 0.95f) * static_cast<float>(width));
        if (x <= splitPx + 1) {
            dstColor[static_cast<size_t>(y) * width + x] = c;
            return;
        }
    }
    if (sharpness <= 0.001f) {
        dstColor[static_cast<size_t>(y) * width + x] = c;
        return;
    }

    const int maxW = static_cast<int>(width) - 1;
    const int maxH = static_cast<int>(height) - 1;
    const float4 n = srcColor[static_cast<size_t>(ClampI(y - 1, 0, maxH)) * width + x];
    const float4 s = srcColor[static_cast<size_t>(ClampI(y + 1, 0, maxH)) * width + x];
    const float4 w = srcColor[static_cast<size_t>(y) * width + ClampI(x - 1, 0, maxW)];
    const float4 e = srcColor[static_cast<size_t>(y) * width + ClampI(x + 1, 0, maxW)];

    const float minR = fminf(fminf(n.x, s.x), fminf(w.x, e.x));
    const float minG = fminf(fminf(n.y, s.y), fminf(w.y, e.y));
    const float minB = fminf(fminf(n.z, s.z), fminf(w.z, e.z));
    const float maxR = fmaxf(fmaxf(n.x, s.x), fmaxf(w.x, e.x));
    const float maxG = fmaxf(fmaxf(n.y, s.y), fmaxf(w.y, e.y));
    const float maxB = fmaxf(fmaxf(n.z, s.z), fmaxf(w.z, e.z));

    const float limR = fminf(minR, 1.0f - maxR) / fmaxf(maxR, 1e-4f);
    const float limG = fminf(minG, 1.0f - maxG) / fmaxf(maxG, 1e-4f);
    const float limB = fminf(minB, 1.0f - maxB) / fmaxf(maxB, 1e-4f);
    const float lobe = -ClampF(fminf(limR, fminf(limG, limB)), 0.0f, 0.25f) * ClampF(sharpness, 0.0f, 1.0f) * 0.85f;
    const float invNorm = 1.0f / (1.0f + 4.0f * lobe);

    float4 out;
    out.x = ClampF((c.x + lobe * (n.x + s.x + w.x + e.x)) * invNorm, 0.0f, 1.0f);
    out.y = ClampF((c.y + lobe * (n.y + s.y + w.y + e.y)) * invNorm, 0.0f, 1.0f);
    out.z = ClampF((c.z + lobe * (n.z + s.z + w.z + e.z)) * invNorm, 0.0f, 1.0f);
    out.w = 1.0f;
    dstColor[static_cast<size_t>(y) * width + x] = out;
}

// Synthese bidirectionnelle de la frame intermediaire (t = 0.5) avec rejet de desocclusion photometrique & profondeur
__global__ void BidirectionalInterpolateKernel(
    const float4* __restrict__ prevColor,
    const float4* __restrict__ currColor,
    const float2* __restrict__ flowHalf,
    const float* __restrict__ depthPrevHalf,
    const float* __restrict__ depthCurrHalf,
    float4* __restrict__ outInterm,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    int depthValid
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float hx = static_cast<float>(x) * 0.5f;
    const float hy = static_cast<float>(y) * 0.5f;
    const int ix = ClampI(static_cast<int>(hx), 0, static_cast<int>(halfW) - 1);
    const int iy = ClampI(static_cast<int>(hy), 0, static_cast<int>(halfH) - 1);

    const float2 mv = flowHalf[static_cast<size_t>(iy) * halfW + ix];
    const float halfMvX = mv.x * 0.5f;
    const float halfMvY = mv.y * 0.5f;

    const float4 warpPrev = SampleBilinearFloat4(prevColor, width, height, static_cast<float>(x) + halfMvX, static_cast<float>(y) + halfMvY);
    const float4 warpCurr = SampleBilinearFloat4(currColor, width, height, static_cast<float>(x) - halfMvX, static_cast<float>(y) - halfMvY);

    // Coherence photometrique (penalise les zones de fortes divergences / artefacts d'occlusion)
    const float photoErr = fabsf(Luma709(warpPrev) - Luma709(warpCurr));
    const float mvMag    = sqrtf(mv.x * mv.x + mv.y * mv.y);
    float wCurr = 0.5f;

    if (depthValid && depthPrevHalf != nullptr && depthCurrHalf != nullptr) {
        const float zPrev = SampleBilinearFloat(depthPrevHalf, halfW, halfH, hx + halfMvX * 0.5f, hy + halfMvY * 0.5f);
        const float zCurr = SampleBilinearFloat(depthCurrHalf, halfW, halfH, hx - halfMvX * 0.5f, hy - halfMvY * 0.5f);
        const float zDiff = fabsf(zCurr - zPrev);
        if (zDiff > 0.06f) {
            // Priorise la surface la plus proche (evite le dedoublement du fond derriere un objet mobile)
            wCurr = (zCurr < zPrev) ? 0.85f : 0.15f;
        }
    }

    // Repli progressif vers la frame courante si mouvement extreme / coupure de scene
    if (photoErr > 0.25f || mvMag > 40.0f) {
        const float fallback = ClampF((photoErr - 0.25f) * 3.0f, 0.0f, 0.85f);
        wCurr = wCurr * (1.0f - fallback) + fallback;
    }

    const float wPrev = 1.0f - wCurr;
    outInterm[static_cast<size_t>(y) * width + x] = make_float4(
        warpPrev.x * wPrev + warpCurr.x * wCurr,
        warpPrev.y * wPrev + warpCurr.y * wCurr,
        warpPrev.z * wPrev + warpCurr.z * wCurr,
        1.0f
    );
}

__global__ void WriteColorSurfaceKernel(
    const float4* __restrict__ srcColor,
    cudaSurfaceObject_t dstSurf,
    uint32_t width,
    uint32_t height,
    uint32_t dxgiFmt
) {
    const uint32_t x = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    WriteSurfaceRgba(dstSurf, x, y, srcColor[static_cast<size_t>(y) * width + x], dxgiFmt);
}

} // namespace

cudaError_t LaunchReadColorToBuffer(
    cudaSurfaceObject_t srcSurface,
    float4* d_dstColor,
    uint32_t width,
    uint32_t height,
    uint32_t dxgiFmt,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    ReadColorKernel<<<dim3((width + 15) / 16, (height + 15) / 16), block, 0, stream>>>(
        srcSurface, d_dstColor, width, height, dxgiFmt
    );
    return cudaGetLastError();
}

cudaError_t LaunchBuildLumaPyramid(
    const float4* d_srcColor,
    float* d_lumaHalf,
    float* d_lumaQtr,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    uint32_t qtrW,
    uint32_t qtrH,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    DownsampleLumaKernel<<<dim3((halfW + 15) / 16, (halfH + 15) / 16), block, 0, stream>>>(
        d_srcColor, d_lumaHalf, width, height, halfW, halfH
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    DownsampleLumaQtrKernel<<<dim3((qtrW + 15) / 16, (qtrH + 15) / 16), block, 0, stream>>>(
        d_lumaHalf, d_lumaQtr, halfW, halfH, qtrW, qtrH
    );
    return cudaGetLastError();
}

cudaError_t LaunchReadColorAndLumaPyramid(
    cudaSurfaceObject_t srcSurface,
    float4* d_currColor,
    float* d_lumaHalf,
    float* d_lumaQtr,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    uint32_t qtrW,
    uint32_t qtrH,
    uint32_t dxgiFmt,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    ReadColorKernel<<<dim3((width + 15) / 16, (height + 15) / 16), block, 0, stream>>>(srcSurface, d_currColor, width, height, dxgiFmt);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    DownsampleLumaKernel<<<dim3((halfW + 15) / 16, (halfH + 15) / 16), block, 0, stream>>>(d_currColor, d_lumaHalf, width, height, halfW, halfH);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    DownsampleLumaQtrKernel<<<dim3((qtrW + 15) / 16, (qtrH + 15) / 16), block, 0, stream>>>(d_lumaHalf, d_lumaQtr, halfW, halfH, qtrW, qtrH);
    return cudaGetLastError();
}

cudaError_t LaunchExtractHalfDepth(
    cudaTextureObject_t depthTex,
    float* d_depthHalf,
    uint32_t halfW,
    uint32_t halfH,
    bool invertedZ,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    ExtractHalfDepthKernel<<<dim3((halfW + 15) / 16, (halfH + 15) / 16), block, 0, stream>>>(
        depthTex, d_depthHalf, halfW, halfH, invertedZ ? 1 : 0
    );
    return cudaGetLastError();
}

cudaError_t LaunchVisualEnhance(
    const float4* d_rawColor,
    const float* d_depthHalf,
    float4* d_outColor,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    bool depthValid,
    float enhanceStrength,
    uint32_t toneMapper,
    float exposureEv,
    float contrast,
    float vibrance,
    float bloomStrength,
    float clarityStrength,
    float ssaoStrength,
    bool splitScreen,
    float splitPosition,
    uint32_t debugView,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    VisualEnhanceKernel<<<dim3((width + 15) / 16, (height + 15) / 16), block, 0, stream>>>(
        d_rawColor, d_depthHalf, d_outColor,
        width, height, halfW, halfH,
        depthValid ? 1 : 0,
        enhanceStrength, toneMapper,
        exposureEv, contrast, vibrance,
        bloomStrength, clarityStrength, ssaoStrength,
        splitScreen ? 1 : 0, splitPosition, debugView
    );
    return cudaGetLastError();
}

cudaError_t LaunchHierarchicalOpticalFlow(
    const float* d_lumaPrevQtr,
    const float* d_lumaCurrQtr,
    const float* d_lumaPrevHalf,
    const float* d_lumaCurrHalf,
    float2* d_flowCoarse,
    float2* d_flowFineRaw,
    float2* d_flowFineClean,
    uint32_t qtrW,
    uint32_t qtrH,
    uint32_t halfW,
    uint32_t halfH,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    CoarseBlockMatchKernel<<<dim3((qtrW + 15) / 16, (qtrH + 15) / 16), block, 0, stream>>>(
        d_lumaPrevQtr, d_lumaCurrQtr, d_flowCoarse, qtrW, qtrH
    );
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    FineLucasKanadeKernel<<<dim3((halfW + 15) / 16, (halfH + 15) / 16), block, 0, stream>>>(
        d_lumaPrevHalf, d_lumaCurrHalf, d_flowCoarse, d_flowFineRaw, halfW, halfH, qtrW, qtrH
    );
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    FilterFlowMedian3x3Kernel<<<dim3((halfW + 15) / 16, (halfH + 15) / 16), block, 0, stream>>>(
        d_flowFineRaw, d_flowFineClean, halfW, halfH
    );
    return cudaGetLastError();
}

cudaError_t LaunchRcasSharpen(
    const float4* d_srcColor,
    float4* d_dstColor,
    uint32_t width,
    uint32_t height,
    float sharpness,
    bool splitScreen,
    float splitPosition,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    RcasSharpenKernel<<<dim3((width + 15) / 16, (height + 15) / 16), block, 0, stream>>>(
        d_srcColor, d_dstColor, width, height, sharpness, splitScreen ? 1 : 0, splitPosition
    );
    return cudaGetLastError();
}

cudaError_t LaunchBidirectionalInterpolate(
    const float4* d_prevColor,
    const float4* d_currColor,
    const float2* d_flowHalf,
    const float* d_depthPrevHalf,
    const float* d_depthCurrHalf,
    float4* d_outIntermediate,
    uint32_t width,
    uint32_t height,
    uint32_t halfW,
    uint32_t halfH,
    bool depthValid,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    BidirectionalInterpolateKernel<<<dim3((width + 15) / 16, (height + 15) / 16), block, 0, stream>>>(
        d_prevColor, d_currColor, d_flowHalf, d_depthPrevHalf, d_depthCurrHalf,
        d_outIntermediate, width, height, halfW, halfH, depthValid ? 1 : 0
    );
    return cudaGetLastError();
}

cudaError_t LaunchWriteRgbaBufferToSurface(
    const float4* d_srcColor,
    cudaSurfaceObject_t dstSurface,
    uint32_t width,
    uint32_t height,
    uint32_t dxgiFmt,
    cudaStream_t stream
) {
    const dim3 block(16, 16);
    WriteColorSurfaceKernel<<<dim3((width + 15) / 16, (height + 15) / 16), block, 0, stream>>>(
        d_srcColor, dstSurface, width, height, dxgiFmt
    );
    return cudaGetLastError();
}

} // namespace neural::fg

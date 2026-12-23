// ============================================================================
// NeuralBooster Module 2 - Decodeur Neural Texture Compression (HLSL cs_5_0)
// Format binaire strictement identique a NtcFormat.hpp et NtcDecoder.cu
// ============================================================================

#define NTC_LATENT_CHANNELS 8
#define NTC_POS_ENC_DIM     4
#define NTC_INPUT_DIM       12
#define NTC_HIDDEN_DIM      32
#define NTC_OUTPUT_DIM      4

#define NTC_W1_OFFSET 0
#define NTC_B1_OFFSET 384
#define NTC_W2_OFFSET 416
#define NTC_B2_OFFSET 1440
#define NTC_W3_OFFSET 1472
#define NTC_B3_OFFSET 1600
#define NTC_TOTAL_WEIGHTS 1604

cbuffer NtcDispatchParams : register(b0) {
    uint  gTexWidth;
    uint  gTexHeight;
    uint  gLatentWidth;
    uint  gLatentHeight;
    uint  gDownscale;
    float gLatentScale;
    float gFarThreshold;
    uint  gInvertedZ;
};

// Poids MLP deja promus FP16 -> float lors du upload D3D11/D3D12
StructuredBuffer<float> gWeights    : register(t0);
// Grille latente compressee INT8 packee (4 valeurs int8 par uint32 -> 2 uint32 par texel latent)
ByteAddressBuffer       gLatents    : register(t1);
// Z-Buffer normalise (R32_FLOAT) pour la decompression selective des texels visibles
Texture2D<float>        gDepthVis   : register(t2);
RWTexture2D<float4>     gOutRgba    : register(u0);

groupshared float gsWeights[NTC_TOTAL_WEIGHTS];

float UnpackSignedByte(uint packedWord, uint byteIdx) {
    uint rawByte = (packedWord >> (byteIdx * 8u)) & 0xFFu;
    int signedVal = (rawByte >= 128u) ? (int(rawByte) - 256) : int(rawByte);
    return float(signedVal);
}

void LoadLatentCell(uint cx, uint cy, out float vec[NTC_LATENT_CHANNELS]) {
    uint baseByte = (cy * gLatentWidth + cx) * NTC_LATENT_CHANNELS;
    uint w0 = gLatents.Load(baseByte);
    uint w1 = gLatents.Load(baseByte + 4u);

    [unroll]
    for (uint i = 0; i < 4; ++i) {
        vec[i]      = UnpackSignedByte(w0, i) * gLatentScale;
        vec[i + 4]  = UnpackSignedByte(w1, i) * gLatentScale;
    }
}

void SampleLatentBilinear(float u, float v, out float outVec[NTC_LATENT_CHANNELS]) {
    float gx = clamp(u * float(gLatentWidth) - 0.5f, 0.0f, float(gLatentWidth - 1u));
    float gy = clamp(v * float(gLatentHeight) - 0.5f, 0.0f, float(gLatentHeight - 1u));

    uint x0 = uint(floor(gx));
    uint y0 = uint(floor(gy));
    uint x1 = min(x0 + 1u, gLatentWidth - 1u);
    uint y1 = min(y0 + 1u, gLatentHeight - 1u);

    float fx = gx - float(x0);
    float fy = gy - float(y0);

    float v00[NTC_LATENT_CHANNELS], v10[NTC_LATENT_CHANNELS];
    float v01[NTC_LATENT_CHANNELS], v11[NTC_LATENT_CHANNELS];
    LoadLatentCell(x0, y0, v00);
    LoadLatentCell(x1, y0, v10);
    LoadLatentCell(x0, y1, v01);
    LoadLatentCell(x1, y1, v11);

    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    [unroll]
    for (uint c = 0; c < NTC_LATENT_CHANNELS; ++c) {
        outVec[c] = w00 * v00[c] + w10 * v10[c] + w01 * v01[c] + w11 * v11[c];
    }
}

float Sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

[numthreads(16, 16, 1)]
void main(uint3 dtid : SV_DispatchThreadID, uint gIdx : SV_GroupIndex) {
    for (uint i = gIdx; i < NTC_TOTAL_WEIGHTS; i += 256u) {
        gsWeights[i] = gWeights[i];
    }
    GroupMemoryBarrierWithGroupSync();

    if (dtid.x >= gTexWidth || dtid.y >= gTexHeight) {
        return;
    }

    // Rejet des texels hors champ / caches derriere le plan lointain
    float rawDepth = gDepthVis.Load(int3(dtid.xy, 0));
    float normDepth = (gInvertedZ != 0u) ? (1.0f - rawDepth) : rawDepth;
    if (normDepth >= gFarThreshold) {
        return;
    }

    float u = (float(dtid.x) + 0.5f) / float(gTexWidth);
    float v = (float(dtid.y) + 0.5f) / float(gTexHeight);

    float lat[NTC_LATENT_CHANNELS];
    SampleLatentBilinear(u, v, lat);

    float input[NTC_INPUT_DIM];
    [unroll]
    for (uint c = 0; c < NTC_LATENT_CHANNELS; ++c) {
        input[c] = lat[c];
    }

    const float twoPi = 6.28318530718f;
    float fx = float(dtid.x % gDownscale) / float(gDownscale);
    float fy = float(dtid.y % gDownscale) / float(gDownscale);
    input[8]  = sin(twoPi * fx);
    input[9]  = cos(twoPi * fx);
    input[10] = sin(twoPi * fy);
    input[11] = cos(twoPi * fy);

    float h1[NTC_HIDDEN_DIM];
    [unroll]
    for (uint o = 0; o < NTC_HIDDEN_DIM; ++o) {
        float acc = gsWeights[NTC_B1_OFFSET + o];
        uint row = NTC_W1_OFFSET + o * NTC_INPUT_DIM;
        [unroll]
        for (uint j = 0; j < NTC_INPUT_DIM; ++j) {
            acc += gsWeights[row + j] * input[j];
        }
        h1[o] = max(acc, 0.0f);
    }

    float h2[NTC_HIDDEN_DIM];
    [unroll]
    for (uint o2 = 0; o2 < NTC_HIDDEN_DIM; ++o2) {
        float acc = gsWeights[NTC_B2_OFFSET + o2];
        uint row = NTC_W2_OFFSET + o2 * NTC_HIDDEN_DIM;
        [unroll]
        for (uint j = 0; j < NTC_HIDDEN_DIM; ++j) {
            acc += gsWeights[row + j] * h1[j];
        }
        h2[o2] = max(acc, 0.0f);
    }

    float outColor[NTC_OUTPUT_DIM];
    [unroll]
    for (uint o3 = 0; o3 < NTC_OUTPUT_DIM; ++o3) {
        float acc = gsWeights[NTC_B3_OFFSET + o3];
        uint row = NTC_W3_OFFSET + o3 * NTC_HIDDEN_DIM;
        [unroll]
        for (uint j = 0; j < NTC_HIDDEN_DIM; ++j) {
            acc += gsWeights[row + j] * h2[j];
        }
        outColor[o3] = saturate(Sigmoid(acc));
    }

    gOutRgba[dtid.xy] = float4(outColor[0], outColor[1], outColor[2], outColor[3]);
}

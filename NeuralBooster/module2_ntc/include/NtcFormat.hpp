#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace neural::ntc {

// Constantes d'architecture strictement partagees entre :
//   - module2_ntc/tools/ntc_encoder.py (encodeur PyTorch QAT INT8)
//   - module2_ntc/src/NtcDecoder.cu    (decodeur CUDA)
//   - module2_ntc/shaders/NtcDecoder.hlsl (decodeur Compute Shader HLSL)
inline constexpr uint32_t kNtcMagic          = 0x4354424Eu; // "NBTC" (little-endian)
inline constexpr uint32_t kNtcVersion        = 1u;
inline constexpr uint32_t kNtcLatentChannels = 8u;
inline constexpr uint32_t kNtcPosEncDim      = 4u; // sin/cos 2*pi*fx, sin/cos 2*pi*fy
inline constexpr uint32_t kNtcInputDim       = kNtcLatentChannels + kNtcPosEncDim; // 12
inline constexpr uint32_t kNtcHiddenDim      = 32u;
inline constexpr uint32_t kNtcOutputDim      = 4u; // RGBA

// Nombre exact de parametres FP16 du MLP decodeur partage :
//   W1[32x12] + b1[32] + W2[32x32] + b2[32] + W3[4x32] + b3[4] = 1604 halfs (3208 octets)
inline constexpr size_t kNtcW1Count = kNtcHiddenDim * kNtcInputDim;   // 384
inline constexpr size_t kNtcB1Count = kNtcHiddenDim;                  // 32
inline constexpr size_t kNtcW2Count = kNtcHiddenDim * kNtcHiddenDim;  // 1024
inline constexpr size_t kNtcB2Count = kNtcHiddenDim;                  // 32
inline constexpr size_t kNtcW3Count = kNtcOutputDim * kNtcHiddenDim;  // 128
inline constexpr size_t kNtcB3Count = kNtcOutputDim;                  // 4
inline constexpr size_t kNtcTotalWeightsFp16 =
    kNtcW1Count + kNtcB1Count + kNtcW2Count + kNtcB2Count + kNtcW3Count + kNtcB3Count;

inline constexpr size_t kNtcW1Offset = 0;
inline constexpr size_t kNtcB1Offset = kNtcW1Offset + kNtcW1Count;
inline constexpr size_t kNtcW2Offset = kNtcB1Offset + kNtcB1Count;
inline constexpr size_t kNtcB2Offset = kNtcW2Offset + kNtcW2Count;
inline constexpr size_t kNtcW3Offset = kNtcB2Offset + kNtcB2Count;
inline constexpr size_t kNtcB3Offset = kNtcW3Offset + kNtcW3Count;

#pragma pack(push, 1)
struct NtcHeader {
    uint32_t magic;            // kNtcMagic ("NBTC")
    uint32_t version;          // kNtcVersion (1)
    uint32_t width;            // Largeur texture originale (px)
    uint32_t height;           // Hauteur texture originale (px)
    uint32_t downscale;        // Facteur de sous-echantillonnage grille latente (2 ou 4)
    uint32_t latentWidth;      // ceil(width / downscale)
    uint32_t latentHeight;     // ceil(height / downscale)
    uint32_t latentChannels;   // kNtcLatentChannels (8)
    uint32_t hiddenDim;        // kNtcHiddenDim (32)
    uint32_t outputChannels;   // kNtcOutputDim (4 = RGBA)
    float    latentScale;      // Echelle de dequantification INT8 -> float (val = int8 * latentScale)
    uint32_t weightsBytes;     // kNtcTotalWeightsFp16 * sizeof(uint16_t)
    uint64_t latentBytes;      // latentWidth * latentHeight * latentChannels (INT8)
    uint32_t payloadCrc32;     // CRC32 IEEE sur [weights | latents]
    uint32_t reserved;
};
#pragma pack(pop)

static_assert(sizeof(NtcHeader) == 64, "NtcHeader doit faire exactement 64 octets.");
static_assert(std::is_trivially_copyable_v<NtcHeader>, "NtcHeader doit etre trivially copyable.");

[[nodiscard]] inline uint32_t ComputeCrc32(const uint8_t* data, size_t size) noexcept {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < size; ++i) {
        crc ^= static_cast<uint32_t>(data[i]);
        for (int b = 0; b < 8; ++b) {
            const uint32_t mask = -(static_cast<int32_t>(crc & 1u));
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

} // namespace neural::ntc

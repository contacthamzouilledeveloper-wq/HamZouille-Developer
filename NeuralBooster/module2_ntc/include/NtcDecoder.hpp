#pragma once

#include "NtcFormat.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace neural::ntc {

struct NtcStats {
    size_t   textureCount    = 0;
    uint64_t compressedBytes = 0;
    uint64_t virtualRawBytes = 0;
    double   savingsPercent  = 0.0;
    float    lastDecodeMs    = 0.0f;
    uint64_t lastDecodedPx   = 0;
};

struct NtcGpuTexture {
    NtcHeader header{};
    int8_t*   d_latents = nullptr;
    __half*   d_weights = nullptr;

    ~NtcGpuTexture();
    NtcGpuTexture() = default;
    NtcGpuTexture(const NtcGpuTexture&) = delete;
    NtcGpuTexture& operator=(const NtcGpuTexture&) = delete;
    NtcGpuTexture(NtcGpuTexture&& other) noexcept;
    NtcGpuTexture& operator=(NtcGpuTexture&& other) noexcept;

    void Release() noexcept;
    [[nodiscard]] bool IsValid() const noexcept { return d_latents != nullptr && d_weights != nullptr; }
    [[nodiscard]] uint64_t CompressedBytes() const noexcept { return header.latentBytes + header.weightsBytes + sizeof(NtcHeader); }
    [[nodiscard]] uint64_t VirtualRawBytes() const noexcept { return static_cast<uint64_t>(header.width) * header.height * 4ull; }
};

class NtcDecoder {
public:
    static bool LoadFromFile(const std::filesystem::path& path, NtcGpuTexture& outTex, std::string& outError);

    // Decompresse la texture vers un buffer RGBA8 VRAM.
    // Si d_visibilityMask != nullptr (tableau uint8_t width*height), seuls les texels != 0 sont evalues par le MLP.
    static bool DecodeToRgba8(
        const NtcGpuTexture& tex,
        uchar4* d_outRgba8,
        const uint8_t* d_visibilityMask,
        cudaStream_t stream
    );

    // Decompresse uniquement les texels visibles a l'ecran en utilisant un tableau de coordonnees UV
    // et un Z-Buffer d'entree (skip immediat des pixels caches / fond).
    static bool DecodeVisibleTexelsToSurface(
        const NtcGpuTexture& tex,
        cudaSurfaceObject_t outSurface,
        cudaTextureObject_t visibilityDepthTex,
        float farPlaneThreshold,
        bool invertedZ,
        uint32_t targetWidth,
        uint32_t targetHeight,
        cudaStream_t stream
    );

    // Construit un masque de visibilite binaire a partir du Z-Buffer (optionnel pour stats/profiling)
    static bool BuildVisibilityMaskFromDepth(
        cudaTextureObject_t depthTex,
        uint8_t* d_outMask,
        uint32_t width,
        uint32_t height,
        float farThreshold,
        bool invertedZ,
        cudaStream_t stream
    );
};

class NtcTextureManager {
public:
    explicit NtcTextureManager(uint64_t vramBudgetBytes = 512ull * 1024ull * 1024ull);
    ~NtcTextureManager() { Clear(); }

    bool LoadPackDirectory(const std::filesystem::path& directory);
    bool RegisterTexture(const std::string& id, const std::filesystem::path& nbtcPath);
    [[nodiscard]] const NtcGpuTexture* FindTexture(const std::string& id) const;
    void Clear();

    [[nodiscard]] NtcStats GetStats() const noexcept;

private:
    uint64_t m_vramBudgetBytes = 0;
    uint64_t m_usedVramBytes   = 0;
    std::unordered_map<std::string, std::unique_ptr<NtcGpuTexture>> m_textures;
};

} // namespace neural::ntc

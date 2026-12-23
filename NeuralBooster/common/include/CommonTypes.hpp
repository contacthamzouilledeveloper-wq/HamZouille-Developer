#pragma once

#include <cstdint>
#include <dxgiformat.h>
#include <string_view>

namespace neural {

enum class GraphicsApi : uint32_t {
    Unknown = 0,
    DX11    = 1,
    DX12    = 2,
    Vulkan  = 3
};

enum class PerformanceMode : uint32_t {
    Quality   = 0,
    Balanced  = 1,
    UltraFps  = 2
};

struct FrameMetadata {
    uint64_t    frameIndex      = 0;
    uint32_t    width           = 0;
    uint32_t    height          = 0;
    DXGI_FORMAT colorFormat     = DXGI_FORMAT_UNKNOWN;
    DXGI_FORMAT depthFormat     = DXGI_FORMAT_UNKNOWN;
    GraphicsApi api             = GraphicsApi::Unknown;
    bool        depthValid      = false;
    bool        depthInvertedZ  = false; // Heuristique Reverse-Z (clear == 0.0f)
    double      captureTimeMs   = 0.0;
};

[[nodiscard]] constexpr std::string_view GraphicsApiToString(GraphicsApi api) noexcept {
    switch (api) {
        case GraphicsApi::DX11:   return "DirectX 11";
        case GraphicsApi::DX12:   return "DirectX 12";
        case GraphicsApi::Vulkan: return "Vulkan";
        default:                  return "Inconnue";
    }
}

[[nodiscard]] constexpr const char* DxgiFormatToString(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
        case DXGI_FORMAT_R8G8B8A8_UNORM:            return "R8G8B8A8_UNORM";
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB:       return "R8G8B8A8_UNORM_SRGB";
        case DXGI_FORMAT_B8G8R8A8_UNORM:            return "B8G8R8A8_UNORM";
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB:       return "B8G8R8A8_UNORM_SRGB";
        case DXGI_FORMAT_R10G10B10A2_UNORM:         return "R10G10B10A2_UNORM";
        case DXGI_FORMAT_R16G16B16A16_FLOAT:        return "R16G16B16A16_FLOAT";
        case DXGI_FORMAT_R11G11B10_FLOAT:           return "R11G11B10_FLOAT";
        case DXGI_FORMAT_R32_FLOAT:                 return "R32_FLOAT";
        case DXGI_FORMAT_R32_TYPELESS:              return "R32_TYPELESS";
        case DXGI_FORMAT_D32_FLOAT:                 return "D32_FLOAT";
        case DXGI_FORMAT_R24G8_TYPELESS:            return "R24G8_TYPELESS";
        case DXGI_FORMAT_D24_UNORM_S8_UINT:         return "D24_UNORM_S8_UINT";
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:     return "R24_UNORM_X8_TYPELESS";
        case DXGI_FORMAT_R32G8X24_TYPELESS:         return "R32G8X24_TYPELESS";
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:      return "D32_FLOAT_S8X24_UINT";
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:  return "R32_FLOAT_X8X24_TYPELESS";
        case DXGI_FORMAT_R16_TYPELESS:              return "R16_TYPELESS";
        case DXGI_FORMAT_D16_UNORM:                 return "D16_UNORM";
        case DXGI_FORMAT_R16_UNORM:                 return "R16_UNORM";
        default:                                    return "OTHER/UNKNOWN";
    }
}

[[nodiscard]] constexpr DXGI_FORMAT StripSrgbFormat(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
        case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return DXGI_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_B8G8R8X8_UNORM_SRGB: return DXGI_FORMAT_B8G8R8X8_UNORM;
        default:                              return fmt;
    }
}

[[nodiscard]] constexpr DXGI_FORMAT DepthResourceToSrvFormat(DXGI_FORMAT fmt) noexcept {
    switch (fmt) {
        case DXGI_FORMAT_R32_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT:
        case DXGI_FORMAT_R32_FLOAT:
            return DXGI_FORMAT_R32_FLOAT;

        case DXGI_FORMAT_R24G8_TYPELESS:
        case DXGI_FORMAT_D24_UNORM_S8_UINT:
        case DXGI_FORMAT_R24_UNORM_X8_TYPELESS:
            return DXGI_FORMAT_R24_UNORM_X8_TYPELESS;

        case DXGI_FORMAT_R32G8X24_TYPELESS:
        case DXGI_FORMAT_D32_FLOAT_S8X24_UINT:
        case DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS:
            return DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;

        case DXGI_FORMAT_R16_TYPELESS:
        case DXGI_FORMAT_D16_UNORM:
        case DXGI_FORMAT_R16_UNORM:
            return DXGI_FORMAT_R16_UNORM;

        default:
            return DXGI_FORMAT_UNKNOWN;
    }
}

} // namespace neural

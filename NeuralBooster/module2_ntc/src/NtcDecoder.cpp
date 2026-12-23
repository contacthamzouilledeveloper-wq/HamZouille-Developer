#include "NtcDecoder.hpp"

#include "ErrorUtils.hpp"
#include "Logger.hpp"

#include <format>
#include <fstream>
#include <utility>

namespace neural::ntc {

NtcGpuTexture::~NtcGpuTexture() {
    Release();
}

NtcGpuTexture::NtcGpuTexture(NtcGpuTexture&& other) noexcept
    : header(other.header), d_latents(other.d_latents), d_weights(other.d_weights) {
    other.d_latents = nullptr;
    other.d_weights = nullptr;
    other.header    = {};
}

NtcGpuTexture& NtcGpuTexture::operator=(NtcGpuTexture&& other) noexcept {
    if (this != &other) {
        Release();
        header          = other.header;
        d_latents       = other.d_latents;
        d_weights       = other.d_weights;
        other.d_latents = nullptr;
        other.d_weights = nullptr;
        other.header    = {};
    }
    return *this;
}

void NtcGpuTexture::Release() noexcept {
    if (d_latents != nullptr) {
        cudaFree(d_latents);
        d_latents = nullptr;
    }
    if (d_weights != nullptr) {
        cudaFree(d_weights);
        d_weights = nullptr;
    }
    header = {};
}

bool NtcDecoder::LoadFromFile(const std::filesystem::path& path, NtcGpuTexture& outTex, std::string& outError) {
    outTex.Release();

    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        outError = std::format("Impossible d'ouvrir le fichier NTC : {}", path.string());
        return false;
    }

    const std::streamsize fileSize = file.tellg();
    if (fileSize < static_cast<std::streamsize>(sizeof(NtcHeader))) {
        outError = "Fichier .nbtc tronque (en-tete incomplet).";
        return false;
    }
    file.seekg(0, std::ios::beg);

    NtcHeader hdr{};
    if (!file.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        outError = "Echec de lecture de l'en-tete .nbtc.";
        return false;
    }

    if (hdr.magic != kNtcMagic || hdr.version != kNtcVersion) {
        outError = std::format("Signature ou version .nbtc invalide (magic=0x{:08X}, ver={}).", hdr.magic, hdr.version);
        return false;
    }
    if (hdr.latentChannels != kNtcLatentChannels || hdr.hiddenDim != kNtcHiddenDim || hdr.outputChannels != kNtcOutputDim) {
        outError = "Architecture MLP .nbtc incompatible avec le decodeur CUDA compile.";
        return false;
    }
    if (hdr.downscale != 2 && hdr.downscale != 4) {
        outError = std::format("Facteur de sous-echantillonnage invalide : {}", hdr.downscale);
        return false;
    }

    const size_t expectedWeightsBytes = kNtcTotalWeightsFp16 * sizeof(uint16_t);
    if (hdr.weightsBytes != expectedWeightsBytes) {
        outError = std::format("Taille des poids MLP invalide ({} vs {} attendus).", hdr.weightsBytes, expectedWeightsBytes);
        return false;
    }

    const uint64_t expectedLatentBytes =
        static_cast<uint64_t>(hdr.latentWidth) * static_cast<uint64_t>(hdr.latentHeight) * static_cast<uint64_t>(hdr.latentChannels);
    if (hdr.latentBytes != expectedLatentBytes || hdr.latentBytes == 0) {
        outError = "Taille de la grille latente incoherente dans l'en-tete .nbtc.";
        return false;
    }

    const uint64_t payloadBytes = static_cast<uint64_t>(hdr.weightsBytes) + hdr.latentBytes;
    if (static_cast<uint64_t>(fileSize) != sizeof(NtcHeader) + payloadBytes) {
        outError = "Taille totale du fichier .nbtc incoherente.";
        return false;
    }

    std::vector<uint8_t> payload(static_cast<size_t>(payloadBytes));
    if (!file.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(payload.size()))) {
        outError = "Echec de lecture des donnees compressees .nbtc.";
        return false;
    }

    const uint32_t computedCrc = ComputeCrc32(payload.data(), payload.size());
    if (computedCrc != hdr.payloadCrc32) {
        outError = std::format("CRC32 invalide (lu=0x{:08X}, calcule=0x{:08X}).", hdr.payloadCrc32, computedCrc);
        return false;
    }

    __half* dWeights = nullptr;
    int8_t* dLatents = nullptr;
    if (!NB_CHECK_CUDA(cudaMalloc(&dWeights, hdr.weightsBytes))) {
        outError = "Allocation VRAM des poids MLP NTC echouee.";
        return false;
    }
    if (!NB_CHECK_CUDA(cudaMalloc(&dLatents, static_cast<size_t>(hdr.latentBytes)))) {
        cudaFree(dWeights);
        outError = "Allocation VRAM de la grille latente NTC echouee.";
        return false;
    }

    const uint8_t* weightsSrc = payload.data();
    const uint8_t* latentsSrc = payload.data() + hdr.weightsBytes;

    if (!NB_CHECK_CUDA(cudaMemcpy(dWeights, weightsSrc, hdr.weightsBytes, cudaMemcpyHostToDevice)) ||
        !NB_CHECK_CUDA(cudaMemcpy(dLatents, latentsSrc, static_cast<size_t>(hdr.latentBytes), cudaMemcpyHostToDevice))) {
        cudaFree(dWeights);
        cudaFree(dLatents);
        outError = "Transfert Host->VRAM du pack .nbtc echoue.";
        return false;
    }

    outTex.header    = hdr;
    outTex.d_weights = dWeights;
    outTex.d_latents = dLatents;
    return true;
}

NtcTextureManager::NtcTextureManager(uint64_t vramBudgetBytes)
    : m_vramBudgetBytes(vramBudgetBytes) {}

bool NtcTextureManager::RegisterTexture(const std::string& id, const std::filesystem::path& nbtcPath) {
    auto tex = std::make_unique<NtcGpuTexture>();
    std::string err;
    if (!NtcDecoder::LoadFromFile(nbtcPath, *tex, err)) {
        NB_LOG_ERROR(std::format("NTC chargement '{}' echoue : {}", id, err));
        return false;
    }

    const uint64_t texBytes = tex->CompressedBytes();
    auto existing = m_textures.find(id);
    const uint64_t prevBytes = (existing != m_textures.end()) ? existing->second->CompressedBytes() : 0ull;

    if (m_vramBudgetBytes > 0 && (m_usedVramBytes - prevBytes + texBytes) > m_vramBudgetBytes) {
        NB_LOG_WARN(std::format("NTC budget VRAM depasse pour '{}' ({} Ko).", id, texBytes / 1024));
        return false;
    }

    m_usedVramBytes = m_usedVramBytes - prevBytes + texBytes;
    NB_LOG_INFO(std::format(
        "NTC texture '{}' chargee : {}x{} (ds={}), {:.1f} Ko VRAM vs {:.1f} Ko brut (economie {:.1f}%).",
        id,
        tex->header.width,
        tex->header.height,
        tex->header.downscale,
        static_cast<double>(texBytes) / 1024.0,
        static_cast<double>(tex->VirtualRawBytes()) / 1024.0,
        (1.0 - static_cast<double>(texBytes) / static_cast<double>(tex->VirtualRawBytes())) * 100.0
    ));
    m_textures[id] = std::move(tex);
    return true;
}

bool NtcTextureManager::LoadPackDirectory(const std::filesystem::path& directory) {
    std::error_code ec;
    if (!std::filesystem::is_directory(directory, ec)) {
        NB_LOG_ERROR(std::format("Repertoire NTC introuvable : {}", directory.string()));
        return false;
    }

    bool anyLoaded = false;
    for (const auto& entry : std::filesystem::recursive_directory_iterator(directory, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        if (entry.path().extension() == ".nbtc") {
            const std::string key = entry.path().stem().string();
            if (RegisterTexture(key, entry.path())) {
                anyLoaded = true;
            }
        }
    }
    return anyLoaded;
}

const NtcGpuTexture* NtcTextureManager::FindTexture(const std::string& id) const {
    const auto it = m_textures.find(id);
    return (it != m_textures.end()) ? it->second.get() : nullptr;
}

void NtcTextureManager::Clear() {
    m_textures.clear();
    m_usedVramBytes = 0;
}

NtcStats NtcTextureManager::GetStats() const noexcept {
    NtcStats stats{};
    stats.textureCount = m_textures.size();
    for (const auto& [key, tex] : m_textures) {
        stats.compressedBytes += tex->CompressedBytes();
        stats.virtualRawBytes += tex->VirtualRawBytes();
    }
    if (stats.virtualRawBytes > 0) {
        stats.savingsPercent = (1.0 - static_cast<double>(stats.compressedBytes) / static_cast<double>(stats.virtualRawBytes)) * 100.0;
    }
    return stats;
}

} // namespace neural::ntc

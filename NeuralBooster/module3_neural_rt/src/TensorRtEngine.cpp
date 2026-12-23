#include "TensorRtEngine.hpp"

#include "Logger.hpp"

#include <format>
#include <fstream>
#include <vector>

#ifdef NEURAL_WITH_TENSORRT
#include <NvOnnxParser.h>
#endif

namespace neural::rt {

namespace {

// Contrat de noms strictement identique a export_neural_rt_onnx.py
constexpr const char* kTensorInColor       = "current_color";
constexpr const char* kTensorInDepthNormal = "depth_normals";
constexpr const char* kTensorInPrevNeural  = "prev_neural";
constexpr const char* kTensorOutEnhanced   = "enhanced_color";

#ifdef NEURAL_WITH_TENSORRT
class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        switch (severity) {
            case Severity::kINTERNAL_ERROR:
            case Severity::kERROR:
                Logger::Instance().Log(LogLevel::Error, std::string("[TensorRT] ") + msg);
                break;
            case Severity::kWARNING:
                Logger::Instance().Log(LogLevel::Warn, std::string("[TensorRT] ") + msg);
                break;
            case Severity::kINFO:
                Logger::Instance().Log(LogLevel::Info, std::string("[TensorRT] ") + msg);
                break;
            case Severity::kVERBOSE:
            default:
                break;
        }
    }
};

TrtLogger& GetTrtLogger() noexcept {
    static TrtLogger s_logger;
    return s_logger;
}
#endif

} // namespace

TensorRtEngine::~TensorRtEngine() {
    Unload();
}

void TensorRtEngine::Unload() {
#ifdef NEURAL_WITH_TENSORRT
    m_context.reset();
    m_engine.reset();
    m_runtime.reset();
#endif
    m_lastW  = 0;
    m_lastH  = 0;
    m_loaded = false;
}

bool TensorRtEngine::BuildEngineFromOnnx(
    const std::filesystem::path& onnxPath,
    const std::filesystem::path& engineOutPath,
    const TensorRtBuildOptions& options,
    std::string& outError
) {
#ifndef NEURAL_WITH_TENSORRT
    (void)onnxPath;
    (void)engineOutPath;
    (void)options;
    outError = "TensorRT SDK non configure a la compilation (-DTENSORRT_ROOT=...).";
    return false;
#else
    if (!std::filesystem::is_regular_file(onnxPath)) {
        outError = std::format("Fichier ONNX introuvable : {}", onnxPath.string());
        return false;
    }

    std::unique_ptr<nvinfer1::IBuilder> builder(nvinfer1::createInferBuilder(GetTrtLogger()));
    if (!builder) {
        outError = "createInferBuilder a echoue.";
        return false;
    }

    std::unique_ptr<nvinfer1::INetworkDefinition> network(builder->createNetworkV2(0U));
    if (!network) {
        outError = "createNetworkV2 a echoue.";
        return false;
    }

    std::unique_ptr<nvonnxparser::IParser> parser(nvonnxparser::createParser(*network, GetTrtLogger()));
    if (!parser) {
        outError = "nvonnxparser::createParser a echoue.";
        return false;
    }

    if (!parser->parseFromFile(onnxPath.string().c_str(), static_cast<int>(nvinfer1::ILogger::Severity::kWARNING))) {
        outError = "Parsing du graphe ONNX echoue (voir logs TensorRT).";
        return false;
    }

    std::unique_ptr<nvinfer1::IBuilderConfig> config(builder->createBuilderConfig());
    if (!config) {
        outError = "createBuilderConfig a echoue.";
        return false;
    }
    config->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, options.workspaceBytes);

    if (options.precision == TensorPrecision::FP16) {
        if (builder->platformHasFastFp16()) {
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
        } else {
            NB_LOG_WARN("TensorRT : FP16 rapide indisponible sur ce GPU, fallback FP32.");
        }
    } else if (options.precision == TensorPrecision::INT8) {
        if (builder->platformHasFastFp16()) {
            config->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
        if (builder->platformHasFastInt8()) {
            config->setFlag(nvinfer1::BuilderFlag::kINT8);
        } else {
            outError = "Ce GPU ne supporte pas l'acceleration INT8 TensorRT.";
            return false;
        }
    }

    // Profil d'optimisation dynamique pour les modes Qualite / Equilibre / Ultra-FPS
    nvinfer1::IOptimizationProfile* profile = builder->createOptimizationProfile();
    if (profile == nullptr) {
        outError = "createOptimizationProfile a echoue.";
        return false;
    }

    const int32_t nbInputs = network->getNbInputs();
    for (int32_t i = 0; i < nbInputs; ++i) {
        nvinfer1::ITensor* inp = network->getInput(i);
        const nvinfer1::Dims dims = inp->getDimensions();
        if (dims.nbDims == 4 && (dims.d[2] == -1 || dims.d[3] == -1)) {
            const int32_t ch = (dims.d[1] > 0) ? dims.d[1] : 3;
            profile->setDimensions(inp->getName(), nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims4{1, ch, static_cast<int32_t>(options.minHeight), static_cast<int32_t>(options.minWidth)});
            profile->setDimensions(inp->getName(), nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims4{1, ch, static_cast<int32_t>(options.optHeight), static_cast<int32_t>(options.optWidth)});
            profile->setDimensions(inp->getName(), nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims4{1, ch, static_cast<int32_t>(options.maxHeight), static_cast<int32_t>(options.maxWidth)});
        }
    }
    config->addOptimizationProfile(profile);

    NB_LOG_INFO(std::format("Compilation TensorRT {} -> {} ...", onnxPath.string(), engineOutPath.string()));
    std::unique_ptr<nvinfer1::IHostMemory> serialized(builder->buildSerializedNetwork(*network, *config));
    if (!serialized) {
        outError = "buildSerializedNetwork a echoue (verifiez la compatibilite ONNX/QDQ/CUDA).";
        return false;
    }

    std::error_code ec;
    if (engineOutPath.has_parent_path()) {
        std::filesystem::create_directories(engineOutPath.parent_path(), ec);
    }

    std::ofstream outFile(engineOutPath, std::ios::binary | std::ios::trunc);
    if (!outFile.is_open()) {
        outError = std::format("Impossible d'ecrire le moteur serialise : {}", engineOutPath.string());
        return false;
    }
    outFile.write(static_cast<const char*>(serialized->data()), static_cast<std::streamsize>(serialized->size()));
    outFile.close();

    NB_LOG_INFO(std::format(
        "Moteur TensorRT genere : {} ({:.2f} Mo).",
        engineOutPath.string(),
        static_cast<double>(serialized->size()) / (1024.0 * 1024.0)
    ));
    return true;
#endif
}

bool TensorRtEngine::LoadEngine(const std::filesystem::path& enginePath, std::string& outError) {
    Unload();

#ifndef NEURAL_WITH_TENSORRT
    (void)enginePath;
    outError = "TensorRT SDK non configure a la compilation (-DTENSORRT_ROOT=...).";
    return false;
#else
    std::ifstream file(enginePath, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        outError = std::format("Moteur TensorRT introuvable : {}", enginePath.string());
        return false;
    }
    const std::streamsize size = file.tellg();
    if (size <= 0) {
        outError = "Fichier .engine vide.";
        return false;
    }
    file.seekg(0, std::ios::beg);

    std::vector<uint8_t> blob(static_cast<size_t>(size));
    if (!file.read(reinterpret_cast<char*>(blob.data()), size)) {
        outError = "Echec de lecture du fichier .engine.";
        return false;
    }

    m_runtime.reset(nvinfer1::createInferRuntime(GetTrtLogger()));
    if (!m_runtime) {
        outError = "createInferRuntime a echoue.";
        return false;
    }

    m_engine.reset(m_runtime->deserializeCudaEngine(blob.data(), blob.size()));
    if (!m_engine) {
        Unload();
        outError = "deserializeCudaEngine a echoue (version TensorRT ou architecture GPU differente).";
        return false;
    }

    m_context.reset(m_engine->createExecutionContext());
    if (!m_context) {
        Unload();
        outError = "createExecutionContext a echoue.";
        return false;
    }

    m_loaded = true;
    NB_LOG_INFO(std::format("Moteur TensorRT charge avec succes : {} ({} tenseurs I/O).", enginePath.string(), m_engine->getNbIOTensors()));
    return true;
#endif
}

bool TensorRtEngine::EnqueueInference(
    const NeuralIoBuffers& buffers,
    uint32_t width,
    uint32_t height,
    cudaStream_t stream
) {
#ifndef NEURAL_WITH_TENSORRT
    (void)buffers;
    (void)width;
    (void)height;
    (void)stream;
    return false;
#else
    if (!m_loaded || !m_context) {
        return false;
    }

    if (m_lastW != width || m_lastH != height) {
        const nvinfer1::Dims4 colorDims{1, 3, static_cast<int32_t>(height), static_cast<int32_t>(width)};
        const nvinfer1::Dims4 depthDims{1, 4, static_cast<int32_t>(height), static_cast<int32_t>(width)};

        if (!m_context->setInputShape(kTensorInColor, colorDims) ||
            !m_context->setInputShape(kTensorInDepthNormal, depthDims) ||
            !m_context->setInputShape(kTensorInPrevNeural, colorDims)) {
            NB_LOG_ERROR(std::format("TensorRT setInputShape echoue pour {}x{}.", width, height));
            return false;
        }
        m_lastW = width;
        m_lastH = height;
    }

    if (!m_context->setTensorAddress(kTensorInColor, buffers.d_currentColor) ||
        !m_context->setTensorAddress(kTensorInDepthNormal, buffers.d_depthNormals) ||
        !m_context->setTensorAddress(kTensorInPrevNeural, buffers.d_prevNeural) ||
        !m_context->setTensorAddress(kTensorOutEnhanced, buffers.d_enhancedColor)) {
        NB_LOG_ERROR("TensorRT setTensorAddress echoue (verifiez les noms de tenseurs ONNX).");
        return false;
    }

    return m_context->enqueueV3(stream);
#endif
}

} // namespace neural::rt

cmake_minimum_required(VERSION 3.24)

project(NeuralBooster
    VERSION 1.0.0
    DESCRIPTION "Universal Neural Graphics & FPS Booster Engine (Native Windows x64)"
    LANGUAGES CXX CUDA
)

if(NOT WIN32)
    message(FATAL_ERROR "NeuralBooster cible exclusivement Windows 10/11 (x64).")
endif()

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "Architecture 64 bits (x64) requise pour l'interoperabilite DX11/DX12/CUDA.")
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES "75;86;89" CACHE STRING "Architectures GPU NVIDIA cibles (Turing/Ampere/Ada)")
endif()

set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
set(CMAKE_CUDA_RUNTIME_LIBRARY "Shared")

option(NEURAL_ENABLE_MODULE2_NTC       "Activer le Module 2 (Neural Texture Compression)" ON)
option(NEURAL_ENABLE_MODULE3_TENSORRT  "Activer le Module 3 (TensorRT Photorealistic Engine)" ON)
option(NEURAL_ENABLE_MODULE4_OPTFLOW   "Activer le Module 4 (Optical Flow & Frame Generation)" ON)
option(NEURAL_ENABLE_MODULE5_IMGUI     "Activer le Module 5 (Overlay Dear ImGui)" ON)

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/lib")

foreach(cfg DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
    set(CMAKE_RUNTIME_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/bin/${cfg}")
    set(CMAKE_LIBRARY_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/bin/${cfg}")
    set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY_${cfg} "${CMAKE_BINARY_DIR}/lib/${cfg}")
endforeach()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompilerWarnings.cmake")

# ==============================================================================
# Dependances externes : CUDA Toolkit, MinHook, Dear ImGui, TensorRT (optionnel)
# ==============================================================================
find_package(CUDAToolkit REQUIRED)
message(STATUS "CUDA Toolkit trouve : ${CUDAToolkit_VERSION} (${CUDAToolkit_INCLUDE_DIRS})")

include(FetchContent)

set(BUILD_SHARED_LIBS OFF CACHE BOOL "Compiler MinHook en bibliotheque statique" FORCE)
FetchContent_Declare(
    minhook
    GIT_REPOSITORY https://github.com/TsudaKageyu/minhook.git
    GIT_TAG        v1.3.4
    GIT_SHALLOW    TRUE
)
FetchContent_MakeAvailable(minhook)

if(NEURAL_ENABLE_MODULE5_IMGUI)
    FetchContent_Declare(
        imgui
        GIT_REPOSITORY https://github.com/ocornut/imgui.git
        GIT_TAG        v1.91.8
        GIT_SHALLOW    TRUE
    )
    FetchContent_MakeAvailable(imgui)
endif()

set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "Chemin racine du SDK NVIDIA TensorRT (ex: C:/TensorRT-10.x)")
set(NEURAL_TENSORRT_FOUND OFF)
if(NEURAL_ENABLE_MODULE3_TENSORRT AND TENSORRT_ROOT)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h
        HINTS "${TENSORRT_ROOT}/include"
        NO_DEFAULT_PATH
    )
    find_library(TENSORRT_NVINFER_LIB
        NAMES nvinfer_10 nvinfer
        HINTS "${TENSORRT_ROOT}/lib"
        NO_DEFAULT_PATH
    )
    find_library(TENSORRT_ONNXPARSER_LIB
        NAMES nvonnxparser_10 nvonnxparser
        HINTS "${TENSORRT_ROOT}/lib"
        NO_DEFAULT_PATH
    )
    if(TENSORRT_INCLUDE_DIR AND TENSORRT_NVINFER_LIB AND TENSORRT_ONNXPARSER_LIB)
        set(NEURAL_TENSORRT_FOUND ON)
        message(STATUS "TensorRT SDK detecte : ${TENSORRT_INCLUDE_DIR}")
    else()
        message(WARNING "TENSORRT_ROOT defini (${TENSORRT_ROOT}) mais headers/libs incomplets.")
    endif()
elseif(NEURAL_ENABLE_MODULE3_TENSORRT)
    message(WARNING "TENSORRT_ROOT non defini. Compilation Module 3 sans runtime TensorRT.")
endif()

# ==============================================================================
# Bibliotheque commune
# ==============================================================================
add_library(neural_common STATIC
    common/src/Logger.cpp
)
target_include_directories(neural_common PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/common/include")
target_compile_definitions(neural_common PUBLIC WIN32_LEAN_AND_MEAN NOMINMAX UNICODE _UNICODE)
target_link_libraries(neural_common PUBLIC CUDA::cudart CUDA::cuda_driver)
set_neural_warnings(neural_common)

# ==============================================================================
# Module 2 : Neural Texture Compression
# ==============================================================================
if(NEURAL_ENABLE_MODULE2_NTC)
    add_library(neural_ntc STATIC
        module2_ntc/src/NtcDecoder.cpp
        module2_ntc/src/NtcDecoder.cu
    )
    target_include_directories(neural_ntc PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/module2_ntc/include")
    target_link_libraries(neural_ntc PUBLIC neural_common CUDA::cudart)
    set_target_properties(neural_ntc PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RUNTIME_LIBRARY Shared
    )
    set_neural_warnings(neural_ntc)

    add_executable(NeuralNtcTool module2_ntc/src/ntc_cli.cpp)
    target_link_libraries(NeuralNtcTool PRIVATE neural_ntc)
    set_neural_warnings(NeuralNtcTool)
endif()

# ==============================================================================
# Module 3 : Rendu Neuronal Photorealiste (TensorRT FP16/INT8)
# ==============================================================================
if(NEURAL_ENABLE_MODULE3_TENSORRT)
    add_library(neural_rt STATIC
        module3_neural_rt/src/NeuralPrePost.cu
        module3_neural_rt/src/TensorRtEngine.cpp
        module3_neural_rt/src/NeuralRenderer.cpp
    )
    target_include_directories(neural_rt PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/module3_neural_rt/include")
    target_link_libraries(neural_rt PUBLIC neural_common CUDA::cudart)
    if(NEURAL_TENSORRT_FOUND)
        target_include_directories(neural_rt PUBLIC "${TENSORRT_INCLUDE_DIR}")
        target_link_libraries(neural_rt PUBLIC "${TENSORRT_NVINFER_LIB}" "${TENSORRT_ONNXPARSER_LIB}")
        target_compile_definitions(neural_rt PUBLIC NEURAL_WITH_TENSORRT=1)
    endif()
    set_target_properties(neural_rt PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RUNTIME_LIBRARY Shared
    )
    set_neural_warnings(neural_rt)

    add_executable(NeuralTrtBuilder module3_neural_rt/src/trt_build_cli.cpp)
    target_link_libraries(NeuralTrtBuilder PRIVATE neural_rt)
    set_neural_warnings(NeuralTrtBuilder)
endif()

# ==============================================================================
# Module 4 : Optical Flow, RCAS Upscaling & Frame Generation x2
# ==============================================================================
if(NEURAL_ENABLE_MODULE4_OPTFLOW)
    add_library(neural_fg STATIC
        module4_upscale_fg/src/OpticalFlowKernels.cu
        module4_upscale_fg/src/OpticalFlowEngine.cpp
    )
    target_include_directories(neural_fg PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/module4_upscale_fg/include")
    target_link_libraries(neural_fg PUBLIC neural_common CUDA::cudart)
    set_target_properties(neural_fg PROPERTIES
        CUDA_SEPARABLE_COMPILATION OFF
        CUDA_RUNTIME_LIBRARY Shared
    )
    set_neural_warnings(neural_fg)
endif()

# ==============================================================================
# Module 5 : Overlay Dear ImGui (DX11 + DX12 + Win32) & Profils
# ==============================================================================
if(NEURAL_ENABLE_MODULE5_IMGUI)
    add_library(neural_imgui STATIC
        "${imgui_SOURCE_DIR}/imgui.cpp"
        "${imgui_SOURCE_DIR}/imgui_draw.cpp"
        "${imgui_SOURCE_DIR}/imgui_tables.cpp"
        "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_win32.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_dx11.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_dx12.cpp"
        module5_overlay/src/ProfileManager.cpp
        module5_overlay/src/OverlayManager.cpp
    )
    target_include_directories(neural_imgui
        PUBLIC
            "${CMAKE_CURRENT_SOURCE_DIR}/module5_overlay/include"
            "${imgui_SOURCE_DIR}"
            "${imgui_SOURCE_DIR}/backends"
    )
    target_link_libraries(neural_imgui
        PUBLIC
            neural_common
            d3d11
            d3d12
            dxgi
            dwmapi
    )
    set_neural_warnings(neural_imgui)
endif()

# ==============================================================================
# Cible 1 : Lanceur & Injecteur (.exe)
# ==============================================================================
add_executable(NeuralBoosterLauncher
    launcher/src/ProcessManager.cpp
    launcher/src/DllInjector.cpp
    launcher/src/main.cpp
)
target_include_directories(NeuralBoosterLauncher PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/launcher/include")
target_link_libraries(NeuralBoosterLauncher PRIVATE neural_common psapi advapi32)
set_neural_warnings(NeuralBoosterLauncher)

# ==============================================================================
# Cible 2 : DLL d'interception graphique & moteur neuronal complet (.dll)
# ==============================================================================
add_library(NeuralBoosterHook SHARED
    hook_dll/src/CudaInterop.cpp
    hook_dll/src/Dx11Backend.cpp
    hook_dll/src/Dx12Backend.cpp
    hook_dll/src/DxgiHooks.cpp
    hook_dll/src/EngineContext.cpp
    hook_dll/src/dllmain.cpp
)
target_include_directories(NeuralBoosterHook
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/hook_dll/include"
        "${minhook_SOURCE_DIR}/include"
)
target_compile_definitions(NeuralBoosterHook PRIVATE NEURAL_HOOK_EXPORTS)
target_link_libraries(NeuralBoosterHook
    PRIVATE
        neural_common
        minhook
        CUDA::cudart
        CUDA::cuda_driver
        d3d11
        d3d12
        dxgi
        d3dcompiler
        dxguid
)
if(NEURAL_ENABLE_MODULE2_NTC)
    target_link_libraries(NeuralBoosterHook PRIVATE neural_ntc)
    target_compile_definitions(NeuralBoosterHook PRIVATE NEURAL_WITH_MODULE2_NTC=1)
endif()
if(NEURAL_ENABLE_MODULE3_TENSORRT)
    target_link_libraries(NeuralBoosterHook PRIVATE neural_rt)
    target_compile_definitions(NeuralBoosterHook PRIVATE NEURAL_WITH_MODULE3_RT=1)
endif()
if(NEURAL_ENABLE_MODULE4_OPTFLOW)
    target_link_libraries(NeuralBoosterHook PRIVATE neural_fg)
    target_compile_definitions(NeuralBoosterHook PRIVATE NEURAL_WITH_MODULE4_FG=1)
endif()
if(NEURAL_ENABLE_MODULE5_IMGUI)
    target_link_libraries(NeuralBoosterHook PRIVATE neural_imgui)
    target_compile_definitions(NeuralBoosterHook PRIVATE NEURAL_WITH_MODULE5_IMGUI=1)
endif()
set_target_properties(NeuralBoosterHook PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
set_neural_warnings(NeuralBoosterHook)

if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux")
    message(FATAL_ERROR "Kidi CUDA builds currently require Linux")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
    set(CMAKE_CUDA_ARCHITECTURES "native" CACHE STRING "Target CUDA architectures")
endif()
# NVIDIA's Linux packages install the toolkit under /usr/local/cuda (a symlink to the active version) without adding
# its bin directory to PATH. CMAKE_CUDA_COMPILER, CUDACXX and nvcc on PATH take precedence.
set(KIDI_CUDA_ROOT "/usr/local/cuda" CACHE PATH "CUDA toolkit searched when nvcc is not on PATH")
if(NOT CMAKE_CUDA_COMPILER AND "$ENV{CUDACXX}" STREQUAL "")
    find_program(KIDI_CUDA_NVCC nvcc PATHS "${KIDI_CUDA_ROOT}/bin" NO_CACHE)
    if(NOT KIDI_CUDA_NVCC)
        message(FATAL_ERROR "nvcc is not on PATH or in ${KIDI_CUDA_ROOT}/bin; install the CUDA 13+ toolkit or set "
                            "KIDI_CUDA_ROOT")
    endif()
    set(CMAKE_CUDA_COMPILER "${KIDI_CUDA_NVCC}" CACHE FILEPATH "CUDA compiler" FORCE)
endif()
enable_language(CUDA)
find_package(CUDAToolkit 13 REQUIRED)

set(KIDI_CUTLASS_ROOT "" CACHE PATH "Optional CUTLASS checkout for Hopper WGMMA int8 GEMM")
add_library(kidi_ops_cuda_runtime STATIC
    runtime.cu
    elementwise.cu
    fused_ops.cu
    attention.cu
    stream_ops.cu
    delta_rule.cu
    projection.cu
    int8_gemm.cu
    dense_gemm.cu
    flash_attention.cu
    vq_experts.cu
    pack.cu
)
add_library(kidi_ops::cuda_runtime ALIAS kidi_ops_cuda_runtime)
target_include_directories(kidi_ops_cuda_runtime PUBLIC "${kidi_ops_SOURCE_DIR}/src")
set_target_properties(kidi_ops_cuda_runtime PROPERTIES
    CUDA_RUNTIME_LIBRARY Static
    CUDA_STANDARD 17
    POSITION_INDEPENDENT_CODE ON
)
if(KIDI_CUTLASS_ROOT)
    if(NOT EXISTS "${KIDI_CUTLASS_ROOT}/include/cutlass/gemm/collective/collective_builder.hpp")
        message(FATAL_ERROR "KIDI_CUTLASS_ROOT must point to a CUTLASS checkout")
    endif()
    if(CMAKE_CUDA_ARCHITECTURES MATCHES "(^|;)(90|native|all)")
        # Hopper's TMA/WGMMA GEMM requires the arch-specific sm_90a target.
        add_library(kidi_ops_cuda_sm90 OBJECT int8_gemm_sm90.cu)
        target_include_directories(kidi_ops_cuda_sm90 PRIVATE "${kidi_ops_SOURCE_DIR}/src")
        target_include_directories(kidi_ops_cuda_sm90 SYSTEM PRIVATE "${KIDI_CUTLASS_ROOT}/include")
        set_target_properties(kidi_ops_cuda_sm90 PROPERTIES
            CUDA_ARCHITECTURES 90a-real
            CUDA_RUNTIME_LIBRARY Static
            CUDA_STANDARD 17
            POSITION_INDEPENDENT_CODE ON
        )
        target_sources(kidi_ops_cuda_runtime PRIVATE $<TARGET_OBJECTS:kidi_ops_cuda_sm90>)
        target_compile_definitions(kidi_ops_cuda_runtime PRIVATE KIDI_CUDA_HAS_SM90=1)
    endif()
endif()
target_link_libraries(kidi_ops_cuda_runtime PRIVATE CUDA::cudart_static)

if(TARGET kidi)
    kidi_ops_add_backend(cuda operators.cpp storage.cpp)
    target_link_libraries(kidi_ops_cuda_backend PUBLIC kidi_ops::cuda_runtime PRIVATE CUDA::cudart_static ynnpack ynnpack_composites)
    target_compile_definitions(kidi PUBLIC KIDI_HAS_CUDA=1)
endif()

add_executable(kidi_ops_cuda_test EXCLUDE_FROM_ALL "${kidi_ops_SOURCE_DIR}/tests/cuda/runtime_test.cpp")
target_link_libraries(kidi_ops_cuda_test PRIVATE kidi_ops::cuda_runtime CUDA::cudart_static)
add_executable(kidi_ops_cuda_projection_benchmark EXCLUDE_FROM_ALL projection_benchmark.cpp)
target_link_libraries(kidi_ops_cuda_projection_benchmark PRIVATE kidi_ops::cuda_runtime CUDA::cudart_static)

set(KIDI_CUVS_ROOT "" CACHE PATH "cuVS SDK root for CUDA HNSW construction")
set(cuvs_prefix "${KIDI_CUVS_ROOT}")
if(NOT cuvs_prefix)
    find_package(Python3 QUIET COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c
                "import importlib.util, pathlib; s = importlib.util.find_spec('libcuvs'); print(pathlib.Path(s.origin).parent if s and s.origin else '')"
            OUTPUT_VARIABLE cuvs_prefix
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET
        )
    endif()
endif()
if(cuvs_prefix)
    set(cuvs_include_hints HINTS "${cuvs_prefix}/include")
    set(cuvs_library_hints HINTS "${cuvs_prefix}/lib64" "${cuvs_prefix}/lib")
endif()
find_path(KIDI_CUVS_INCLUDE_DIR cuvs/neighbors/hnsw.h ${cuvs_include_hints})
find_path(KIDI_DLPACK_INCLUDE_DIR dlpack/dlpack.h ${cuvs_include_hints})
find_library(KIDI_CUVS_C_LIBRARY cuvs_c ${cuvs_library_hints})
if(KIDI_CUVS_INCLUDE_DIR AND KIDI_DLPACK_INCLUDE_DIR AND KIDI_CUVS_C_LIBRARY)
    message(STATUS "Found cuVS for GPU HNSW construction: ${KIDI_CUVS_C_LIBRARY}")
    find_package(Threads REQUIRED)
    # cuVS exposes a host API; avoid linking a second CUDA runtime into this adapter.
    set_source_files_properties(index.cu PROPERTIES LANGUAGE CXX)
    add_executable(kidi_index_cuda_helper index.cu)
    target_compile_features(kidi_index_cuda_helper PRIVATE cxx_std_23)
    set_target_properties(kidi_index_cuda_helper PROPERTIES
        OUTPUT_NAME kidi-index-cuda RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
    target_include_directories(kidi_index_cuda_helper PRIVATE
        "${KIDI_CUVS_INCLUDE_DIR}" "${KIDI_DLPACK_INCLUDE_DIR}" ${CUDAToolkit_INCLUDE_DIRS})
    target_link_libraries(kidi_index_cuda_helper PRIVATE "${KIDI_CUVS_C_LIBRARY}" Threads::Threads)
    install(TARGETS kidi_index_cuda_helper RUNTIME DESTINATION bin)
elseif(KIDI_CUVS_ROOT)
    message(FATAL_ERROR
        "KIDI_CUVS_ROOT was set to '${KIDI_CUVS_ROOT}', but cuVS/DLPack could not be found "
        "(KIDI_CUVS_INCLUDE_DIR=${KIDI_CUVS_INCLUDE_DIR}, "
        "KIDI_DLPACK_INCLUDE_DIR=${KIDI_DLPACK_INCLUDE_DIR}, "
        "KIDI_CUVS_C_LIBRARY=${KIDI_CUVS_C_LIBRARY})")
else()
    message(STATUS "cuVS SDK not found; building CUDA inference without GPU HNSW index construction")
endif()
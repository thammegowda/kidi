enable_language(OBJCXX)
find_library(KIDI_FOUNDATION_FRAMEWORK Foundation REQUIRED)
find_library(KIDI_METAL_FRAMEWORK Metal REQUIRED)
find_library(KIDI_MPS_FRAMEWORK MetalPerformanceShaders REQUIRED)
find_library(KIDI_MPSGRAPH_FRAMEWORK MetalPerformanceShadersGraph REQUIRED)
find_library(KIDI_ACCELERATE_FRAMEWORK Accelerate REQUIRED)

set(KIDI_MPS_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${KIDI_MPS_GENERATED}")

set(KIDI_MPS_METAL_SOURCES)
foreach(kernel common packed_weights command_batch eager_kernels quantized_linear vq_kernels mpp_kernels)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.metal")
    list(APPEND KIDI_MPS_METAL_SOURCES "${source}")
    string(TOUPPER "${kernel}" symbol)
    kidi_embed_text("${source}" "${KIDI_MPS_GENERATED}/${kernel}_metal_source.h" "KIDI_${symbol}_METAL_SOURCE")
endforeach()
kidi_embed_text("${CMAKE_CURRENT_SOURCE_DIR}/geometry.h" "${KIDI_MPS_GENERATED}/geometry_metal_source.h"
    "KIDI_GEOMETRY_METAL_SOURCE")

kidi_ops_add_backend(metal
    command_batch.mm
    graph.mm
    operators.cpp
    quantized_linear.mm
    eager_kernels.mm
    kernels.mm
    storage.mm
    ${KIDI_MPS_METAL_SOURCES}
)
set_source_files_properties(${KIDI_MPS_METAL_SOURCES} PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties(command_batch.mm graph.mm quantized_linear.mm eager_kernels.mm kernels.mm storage.mm
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(kidi_ops_metal_backend PRIVATE "${kidi_SOURCE_DIR}/kidi-ops/src" "${KIDI_MPS_GENERATED}")
target_link_libraries(kidi_ops_metal_backend PRIVATE ynnpack ynnpack_composites)
target_compile_definitions(kidi PRIVATE KIDI_HAS_METAL=1)
target_link_libraries(kidi PRIVATE
    ${KIDI_FOUNDATION_FRAMEWORK}
    ${KIDI_METAL_FRAMEWORK}
    ${KIDI_MPS_FRAMEWORK}
    ${KIDI_MPSGRAPH_FRAMEWORK}
    ${KIDI_ACCELERATE_FRAMEWORK}
)

if(KIDI_BUILD_BENCHMARKS)
    add_executable(kidi_metal_packed_bench packed_linear_bench.mm)
    set_source_files_properties(packed_linear_bench.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(kidi_metal_packed_bench PRIVATE kidi::kidi ${KIDI_METAL_FRAMEWORK} ${KIDI_MPS_FRAMEWORK})
    add_executable(kidi_metal_int8_bench int8_linear_bench.cpp)
    target_link_libraries(kidi_metal_int8_bench PRIVATE kidi::kidi)
    add_executable(kidi_metal_lowering_bench lowering_bench.mm)
    set_source_files_properties(lowering_bench.mm PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
    target_link_libraries(kidi_metal_lowering_bench PRIVATE
        kidi::kidi ${KIDI_FOUNDATION_FRAMEWORK} ${KIDI_METAL_FRAMEWORK} ${KIDI_MPSGRAPH_FRAMEWORK})
    set_target_properties(kidi_metal_packed_bench kidi_metal_int8_bench kidi_metal_lowering_bench
        PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

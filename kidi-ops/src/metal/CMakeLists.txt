set(KIDI_MPS_GENERATED "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${KIDI_MPS_GENERATED}")

set(KIDI_MPS_METAL_SOURCES)
foreach(kernel command_batch eager_kernels quantized_linear vq_kernels mpp_kernels)
    set(source "${CMAKE_CURRENT_SOURCE_DIR}/${kernel}.metal")
    list(APPEND KIDI_MPS_METAL_SOURCES "${source}")
    string(TOUPPER "${kernel}" symbol)
    kidi_embed_text("${source}" "${KIDI_MPS_GENERATED}/${kernel}_metal_source.h" "KIDI_${symbol}_METAL_SOURCE")
endforeach()

kidi_ops_add_backend(metal
    command_batch.mm
    graph.mm
    operators.cpp
    quantized_linear.mm
    eager_kernels.mm
    storage.mm
    ${KIDI_MPS_METAL_SOURCES}
)
set_source_files_properties(${KIDI_MPS_METAL_SOURCES} PROPERTIES HEADER_FILE_ONLY TRUE)
set_source_files_properties(command_batch.mm graph.mm quantized_linear.mm eager_kernels.mm storage.mm
    PROPERTIES COMPILE_OPTIONS "-fobjc-arc")
target_include_directories(kidi_ops_metal_backend PRIVATE "${kidi_SOURCE_DIR}/kidi-ops/src" "${KIDI_MPS_GENERATED}")
target_link_libraries(kidi_ops_metal_backend PRIVATE ynnpack ynnpack_composites)

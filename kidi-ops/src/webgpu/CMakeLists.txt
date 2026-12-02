kidi_ops_add_backend(webgpu
    operators.cpp
    storage.cpp
)
target_link_libraries(kidi_ops_webgpu_backend PRIVATE nlohmann_json::nlohmann_json)
target_compile_definitions(kidi PUBLIC KIDI_HAS_WEBGPU=1)

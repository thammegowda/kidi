if(TARGET kidi::checkpoint_packages)
    return()
endif()

set(KIDI_CHECKPOINT_GENERATED "${CMAKE_BINARY_DIR}/generated/checkpoint")
file(MAKE_DIRECTORY "${KIDI_CHECKPOINT_GENERATED}")
set(KIDI_PACKAGE_SOURCE "${CMAKE_CURRENT_LIST_DIR}/../kidi/checkpoint/packages.jsonl")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KIDI_PACKAGE_SOURCE}")
file(READ "${KIDI_PACKAGE_SOURCE}" KIDI_EMBEDDED_TEXT)
set(KIDI_EMBEDDED_SYMBOL KIDI_PACKAGE_SPECS_JSONL)
configure_file("${CMAKE_CURRENT_LIST_DIR}/embed_text.h.in" "${KIDI_CHECKPOINT_GENERATED}/packages_jsonl.h" @ONLY)

add_library(kidi_checkpoint_packages STATIC "${CMAKE_CURRENT_LIST_DIR}/../kidi/checkpoint/packages.cpp")
add_library(kidi::checkpoint_packages ALIAS kidi_checkpoint_packages)
target_compile_features(kidi_checkpoint_packages PUBLIC cxx_std_23)
target_include_directories(kidi_checkpoint_packages PUBLIC "${CMAKE_CURRENT_LIST_DIR}/.."
    PRIVATE "${KIDI_CHECKPOINT_GENERATED}")
target_link_libraries(kidi_checkpoint_packages PRIVATE yaml-cpp::yaml-cpp)

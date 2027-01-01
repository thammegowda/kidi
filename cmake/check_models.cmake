# cmake -DROOT=<repository> -P cmake/check_models.cmake
# Fails when shared code includes a model's folder, or one model includes another's without an explicit precursor
# dependency. Qwen4 intentionally extends Qwen3.5; unrelated models must keep shared code in kidi/layers or kidi/model.
cmake_minimum_required(VERSION 3.24)
set(KIDI_MODEL_DEPENDENCIES_qwen4 qwen3_5)
file(GLOB_RECURSE sources
    "${ROOT}/kidi/*.cpp" "${ROOT}/kidi/*.h" "${ROOT}/kidi-agent/*.cpp" "${ROOT}/kidi-agent/*.h"
    "${ROOT}/kidi-ops/src/*.cpp" "${ROOT}/kidi-ops/src/*.h" "${ROOT}/kidi-ops/src/*.mm" "${ROOT}/kidi-ops/src/*.cu"
    "${ROOT}/tests/kidi/model/*/*.cpp" "${ROOT}/tests/kidi/model/*/*.h")
set(violations "")
foreach(source IN LISTS sources)
    file(RELATIVE_PATH path "${ROOT}" "${source}")
    set(owner "")
    if(path MATCHES "^(tests/)?kidi/model/([^/]+)/")
        set(owner "${CMAKE_MATCH_2}")
    endif()
    set(dependencies "${KIDI_MODEL_DEPENDENCIES_${owner}}")
    file(STRINGS "${source}" includes REGEX "^#include \"kidi/model/[^/\"]+/")
    foreach(line IN LISTS includes)
        string(REGEX MATCH "kidi/model/([^/\"]+)/[^\"]*" header "${line}")
        if(NOT CMAKE_MATCH_1 STREQUAL owner AND NOT CMAKE_MATCH_1 IN_LIST dependencies)
            string(APPEND violations "\n  ${path} includes ${header}")
        endif()
    endforeach()
endforeach()
if(violations)
    message(FATAL_ERROR "model code is used outside its folder:${violations}")
endif()

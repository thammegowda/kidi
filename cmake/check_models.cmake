# cmake -DROOT=<repository> -P cmake/check_models.cmake
# Fails when shared code includes a model's folder, or one model includes another's, so that adding or removing a
# model stays a change to its own folder and its tests. Code two models need belongs in kidi/layers or kidi/model.
cmake_minimum_required(VERSION 3.24)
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
    file(STRINGS "${source}" includes REGEX "^#include \"kidi/model/[^/\"]+/")
    foreach(line IN LISTS includes)
        string(REGEX MATCH "kidi/model/([^/\"]+)/[^\"]*" header "${line}")
        if(NOT CMAKE_MATCH_1 STREQUAL owner)
            string(APPEND violations "\n  ${path} includes ${header}")
        endif()
    endforeach()
endforeach()
if(violations)
    message(FATAL_ERROR "model code is used outside its folder:${violations}")
endif()

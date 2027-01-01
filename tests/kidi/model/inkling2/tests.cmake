if(KIDI_ENABLE_CUDA)
    # These checkpoints do not fit together on the single-GPU two-slot fallback.
    kidi_add_test(kidi_inkling2_test ${CMAKE_CURRENT_LIST_DIR}/model_test.cpp LABELS native cuda RESOURCE_LOCK inkling2_model)
endif()
if(KIDI_BUILD_INTEGRATION_TESTS)
    # Real-checkpoint CPU INT8 regression (~26 GB cache, 64 GiB of RAM); kept out of the fast `make test` loop.
    kidi_add_test(kidi_inkling2_cpu_test ${CMAKE_CURRENT_LIST_DIR}/cpu_test.cpp RESOURCE_LOCK inkling2_model)
    # Stable source code for the teacher-forced prefill quality check.
    target_compile_definitions(kidi_inkling2_cpu_test PRIVATE
        KIDI_INKLING2_TEXT_FIXTURE="${KIDI_THIRD_PARTY_DIR}/ynnpack-dev/third_party/googletest/googletest/src/gtest.cc")
endif()
kidi_add_test(kidi_inkling2_vision_test ${CMAKE_CURRENT_LIST_DIR}/vision_test.cpp SIMD)
target_compile_definitions(kidi_inkling2_vision_test
                           PRIVATE KIDI_INKLING2_VISION_FIXTURE="${CMAKE_CURRENT_LIST_DIR}/data/vision")
kidi_add_test(kidi_inkling2_package_test ${CMAKE_CURRENT_LIST_DIR}/package_test.cpp)
kidi_add_test(kidi_inkling2_tool_format_test ${CMAKE_CURRENT_LIST_DIR}/tool_format_test.cpp)

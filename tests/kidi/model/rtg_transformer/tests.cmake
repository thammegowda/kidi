if(KIDI_BUILD_INTEGRATION_TESTS)
    if(NOT KIDI_ENABLE_CUDA)
        add_test(NAME kidi_rtg_regression_test COMMAND "${KIDI_TEST_PYTHON}"
            "${CMAKE_CURRENT_LIST_DIR}/regression.py" run --binary "$<TARGET_FILE:kidi_cli>"
            --backend "${KIDI_TEST_BACKEND}" --threads "${KIDI_TEST_THREADS}" --min-chrf "${KIDI_TEST_MIN_CHRF}")
        set_tests_properties(kidi_rtg_regression_test PROPERTIES LABELS regression WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}")
    else()
        message(STATUS "RTG regression excluded: RTG does not support the CUDA backend")
    endif()
endif()

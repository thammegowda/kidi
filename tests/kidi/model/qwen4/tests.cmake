kidi_add_test(kidi_qwen4_test ${CMAKE_CURRENT_LIST_DIR}/model_test.cpp SIMD LABELS ${KIDI_MODEL_TEST_LABELS})
target_compile_definitions(kidi_qwen4_test PRIVATE KIDI_QWEN4_FIXTURE="${CMAKE_CURRENT_LIST_DIR}/data/text")

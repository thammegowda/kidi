kidi_add_test(kidi_qwen3_5_test ${CMAKE_CURRENT_LIST_DIR}/model_test.cpp LABELS ${KIDI_MODEL_TEST_LABELS})
target_compile_definitions(kidi_qwen3_5_test PRIVATE KIDI_QWEN3_5_FIXTURE="${CMAKE_CURRENT_LIST_DIR}/data/text"
                                                     KIDI_QWEN3_5_VISION_FIXTURE="${CMAKE_CURRENT_LIST_DIR}/data/vision")
kidi_add_test(kidi_qwen3_5_package_test ${CMAKE_CURRENT_LIST_DIR}/package_test.cpp)
target_compile_definitions(kidi_qwen3_5_package_test PRIVATE
    KIDI_HUB_FIXTURE="${PROJECT_SOURCE_DIR}/tests/data/hub/tiny-f32-2x2/model.safetensors")

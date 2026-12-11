find_package(doctest CONFIG REQUIRED)
add_library(test_utils STATIC
    test_utils.cpp
    test_utils.hpp
)
target_include_directories(test_utils PUBLIC
    "${PROJECT_SOURCE_DIR}/birdhub/video"
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(test_utils PUBLIC 
    Video 
    ${OpenCV_LIBS}
)


add_executable(all_tests main.cpp test_video.cpp test_events.cpp test_detection.cpp test_recorder.cpp test_orchestration.cpp test_bird_detector.cpp test_single_class_sequence_detector.cpp test_motion_activated_detector.cpp test_effectors.cpp test_remote_events.cpp test_pixel_format.cpp test_onnx_info.cpp test_health_reporter.cpp test_live_view.cpp)
target_include_directories(all_tests PUBLIC
                         "${PROJECT_BINARY_DIR}"
                         "${PROJECT_SOURCE_DIR}/birdhub/video"
                         "${PROJECT_SOURCE_DIR}/birdhub/events"
                         "${PROJECT_SOURCE_DIR}/birdhub/detection"
                        "${PROJECT_SOURCE_DIR}/birdhub/orchestration"
                         "${PROJECT_SOURCE_DIR}/birdhub/recording"
                         "${PROJECT_SOURCE_DIR}/birdhub/memory_management"
                         "${PROJECT_SOURCE_DIR}/birdhub/effectors"
                         "${PROJECT_SOURCE_DIR}/birdhub/remote_events"
                         ${OpenCV_INCLUDE_DIRS}
                         )
target_link_libraries(all_tests PRIVATE doctest::doctest ${OpenCV_LIBS})
target_link_libraries(all_tests PUBLIC Events Video Detection Orchestration Recorder MemoryManagement test_utils Effectors RemoteEvents)

# add executable for e2e test files
add_executable(e2e_tests main.cpp test_e2e_integration.cpp test_server_fixtures.cpp)
target_include_directories(e2e_tests PUBLIC
                           "${PROJECT_BINARY_DIR}"
                           "${PROJECT_SOURCE_DIR}/birdhub/video"
                           "${PROJECT_SOURCE_DIR}/birdhub/events"
                           "${PROJECT_SOURCE_DIR}/birdhub/detection"
                           "${PROJECT_SOURCE_DIR}/birdhub/orchestration"
                           "${PROJECT_SOURCE_DIR}/birdhub/recording"
                           "${PROJECT_SOURCE_DIR}/birdhub/memory_management"
                           "${PROJECT_SOURCE_DIR}/birdhub/effectors"
                           "${PROJECT_SOURCE_DIR}/birdhub/remote_events"
                           ${OpenCV_INCLUDE_DIRS}
                           )
target_compile_definitions(e2e_tests PRIVATE BIRDHUB_SERVER_DIR="${CMAKE_SOURCE_DIR}/birdhub-server")
target_link_libraries(e2e_tests PRIVATE doctest::doctest ${OpenCV_LIBS})
target_link_libraries(e2e_tests PUBLIC Events Video Detection Orchestration Recorder MemoryManagement test_utils Effectors RemoteEvents)

# add executable for performance test files  
add_executable(perf_tests main.cpp test_e2e_performance.cpp)
target_include_directories(perf_tests PUBLIC
                           "${PROJECT_BINARY_DIR}"
                           "${PROJECT_SOURCE_DIR}/birdhub/video"
                           "${PROJECT_SOURCE_DIR}/birdhub/events"
                           "${PROJECT_SOURCE_DIR}/birdhub/detection"
                           "${PROJECT_SOURCE_DIR}/birdhub/orchestration"
                           "${PROJECT_SOURCE_DIR}/birdhub/recording"
                           "${PROJECT_SOURCE_DIR}/birdhub/memory_management"
                           ${OpenCV_INCLUDE_DIRS}
                           )
target_link_libraries(perf_tests PRIVATE doctest::doctest ${OpenCV_LIBS})
target_link_libraries(perf_tests PUBLIC Events Video Detection Orchestration Recorder MemoryManagement test_utils)

# Tests read fixtures (weights/, tests/test_videos/) relative to the repo root.
add_test(NAME all_tests COMMAND all_tests WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})

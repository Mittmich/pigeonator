cmake_minimum_required(VERSION 3.22)

project(pigeonator CXX)

# Dependencies come from Conan: configure with
#   -DCMAKE_TOOLCHAIN_FILE=build/conan_toolchain.cmake
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

# -DPGN_SANITIZER=thread (or address) instruments our own code; use with a
# Debug or RelWithDebInfo build to find data races between the worker threads.
set(PGN_SANITIZER "" CACHE STRING "Sanitizer to build with: thread, address or empty")
if(PGN_SANITIZER)
    add_compile_options(-fsanitize=${PGN_SANITIZER} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${PGN_SANITIZER})
endif()

find_package(OpenCV REQUIRED)
find_package(doctest REQUIRED)
find_package(CLI11 REQUIRED)
find_package(httplib REQUIRED)
find_package(nlohmann_json REQUIRED)
#include_directories( ${OpenCV_INCLUDE_DIRS} )

#find_package(PkgConfig REQUIRED)
#pkg_check_modules(LIBCAMERA REQUIRED libcamera)


# add shared libraries

add_subdirectory(birdhub/logging)
add_subdirectory(birdhub/video)
add_subdirectory(birdhub/events)
add_subdirectory(birdhub/orchestration)
add_subdirectory(birdhub/recording)
add_subdirectory(birdhub/detection)
add_subdirectory(birdhub/memory_management)
add_subdirectory(birdhub/effectors)
add_subdirectory(birdhub/remote_events)

# app

add_executable(pgn birdhub/birdhub.cpp)
# Sent in the health reports. Taken from git when configuring, or given with
# -DPGN_VERSION=... (e.g. for a copy of the source without .git).
if(NOT PGN_VERSION)
    execute_process(
        COMMAND git describe --always --dirty
        WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
        OUTPUT_VARIABLE PGN_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET)
endif()
if(NOT PGN_VERSION)
    set(PGN_VERSION "unknown")
endif()
target_compile_definitions(pgn PRIVATE PGN_VERSION="${PGN_VERSION}")
add_executable(example birdhub/example.cpp)
add_executable(run_onnx_on_video birdhub/run_onnx_on_video.cpp)
add_executable(track_video birdhub/track_video.cpp)
#target_include_directories(pgn PUBLIC ${LIBCAMERA_INCLUDE_DIRS})
target_include_directories(pgn PRIVATE 
        "${PROJECT_BINARY_DIR}"
        "${PROJECT_SOURCE_DIR}/birdhub/video"
        "${PROJECT_SOURCE_DIR}/birdhub/orchestration"
        "${PROJECT_SOURCE_DIR}/birdhub/events"
        "${PROJECT_SOURCE_DIR}/birdhub/detection"
        "${PROJECT_SOURCE_DIR}/birdhub/recording"
        "${PROJECT_SOURCE_DIR}/birdhub/memory_management"
        "${PROJECT_SOURCE_DIR}/birdhub/effectors"
        "${PROJECT_SOURCE_DIR}/birdhub/remote_events"
        "${PROJECT_SOURCE_DIR}/birdhub/logging"
        ${OpenCV_INCLUDE_DIRS} )
target_include_directories(run_onnx_on_video PRIVATE 
        "${PROJECT_BINARY_DIR}"
        "${PROJECT_SOURCE_DIR}/birdhub/video"
        "${PROJECT_SOURCE_DIR}/birdhub/orchestration"
        "${PROJECT_SOURCE_DIR}/birdhub/events"
        "${PROJECT_SOURCE_DIR}/birdhub/detection"
        "${PROJECT_SOURCE_DIR}/birdhub/recording"
        "${PROJECT_SOURCE_DIR}/birdhub/memory_management"        ${OpenCV_INCLUDE_DIRS} )
target_link_libraries(pgn PRIVATE ${LIBCAMERA_LIBRARIES} opencv::opencv CLI11::CLI11 Video Events Orchestration Detection Recorder MemoryManagement Effectors RemoteEvents Logger)
target_link_libraries(example PRIVATE ${LIBCAMERA_LIBRARIES} opencv::opencv Video Events Orchestration Detection Recorder MemoryManagement)
target_link_libraries(run_onnx_on_video PRIVATE ${LIBCAMERA_LIBRARIES} opencv::opencv Video Events Orchestration Detection Recorder MemoryManagement)
target_link_libraries(track_video PRIVATE opencv::opencv CLI11::CLI11 Detection Events MemoryManagement Logger)
target_include_directories(track_video PRIVATE
        "${PROJECT_SOURCE_DIR}/birdhub/events"
        "${PROJECT_SOURCE_DIR}/birdhub/detection"
        "${PROJECT_SOURCE_DIR}/birdhub/memory_management"
        "${PROJECT_SOURCE_DIR}/birdhub/logging")
# tests

enable_testing()
add_subdirectory(tests/)
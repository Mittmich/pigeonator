add_library(Recorder recorder.hpp recorder.cpp)
find_package(nlohmann_json REQUIRED)
target_link_libraries(Recorder PRIVATE nlohmann_json::nlohmann_json)
target_include_directories(Recorder PUBLIC ${OpenCV_INCLUDE_DIRS})
target_include_directories(Recorder PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/../logging)
target_link_libraries(Recorder PUBLIC Logger)
target_include_directories(Recorder
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../video
)
target_link_libraries(Recorder
    PUBLIC
        Video
)

target_include_directories(Recorder
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../events
)
target_link_libraries(Recorder
    PUBLIC
        Events
)
target_include_directories(Recorder
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../memory_management
)
target_include_directories(Recorder
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/../detection
)
target_link_libraries(Recorder
    PUBLIC
        MemoryManagement
)
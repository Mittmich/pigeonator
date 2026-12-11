add_library(RemoteEvents
    remote_events.hpp remote_events.cpp
    system_stats.hpp system_stats.cpp
    health_reporter.hpp health_reporter.cpp
    live_view.hpp live_view.cpp
)
find_package(httplib REQUIRED)
find_package(nlohmann_json REQUIRED)

target_include_directories(RemoteEvents
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/../events
)
target_link_libraries(RemoteEvents
    PUBLIC
        Events
        MemoryManagement
        Logger
        httplib::httplib
        nlohmann_json::nlohmann_json
)

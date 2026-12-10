add_library(Events events.hpp events.cpp)
target_include_directories(Events PUBLIC ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
# Every module that subscribes to events runs its own thread.
target_link_libraries(Events PUBLIC opencv::opencv Threads::Threads)

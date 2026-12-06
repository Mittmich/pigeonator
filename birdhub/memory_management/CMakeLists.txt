add_library(MemoryManagement mm.hpp mm.cpp)
target_include_directories(MemoryManagement PUBLIC ${OpenCV_INCLUDE_DIRS} ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(MemoryManagement PUBLIC opencv::opencv)

# Standalone E8 lattice-codebook Linear prototype; no MNN dependency yet.
#   cmake -S tools/e8lattice -B build_e8 -DCMAKE_BUILD_TYPE=Release && cmake --build build_e8
cmake_minimum_required(VERSION 3.10)
project(MNNE8Lattice CXX)
set(CMAKE_CXX_STANDARD 11)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_library(MNNE8Linear STATIC ${CMAKE_CURRENT_LIST_DIR}/E8Linear.cpp)
target_compile_options(MNNE8Linear PRIVATE -O3 -fno-rtti -fno-exceptions)
add_executable(e8_test ${CMAKE_CURRENT_LIST_DIR}/e8_test.cpp)
target_compile_options(e8_test PRIVATE -O3 -fno-rtti -fno-exceptions)
target_link_libraries(e8_test MNNE8Linear)

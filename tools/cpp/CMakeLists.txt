# The libtorch load test for .plaud files (see plaud_load_test.cpp).
#   cmake -B build -DCMAKE_PREFIX_PATH=/path/to/libtorch && cmake --build build
#   build/plaud_load_test MODEL.plaud [OTHER.plaud] [reps=20] [intra_op_threads=1]
cmake_minimum_required(VERSION 3.25)
project(plaud_load_test CXX)
set(CMAKE_CXX_STANDARD 17)
find_package(Torch REQUIRED)
add_executable(plaud_load_test plaud_load_test.cpp)
target_link_libraries(plaud_load_test "${TORCH_LIBRARIES}")

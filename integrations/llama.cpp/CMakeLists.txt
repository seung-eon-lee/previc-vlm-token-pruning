# PreViC for llama.cpp: helper library previc-mtmd and an example program.
#
#   cmake -S integrations/llama.cpp -B build-llama -DCMAKE_BUILD_TYPE=Release [-DGGML_CUDA=ON]
#         [-DLLAMA_CPP_DIR=/path/to/llama.cpp]
#
# Without LLAMA_CPP_DIR, the llama.cpp commit this was tested with is downloaded.
cmake_minimum_required(VERSION 3.18)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
project(previc_llama_cpp LANGUAGES C CXX)

set(LLAMA_CPP_DIR "" CACHE PATH "Existing llama.cpp source tree (empty: download the tested commit)")
set(PREVIC_LLAMA_CPP_COMMIT "525dba5653262812d0a607e9ef1d81a9c74a2fee" CACHE STRING "llama.cpp commit to download")
option(PREVIC_LLAMA_BUILD_EXAMPLE "Build previc-mtmd-example" ON)
option(PREVIC_LLAMA_BUILD_TESTS "Build test-previc-mtmd" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# llama.cpp: only the libraries llama and mtmd (skipped if a parent project already added them)
if(TARGET llama AND NOT TARGET mtmd)
  message(FATAL_ERROR "previc: your project already adds llama.cpp, but without libmtmd. "
                      "Set LLAMA_BUILD_MTMD to ON before adding llama.cpp.")
endif()
if(NOT TARGET mtmd)
  set(LLAMA_BUILD_COMMON OFF CACHE BOOL "")
  set(LLAMA_BUILD_TESTS OFF CACHE BOOL "")
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "")
  set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "")
  set(LLAMA_BUILD_SERVER OFF CACHE BOOL "")
  set(LLAMA_BUILD_APP OFF CACHE BOOL "")
  set(LLAMA_BUILD_MTMD ON CACHE BOOL "")
  if(LLAMA_CPP_DIR)
    add_subdirectory(${LLAMA_CPP_DIR} ${CMAKE_BINARY_DIR}/llama.cpp EXCLUDE_FROM_ALL)
  else()
    include(FetchContent)
    FetchContent_Declare(llama_cpp
      URL https://github.com/ggml-org/llama.cpp/archive/${PREVIC_LLAMA_CPP_COMMIT}.tar.gz)
    FetchContent_MakeAvailable(llama_cpp)
  endif()
endif()

if(NOT TARGET previc_static)
  set(PREVIC_BUILD_TESTS OFF CACHE BOOL "")
  add_subdirectory(${CMAKE_CURRENT_SOURCE_DIR}/../.. ${CMAKE_BINARY_DIR}/previc EXCLUDE_FROM_ALL)
endif()

add_library(previc-mtmd STATIC previc-mtmd.cpp)
target_include_directories(previc-mtmd PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(previc-mtmd PUBLIC mtmd llama previc_static)
if(NOT MSVC)
  target_compile_options(previc-mtmd PRIVATE -Wall -Wextra)
endif()

if(PREVIC_LLAMA_BUILD_EXAMPLE)
  add_executable(previc-mtmd-example example.cpp)
  target_link_libraries(previc-mtmd-example PRIVATE previc-mtmd)
endif()

if(PREVIC_LLAMA_BUILD_TESTS)
  add_executable(test-previc-mtmd test_previc_mtmd.cpp)
  target_link_libraries(test-previc-mtmd PRIVATE previc-mtmd)
endif()

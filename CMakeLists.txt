cmake_minimum_required(VERSION 3.15)
project(previc VERSION 0.1.0 LANGUAGES C CXX)

option(PREVIC_OPENMP "Parallelise residual scoring with OpenMP" ON)
option(PREVIC_BUILD_TESTS "Build C/C++ tests" ON)
option(PREVIC_PYTHON "Build the shared library into the Python package (scikit-build-core)" OFF)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

add_library(previc SHARED core/src/previc.c)
target_include_directories(previc PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/core/include>
  $<INSTALL_INTERFACE:include>)
target_compile_definitions(previc PRIVATE PREVIC_BUILD_SHARED)
set_target_properties(previc PROPERTIES C_VISIBILITY_PRESET hidden)
if(NOT PREVIC_PYTHON)
  # Wheels cannot store the libprevic.so -> .so.0 -> .so.0.1.0 symlinks; they would hold 3 copies.
  set_target_properties(previc PROPERTIES VERSION ${PROJECT_VERSION} SOVERSION 0)
endif()
if(NOT MSVC)
  target_link_libraries(previc PRIVATE m)
  target_compile_options(previc PRIVATE -Wall -Wextra -O3)
endif()

add_library(previc_static STATIC core/src/previc.c)
target_include_directories(previc_static PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/core/include>
  $<INSTALL_INTERFACE:include>)
if(NOT MSVC)
  target_link_libraries(previc_static PUBLIC m)
  target_compile_options(previc_static PRIVATE -O3)
endif()

if(PREVIC_OPENMP)
  find_package(OpenMP COMPONENTS C)
  if(OpenMP_C_FOUND)
    target_link_libraries(previc PRIVATE OpenMP::OpenMP_C)
    target_link_libraries(previc_static PUBLIC OpenMP::OpenMP_C)
  endif()
endif()

if(PREVIC_PYTHON)
  install(TARGETS previc LIBRARY DESTINATION previc RUNTIME DESTINATION previc)
else()
  include(GNUInstallDirs)
  install(TARGETS previc previc_static EXPORT previcTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
  install(FILES core/include/previc.h core/include/previc.hpp DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
  install(EXPORT previcTargets NAMESPACE previc:: DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/previc)
endif()

if(PREVIC_BUILD_TESTS AND NOT PREVIC_PYTHON)
  enable_testing()
  add_executable(test_previc_c core/tests/test_previc.c)
  target_link_libraries(test_previc_c PRIVATE previc_static)
  add_test(NAME previc_c COMMAND test_previc_c)
  add_executable(test_previc_cpp core/tests/test_previc.cpp)
  target_link_libraries(test_previc_cpp PRIVATE previc_static)
  add_test(NAME previc_cpp COMMAND test_previc_cpp)
endif()

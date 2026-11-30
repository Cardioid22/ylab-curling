cmake_minimum_required(VERSION 3.26)
project(dc4_rl_sim LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

# Official DigitalCurling library (DC4 generation), pinned.
# Only the core headers and the FCV1 simulator are used.
set(DIGITALCURLING_BUILD_PLAYERS OFF CACHE BOOL "" FORCE)
set(DIGITALCURLING_BUILD_PLUGIN_LOADER OFF CACHE BOOL "" FORCE)
set(DIGITALCURLING_BUILD_TEST OFF CACHE BOOL "" FORCE)
set(DIGITALCURLING_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(UUIDV7LIB_FORCE_NATIVE ON CACHE BOOL "" FORCE)

include(FetchContent)
FetchContent_Declare(
  digitalcurling
  GIT_REPOSITORY https://github.com/digitalcurling/DigitalCurling.git
  GIT_TAG        bc62fe3d0b0fae3672f8a53aff8458fdfd391c22
)
FetchContent_MakeAvailable(digitalcurling)

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c "import pybind11; print(pybind11.get_cmake_dir())"
                OUTPUT_VARIABLE pybind11_DIR OUTPUT_STRIP_TRAILING_WHITESPACE)
find_package(pybind11 CONFIG REQUIRED)

pybind11_add_module(dcsim cpp/dcsim.cpp $<TARGET_OBJECTS:digitalcurling_simulator_fcv1_obj>)
target_include_directories(dcsim PRIVATE
  ${digitalcurling_SOURCE_DIR}/src/simulator/src/fcv1)
target_link_libraries(dcsim PRIVATE digitalcurling::plugin_api box2d)
if(MSVC)
  target_compile_options(dcsim PRIVATE /utf-8 /O2)
endif()

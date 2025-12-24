cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(flash-attn LANGUAGES CXX CUDA)

set(EXECUTABLE_OUTPUT_PATH ${CMAKE_SOURCE_DIR}/out)
set(LIBRARY_OUTPUT_PATH ${CMAKE_SOURCE_DIR})
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_PREFIX_PATH 
  "/path/to/.venv/lib/python3.11/site-packages" ; 
  ${CMAKE_PREFIX_PATH}
)

find_package(Python3 COMPONENTS Interpreter Development REQUIRED)
find_package(Torch REQUIRED)

add_library(flash-attn SHARED 
  main.cpp  
  flash_v1.cu
  flash_v2.cu
)
target_compile_definitions(flash-attn PRIVATE _GLIBCXX_USE_CXX11_ABI=1)
target_compile_options(flash-attn PRIVATE
  $<$<COMPILE_LANGUAGE:CXX>:-O3>
  $<$<COMPILE_LANGUAGE:CUDA>:-O3;--use_fast_math;-Xcompiler=-fPIC;-D_GLIBCXX_USE_CXX11_ABI=1>
)

target_link_directories(flash-attn PRIVATE 
  "/path/to/.venv/lib/python3.11/site-packages/torch/lib"
)
target_link_libraries(flash-attn PRIVATE
  ${TORCH_LIBRARIES}
  torch_python
  Python3::Python
)
set_target_properties(flash-attn PROPERTIES
  CXX_STANDARD 17
  CUDA_STANDARD 17
  PREFIX ""
  OUTPUT_NAME "flash_attn"
  SUFFIX ".so"
)
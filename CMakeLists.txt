cmake_minimum_required(VERSION 3.26)
project(lightops LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")
include(CUDAArchFlags)

# Selective module build: e.g. -DLIGHTOPS_BUILD_MODULES="norm_residual;moe;kda"
set(LIGHTOPS_BUILD_MODULES "ALL" CACHE STRING "Semicolon-separated list of kernel modules to build, or ALL")

find_package(Python3 REQUIRED COMPONENTS Interpreter Development.Module)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import torch; print(torch.utils.cmake_prefix_path)"
    OUTPUT_VARIABLE TORCH_CMAKE_PREFIX_PATH
    OUTPUT_STRIP_TRAILING_WHITESPACE
    RESULT_VARIABLE TORCH_CMD_RES
)
if(NOT TORCH_CMD_RES EQUAL 0)
    message(FATAL_ERROR "Failed to query torch.utils.cmake_prefix_path")
endif()
list(APPEND CMAKE_PREFIX_PATH "${TORCH_CMAKE_PREFIX_PATH}")
find_package(Torch REQUIRED)

# Reusable header-only C++/CUDA primitives library
add_library(lightops_primitives INTERFACE)
target_include_directories(lightops_primitives INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/include"
)

# Optional CUTLASS include path (compiler-level template headers only)
if(DEFINED ENV{CUTLASS_DIR})
    target_include_directories(lightops_primitives INTERFACE "$ENV{CUTLASS_DIR}/include")
elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass/include")
    target_include_directories(lightops_primitives INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/third_party/cutlass/include")
endif()

set(ALL_KERNEL_MODULES
    norm_residual
    quant
    kda
    dsa
    gemm
    moe
    comm
    spec
    memory
)

if(LIGHTOPS_BUILD_MODULES STREQUAL "ALL")
    set(ENABLED_MODULES ${ALL_KERNEL_MODULES})
else()
    set(ENABLED_MODULES ${LIGHTOPS_BUILD_MODULES})
endif()

set(LIGHTOPS_KERNEL_LIBS "")
foreach(mod IN LISTS ENABLED_MODULES)
    set(mod_dir "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/${mod}")
    if(EXISTS "${mod_dir}/CMakeLists.txt")
        add_subdirectory("${mod_dir}")
        if(TARGET "lightops_${mod}")
            list(APPEND LIGHTOPS_KERNEL_LIBS "lightops_${mod}")
            add_compile_definitions("LIGHTOPS_HAS_${mod}=1")
        endif()
    endif()
endforeach()

Python3_add_library(_lightops_C MODULE WITH_SOABI
    csrc/bindings/torch_bindings.cpp
)
target_link_libraries(_lightops_C PRIVATE
    lightops_primitives
    ${LIGHTOPS_KERNEL_LIBS}
    "${TORCH_LIBRARIES}"
)
set_target_properties(_lightops_C PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/python/lightops"
)

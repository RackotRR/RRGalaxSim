cmake_minimum_required(VERSION 3.29)
project(rrgsim_processor LANGUAGES CXX CUDA)

add_library(${PROJECT_NAME} STATIC
    src/proc_processor.cpp
    src/proc_config.cpp
    src/proc_mesh.cu
)

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(${PROJECT_NAME}
    PRIVATE
        exprtk
        fmt::fmt
        rrgsim_io
    PUBLIC
        rrgsim_common
        rrgsim_mesh
)
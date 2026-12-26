cmake_minimum_required(VERSION 3.29)
project(rrgsim_mesh_io LANGUAGES CXX CUDA)

add_library(${PROJECT_NAME} STATIC
    src/m_print.cu
)

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(${PROJECT_NAME}
    PUBLIC
        rrgsim_common
    PRIVATE
        rrgsim_io
        rrgsim_mesh
)
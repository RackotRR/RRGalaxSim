cmake_minimum_required(VERSION 3.29)
project(rrgsim_mesh LANGUAGES CXX CUDA)

add_library(${PROJECT_NAME} STATIC
    src/m_common_mesh_solver.cu
    src/m_mesh_solver_rect.cu
    src/m_mesh_solver_sph.cu
    src/m_mesh_solver_polar.cu
)

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)

target_link_libraries(${PROJECT_NAME}
    PUBLIC
        rrgsim_common
)

add_subdirectory(io)

add_executable(${PROJECT_NAME}_test
    test/m_mesh_solver_rect_test.cu
    test/m_mesh_solver_sph_test.cu
    test/m_mesh_solver_test.cu
    test/main.cpp
)
target_link_libraries(${PROJECT_NAME}_test
    PUBLIC
        rrgsim_mesh
        MereTDD::MereTDD
)
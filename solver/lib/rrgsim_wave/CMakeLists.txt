cmake_minimum_required(VERSION 3.29)
project(rrgsim_wave LANGUAGES CXX CUDA)

# библиотека с общим кодом
add_library(${PROJECT_NAME} STATIC
    src/wave_common.cu
    src/wave_rect.cu
    src/wave_sph.cu
    src/wave_steady_checker.cu
)

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)

target_link_libraries(${PROJECT_NAME}
    PUBLIC
        rrgsim_common
        rrgsim_mesh
    PRIVATE
        rrgsim_io
        rrgsim_mesh_io
)


add_executable(${PROJECT_NAME}_test
    test/test_wave_sph.cu
    test/main.cpp
)
target_link_libraries(${PROJECT_NAME}_test
    PUBLIC
        rrgsim_wave
        MereTDD::MereTDD
)
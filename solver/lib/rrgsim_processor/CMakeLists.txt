cmake_minimum_required(VERSION 3.29)
project(rrgsim_processor LANGUAGES CXX)

add_library(${PROJECT_NAME} STATIC
    src/proc_processor.cpp
)

target_include_directories(${PROJECT_NAME}
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(${PROJECT_NAME}
    PRIVATE
        exprtk
        nlohmann_json
        fmt::fmt
)
cmake_minimum_required(VERSION 3.29)
project(rrgsim_processor_app LANGUAGES CXX)

add_executable(${PROJECT_NAME}
    src/processor.cpp
)
target_link_libraries(${PROJECT_NAME}
    PUBLIC
        rrgsim_processor
        fmt::fmt
)
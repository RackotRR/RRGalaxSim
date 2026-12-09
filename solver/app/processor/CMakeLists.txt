cmake_minimum_required(VERSION 3.29)
project(rrgsim_processor_app LANGUAGES CUDA CXX)

add_executable(${PROJECT_NAME}
    src/processor.cu
)
target_link_libraries(${PROJECT_NAME}
    PUBLIC
        rrgsim_processor
        fmt::fmt
)
set_target_properties(${PROJECT_NAME}
    PROPERTIES
        CUDA_RESOLVE_DEVICE_SYMBOLS ON
)
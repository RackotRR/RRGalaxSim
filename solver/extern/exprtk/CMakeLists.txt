cmake_minimum_required(VERSION 3.20)
project(RRTIME)

add_library(exprtk INTERFACE)
add_library(exprtk::exprtk ALIAS exprtk)

target_include_directories(exprtk
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
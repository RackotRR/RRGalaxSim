cmake_minimum_required(VERSION 3.20)
project(MereTDD)

add_library(MereTDD INTERFACE)
add_library(MereTDD::MereTDD ALIAS MereTDD)

target_include_directories(MereTDD
    INTERFACE
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)
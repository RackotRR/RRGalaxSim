#include "MereTDD/MereTDD.h"
#include <iostream>
#include <spdlog/spdlog.h>

int main() {
    spdlog::set_level(spdlog::level::err);
    return MereTDD::runTests(std::cout);
}
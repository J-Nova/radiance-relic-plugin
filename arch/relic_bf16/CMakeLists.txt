# Builds in radiance's tree, or standalone against an installed radiance
# (`cmake -S arch/relic_bf16 -B build -DCMAKE_PREFIX_PATH=<radiance prefix>`); see
# cmake/RadAddPlugin.cmake. The guard is what makes the same file work in both homes.
if(NOT COMMAND rad_add_plugin)
  cmake_minimum_required(VERSION 3.21)
  project(relic_bf16 LANGUAGES CXX)
  find_package(radiance REQUIRED)
  rad_plugin_defaults()
endif()

rad_add_plugin(relic_bf16 architectures SOURCES ${CMAKE_CURRENT_SOURCE_DIR}/relic_bf16.cpp)

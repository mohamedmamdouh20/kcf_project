cmake_minimum_required(VERSION 3.22)

# Source files
file(GLOB_RECURSE SOURCES source/*.cpp)

# K2 and K5 keep many vector registers in use. GCC's first scheduling pass reorders the loads so
# that they run out and values go to memory and back (seen in working_example), so it is off.
set_source_files_properties(source/K2_rvv.cpp source/K5_rvv.cpp
                            PROPERTIES COMPILE_OPTIONS "-fno-schedule-insns")

# Bare-metal library (gem5): nexus-am includes + freestanding flags.
add_library(${CMAKE_PROJECT_NAME}_gem5 STATIC ${SOURCES})
set_target_properties(${CMAKE_PROJECT_NAME}_gem5 PROPERTIES
                        CXX_STANDARD 20
                        CXX_EXTENSIONS OFF)

target_include_directories(${CMAKE_PROJECT_NAME}_gem5 PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/images
    ${NEXUS_AM_HOME}/am
    ${NEXUS_AM_HOME}/am/include
    ${NEXUS_AM_HOME}/libs/klib/include
    ${NEXUS_AM_HOME}/am/src/nemu/include
    ${NEXUS_AM_HOME}/am/src/xs/include)

# The RVV kernels use the types and constants of the scalar ones (K1Roi, K5Model, ...). After
# lib/include, so that lib's own image_Add.hpp is found before the reference one.
target_include_directories(${CMAKE_PROJECT_NAME}_gem5 PRIVATE
    ${CMAKE_SOURCE_DIR}/test/reference/include)

# nexus-am defines are needed to compile image.hpp's riscv_port.hpp include.
target_compile_options(${CMAKE_PROJECT_NAME}_gem5 PUBLIC ${RISCV_AM_DEFINE_FLAGS})
target_compile_options(${CMAKE_PROJECT_NAME}_gem5 PRIVATE ${RISCV_BAREMETAL_COMPILE_FLAGS})

# Hosted library (qemu-user): project headers only, no nexus-am or freestanding.
add_library(${CMAKE_PROJECT_NAME}_qemu STATIC ${SOURCES})
set_target_properties(${CMAKE_PROJECT_NAME}_qemu PROPERTIES
                        CXX_STANDARD 20
                        CXX_EXTENSIONS OFF)

target_include_directories(${CMAKE_PROJECT_NAME}_qemu PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_include_directories(${CMAKE_PROJECT_NAME}_qemu PRIVATE   # after lib/include, as above
    ${CMAKE_SOURCE_DIR}/test/reference/include)

# Hosted glibc build: counter stale global freestanding flags in CMAKE_*_FLAGS cache.
target_compile_options(${CMAKE_PROJECT_NAME}_qemu PRIVATE
  -fno-freestanding -fbuiltin)

target_compile_definitions(${CMAKE_PROJECT_NAME}_qemu PUBLIC RISCV_QEMU)

# The two libraries need each other: the RVV kernels call ref::fft2, and the tracker in reference
# calls the RVV kernels. Saying so makes CMake list both twice when linking.
target_link_libraries(${CMAKE_PROJECT_NAME}_gem5 INTERFACE reference_gem5)
target_link_libraries(${CMAKE_PROJECT_NAME}_qemu INTERFACE reference_qemu)

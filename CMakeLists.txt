CMAKE_MINIMUM_REQUIRED(VERSION 3.10)

project(ModelDeployTensorRT CXX)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

#add_compile_options(-g)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

include_directories(${CMAKE_SOURCE_DIR}/src)

add_executable(ModelDeployTensorRT
    src/main.cpp
    src/deploy/ModelDeployHelper.cpp
    src/deploy/ModelDeployTensorRT.cpp
)

file(COPY ${CMAKE_SOURCE_DIR}/assets/fishOne.jpg DESTINATION ${CMAKE_BINARY_DIR})

option(LLMDEPLOY_BUILD_TESTS "Build unit tests" ON)
if(LLMDEPLOY_BUILD_TESTS)
  enable_testing()
  add_subdirectory(test)
endif()

target_link_libraries(ModelDeployTensorRT 
${OpenCV_LIBS} 
${CUDA_LIBRARIES}
nvinfer 
nvonnxparser
)

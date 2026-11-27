CMAKE_MINIMUM_REQUIRED(VERSION 3.10)

project(ModelDeployTensorRT CXX)
set(CMAKE_CXX_STANDARD 17)

add_compile_options(-g)

find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

# src 根目录加入 include 搜索路径, 使 "core/..."、"deploy/..." 形式的 include 生效
include_directories(${CMAKE_SOURCE_DIR}/src)

add_executable(ModelDeployTensorRT
    src/main.cpp
    src/core/BoundedQueue.hpp
    src/core/NvtxRange.h
    src/core/ThreadPool.hpp
    src/deploy/IModelDeploy.h
    src/deploy/LabelString.h
    src/deploy/Logger.h
    src/deploy/ModelDeployHelper.cpp
    src/deploy/ModelDeployHelper.h
    src/deploy/ModelDeployTensorRT.cpp
    src/deploy/ModelDeployTensorRT.h
    src/pipeline/InferPipeline.hpp
)

file(COPY ${CMAKE_SOURCE_DIR}/assets/fishOne.jpg DESTINATION ${CMAKE_BINARY_DIR})

# ---------------- 单元测试 (gtest) ----------------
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

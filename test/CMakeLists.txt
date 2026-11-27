# 单元测试 (gtest)
find_package(GTest REQUIRED)

# 测试资产路径 (fishOne.jpg) 以编译定义传给测试
set(LLMDEPLOY_TEST_ASSET "${CMAKE_SOURCE_DIR}/assets/fishOne.jpg")

function(llmdeploy_add_test name)
  cmake_parse_arguments(ARG "" "" "SRCS;LIBS" ${ARGN})
  add_executable(${name} ${name}.cpp ${ARG_SRCS})
  target_include_directories(${name} PRIVATE ${CMAKE_SOURCE_DIR}/src)
  target_compile_definitions(${name} PRIVATE TEST_ASSET="${LLMDEPLOY_TEST_ASSET}")
  target_link_libraries(${name} GTest::gtest_main pthread ${ARG_LIBS})
  add_test(NAME ${name} COMMAND ${name})
endfunction()

llmdeploy_add_test(test_bounded_queue)
llmdeploy_add_test(test_thread_pool)
# 流水线测试用到 ModelDeployHelper::PreprocessImage 的实现 -> 编入源文件并链 OpenCV
llmdeploy_add_test(test_infer_pipeline
  SRCS ${CMAKE_SOURCE_DIR}/src/deploy/ModelDeployHelper.cpp
  LIBS ${OpenCV_LIBS})
# 真机端到端推理测试 (迁移自 src/main.cpp): 需要 GPU/TensorRT 与 onnx 模型
# 模型路径经环境变量 LLMDEPLOY_ONNX_MODEL 传入, 未设置时测试自动 GTEST_SKIP
llmdeploy_add_test(test_ModelDeployTensorRT
  SRCS ${CMAKE_SOURCE_DIR}/src/deploy/ModelDeployHelper.cpp
       ${CMAKE_SOURCE_DIR}/src/deploy/ModelDeployTensorRT.cpp
  LIBS ${OpenCV_LIBS} ${CUDA_LIBRARIES} nvinfer nvonnxparser)

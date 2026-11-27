// 真实端到端推理流程测试 (迁移自 src/main.cpp 的测试流程)
// 前置条件: GPU + TensorRT 运行时 + onnx 模型, 模型路径由环境变量指定:
//   LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx ./test_ModelDeployTensorRT
// 未设置环境变量时自动 GTEST_SKIP, 无 GPU/模型的 CI 环境不受影响
#include "deploy/IModelDeploy.h"
#include "pipeline/InferPipeline.hpp"
#include "deploy/LabelString.h"
#include "deploy/ModelDeployHelper.h"
#include "deploy/ModelDeployTensorRT.h"

#include <gtest/gtest.h>

#include <chrono>
#include <atomic>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace {

constexpr int kInputH = 224;
constexpr int kInputW = 224;
const nvinfer1::Dims kInputDims{4, {1, 3, kInputH, kInputW}};
// 批量类 case 的统一帧数, 各 case 用同一帧数跑, 输出 img/s 即可横向对比
constexpr int kBatchCount = 32;

// 加载真实模型, 进程内只加载一次 (engine 有磁盘缓存, 首次构建较慢)
// 返回空指针表示环境变量未设置, 调用方应 GTEST_SKIP
std::shared_ptr<IModelDeploy> GetOrLoadModel() {
  static const std::shared_ptr<IModelDeploy> model = [] {
    const char* model_path = std::getenv("LLMDEPLOY_ONNX_MODEL");
    if (model_path == nullptr) {
      return std::shared_ptr<IModelDeploy>{};
    }
    auto deploy = std::make_shared<ModelDeployTensorRT>();
    deploy->LoadModel(model_path);
    return std::shared_ptr<IModelDeploy>{std::move(deploy)};
  }();
  return model;
}

// 断言单帧输出合法并打印预测类别
void ExpectValidPrediction(const std::vector<float>& result, const std::string& tag) {
  ASSERT_FALSE(result.empty()) << tag << ": empty inference output";
  const int max_index = ModelDeployHelper::GetMaxValueIndex(result);
  EXPECT_GE(max_index, 0);
  EXPECT_LT(max_index, static_cast<int>(result.size()));
  std::cout << tag << " -> class " << max_index << " (" << imagenet_zh_labels[max_index] << ")"
            << std::endl;
}

// 统一的批量耗时/吞吐输出格式, 便于各 case 横向对比
void PrintBatchThroughput(const std::string& tag, int frame_count, double ms) {
  std::cout << "[" << tag << "] " << frame_count << " imgs in " << ms << " ms  ("
            << frame_count * 1000.0 / ms << " img/s)" << std::endl;
}

// [迁移自 main] 单张本地图片重复推理 + 计时
TEST(ModelDeployTensorRTTest, LocalImageRepeatedInference) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  constexpr int kRepeatCount = 5;
  double total_time_ms = 0.0;
  size_t expect_size = 0;
  for (int i = 0; i < kRepeatCount; ++i) {
    const auto start_time = std::chrono::steady_clock::now();
    const std::vector<float> preprocessed_image =
        ModelDeployHelper::PreprocessImage(TEST_ASSET, kInputH, kInputW);
    const std::vector<float> result = model_deploy->Inference(preprocessed_image, kInputDims);
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start_time)
            .count();
    total_time_ms += elapsed_ms;
    std::cout << "[Timing] LocalImage #" << i << ": " << elapsed_ms << " ms" << std::endl;

    if (expect_size == 0) {
      expect_size = result.size();
      ExpectValidPrediction(result, "LocalImage");
    } else {
      EXPECT_EQ(result.size(), expect_size);  // 同一输入, 输出形状应稳定
    }
  }
  EXPECT_GT(expect_size, 0u);
  std::cout << "[Timing] average: " << total_time_ms / kRepeatCount << " ms over "
            << kRepeatCount << " runs" << std::endl;
}

// [迁移自 main] 串行基线: 一张图 读完 -> 预处理 -> 推理 -> 下一张
TEST(ModelDeployTensorRTTest, SerialBatch) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  const std::vector<std::string> batch_paths(kBatchCount, TEST_ASSET);

  const auto serial_t0 = std::chrono::steady_clock::now();
  for (const auto& p : batch_paths) {
    const auto blob = ModelDeployHelper::PreprocessImage(p, kInputH, kInputW);
    (void)model_deploy->Inference(blob, kInputDims);
  }
  const double serial_ms = std::chrono::duration<double, std::milli>(
                               std::chrono::steady_clock::now() - serial_t0)
                               .count();
  EXPECT_GT(serial_ms, 0.0);
  PrintBatchThroughput("Serial", kBatchCount, serial_ms);
}

// 解码线程池 -> 有界队列 -> 推理线程 的流水线, 与 SerialBatch 对比吞吐
TEST(ModelDeployTensorRTTest, PipelineBatch) {
  auto model_deploy = GetOrLoadModel();
  if (!model_deploy) {
    GTEST_SKIP() << "set LLMDEPLOY_ONNX_MODEL=/path/to/model.onnx to enable this GPU test";
  }

  const std::vector<std::string> batch_paths(kBatchCount, TEST_ASSET);

  std::atomic<int> ok_frames{0};
  deploy::PipelineOptions opt;
  opt.workers = 8;
  opt.queue_cap = 16;
  opt.input_dims = kInputDims;
  opt.on_result = [&ok_frames](const std::vector<float>& result) {
    const int id = ok_frames.fetch_add(1);
    if (id >= 3) return;  // 前 3 帧打印类别, 其余只计数
    const int max_index = ModelDeployHelper::GetMaxValueIndex(result);
    std::cout << "[Pipeline] frame #" << id << " -> class " << max_index << " ("
              << imagenet_zh_labels[max_index] << ")" << std::endl;
  };

  const auto pipeline_t0 = std::chrono::steady_clock::now();
  deploy::RunBatchInference(*model_deploy, batch_paths, opt);
  const double pipeline_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - pipeline_t0)
                                 .count();

  EXPECT_EQ(ok_frames.load(), kBatchCount);
  EXPECT_GT(pipeline_ms, 0.0);

  PrintBatchThroughput("Pipeline", kBatchCount, pipeline_ms);
  std::cout << "[Pipeline] " << ok_frames.load() << "/" << kBatchCount << " ok" << std::endl;
}

}  // namespace

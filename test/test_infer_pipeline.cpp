#include "core/InferPipeline.hpp"

#include <algorithm>
#include <atomic>
#include <iostream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

class MockModel : public IModelDeploy {
 public:
  std::atomic<int> inference_count{0};
  std::atomic<int> concurrent{0};
  std::atomic<int> max_concurrent{0};

  void LoadModel(const std::string&) override {}

  std::vector<float> Inference(const std::vector<float>& input) override {
    const int c = concurrent.fetch_add(1) + 1;
    int prev = max_concurrent.load();
    while (c > prev && !max_concurrent.compare_exchange_weak(prev, c)) {
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    concurrent.fetch_sub(1);
    ++inference_count;
    return input;
  }
};

std::vector<std::string> MakePaths(int n_good, int n_bad = 0) {
  std::vector<std::string> paths;
  for (int i = 0; i < n_good; ++i) paths.push_back(TEST_ASSET);
  for (int i = 0; i < n_bad; ++i) paths.push_back("/nonexistent/no_such.jpg");
  return paths;
}

TEST(InferPipelineTest, AllGoodFramesProcessed) {
  MockModel model;
  const auto paths = MakePaths(8);
  std::atomic<int> result_cb{0};

  deploy::PipelineOptions opt;
  opt.workers = 4;
  opt.on_result = [&](const std::vector<float>&) { ++result_cb; };

  deploy::RunBatchInference(model, paths, opt);

  EXPECT_EQ(result_cb.load(), 8);
  EXPECT_EQ(model.inference_count.load(), 8);
}

TEST(InferPipelineTest, DecodeFailureDoesNotBreakPipeline) {
  MockModel model;
  const auto paths = MakePaths(6, 3);
  std::atomic<int> result_cb{0};

  deploy::PipelineOptions opt;
  opt.workers = 1;
  opt.on_result = [&](const std::vector<float>&) { ++result_cb; };

  std::ostringstream captured;
  auto* old_buf = std::cout.rdbuf(captured.rdbuf());
  deploy::RunBatchInference(model, paths, opt);
  std::cout.rdbuf(old_buf);

  EXPECT_EQ(result_cb.load(), 6);
  EXPECT_EQ(model.inference_count.load(), 6);
  const std::string out = captured.str();
  EXPECT_NE(out.find("warn"), std::string::npos);
  EXPECT_EQ(std::count(out.begin(), out.end(), '\n'), 3);
}

TEST(InferPipelineTest, InferenceRunsOnSingleThread) {
  MockModel model;
  const auto paths = MakePaths(8);

  deploy::RunBatchInference(model, paths, {});

  EXPECT_EQ(model.inference_count.load(), 8);
  EXPECT_EQ(model.max_concurrent.load(), 1);
}

TEST(InferPipelineTest, EmptyPathListReturnsImmediately) {
  MockModel model;
  deploy::RunBatchInference(model, {}, {});
  EXPECT_EQ(model.inference_count.load(), 0);
}

TEST(InferPipelineTest, AllBadPathsZeroInference) {
  MockModel model;
  const auto paths = MakePaths(0, 4);
  std::atomic<int> result_cb{0};
  deploy::PipelineOptions opt;
  opt.on_result = [&](const std::vector<float>&) { ++result_cb; };

  deploy::RunBatchInference(model, paths, opt);

  EXPECT_EQ(result_cb.load(), 0);
  EXPECT_EQ(model.inference_count.load(), 0);
}

TEST(InferPipelineTest, ResultCallbackReceivesInferenceOutput) {
  MockModel model;
  const auto paths = MakePaths(2);
  std::atomic<bool> echo_ok{true};
  std::vector<float> expect_blob;

  deploy::PipelineOptions opt;
  opt.workers = 2;
  opt.on_result = [&](const std::vector<float>& result) {
    if (expect_blob.empty()) {
      expect_blob = result;
    } else if (result != expect_blob) {
      echo_ok = false;
    }
  };
  deploy::RunBatchInference(model, paths, opt);

  EXPECT_TRUE(echo_ok.load());
  EXPECT_EQ(expect_blob.size(), kChannelNum * kTargetH * kTargetW);
}

}

#ifndef LLMDEPLOY_INFER_PIPELINE_H_
#define LLMDEPLOY_INFER_PIPELINE_H_

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common/CommonDefine.h"
#include "core/BoundedQueue.hpp"
#include "core/ThreadPool.hpp"
#include "deploy/IModelDeploy.h"
#include "deploy/ModelDeployHelper.h"

namespace deploy {

struct PipelineOptions {
  int workers = 8;
  size_t queue_cap = 16;
  std::function<void(const std::vector<float>&)> on_result;
};

using DataQueue = BoundedQueue<std::vector<float>>;

inline void RunBatchInference(IModelDeploy& model,
                              const std::vector<std::string>& paths,
                              const PipelineOptions& opt = {}) {
  ThreadPool pool(static_cast<size_t>(opt.workers));
  DataQueue data_queue(opt.queue_cap);

  std::string consumer_err;
  std::thread consumer([&] {
    try {
      for (;;) {
        std::vector<float> blob = data_queue.Pop();
        if (blob.empty()) break;
        auto result = model.Inference(blob);
        if (opt.on_result) opt.on_result(result);
      }
    } catch (const std::exception& e) {
      consumer_err = e.what();
      data_queue.Stop();
    } catch (...) {
      consumer_err = "unknown exception";
      data_queue.Stop();
    }
  });

  std::vector<std::future<void>> futs;
  futs.reserve(paths.size());
  for (const auto& path : paths) {
    futs.push_back(pool.Submit([&data_queue, &opt, path] {
      std::vector<float> blob;
      try {
        blob = ModelDeployHelper::PreprocessImage(path, kTargetH, kTargetW);
      } catch (...) {
        std::cout << "warn: decode failed, skip frame: " << path << std::endl;
        return;
      }
      data_queue.Push(std::move(blob));
    }));
  }

  try {
    for (auto& f : futs) {
      f.get();
    }
  } catch (...) {
    data_queue.Stop();
    consumer.join();
    throw;
  }
  data_queue.Push({});
  consumer.join();
  if (!consumer_err.empty())
    throw std::runtime_error(std::string("consumer(inference) thread error: ") + consumer_err);
}

}

#endif

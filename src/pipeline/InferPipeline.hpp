#ifndef LLMDEPLOY_INFER_PIPELINE_H_
#define LLMDEPLOY_INFER_PIPELINE_H_

// ===================== 批量推理流水线装配 =====================
//   paths ──► [解码线程池] ──► [有界队列, 背压] ──► [推理线程(唯一)] ──► on_result
//
//   - 池 worker 跑 PreprocessImage (imread+resize+归一化+CHW), 复用现有实现
//   - 推理必须单线程消费 (TRT execution context 非线程安全)
//   - 坏帧不中断流水线: 解码失败在生产端打 warn 日志, 坏帧不入队;
//     消费端只保留正常处理逻辑
//
//   基础组件: BoundedQueue.hpp / ThreadPool.hpp
#include <chrono>
#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "core/BoundedQueue.hpp"
#include "core/ThreadPool.hpp"
#include "deploy/IModelDeploy.h"
#include "deploy/ModelDeployHelper.h"

namespace deploy {

struct PipelineOptions {
  int input_h = 224;
  int input_w = 224;
  int workers = 8;             // 解码线程数 (CPU 密集, 物理核一半起步)
  size_t queue_cap = 16;       // 结果队列容量 = 2*workers 起步
  nvinfer1::Dims input_dims{4, {1, 3, 224, 224}};
  // 推理完成回调, 在推理线程内执行, 需保持轻量 (重活请自行再丢回池)
  std::function<void(const std::vector<float>&)> on_result;
};

// 数据队列: 队列元素就是最朴素的 vector<float> (预处理 blob)。
// 合法预处理结果必为 3*H*W 个 float, 不会为空, 生产端只 push 有效帧,
// 因此空 vector 仅作消费者退出用的哨兵。
using DataQueue = BoundedQueue<std::vector<float>>;

// paths 解码 -> 预处理(池) -> Inference(单消费线程) -> on_result 回调
// 阻塞至全部帧处理完毕, 无返回值。
// 全部解码完成后 push 空帧哨兵, 消费者收到即自然退出。
inline void RunBatchInference(IModelDeploy& model,
                              const std::vector<std::string>& paths,
                              const PipelineOptions& opt = {}) {
  ThreadPool pool(static_cast<size_t>(opt.workers));
  DataQueue data_queue(opt.queue_cap);

  // 消费者: 推理线程 (唯一触碰 TRT context 的线程)。
  // std::thread 体内的异常无法自动外传 (逸出会直接 std::terminate),
  // 所以函数体一开始就 try/catch: 捕获后记下具体报错, join 完在调用方线程重抛。
  std::string consumer_err;
  std::thread consumer([&] {
    try {
      for (;;) {
        std::vector<float> blob = data_queue.Pop();
        if (blob.empty()) break;  // 哨兵: 有效帧已全部消费完
        auto result = model.Inference(blob, opt.input_dims);
        if (opt.on_result) opt.on_result(result);
      }
    } catch (const std::exception& e) {
      consumer_err = e.what();
      data_queue.Stop();  // 放开阻塞中的生产端 Push / 消费端 Pop, 避免 join 前死锁
    } catch (...) {
      consumer_err = "unknown exception";
      data_queue.Stop();
    }
  });

  // 生产者: 解码+预处理任务入池, 只 push 有效帧
  // (任务内异常经 packaged_task 存入 future, get() 时重抛)
  std::vector<std::future<void>> futs;
  futs.reserve(paths.size());
  for (const auto& path : paths) {
    futs.push_back(pool.Submit([&data_queue, &opt, path] {
      std::vector<float> blob;
      try {
        blob = ModelDeployHelper::PreprocessImage(path, opt.input_h, opt.input_w);
      } catch (...) {  // 读图/解码失败: 生产端记 warn, 坏帧不入队, 不中断流水线
        std::cout << "warn: decode failed, skip frame: " << path << std::endl;
        return;
      }
      data_queue.Push(std::move(blob));
    }));
  }
  // 关键: 等全部解码任务执行完毕再发哨兵,
  // 否则哨兵可能排在真实帧之前, 消费者提前退出 (踩过的坑)
  for (auto& f : futs) f.get();
  data_queue.Push({});  // 空帧哨兵, 消费者收到即退出
  consumer.join();
  if (!consumer_err.empty())
    throw std::runtime_error(std::string("consumer(inference) thread error: ") + consumer_err);
}

}  // namespace deploy

#endif  // LLMDEPLOY_INFER_PIPELINE_H_

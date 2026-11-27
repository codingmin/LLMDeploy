// ThreadPool 单元测试
#include "core/ThreadPool.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {


TEST(ThreadPoolTest, ConstructWithZeroThreadsThrows) {
  EXPECT_THROW(deploy::ThreadPool pool(0), std::invalid_argument);
  EXPECT_THROW(deploy::ThreadPool pool(33), std::invalid_argument);
}

TEST(ThreadPoolTest, SubmitReturnsFutureWithResult) {
  deploy::ThreadPool pool(2);
  auto fut = pool.Submit([] { return 40 + 2; });
  EXPECT_EQ(fut.get(), 42);
}

TEST(ThreadPoolTest, SubmitWorksWithMaxThreadCount) {
  // 线程数上界 iMaxNumberOfThreads=32: 不抛异常, Submit 正常工作
  deploy::ThreadPool pool(32);
  auto fut = pool.Submit([] { return 40 + 2; });
  EXPECT_EQ(fut.get(), 42);
}

TEST(ThreadPoolTest, TaskExceptionPropagatesViaFuture) {
  deploy::ThreadPool pool(2);
  auto fut = pool.Submit([]() -> int { throw std::runtime_error("boom"); });
  EXPECT_THROW(fut.get(), std::runtime_error);
}

TEST(ThreadPoolTest, TasksRunConcurrently) {
  // 4 个各睡 100ms 的任务, 4 线程池应 ~100ms 完成;
  // 若串行则 400ms。阈值放宽到 250ms 防止 CI 抖动误报。
  deploy::ThreadPool pool(4);
  const auto t0 = std::chrono::steady_clock::now();
  std::vector<std::future<void>> futs;
  for (int i = 0; i < 4; ++i)
    futs.push_back(pool.Submit([] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); }));
  for (auto& f : futs) f.get();
  const double ms = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0).count();
  EXPECT_LT(ms, 250.0);
}

TEST(ThreadPoolTest, AllSubmittedTasksExecute) {
  deploy::ThreadPool pool(4);
  std::atomic<int> counter{0};
  std::vector<std::future<void>> futs;
  for (int i = 0; i < 1000; ++i)
    futs.push_back(pool.Submit([&counter] { ++counter; }));
  for (auto& f : futs) f.get();
  EXPECT_EQ(counter.load(), 1000);  // 不丢任务、无数据竞争(投毒检测靠 ASan/TSan 另跑)
}

TEST(ThreadPoolTest, ConcurrentSubmitFromManyThreadsNoLoss) {
  // 多个生产者线程并发 Submit: 8 线程各投 250 个任务, 边投边被消费,
  // 验证队列互斥正确 —— 不丢任务、不重复、无数据竞争。
  // 每个生产者只写自己的 bucket, 收集 future 无需加锁。
  deploy::ThreadPool pool(4);
  constexpr int kProducers = 8;
  constexpr int kPerProducer = 250;
  std::atomic<int> counter{0};
  std::vector<std::vector<std::future<void>>> buckets(kProducers);
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p] {
      for (int i = 0; i < kPerProducer; ++i)
        buckets[p].push_back(pool.Submit([&counter] { ++counter; }));
    });
  }
  for (auto& t : producers) t.join();
  for (auto& b : buckets)
    for (auto& f : b) f.get();
  EXPECT_EQ(counter.load(), kProducers * kPerProducer);
}

TEST(ThreadPoolTest, ConcurrentSubmitFutureTaskPairingIntact) {
  // 并发 Submit 时 packaged_task 的打包/入队不能错位:
  // 任务返回全局唯一 id, 全部 future.get() 后 id 应恰好是 0..N-1 各一次;
  // 若 task 与 future 配对错乱则会出现重复或缺失。
  deploy::ThreadPool pool(4);
  constexpr int kProducers = 8;
  constexpr int kPerProducer = 100;
  std::atomic<int> next_id{0};
  std::mutex mu;
  std::vector<std::future<int>> futs;
  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&] {
      std::vector<std::future<int>> local;
      for (int i = 0; i < kPerProducer; ++i) {
        const int id = next_id.fetch_add(1);
        local.push_back(pool.Submit([id] { return id; }));
      }
      std::lock_guard<std::mutex> lk(mu);
      futs.insert(futs.end(), std::make_move_iterator(local.begin()),
                  std::make_move_iterator(local.end()));
    });
  }
  for (auto& t : producers) t.join();
  ASSERT_EQ(futs.size(), static_cast<size_t>(kProducers * kPerProducer));
  std::vector<int> got;
  got.reserve(futs.size());
  for (auto& f : futs) got.push_back(f.get());
  std::sort(got.begin(), got.end());
  for (int i = 0; i < static_cast<int>(got.size()); ++i) EXPECT_EQ(got[i], i);
}

TEST(ThreadPoolTest, DestructorJoinsWorkersAndDrainsNothing) {
  // 析构即停止: 未执行的任务留在队列中丢弃, 但已运行任务必须被 join 完
  std::atomic<bool> ran{false};
  {
    deploy::ThreadPool pool(1);
    pool.Submit([&] {
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
      ran = true;
    });
  }  // 析构: join 正在运行的任务, 不会撕裂线程
  EXPECT_TRUE(ran.load());
}

}  // namespace

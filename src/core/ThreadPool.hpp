#ifndef LLMDEPLOY_THREAD_POOL_H_
#define LLMDEPLOY_THREAD_POOL_H_

#include <condition_variable>
#include <exception>
#include <functional>
#include <future>
#include <iostream>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

namespace deploy {

inline constexpr int kMaxNumberOfThreads = 32;

class ThreadPool {
 public:
  explicit ThreadPool(size_t n) {
    if(n==0 || n > kMaxNumberOfThreads) throw std::invalid_argument("ThreadPool must have at least one thread and not exceed maximum");
    for (size_t i = 0; i < n; ++i)
      workers_.emplace_back([this] { WorkerLoop(); });
  }
  ~ThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  ThreadPool(const ThreadPool&) = delete;
  ThreadPool& operator=(const ThreadPool&) = delete;

  template <class F>
  auto Submit(F&& f) -> std::future<decltype(f())> {
    using R = decltype(f());
    auto task = std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
    std::future<R> fut = task->get_future();
    {
      std::lock_guard<std::mutex> lk(mu_);
      tasks_.emplace([task] { (*task)(); });
    }
    cv_.notify_one();
    return fut;
  }

 private:
  void WorkerLoop() {
    try {
      for (;;) {
        std::function<void()> task;
        {
          std::unique_lock<std::mutex> lk(mu_);
          cv_.wait(lk, [this] { return stop_ || !tasks_.empty(); });
          if (stop_ && tasks_.empty()) return;
          task = std::move(tasks_.front());
          tasks_.pop();
        }
        task();
      }
    } catch (const std::exception& e) {
      std::cerr << "error: worker loop exception, worker exits: " << e.what() << std::endl;
    } catch (...) {
      std::cerr << "error: worker loop unknown exception, worker exits" << std::endl;
    }
  }

  std::vector<std::thread> workers_;
  std::queue<std::function<void()>> tasks_;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
};

}

#endif

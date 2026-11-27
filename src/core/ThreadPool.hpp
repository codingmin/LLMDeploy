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

static const int iMaxNumberOfThreads = 32;

namespace deploy {

// ---------------- 线程池: Submit 返回 future ----------------
// 任务抛出的异常经 packaged_task 捕获, 从 future.get() 重抛。
// 析构时拒绝新任务并 join 全部 worker (RAII)。
class ThreadPool {
 public:
  explicit ThreadPool(size_t n) {
    if(n==0 || n > iMaxNumberOfThreads) throw std::invalid_argument("ThreadPool must have at least one thread and not exceed maximum");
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
    // WorkerLoop 是线程入口, 异常逃出会导致 std::terminate 整个进程。
    // 内层 catch 兜住单条任务, 任务炸了只丢这一条, worker 继续取下一条;
    // 外层 catch 兜住 cv_.wait 等循环体自身的意外异常, 防止逃出线程入口,
    // 走到这里说明线程已处于未知状态, 记日志后让本线程退出。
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
        try {
          task();
        } catch (const std::exception& e) {
          std::cerr << "error: worker task exception: " << e.what() << std::endl;
        } catch (...) {
          std::cerr << "error: worker task unknown exception" << std::endl;
        }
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

}  // namespace deploy

#endif  // LLMDEPLOY_THREAD_POOL_H_

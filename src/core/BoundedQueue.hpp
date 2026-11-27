#ifndef LLMDEPLOY_BOUNDED_QUEUE_H_
#define LLMDEPLOY_BOUNDED_QUEUE_H_

#include <condition_variable>
#include <mutex>
#include <queue>

namespace deploy {

// ---------------- 有界阻塞队列 (背压核心) ----------------
// Push 在队列满时阻塞 (掐住生产端), Pop 在队列空时阻塞 (消费者等待)。
// Stop() 唤醒所有等待者: 阻塞的 Pop 返回空对象, 阻塞的 Push 直接丢弃。
template <class T>
class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap) : cap_(cap) {}

  void Push(T v) {
    std::unique_lock<std::mutex> lk(mu_);
    not_full_.wait(lk, [this] { return q_.size() < cap_ || stopped_; });
    if (stopped_) return;
    q_.push(std::move(v));
    not_empty_.notify_one();
  }

  T Pop() {
    std::unique_lock<std::mutex> lk(mu_);
    not_empty_.wait(lk, [this] { return !q_.empty() || stopped_; });
    if (q_.empty()) return T{};
    T v = std::move(q_.front());
    q_.pop();
    not_full_.notify_one();
    return v;
  }

  bool Stopped() const {
    std::lock_guard<std::mutex> lk(mu_);
    return stopped_;
  }

  void Stop() {
    std::unique_lock<std::mutex> lk(mu_);
    stopped_ = true;
    not_empty_.notify_all();
    not_full_.notify_all();
  }

 private:
  std::queue<T> q_;
  size_t cap_;
  mutable std::mutex mu_;
  std::condition_variable not_full_, not_empty_;
  bool stopped_ = false;
};

}  // namespace deploy

#endif  // LLMDEPLOY_BOUNDED_QUEUE_H_

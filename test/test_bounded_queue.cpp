#include "core/BoundedQueue.hpp"

#include <algorithm>
#include <atomic>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

namespace {

TEST(BoundedQueueTest, PushPopIsFifo) {
  deploy::BoundedQueue<int> q(8);
  q.Push(1);
  q.Push(2);
  q.Push(3);
  EXPECT_EQ(q.Pop(), 1);
  EXPECT_EQ(q.Pop(), 2);
  EXPECT_EQ(q.Pop(), 3);
}

TEST(BoundedQueueTest, PopOnEmptyAfterStopReturnsDefault) {
  deploy::BoundedQueue<int> q(4);
  q.Stop();
  EXPECT_EQ(q.Pop(), 0);
  EXPECT_TRUE(q.Stopped());
}

TEST(BoundedQueueTest, StopUnblocksWaitingPop) {
  deploy::BoundedQueue<int> q(4);
  std::thread waiter([&q] { q.Pop(); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  q.Stop();
  waiter.join();
  SUCCEED();
}

TEST(BoundedQueueTest, PushBlocksWhenFullThenUnblocksAfterPop) {
  deploy::BoundedQueue<int> q(2);
  q.Push(1);
  q.Push(2);
  std::atomic<int> pushed{0};
  std::thread producer([&] {
    q.Push(3);
    pushed = 3;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(pushed.load(), 0);
  EXPECT_EQ(q.Pop(), 1);
  producer.join();
  EXPECT_EQ(pushed.load(), 3);
  EXPECT_EQ(q.Pop(), 2);
  EXPECT_EQ(q.Pop(), 3);
}

TEST(BoundedQueueTest, MultiProducerMultiConsumerNoLoss) {
  constexpr int kProducers = 4, kConsumers = 4, kPerProducer = 500;
  deploy::BoundedQueue<int> q(16);
  std::vector<std::thread> producers, consumers;
  std::mutex mu;
  std::multiset<int> consumed;

  for (int c = 0; c < kConsumers; ++c)
    consumers.emplace_back([&] {
      for (;;) {
        int v = q.Pop();
        if (v < 0) break;
        std::lock_guard<std::mutex> lk(mu);
        consumed.insert(v);
      }
    });
  for (int p = 0; p < kProducers; ++p)
    producers.emplace_back([&q, p] {
      for (int i = 0; i < kPerProducer; ++i) q.Push(p * kPerProducer + i);
    });
  for (auto& t : producers) t.join();
  for (int c = 0; c < kConsumers; ++c) q.Push(-1);
  for (auto& t : consumers) t.join();

  ASSERT_EQ(static_cast<int>(consumed.size()), kProducers * kPerProducer);
  std::vector<int> expect;
  for (int v = 0; v < kProducers * kPerProducer; ++v) expect.push_back(v);
  EXPECT_TRUE(std::equal(expect.begin(), expect.end(), consumed.begin()));
}

}

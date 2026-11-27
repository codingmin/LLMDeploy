// BoundedQueue 单元测试
#include "core/BoundedQueue.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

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
  EXPECT_EQ(q.Pop(), 0);  // Stop 后 Pop 立即返回默认值, 不阻塞
  EXPECT_TRUE(q.Stopped());
}

TEST(BoundedQueueTest, StopUnblocksWaitingPop) {
  deploy::BoundedQueue<int> q(4);
  std::thread waiter([&q] { q.Pop(); });  // 阻塞在空队列上
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  q.Stop();                               // 必须唤醒它
  waiter.join();                          // 若未唤醒, join 永久挂起 => 测试超时失败
  SUCCEED();
}

TEST(BoundedQueueTest, PushBlocksWhenFullThenUnblocksAfterPop) {
  deploy::BoundedQueue<int> q(2);
  q.Push(1);
  q.Push(2);                          // 已满
  std::atomic<int> pushed{0};
  std::thread producer([&] {
    q.Push(3);                        // 阻塞, 直到消费者 Pop 释放槽位
    pushed = 3;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  EXPECT_EQ(pushed.load(), 0);        // 背压: 生产端被掐住
  EXPECT_EQ(q.Pop(), 1);              // 腾出槽位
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
        if (v < 0) break;  // 收到 -1 哨兵退出
        std::lock_guard<std::mutex> lk(mu);
        consumed.insert(v);
      }
    });
  for (int p = 0; p < kProducers; ++p)
    producers.emplace_back([&q, p] {
      for (int i = 0; i < kPerProducer; ++i) q.Push(p * kPerProducer + i);
    });
  for (auto& t : producers) t.join();
  for (int c = 0; c < kConsumers; ++c) q.Push(-1);  // 逐个哨兵关停消费者
  for (auto& t : consumers) t.join();

  // 无丢失: 消费总数与元素集合必须和生产完全一致
  ASSERT_EQ(static_cast<int>(consumed.size()), kProducers * kPerProducer);
  std::vector<int> expect;
  for (int v = 0; v < kProducers * kPerProducer; ++v) expect.push_back(v);
  EXPECT_TRUE(std::equal(expect.begin(), expect.end(), consumed.begin()));
}

}  // namespace

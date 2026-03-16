#pragma once

#include <queue>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <concepts>

// thread-safe queue with configurable max size
// when full the oldest entry is dropped so the queue always holds the most recent items
// this is ideal for real-time video pipelines where stale frames should be discarded
template<typename T>
class thread_safe_queue {
public:
    explicit thread_safe_queue(size_t max_size = 1) : max_size_(max_size) {}

    // push an item, dropping the oldest if the queue is full
    void push(const T& item) {
        std::lock_guard lock(mutex_);
        if (queue_.size() >= max_size_) {
            queue_.pop();
        }
        queue_.push(item);
        cv_.notify_one();
    }

    void push(T&& item) {
        std::lock_guard lock(mutex_);
        if (queue_.size() >= max_size_) {
            queue_.pop();
        }
        queue_.push(std::move(item));
        cv_.notify_one();
    }

    // pop an item, waiting up to timeout_ms milliseconds
    // returns false if the timeout elapsed with no item available
    [[nodiscard]] bool pop(T& item, int timeout_ms = 50) {
        std::unique_lock lock(mutex_);
        if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                [this] { return !queue_.empty(); })) {
            return false;
        }
        item = std::move(queue_.front());
        queue_.pop();
        return true;
    }

    [[nodiscard]] size_t size() const {
        std::lock_guard lock(mutex_);
        return queue_.size();
    }

    [[nodiscard]] bool empty() const {
        std::lock_guard lock(mutex_);
        return queue_.empty();
    }

    void clear() {
        std::lock_guard lock(mutex_);
        queue_ = {};
    }

private:
    std::queue<T> queue_;
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    size_t max_size_;
};

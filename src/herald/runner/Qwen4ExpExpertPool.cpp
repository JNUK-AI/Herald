// REQ-019-01, REQ-004-01, REQ-008, REQ-009, REQ-014-01, REQ-021-02.
#include "herald/runner/Qwen4ExpRunner.hpp"

#include "compute/HostQuant.hpp"
#include "gguf/Quant.hpp"
#include "herald/types/ToolCalling.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <numeric>
#include <string>
#include <sys/mman.h>
#include <unordered_set>

namespace herald::runner {

void Qwen4ExpTypes::ExpertPool::startWorkers(std::size_t threadCount)
{
    auto runBatch = [this](const std::function<void(std::size_t)>* task, std::size_t count) {
        for (std::size_t idx = m_next.fetch_add(1, std::memory_order_relaxed); idx < count; idx = m_next.fetch_add(1, std::memory_order_relaxed)) {
            (*task)(idx);
            std::lock_guard<std::mutex> doneLock(m_mutex);
            if (--m_remaining == 0) {
                m_cvDone.notify_one();
            }
        }
    };
    this->m_workers.reserve(threadCount);
    for (std::size_t w = 0; w < threadCount; ++w) {
        this->m_workers.emplace_back([this, runBatch]() {
            std::uint64_t seenGen = 0;
            while (true) {
                std::unique_lock<std::mutex> lock(m_mutex);
                m_cvWork.wait(lock, [&]() { return m_stop || (m_generation != seenGen); });
                if (m_stop) {
                    return;
                }
                seenGen                                      = m_generation;
                const std::function<void(std::size_t)>* task = m_task;
                const std::size_t count                      = m_count;
                lock.unlock();
                runBatch(task, count);
            }
        });
    }
}

void Qwen4ExpTypes::ExpertPool::shutdown() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_cvWork.notify_all();
    for (std::thread& t : m_workers) {
        if (t.joinable()) {
            t.join();
        }
    }
}

void Qwen4ExpTypes::ExpertPool::parallelFor(std::size_t count, const std::function<void(std::size_t)>& task) noexcept
{
    if (count == 0) {
        return;
    }
    if (m_workers.empty() || (count == 1)) {
        for (std::size_t i = 0; i < count; ++i) {
            task(i);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_task  = &task;
        m_count = count;
        m_next.store(0, std::memory_order_relaxed);
        m_remaining = count;
        ++m_generation;
    }
    m_cvWork.notify_all();
    std::unique_lock<std::mutex> lock(m_mutex);
    m_cvDone.wait(lock, [&]() { return m_remaining == 0; });
}

} // namespace herald::runner

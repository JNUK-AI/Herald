// REQ-007, REQ-008, REQ-010, REQ-011 / COMP-005.
#include "x86_64/generic/ThreadPool.hpp"

#include <algorithm>

namespace Compute::Kernels::X8664 {

ThreadPool::ThreadPool(std::size_t numThreads)
{
    if (numThreads == 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        numThreads = hw > 0 ? static_cast<std::size_t>(hw) : 1;
    }
    if (numThreads <= 1)
        return;

    m_workers.reserve(numThreads - 1);
    for (std::size_t i = 0; i < numThreads - 1; ++i)
        m_workers.emplace_back([this, i]() noexcept { workerLoop(i); });
}

ThreadPool::~ThreadPool() noexcept
{
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_stop = true;
    }
    m_workCv.notify_all();
    for (auto& w : m_workers) {
        if (w.joinable())
            w.join();
    }
}

void ThreadPool::parallelFor(std::size_t count, std::size_t minParallel, RangeFn fn, void* context) noexcept
{
    if (count == 0 || fn == nullptr)
        return;

    const std::size_t totalThreads = threadCount();
    if (totalThreads <= 1 || count < minParallel) {
        fn(0, count, context);
        return;
    }

    const std::size_t workerCount = m_workers.size();
    const std::size_t chunk = (count + totalThreads - 1) / totalThreads;

    {
        std::lock_guard<std::mutex> lock(m_mutex);
        m_count = count;
        m_fn = fn;
        m_context = context;
        m_remaining = workerCount;
        ++m_generation;
    }
    m_workCv.notify_all();

    // Calling thread executes the final slice so zero CPU cores sit idle.
    const std::size_t callerBegin = std::min(count, workerCount * chunk);
    if (callerBegin < count)
        fn(callerBegin, count, context);

    std::unique_lock<std::mutex> lock(m_mutex);
    m_doneCv.wait(lock, [this]() noexcept { return m_remaining == 0; });
}

void ThreadPool::workerLoop(std::size_t workerIndex) noexcept
{
    std::size_t seenGen = 0;
    for (;;) {
        RangeFn fn = nullptr;
        void* context = nullptr;
        std::size_t count = 0;
        std::size_t totalThreads = 0;

        {
            std::unique_lock<std::mutex> lock(m_mutex);
            m_workCv.wait(lock, [this, seenGen]() noexcept { return m_stop || m_generation != seenGen; });
            if (m_stop && m_generation == seenGen)
                return;
            seenGen = m_generation;
            fn = m_fn;
            context = m_context;
            count = m_count;
            totalThreads = m_workers.size() + 1;
        }

        const std::size_t chunk = (count + totalThreads - 1) / totalThreads;
        const std::size_t begin = std::min(count, workerIndex * chunk);
        const std::size_t end = std::min(count, begin + chunk);
        if (begin < end && fn != nullptr)
            fn(begin, end, context);

        {
            std::lock_guard<std::mutex> lock(m_mutex);
            if (--m_remaining == 0)
                m_doneCv.notify_one();
        }
    }
}

} // namespace Compute::Kernels::X8664

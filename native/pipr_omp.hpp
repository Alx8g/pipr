// pipr_omp.hpp -- a tiny fork/join runtime with the OpenMP subset libsais needs.
//
// Zero external dependencies: std::thread workers that are created on demand and
// then parked, a team barrier, and thread-local team identity so that
// thread_num()/num_threads() behave like omp_get_thread_num()/omp_get_num_threads()
// (including inside functions called from a region).  Nested regions run with a
// team of one, as OpenMP does with nesting disabled.
//
// Waiting is spin-then-block: a worker or barrier participant spins briefly
// (regions in libsais are issued back to back) and then sleeps on a C++20 atomic
// wait, so a heavily loaded machine does not lose whole quanta to spinning.

#ifndef PIPR_OMP_HPP_INCLUDED
#define PIPR_OMP_HPP_INCLUDED

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

namespace pipr_omp {

inline void cpu_relax() noexcept {
#if defined(__aarch64__)
    __asm__ __volatile__("yield");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#endif
}

constexpr int kSpinIterations = 4000;

struct Team {
    int nth = 1;
    alignas(64) std::atomic<int> arrived{0};
    alignas(64) std::atomic<uint32_t> generation{0};
    alignas(64) std::atomic<int> finished{0};
    const std::function<void()> *fn = nullptr;
};

struct ThreadIdentity {
    Team *team = nullptr;
    int tid = 0;
};

inline ThreadIdentity &identity() noexcept {
    thread_local ThreadIdentity id;
    return id;
}

inline int thread_num() noexcept { return identity().team ? identity().tid : 0; }
inline int num_threads() noexcept { return identity().team ? identity().team->nth : 1; }
inline int max_threads() noexcept {
    const unsigned hw = std::thread::hardware_concurrency();
    return (int)std::clamp<unsigned>(hw == 0 ? 1u : hw, 1u, 64u);
}

inline void wait_while_equal(const std::atomic<uint32_t> &a, uint32_t old) noexcept {
    for (int i = 0; i < kSpinIterations; ++i) {
        if (a.load(std::memory_order_acquire) != old) return;
        cpu_relax();
    }
    while (a.load(std::memory_order_acquire) == old) a.wait(old, std::memory_order_acquire);
}

inline void barrier() noexcept {
    ThreadIdentity &id = identity();
    Team *t = id.team;
    if (t == nullptr || t->nth <= 1) return;
    const uint32_t gen = t->generation.load(std::memory_order_acquire);
    if (t->arrived.fetch_add(1, std::memory_order_acq_rel) == t->nth - 1) {
        t->arrived.store(0, std::memory_order_relaxed);
        t->generation.store(gen + 1, std::memory_order_release);
        t->generation.notify_all();
        return;
    }
    wait_while_equal(t->generation, gen);
}

// One parked worker.  The owner hands it (team, tid) through `slot` and bumps
// `epoch`; the worker runs the team function and reports through team->finished.
struct Worker {
    alignas(64) std::atomic<uint32_t> epoch{0};
    alignas(64) std::atomic<uint32_t> done{0};
    Team *team = nullptr;
    int tid = 0;
    bool stop = false;
    std::thread thread;

    void run() {
        uint32_t seen = 0;
        for (;;) {
            wait_while_equal(epoch, seen);
            seen = epoch.load(std::memory_order_acquire);
            if (stop) return;
            Team *t = team;
            ThreadIdentity &id = identity();
            id.team = t;
            id.tid = tid;
            (*t->fn)();
            id.team = nullptr;
            id.tid = 0;
            // The worker object outlives every team, so signalling on it is
            // safe even after the owner has returned and destroyed `t`.
            done.store(seen, std::memory_order_release);
            done.notify_one();
        }
    }
};

class Pool {
public:
    static Pool &instance() {
        // Worker threads park in atomic waits for the whole process lifetime.
        // Deliberately leak this process scoped pool so no worker can still be
        // inside a wait while static destruction tears the pool down.
        static Pool *pool = new Pool();
        return *pool;
    }

    // Borrow up to `count` parked workers (creating them when needed).
    void acquire(int count, std::vector<Worker *> &out) {
        std::lock_guard<std::mutex> lock(mu_);
        while ((int)out.size() < count) {
            if (!idle_.empty()) {
                out.push_back(idle_.back());
                idle_.pop_back();
                continue;
            }
            if (all_.size() >= kMaxWorkers) break;
            auto w = std::make_unique<Worker>();
            Worker *raw = w.get();
            raw->thread = std::thread([raw] { raw->run(); });
            all_.push_back(std::move(w));
            out.push_back(raw);
        }
    }

    void release(const std::vector<Worker *> &ws) {
        std::lock_guard<std::mutex> lock(mu_);
        for (Worker *w : ws) idle_.push_back(w);
    }

    ~Pool() {
        for (auto &w : all_) {
            w->stop = true;
            w->epoch.fetch_add(1, std::memory_order_acq_rel);
            w->epoch.notify_all();
        }
        for (auto &w : all_) {
            if (w->thread.joinable()) w->thread.join();
        }
    }

private:
    static constexpr size_t kMaxWorkers = 63;
    std::mutex mu_;
    std::vector<std::unique_ptr<Worker>> all_;
    std::vector<Worker *> idle_;
};

// Run fn on a team of up to nth threads (the caller is thread 0).
template <class F>
inline void parallel(int nth, F &&f) {
    ThreadIdentity &id = identity();
    if (nth <= 1 || (id.team != nullptr && id.team->nth > 1)) {
        Team solo;
        Team *saved_team = id.team;
        const int saved_tid = id.tid;
        id.team = &solo;
        id.tid = 0;
        f();
        id.team = saved_team;
        id.tid = saved_tid;
        return;
    }
    std::vector<Worker *> workers;
    Pool::instance().acquire(std::min(nth, 64) - 1, workers);
    Team team;
    team.nth = 1 + (int)workers.size();
    const std::function<void()> fn = [&f]() { f(); };
    team.fn = &fn;
    std::vector<uint32_t> tickets(workers.size());
    for (size_t i = 0; i < workers.size(); ++i) {
        Worker *w = workers[i];
        w->team = &team;
        w->tid = (int)i + 1;
        tickets[i] = w->epoch.fetch_add(1, std::memory_order_acq_rel) + 1;
        w->epoch.notify_one();
    }
    Team *saved_team = id.team;
    const int saved_tid = id.tid;
    id.team = &team;
    id.tid = 0;
    f();
    id.team = saved_team;
    id.tid = saved_tid;
    for (size_t i = 0; i < workers.size(); ++i) {
        Worker *w = workers[i];
        const uint32_t want = tickets[i];
        int spins = 0;
        for (;;) {
            const uint32_t d = w->done.load(std::memory_order_acquire);
            if (d == want) break;
            if (spins < kSpinIterations) {
                ++spins;
                cpu_relax();
            } else {
                w->done.wait(d, std::memory_order_acquire);
            }
        }
    }
    Pool::instance().release(workers);
}

struct CriticalGuard {
    static std::mutex &mutex() {
        static std::mutex m;
        return m;
    }
    CriticalGuard() { mutex().lock(); }
    ~CriticalGuard() { mutex().unlock(); }
    CriticalGuard(const CriticalGuard &) = delete;
    CriticalGuard &operator=(const CriticalGuard &) = delete;
};

}  // namespace pipr_omp

#endif  // PIPR_OMP_HPP_INCLUDED

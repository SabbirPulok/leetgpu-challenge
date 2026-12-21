// practice_pad.cpp — concurrency interview pad: correctness, coordination, scarcity
//
// Build & test fixed versions:  g++ -std=c++20 -O2 -pthread practice_pad.cpp -o pad && ./pad
// Show the broken versions:     ./pad broken
// Race check (fixed versions):  g++ -std=c++20 -O1 -g -fsanitize=thread -pthread practice_pad.cpp -o pad_tsan && ./pad_tsan
//
// How to practice: for each section, write BASE from memory (<= 20 min), then do each FOLLOW-UP.
//
// Quick-answer sheet
//   mutex vs atomic?        atomic: one word, one operation. mutex: invariant spans several steps/variables.
//   atomic fixes CTA?       No. Each op is atomic, the check+act pair is not -> mutex or CAS loop.
//   CAS weak vs strong?     weak may fail spuriously; fine inside a retry loop and can be cheaper.
//   why predicate in wait?  spurious wakeups + lost wakeups; wait(lk, pred) re-checks under the lock.
//   notify with lock held?  correct either way; unlocking first avoids waking a thread straight into a blocked mutex.
//   how do consumers exit?  close(): set flag under lock, notify_all, pop() returns nullopt once drained.
//   backpressure options?   block producer / drop (try_push) / return busy / block with timeout.
//   mutex vs semaphore?     mutex has an owner and 1 permit; semaphore counts N permits, any thread may release.
//   deadlock fix?           global lock order, or std::scoped_lock(a, b) to take both at once.

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <semaphore>
#include <shared_mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace std::chrono_literals;

template <class F>
static void run_threads(int n, F f) {              // template: accepts any lambda
    std::vector<std::thread> ts;
    for (int i = 0; i < n; ++i) ts.emplace_back(f, i);
    for (auto& t : ts) t.join();
}

// =====================================================================
// 1. CORRECTNESS
// =====================================================================

// ---- 1A. Read-modify-write: counter++ is load, add, store ----------
namespace rmw {
// BROKEN: two threads load the same value, both store value+1 -> lost update.
// (volatile only keeps the compiler from merging the loop; it is NOT synchronization.)
volatile int counter_racy = 0;
void inc_racy(int n) { for (int i = 0; i < n; ++i) counter_racy = counter_racy + 1; }

// BASE fix 1: mutex
int counter_mtx = 0;
std::mutex m;
void inc_mutex(int n) {
    for (int i = 0; i < n; ++i) {
        std::lock_guard<std::mutex> g(m);
        ++counter_mtx;
    }
}

// BASE fix 2: atomic (relaxed is enough: we need atomicity only, join() gives the ordering)
std::atomic<int> counter_atomic{0};
void inc_atomic(int n) {
    for (int i = 0; i < n; ++i) counter_atomic.fetch_add(1, std::memory_order_relaxed);
}

// FOLLOW-UP: "implement a lock with an atomic" -> test-and-test-and-set spinlock
class SpinLock {
public:
    void lock() {
        while (flag_.test_and_set(std::memory_order_acquire))
            while (flag_.test(std::memory_order_relaxed)) {}   // spin on a read, not on writes
    }
    void unlock() { flag_.clear(std::memory_order_release); }
private:
    std::atomic_flag flag_;                                   // C++20: starts clear
};
int counter_spin = 0;
SpinLock spin;
void inc_spin(int n) {
    for (int i = 0; i < n; ++i) {
        std::lock_guard<SpinLock> g(spin);                    // works: SpinLock has lock/unlock
        ++counter_spin;
    }
}
// Talk: spinlock is good for very short critical sections; it wastes CPU if held long.
}  // namespace rmw

// ---- 1B. Check-then-act: the check and the act must be ONE step ------
namespace cta {
// BROKEN: atomic variable, still racy -> balance goes negative
std::atomic<int> bal_racy{100};
bool withdraw_racy(int amt) {
    if (bal_racy.load() >= amt) {             // check
        std::this_thread::sleep_for(1ms);     // (widen the window for the demo)
        bal_racy.fetch_sub(amt);              // act: state may have changed
        return true;
    }
    return false;
}

// BASE fix 1: mutex around check + act
int bal_mtx = 100;
std::mutex m;
bool withdraw_mutex(int amt) {
    std::lock_guard<std::mutex> g(m);
    if (bal_mtx < amt) return false;
    bal_mtx -= amt;
    return true;
}

// BASE fix 2: CAS loop — retry on failure, stop on success
std::atomic<int> bal_cas{100};
bool withdraw_cas(int amt) {
    int cur = bal_cas.load();
    while (cur >= amt) {
        if (bal_cas.compare_exchange_weak(cur, cur - amt)) return true;
        // failure: cur now holds the latest value -> re-check
    }
    return false;
}

// FOLLOW-UP: transfer between two accounts -> deadlock risk
struct Account {
    std::mutex m;
    int bal = 0;
};
// BROKEN idea: lock(from.m); lock(to.m);  T1: a->b and T2: b->a each hold one lock -> deadlock
bool transfer(Account& from, Account& to, int amt) {
    if (&from == &to) return false;
    std::scoped_lock lk(from.m, to.m);       // takes both locks deadlock-free
    if (from.bal < amt) return false;
    from.bal -= amt;
    to.bal += amt;
    return true;
}

// FOLLOW-UP: many readers, few writers -> shared_mutex
class Cache {
public:
    std::optional<int> get(int k) const {
        std::shared_lock<std::shared_mutex> lk(m_);           // many readers at once
        auto it = map_.find(k);
        if (it == map_.end()) return std::nullopt;
        return it->second;
    }
    void put(int k, int v) {
        std::unique_lock<std::shared_mutex> lk(m_);           // one writer, no readers
        map_[k] = v;
    }
private:
    mutable std::shared_mutex m_;
    std::unordered_map<int, int> map_;
};

// FOLLOW-UP: lazy init is check-then-act too ("if (!p) p = new X;")
// Answer: function-local static (thread-safe since C++11) or std::call_once.
struct Config { int value = 42; };
Config& get_config() { static Config c; return c; }
}  // namespace cta

// =====================================================================
// 2. COORDINATION
// =====================================================================
namespace coord {
// BROKEN: consumer polls. Lock inside the loop, so the only bug is wasted CPU.
// (Reading q with NO lock would be worse: a data race, undefined behavior.)
long consume_polling(std::queue<int>& q, std::mutex& m, int total) {
    long polls = 0;
    for (int got = 0; got < total;) {
        std::lock_guard<std::mutex> lk(m);
        if (!q.empty()) { q.pop(); ++got; }
        else ++polls;                               // nothing there: spin again
    }
    return polls;
}

// HALF-FIX: exponential backoff (fewer polls, but adds latency)
long consume_backoff(std::queue<int>& q, std::mutex& m, int total) {
    long polls = 0;
    auto backoff = 1us;
    for (int got = 0; got < total;) {
        std::unique_lock<std::mutex> lk(m);
        if (!q.empty()) {
            q.pop(); ++got;
            backoff = 1us;                          // reset after work
        } else {
            lk.unlock();                            // never sleep holding the lock
            ++polls;
            std::this_thread::sleep_for(backoff);
            backoff = std::min(backoff * 2, std::chrono::microseconds(1000));  // cap it
        }
    }
    return polls;
}

// BASE fix: bounded blocking queue
//   Q1 "how does the consumer know work arrived?"  -> sleeps on not_empty_, producer notifies
//   Q2 "what if work arrives too fast?"            -> capacity; producer sleeps on not_full_
template <class T>
class BoundedQueue {
public:
    explicit BoundedQueue(size_t cap) : cap_(cap) {}

    bool push(T v) {
        std::unique_lock<std::mutex> lk(m_);
        not_full_.wait(lk, [&] { return q_.size() < cap_ || closed_; });    // backpressure
        if (closed_) return false;
        q_.push(std::move(v));
        max_size_ = std::max(max_size_, q_.size());
        lk.unlock();
        not_empty_.notify_one();
        return true;
    }

    std::optional<T> pop() {
        std::unique_lock<std::mutex> lk(m_);
        not_empty_.wait(lk, [&] { return !q_.empty() || closed_; });        // sleep, no polling
        if (q_.empty()) return std::nullopt;                                // closed and drained
        T v = std::move(q_.front());
        q_.pop();
        lk.unlock();
        not_full_.notify_one();
        return v;
    }

    void close() {                                                          // shutdown
        { std::lock_guard<std::mutex> g(m_); closed_ = true; }
        not_empty_.notify_all();
        not_full_.notify_all();
    }

    // FOLLOW-UP: non-blocking push (drop / return "busy" instead of waiting)
    bool try_push(T v) {
        {
            std::lock_guard<std::mutex> g(m_);
            if (closed_ || q_.size() >= cap_) return false;
            q_.push(std::move(v));
        }
        not_empty_.notify_one();
        return true;
    }

    // FOLLOW-UP: pop with timeout
    std::optional<T> pop_for(std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lk(m_);
        bool ready = not_empty_.wait_for(lk, timeout, [&] { return !q_.empty() || closed_; });
        if (!ready || q_.empty()) return std::nullopt;                      // timed out, or closed
        T v = std::move(q_.front());
        q_.pop();
        lk.unlock();
        not_full_.notify_one();
        return v;
    }

    size_t max_size() { std::lock_guard<std::mutex> g(m_); return max_size_; }

private:
    std::mutex m_;
    std::condition_variable not_empty_, not_full_;   // two CVs: wake only the side that can progress
    std::queue<T> q_;
    size_t cap_;
    size_t max_size_ = 0;
    bool closed_ = false;
};

// FOLLOW-UP: "make it lock-free" for ONE producer + ONE consumer -> SPSC ring buffer
template <class T, size_t N>                         // N must be a power of two
class SpscRing {
    static_assert((N & (N - 1)) == 0, "N must be a power of two");
public:
    bool push(const T& v) {                          // called only by the producer
        size_t t = tail_.load(std::memory_order_relaxed);
        if (t - head_.load(std::memory_order_acquire) == N) return false;   // full
        buf_[t & (N - 1)] = v;
        tail_.store(t + 1, std::memory_order_release);   // publish the slot
        return true;
    }
    bool pop(T& out) {                               // called only by the consumer
        size_t h = head_.load(std::memory_order_relaxed);
        if (h == tail_.load(std::memory_order_acquire)) return false;       // empty
        out = buf_[h & (N - 1)];
        head_.store(h + 1, std::memory_order_release);   // free the slot
        return true;
    }
private:
    std::array<T, N> buf_{};
    alignas(64) std::atomic<size_t> head_{0};        // separate cache lines: no false sharing
    alignas(64) std::atomic<size_t> tail_{0};
};
// Talk: works only for 1P/1C; MPMC needs CAS on head/tail and per-slot sequence numbers.
}  // namespace coord

// =====================================================================
// 3. SCARCITY
// =====================================================================
namespace scarce {
struct UsageMeter {                                  // records peak concurrent users
    std::atomic<int> active{0}, peak{0};
    void enter() {
        int now = ++active, p = peak.load();
        while (now > p && !peak.compare_exchange_weak(p, now)) {}
    }
    void leave() { --active; }
};

void query(UsageMeter& meter) {                      // stands in for "use the DB connection"
    meter.enter();
    std::this_thread::sleep_for(5ms);
    meter.leave();
}

// BROKEN: no limit — 12 threads use a resource that allows 3
void use_db_unlimited(UsageMeter& meter) { query(meter); }

// BROKEN too: acquire/release by hand — if query() throws, the permit is lost forever
//   sem.acquire(); query(); sem.release();

// BASE fix 1: counting semaphore + RAII permit (released even on exception)
class Permit {
public:
    explicit Permit(std::counting_semaphore<>& s) : s_(s) { s_.acquire(); }
    ~Permit() { s_.release(); }
    Permit(const Permit&) = delete;
    Permit& operator=(const Permit&) = delete;
private:
    std::counting_semaphore<>& s_;
};
void use_db_safe(std::counting_semaphore<>& sem, UsageMeter& meter) {
    Permit p(sem);
    query(meter);
}

// FOLLOW-UP: give up after a timeout instead of waiting forever
bool use_db_timeout(std::counting_semaphore<>& sem, UsageMeter& meter) {
    if (!sem.try_acquire_for(10ms)) return false;    // caller can retry or report busy
    query(meter);                                    // (production: wrap this in RAII too)
    sem.release();
    return true;
}

// FOLLOW-UP: implement a semaphore yourself (mutex + condition variable + count)
class Semaphore {
public:
    explicit Semaphore(int n) : permits_(n) {}
    void acquire() {
        std::unique_lock<std::mutex> lk(m_);
        cv_.wait(lk, [&] { return permits_ > 0; });
        --permits_;
    }
    void release() {
        { std::lock_guard<std::mutex> g(m_); ++permits_; }
        cv_.notify_one();
    }
private:
    std::mutex m_;
    std::condition_variable cv_;
    int permits_;
};

// BASE fix 2: object pool (resources WITH STATE) = blocking queue of free objects
struct Connection { int uses = 0; };

template <class T>
class Pool {
public:
    explicit Pool(int n) : idle_(n) {
        for (int i = 0; i < n; ++i) {
            objs_.push_back(std::make_unique<T>());
            idle_.push(objs_.back().get());
        }
    }

    class Handle {                                   // RAII: returns the object to the pool
    public:
        Handle(Pool* p, T* obj) : pool_(p), obj_(obj) {}
        Handle(Handle&& o) noexcept : pool_(o.pool_), obj_(std::exchange(o.obj_, nullptr)) {}
        Handle(const Handle&) = delete;
        Handle& operator=(const Handle&) = delete;
        Handle& operator=(Handle&&) = delete;
        ~Handle() { if (obj_) pool_->idle_.push(obj_); }
        T* operator->() { return obj_; }
    private:
        Pool* pool_;
        T* obj_;
    };

    Handle acquire() { return Handle(this, *idle_.pop()); }   // blocks while all are in use

    int total_uses() const {
        int s = 0;
        for (auto& o : objs_) s += o->uses;
        return s;
    }

private:
    std::vector<std::unique_ptr<T>> objs_;           // owns the objects
    coord::BoundedQueue<T*> idle_;                   // hands them out
};
}  // namespace scarce

// =====================================================================
// Tests (fixed versions) and demos (broken versions)
// =====================================================================
static void test_fixed() {
    constexpr int T = 8, N = 50000;

    // 1A
    run_threads(T, [](int) { rmw::inc_mutex(N); });
    run_threads(T, [](int) { rmw::inc_atomic(N); });
    run_threads(T, [](int) { rmw::inc_spin(N); });
    assert(rmw::counter_mtx == T * N && rmw::counter_atomic == T * N && rmw::counter_spin == T * N);

    // 1B
    std::atomic<int> ok_m{0}, ok_c{0};
    run_threads(10, [&](int) { if (cta::withdraw_mutex(30)) ++ok_m; });
    run_threads(10, [&](int) { if (cta::withdraw_cas(30)) ++ok_c; });
    assert(cta::bal_mtx == 10 && cta::bal_cas == 10 && ok_m == 3 && ok_c == 3);

    cta::Account a, b;
    a.bal = b.bal = 1000;
    run_threads(2, [&](int id) {
        for (int i = 0; i < 20000; ++i) id ? cta::transfer(a, b, 1) : cta::transfer(b, a, 1);
    });
    assert(a.bal + b.bal == 2000);                   // money conserved, no deadlock

    cta::Cache cache;
    run_threads(4, [&](int id) {
        for (int i = 0; i < 1000; ++i) { cache.put(id * 1000 + i, i); (void)cache.get(i); }
    });
    assert(cache.get(3999).value() == 999 && cta::get_config().value == 42);

    // 2: MPMC bounded queue — every item delivered exactly once, size never above cap
    coord::BoundedQueue<int> q(8);
    std::atomic<long> sum{0};
    std::vector<std::thread> consumers;
    for (int i = 0; i < 4; ++i)
        consumers.emplace_back([&] { while (auto x = q.pop()) sum += *x; });
    run_threads(4, [&](int) { for (int i = 1; i <= 1000; ++i) q.push(i); });
    q.close();
    for (auto& c : consumers) c.join();
    assert(sum == 4L * 1000 * 1001 / 2 && q.max_size() <= 8);

    coord::BoundedQueue<int> small(1);
    assert(small.try_push(1) && !small.try_push(2));               // full -> rejected
    assert(small.pop_for(1ms).value() == 1 && !small.pop_for(5ms)); // empty -> timeout

    coord::SpscRing<int, 64> ring;
    std::thread prod([&] { for (int i = 0; i < 100000; ++i) while (!ring.push(i)) {} });
    for (int i = 0; i < 100000; ++i) { int x; while (!ring.pop(x)) {} assert(x == i); }  // FIFO order
    prod.join();

    // 3
    std::counting_semaphore<> sem(3);
    scarce::UsageMeter m1, m2, m3;
    run_threads(12, [&](int) { scarce::use_db_safe(sem, m1); });
    scarce::Semaphore own(3);
    run_threads(12, [&](int) { own.acquire(); scarce::query(m2); own.release(); });
    assert(m1.peak <= 3 && m2.peak <= 3);

    for (int i = 0; i < 3; ++i) sem.acquire();                     // hold every permit
    assert(!scarce::use_db_timeout(sem, m3));                      // -> times out
    sem.release(3);

    scarce::Pool<scarce::Connection> pool(3);
    scarce::UsageMeter m4;
    run_threads(12, [&](int) {
        auto conn = pool.acquire();
        conn->uses++;                                              // exclusive while held
        scarce::query(m4);
    });
    assert(m4.peak <= 3 && pool.total_uses() == 12);

    std::printf("all fixed versions passed\n");
}

static void demo_broken() {
    constexpr int T = 8, N = 200000;
    run_threads(T, [](int) { rmw::inc_racy(N); });
    std::printf("1A racy counter: %d (expected %d)\n", rmw::counter_racy, T * N);

    run_threads(10, [](int) { cta::withdraw_racy(30); });
    std::printf("1B racy withdraw: balance %d (expected 10)\n", cta::bal_racy.load());

    for (int mode = 0; mode < 2; ++mode) {
        std::queue<int> q;
        std::mutex m;
        long polls = 0;
        std::thread c([&] {
            polls = mode == 0 ? coord::consume_polling(q, m, 10) : coord::consume_backoff(q, m, 10);
        });
        for (int i = 0; i < 10; ++i) {
            std::this_thread::sleep_for(5ms);
            std::lock_guard<std::mutex> g(m);
            q.push(i);
        }
        c.join();
        std::printf("2 %s: %ld empty polls for 10 items\n", mode == 0 ? "polling" : "backoff", polls);
    }

    scarce::UsageMeter meter;
    run_threads(12, [&](int) { scarce::use_db_unlimited(meter); });
    std::printf("3 unlimited: peak %d users (limit 3)\n", meter.peak.load());
}

int main(int argc, char** argv) {
    if (argc > 1 && std::strcmp(argv[1], "broken") == 0) demo_broken();
    else test_fixed();
}
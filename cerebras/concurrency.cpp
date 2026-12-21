#include <algorithm>
#include <thread>
#include <vector>
#include <functional>
#include <queue>

static void run_threads(int n, std::function<void(int)>& func)
{
    std::vector<std::thread> threads;

    for(int i = 0; i < n; i++)
    {
        threads.emplace_back(func, i);
    }

    for(auto& th : threads)
    {
        th.join();
    }
}


// Problem : Check then act
// Bet check and act without synchronization can lead to race conditions 
// Result inconsistent output

volatile int counter = 0;

static void increment_counter(int n)
{
    for(int i = 0; i < n; i++)
    {
        counter++;
    }
}

//fix: mutex lock
#include <mutex>
#include <condition_variable>

std::condition_variable cv;

std::mutex mtx;

static void increment_counter_mutex(int n)
{
    std::unique_lock<std::mutex> lock(mtx);
    for(int i = 0; i < n; i++)
    {
        counter++;
    }
    cv.notify_all();
}

#include <atomic>

std::atomic<int> atomic_counter = 0;

static void increment_counter_atomic(int n)
{
    for(int i = 0; i < n; i++)
    {
        atomic_counter.fetch_add(1);
    }
}

// Check then act 
// problem occurs when a thread checks a condition and acts on it without proper synchronization, leading to race conditions.

static void subtract_counter(int threshold)
{
    if(atomic_counter.load() >= threshold)
    {
        atomic_counter.fetch_sub(1);
    }
}

// Fix: locks
static void subtract_counter_mutex(int threshold)
{
    std::unique_lock<std::mutex> lock(mtx);
    if(counter >= threshold)
    {
        counter--;
    }
    cv.notify_all();
}

// Fix: lock free
static bool subtract_lock_free(int threshold) {
    int cur = atomic_counter.load();                 
    while (cur >= threshold) {
        if (atomic_counter.compare_exchange_weak(cur, cur - 1)) return true;
        // failure: cur now holds the current value -> re-check and retry
    }
    return false;
}

// Talking points: use mutex when the invariant covers several variables or several steps
// Use an atomic for single word
// Use CAS for a lock-free update with a condition
// Deadlock: two locks taken in opposite orders by two different threads. Global Lock: scoped_lock

// 2. Coordination
// Worker thread polling indefinietly amount untill new data arrives and burns out your CPU
// Backoff or expoential backoff
// Conditional Variable: consumer went to sleep and producer wakes it up
// Another question : If requests piles up pretty fast and consumer can't catch up
// Solution: Bounded Queue

//Worker thread keep polling

std::queue<int> q;

static void worker_thread()
{
    while(q.empty())
    {
        
    }
    int item  = q.front();
    q.pop();
}


static void consume_thread_withback()
{
    auto backoff = std::chrono::milliseconds(100);

    std::unique_lock<std::mutex> lock(mtx);

    if(!q.empty())
    {
        int item = q.front();
        q.pop();
    }
    else
    {
        std::this_thread::sleep_for(backoff);
        backoff = std::min(backoff * 2, std::chrono::milliseconds(100000));
    }
}

static void consumer_thread_with_backoff(int total)
{
    auto backoff = std::chrono::milliseconds(100);

    for(int got = 0; got < total; )
    {
        std::unique_lock<std::mutex> lock(mtx);
        if(!q.empty())
        {
            int item = q.front();
            q.pop();
            got++;
        }
        else
        {
            lock.unlock();
            std::this_thread::sleep_for(backoff);
            backoff *= 2; // exponential backoff
        }
    }
}

static void producer_thread(int item)
{
    this_thread::sleep_for(std::chrono::milliseconds(100));
    std::unique_lock<std::mutex> lock(mtx);
    q.push(item);
}

static void consumer_thread_with_condvar()
{
    std::unique_lock<std::mutex> lock(mtx);
    cv.wait(lock, []{ return !q.empty(); });
    int item = q.front();
    q.pop();
    cv.notify_all();
}

static void producer_thread_with_condvar(int item)
{
    std::unique_lock<std::mutex> lock(mtx);
    // q size can't blow up: backpressure
    cv.wait(lock, []{return q.size() < 5; });
    q.push(item);
    cv.notify_all();
}

// 3.Scare resource
// There are N identical resources, so I use a counting semaphore initialized to N, with an RAII guard so the permit is always released, even on an exception. If the resources are objects with state, I use a pool: a blocking queue of free objects, and acquire blocks when the pool is empty
std::counting_semaphore<>sem(3);

void use_db()
{
    sem.acquire();
    query(); // can throws an exception and release never called off
    sem.release();
}

// Use RAII to safely acquire and release the semaphore
class Permit{
    public:
    explicit Permit(std::counting_semaphore<>& sem) : sem_(sem)
    {
        sem_.acquire();
    }
    ~Permit()
    {
        sem_.release();
    }
    private:
    std::counting_semaphore<>& sem_;
};

void use_db_safe()
{
    Permit p(sem);
    query();
}

// Fix 2: bounded blocking queue

BoundedBlockingQueue<int> bbq(5); // capacity 5

void use_db()
{
    int c = bbq.pop(); // blocking pop from the bounded blocking queue
    query();
    bbq.push(c);
}
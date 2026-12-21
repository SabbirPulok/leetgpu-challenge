#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <atomic>

std::mutex mtx;
std::condition_variable cv;

//global counter
int counter = 0;

//shared counter
int shared_counter = 0;

void producer(int n)
{
    std::unique_lock<std::mutex> lock(mtx);
    shared_counter += n;
    cv.notify_all();
}

int consumer(int threshold)
{
    std::unique_lock<std::mutex> lock(mtx);
    cv.wait(lock, [threshold]
    {
        return shared_counter > threshold;

    });

    return shared_counter;
}

std::atomic<int> atomicCounter(0);

void atomicProducer(int n)
{
    atomicCounter.fetch_add(n);
}

int atomicConsumer(int threshold)
{
    int value = atomicCounter.load();
    while(value <= threshold && 
        !atomicCounter.compare_exchange_weak(value, atomicCounter.load() + 1))
        // compare_exchnage_weak(old_value, new_value) updates 'value' with the current atomicCounter value if the exchange fails
    {

    }
    return value;
}

int main()
{
    int MAX_THREADS = std::thread::hardware_concurrency();

    for(int i = 0; i < MAX_THREADS; i++)
    {
        if(i % 2 == 0)
        {
            std::thread(producer, 1).join();
            std::thread(atomicProducer, 1).join();
        }
        else
        {
            std::thread(consumer, 1).join();
            std::thread(atomicConsumer, 1).join();
        }
    }

    std::cout << "Final shared counter: " << shared_counter << std::endl;
    std::cout << "Final atomic counter: " << atomicCounter.load() << std::endl;
}

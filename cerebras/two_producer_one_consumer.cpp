#include <iostream>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <vector>

std::mutex mtx;
std::condition_variable cv;

class SharedBuffer
{
    private:
        std::vector<int> buffer;
        size_t capacity;

    public:
        SharedBuffer(size_t cap) : capacity(cap) {buffer.reserve(cap);}

        void push(int item)
        {
            std::unique_lock<std::mutex>lock(mtx);

            cv.wait(lock, [this]{
                return buffer.size() < capacity;
            });

            buffer.push_back(item);

            cv.notify_all();
        }

        int pop()
        {
            int item;
            {
                std::unique_lock<std::mutex>lock(mtx);

                cv.wait(lock, [this]{
                    return !buffer.empty();
                });
                item = buffer.back();
                buffer.pop_back();

                cv.notify_all();
            }
            
            return item;
        }
};
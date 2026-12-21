#include <iostream>

using namespace std;

int binarySearch(int* arr, size_t size, int target)
{
    int start = 0;
    int end = size - 1;

    while(start < end)
    {
        int mid = start + (end - start) / 2;

        if(arr[mid] == target)
            return mid;
        else if(arr[mid] < target)
            start = mid + 1;
        else
            end = mid - 1;

    }

    return start;
}
// find the first negative integer in each window of size k
// Idea: Use a queue to keep track of negative integers in the current window
// Front of the queue will always have the first negative integer of the current window
// When the window slides, remove elements from the front of the queue if they are out of the current window

#include <bits/stdc++.h>
using namespace std;

vector<int> firstNegativeInWindow(vector<int>& arr, int k) {
    queue<int> q;

    int l = 0, r = 0;

    int n = arr.size();
    vector<int> result;

    while(r < n)
    {
        q.push(r);

        if(r - l + 1 == k)
        {
            if(!q.empty())
                result.push_back(arr[q.front()]);
            else
                result.push_back(0);

            if(!q.empty() && arr[q.front()] == arr[l]) q.pop();

            l++;
        }
        r++;
    }

    return result;
}

int main()
{
    vector<int> arr1{10, -1, 3, -5, -4, 3, 11, 23, -2};
    vector<int> arr2{-2, 1, 3, -5, -4, 3, 11, 23, -2};
    assert((firstNegativeInWindow(arr1, 3) == vector<int>{-1, -1, -5, -5, -4, 0, -2}));
    assert((firstNegativeInWindow(arr2, 3) == vector<int>{-2, 0, -5, -5, -4, 0, -2}));

    cout << "All test cases passed!" << endl;
    return 0;
}
// You are given an array of integers nums, there is a sliding window of size k which is moving from the very left of the array to the very right. You can only see the k numbers in the window. Each time the sliding window moves right by one position.

// Return the max sliding window.

#include <bits/stdc++.h>
using namespace std;

class Solution {
public:
    vector<int> maxSlidingWindow(vector<int>& nums, int k) {
        deque<int> dq;

        int n = nums.size();
        int r = 0, l = 0;
        vector<int> result(n-k+1);

        while(r < n)
        {
            while(!dq.empty() && nums[dq.back()] < nums[r])
            {
                dq.pop_back();
            }

            dq.push_back(r);

            if(l > dq.front())
                dq.pop_front();

            if(r + 1 >= k)
            {
                result[l] = nums[dq.front()];
                l++;
            }
            r++;
        }

        return result;
    }
};

int main() {
    Solution sol;
    vector<int> nums1{1,3,-1,-3,5,3,6,7};
    int k1 = 3;
    vector<int> result1 = sol.maxSlidingWindow(nums1, k1);
    for(int val : result1)
        cout << val << " ";
    cout << endl;

    vector<int> nums2{1};
    int k2 = 1;
    vector<int> result2 = sol.maxSlidingWindow(nums2, k2);
    for(int val : result2)
        cout << val << " ";
    cout << endl;

    return 0;
}
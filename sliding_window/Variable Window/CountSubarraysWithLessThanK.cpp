// The score of an array is defined as the product of its sum and its length.

//     For example, the score of [1, 2, 3, 4, 5] is (1 + 2 + 3 + 4 + 5) * 5 = 75.

// Given a positive integer array nums and an integer k, return the number of non-empty subarrays of nums whose score is strictly less than k.

// A subarray is a contiguous sequence of elements within an array.

#include <bits/stdc++.h>
using namespace std;

class Solution {
public:
    long long countSubarrays(vector<int>& nums, long long k) {
        int l = 0, r = 0;
        int n = nums.size();
        long long windowSum = 0;   
        long long count = 0;

        while(r < n)
        {
            windowSum += nums[r];

            while(l <= r && windowSum * (r-l+1) >= k)
            {
                windowSum -= nums[l];
                l++;
            }
            count += (r - l +1);
            r++;
        }

        return count;
    }
};

int main()
{
    int n;
    long long k;
    cin >> n >> k;

    vector<int> nums(n);
    for(int &x : nums) cin >> x;

    Solution sol;
    cout << sol.countSubarrays(nums, k) << '\n';

    return 0;
}
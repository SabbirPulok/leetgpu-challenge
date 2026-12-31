// Given an array of positive integers nums and a positive integer target, return the minimal length of a subarray whose sum is greater than or equal to target. If there is no such subarray, return 0 instead.

#include <bits/stdc++.h>
using namespace std;

class Solution {
public:
    int minSubArrayLen(int target, vector<int>& nums) {
        int r = 0, l = 0;
        int sum = 0;
        int length = INT_MAX;
        int n = nums.size();
    
        while(r < n)
        {
            sum += nums[r];

            while(sum >= target)
            {
                length = min(length, r - l + 1);
                sum -= nums[l];
                l++;
            }
            r++;
        }

        return length == INT_MAX ? 0 : length;
    }
};

int main()
{
    int target, n;
    cin >> target >> n;

    vector<int> nums(n);
    for(int &x : nums) cin >> x;

    Solution sol;
    cout << sol.minSubArrayLen(target, nums) << '\n';

    return 0;
}
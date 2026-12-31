
#include<bits/stdc++.h>

using namespace std;

class Solution {
public:
    long long maximumSubarraySum(vector<int>& nums, int k) {
        unordered_map<int, int> window;
        
        int n = nums.size();

        int l = 0, r = 0;
        long long windowSum = 0;
        long long maxSum = 0;

        while(r < n)
        {
            windowSum += nums[r];
            window[nums[r]]++;

            if(r-l+1 == k && window.size() == k)
            {
                maxSum = max(maxSum, windowSum);
            }

            if(r - l + 1 == k)
            {
                window[nums[l]]--;
                if(window[nums[l]] == 0)
                {
                    window.erase(nums[l]);
                }
                windowSum -= nums[l];
                l++;
            }
            r++;
        }

        return maxSum;
    }
};

int main()
{
    Solution solution;
    vector<int> nums = {1, 1, 1, 7, 8, 9};
    cout << solution.maximumSubarraySum(nums, 3) << endl; //expected 24
    return 0;
}
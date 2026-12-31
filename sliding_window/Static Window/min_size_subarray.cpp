
#include<bits/stdc++.h>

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
                std::cout << "Current length: " << length << std::endl;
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
    Solution solution;
    vector<int> nums = {2, 3, 1, 2, 4, 3};
    cout << solution.minSubArrayLen(7, nums) << endl;
    return 0;
}
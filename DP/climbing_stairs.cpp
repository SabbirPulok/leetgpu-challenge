// You are climbing a staircase. It takes n steps to reach the top.

// Each time you can either climb 1 or 2 steps. In how many distinct ways can you climb to the top?

// testcase:
// Input: 2
// Output: 2
// explanation:
// There are two ways to climb 2 steps: 1+1 or 2.

 
#include <vector>
#include <iostream>

using namespace std;

class Solution {
public:
    vector<int> DP;
    int dp(int n)
    {
        if(n == 0 || n == 1) return 1;

        if(DP[n] != -1) return DP[n];

        return DP[n] = dp(n-1) + dp(n-2);
    }

    int climbStairs(int n) {
        DP.assign(n+1, -1);
        return dp(n);
    }
};

int main()
{
    int n;
    cin >> n;
    Solution solution;
    cout << solution.climbStairs(n) << '\n';
}
#include <bits/stdc++.h>

using namespace std;

class Solution {
public:
    vector<int> DP;
    
    int dp(int i, vector<int>&cost, int n)
    {
        if(i >= n) return 0;

        if(DP[i] != -1) return DP[i];

        return DP[i] = cost[i] + min(dp(i + 1, cost, n),
                                     dp(i + 2, cost, n));
    }
    
    int minCostClimbingStairs(vector<int>& cost) {
        int n = cost.size();

        DP.assign(n, -1);

        return min(dp(0, cost, n), dp(1, cost, n));
    }
};

int main()
{
    int n;
    cin >> n;
    vector<int> cost(n);
    for(int i = 0; i < n; ++i)
    {
        cin >> cost[i];
    }
    Solution solution;
    cout << solution.minCostClimbingStairs(cost) << '\n';
}
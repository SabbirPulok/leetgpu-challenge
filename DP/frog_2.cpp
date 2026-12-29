// Can jump up to k steps at a time.

// Find the minimum total cost to reach the last stone.

#include <bits/stdc++.h>
using namespace std;

vector<int> heights;

vector<int> DP;

int dp(int i, int k, int n)
{
    if(i == n - 1) return 0;

    if(DP[i] != -1) return DP[i];

    int ans = INT_MAX;

    for(int j = 1; j <= k && i+j < n; j++)
    {
        ans = min(ans, dp(i+j, k, n) + abs(heights[i] - heights[i+j]));
    }

    return DP[i] = ans;
}

int main()
{
    int n, k;
    cin >> n >> k;

    heights.resize(n);
    for(int &h : heights) cin >> h;

    DP.assign(n, -1);
    cout << dp(0, k, n) << '\n';

    return 0;
}

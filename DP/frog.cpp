// There is a frog who is initially on Stone 1. He will repeat the following action some number of times to reach Stone N:

//    If the frog is currently on Stone i, jump to Stone i+1 or Stone i+2. Here, a cost of ∣hi​−hj​∣ is incurred, where j is the stone to land on.

// Find the minimum possible total cost incurred before the frog reaches Stone N.

// DP problem can be solved by two steps
// 1. Define the DP state: DP[i] = minimum cost to reach Stone i
// 2. Transition: each step we have two choices: jump from Stone i-1 or Stone i-2.
//    DP[i] = min(DP[i-1] + |h[i]-h[i-1]|, DP[i-2] + |h[i]-h[i-2]|)
// 3. For optimization, we will store the already calculated results into a DP array, called memoization

#include <bits/stdc++.h>

using namespace std;

constexpr int NMAX = 1e5 + 5;

int n;
int h[NMAX];
int DP[NMAX];

int dp(int i) 
{
    if (i == n) return 0;
    if(DP[i] != -1) return DP[i];

    int ans = dp(i+1) + abs(h[i] - h[i+1]);

    if (i + 2 <= n)
    {
        ans = min(ans, dp(i+2) + abs(h[i] - h[i+2]));
    }

    DP[i] = ans;

    return ans;
}
int main()
{
    cin >> n; 
    for(int i = 1; i <= n; ++i)
    {
        cin >> h[i];
    }
    memset(DP, -1, sizeof(int) * NMAX);

    cout << dp(1) << '\n';
}

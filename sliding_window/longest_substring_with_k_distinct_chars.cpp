// Longest Substring with at most K distinct characters
// Sliding Window to track substrings
// Expand the window and shrink it when the number of distinct characters exceeds K
// Update the maximum length whenever the window contains at most K distinct characters

#include <bits/stdc++.h>
using namespace std;

class Solution {
public:
    long long longestKSubStr(const string& s, int k)
    {
        unordered_map<char, int> freq_map;

        int n = s.size();
        int start = 0, end = 0;
        long long max_len = 0;

        while(end < n)
        {
            freq_map[s[end]]++;

            while(freq_map.size() > k)
            {
                freq_map[s[start]]--;
                if(freq_map[s[start]] == 0)
                    freq_map.erase(s[start]);
                start++;
            }
            max_len = max(max_len, static_cast<long long>(end - start + 1));
            end++;
        }
        return max_len;
    }
};

int main()
{
    Solution sol;
    assert(sol.longestKSubStr(string("eceba"), 2) == 3);
    assert(sol.longestKSubStr(string("aa"), 1) == 2);
    assert(sol.longestKSubStr(string("a"), 0) == 0);
    cout << "All tests passed!" << '\n';
    return 0;
}
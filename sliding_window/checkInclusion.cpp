// Given two strings `s1` and `s2`, return `true` if `s2` contains a of `s1`, or `false` otherwise.

// In other words, return `true` if one of `s1`'s permutations is the substring of `s2`.
#include <iostream>
#include <vector>
#include <string>
#include <cassert>
using namespace std;

class Solution {
public:
    bool checkInclusion(string s1, string s2) {
        if(s1.size() > s2.size()) return false;

        vector<int> set_s1(26, 0);
        vector<int> set_s2(26, 0);

        for(int i = 0; i < s1.size(); i++)
        {
            set_s1[s1[i] - 'a']++;
            set_s2[s2[i] - 'a']++;
        }

        int count = 0;

        for(int i = 0; i < 26; i++)
        {
            if(set_s1[i] == set_s2[i])
                count++;
        }

        int l = 0;

        for(int r = s1.size(); r < s2.size(); r++, l++)
        {
            if(count == 26) return true;

            int leftChar = s2[l] - 'a';
            int rightChar = s2[r] - 'a';

            set_s2[rightChar]++;

            if(set_s1[rightChar] == set_s2[rightChar])
            {
                count++;
            }
            else if(set_s1[rightChar] + 1 == set_s2[rightChar])
            {
                count--;
            }

            set_s2[leftChar]--;

            if(set_s1[leftChar] == set_s2[leftChar])
            {
                count++;
            }
            else if(set_s1[leftChar] - 1 == set_s2[leftChar])
            {
                count--;
            }
        }

        return count == 26;
    }
};

int main()
{
    Solution sol;
    assert(sol.checkInclusion("ab", "eidbaooo") == true);
    assert(sol.checkInclusion("ab", "eidboaoo") == false);
    assert(sol.checkInclusion("adc", "dcda") == true);
    assert(sol.checkInclusion("a", "a") == true);
    cout<< "All test cases passed!" << endl;

    return 0;
}
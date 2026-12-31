#include<bits/stdc++.h>

using namespace std;

int CountGoodString(string s)
{
   int count = 0;
   int n = s.size();
   int start = 0, end = 0;

   while(end < n)
   {
     if(end - start + 1 == 3)
     {
       char a  = s[start], b = s[start+1], c = s[end];
       if(a != b && b != c && c != a)
       {
          count++;
       }
       start++;
     }
     end++;
     }
     return count;
}

void test()
{
   assert(CountGoodString("xyzzaz") == 1);
   assert(CountGoodString("aababcabc") == 4);
   assert(CountGoodString("abc") == 1);
   std::cout << "All test cases passed!" << std::endl;
}

int main()
{
   test();
   return 0;
}

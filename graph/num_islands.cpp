class Solution {
public:
    void dfs(vector<vector<char>>&grid, int r, int c)
    {
        if(r < 0 || c < 0 || r >= grid.size() || c >= grid[0].size() || grid[r][c] == '0')
            return;

        grid[r][c] = '0';

        //Visit all four neighbors
        dfs(grid, r+1, c);
        dfs(grid, r, c+1);
        dfs(grid, r-1, c);
        dfs(grid, r, c-1);
    }
    int numIslands(vector<vector<char>>& grid) {
       int nIslands = 0;

       int rows = grid.size();
       int cols = grid[0].size();

       for(int i = 0; i < rows; i++) 
       {
        for(int j = 0; j < cols; j++)
        {
            if(grid[i][j]=='1')
            {
                dfs(grid, i, j);
                nIslands++;
            }
        }
       }

       return nIslands;
    }
};
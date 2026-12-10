// You are given a m×nm×n 2D grid initialized with these three possible values:

//     -1 - A water cell that can not be traversed.
//     0 - A treasure chest.
//     INF - A land cell that can be traversed. We use the integer 2^31 - 1 = 2147483647 to represent INF.

// Fill each land cell with the distance to its nearest treasure chest. If a land cell cannot reach a treasure chest then the value should remain INF.

// Assume the grid can only be traversed up, down, left, or right.

// Modify the grid in-place.


#include <iostream>
#include <vector>
#include <queue>
#include <utility>

#define INF 2147483647
using Grid = std::vector<std::vector<int>>;
std::vector<std::vector<int>> directions = {{-1, 0}, {1, 0}, {0, -1}, {0, 1}};

class Solution{
    public:
    void islandsAndTreasure(Grid& grid)
    {
        int rows = grid.size();
        int cols = grid[0].size();

        std::queue<std::pair<int, int>>q;

        for(int r = 0; r < rows; r++)
        {
            for(int c = 0; c < cols; c++)
            {
                if(grid[r][c] == 0)
                    q.push({r, c});
            }
        }

        while(!q.empty())
        {
            auto[r, c] = q.front();
            q.pop();

            for(auto dir : directions)
            {
                int nr = r + dir[0];
                int nc = c + dir[1];

                if(nr > 0 && nc > 0 && nr < rows && nc < cols && grid[nr][nc] == INF)
                {
                    grid[nr][nc] = grid[r][c] + 1;
                    q.push({nr, nc});
                }
            }
        }

    }
};
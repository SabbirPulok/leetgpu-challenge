#include <iostream>
#include <vector>

using namespace std;

class PrefixSum2D {
    int rows, cols;

    public:
    vector<vector<int>> prefixSum;

    PrefixSum2D(vector<vector<int>> &grid)
    {
        rows = grid.size();
        cols = grid[0].size();

        prefixSum.assign(rows+1, vector<int>(cols+1, 0));

        // construct prefix sum
        for(int r = 0; r < rows; r++)
        {
            for(int c = 0; c < cols; c++)
            {
                //sum = above + left - topleft
                prefixSum[r+1][c+1] = prefixSum[r][c+1] + prefixSum[r+1][c] - prefixSum[r][c];
            }
        }
    }

    //query (r1,c1, r2,c2) -> return sum
    int query(int r1, int c1, int r2, int c2)
    {
        // prefix sum cur element - above rows - left cols + top left
        return prefixSum[r2+1][c2+1] - prefixSum[r1][c2+1] - prefixSum[r2+1][c1] + prefixSum[r1][c1];
    }

};

int main()
{
    vector<vector<int>> grid = {
        {1, 2, 3},
        {4, 5, 6},
        {7, 8, 9}
    };

    PrefixSum2D ps(grid);

    cout << ps.query(0, 0, 1, 1) << endl; // Output: 12 (1+2+4+5)
    cout << ps.query(1, 1, 2, 2) << endl; // Output: 28 (5+6+8+9)

    return 0;
}

// Parallelize it on GPU
// CPU approach will create data dependencies on GPU
// To parallelize, consider using a two-pass approach (separability):
// 1. 1D prefix sum on every single row (Row-wise 1D scan)
// 2. 1D parallel prefix sum on every column of the result
// prefixSum(A) = ColumnScan(RowScan(A))

// Still strided access pattern on col-wise approach will hurt performance
// Transpose it instead of strided column scan
// 1. Row-wise scan
// 2. Transpose the matrix (use shared memory tiles with padding to avoid bank conflicts)
// 3. Row-wise scan again on the transport matrix (mathematically a columns scan)
// 4. Transpose back to original orientation

// B. Shared memory + Warp shuffles for 1D Scan
// Load a chunk of row into shared memory
// Use warp-level intrinsics to compute inclusive scan within the warp
// Use Belloch Scan (block-level scan) across warps
// Finally, write back the results from shared memory to global memory

// C. Shared memory bank conflict
// avoid it thorugh padding

// D. Fuse Row Scan + Transpose
// Instead of performing row scan and then transpose separately, fuse them into a single kernel
// 1. Load a tile of the matrix into shared memory
// 2. Perform row-wise scan within the tile
// 3. Transpose the tile in shared memory
// 4. Write back the transposed tile to global memory
// 5. Repeat for all tiles until the entire matrix is processed

// Hills and Steele Prefix Sum (O(nlogn) )
// The Hillis-Steele algorithm solves the prefix sum problem by trading extra arithmetic 
// for fewer sequential steps, finishing in only $\log_2(n)$ parallel rounds. 
// Rather than passing a single running total down the line one element at a time, 
// every position simultaneously merges its current partial sum with the partial sum 
// at a distance that doubles each round—first looking 1 step back, then 2, then 4, and so on.
// That exponential jump means the coverage of each element doubles every iteration, 
// so after round $k$ every position already holds the combined total of the $2^k$ elements 
//leading up to it. 
// Because all positions update at the same time, 
// reading a neighbor's value while it is being overwritten would corrupt the result, 
// so the algorithm treats each round as a clean snapshot transition from a frozen previous state to a new next state. 
// It is exceptionally simple and step-efficient, though it does redundant additions across overlapping windows, making its total work $O(n \log n)$ instead of the linear $O(n)$ achieved by tree-based methods like Blelloch.
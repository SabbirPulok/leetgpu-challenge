#include<bits/stdc++.h>

using namespace std;

// dist[] = {0, INF, INF, ...}
// PQ {weight, node}
// For each adjacent node v of u, if dist[v] > dist[u] + weight, update dist[v] to dist[u] + weight and push {dist[v], v} into PQ

vector<int> dijkstra(int src, unordered_map<int, vector<pair<int, int>>>& adj)
{
    int size = adj.size();

    vector<int> dist(size, INT_MAX);

    //min heap
    priority_queue<pair<int, int>, vector<pair<int, int>>, greater<pair<int, int>>> pq;

    dist[src] = 0;
    pq.push({src, 0});

    while(!pq.empty())
    {
        int d = pq.top().first; // first weight, second node
        int u = pq.top().second;

        pq.pop();

        if(d > dist[u])
            continue;
        
        for(const auto& x : adj[u])
        {
            int v = x.first;
            int w = x.second;

            if(dist[v] > d + w)
            {
                dist[v] = d + w;
                pq.push({d + w, v});
            }

        }
    }

    return dist;
}

int main()
{    
    vector<vector<int>> edges(10);

    edges = {
        {0, 1, 4},
        {0, 2, 1},
        {2, 1, 2},
        {1, 3, 1},
        {2, 3, 5},
        {3, 4, 3}
    };

    unordered_map<int, vector<pair<int, int>>> adj;

    for(const auto& edge : edges)
    {
        int u = edge[0];
        int v = edge[1];
        int w = edge[2];

        adj[u].push_back({v, w});
        adj[v].push_back({u, w});
    }

    vector<int> dist = dijkstra(0, adj);

    for(int d : dist)
        cout << d << " ";
    cout << endl;
    //
}
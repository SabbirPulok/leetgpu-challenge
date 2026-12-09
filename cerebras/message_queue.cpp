// Imagine a message queue with millions of messages. Every message is published to a specific channel (Channel 0, Channel 1, Channel 2)
// At any point in time system can merge two channels into one
// Given a message, which merged channel does it belong to right now?

// Idea
// Each message keeps track of original channel id
// Maintain a tiny structure that only tracks which channels have merged which

// forwarding address system
// When channel 1 merges into Channel 0, "Channel 1 now forwarded to Channel 0"

#include <iostream>
#include <string>
#include <utility>
#include <vector>

struct Message {
    int id;
    std::string payload;
    int original_channel_id;
};

class ChannelManager {
    private:
        std::vector<int>parent; // points to the parent channel;
        std::vector<int>rank; // used for union by rank optimization

    public:
        int CreateChannel() {
            int id = static_cast<int>(parent.size());
            parent.push_back(id);
            rank.push_back(0);
            return id;
        }

        int find(int c)
        {
            int root = c;

            while(parent[root] != root)
            {
                root = parent[root];
            }

            //union find
            while(parent[c] != root)
            {
                int next = parent[c];
                parent[c] = root;
                c = next;
            }
        }

        int merge(int c1, int c2)
        {
            int root1 = find(c1);
            int root2 = find(c2);

            if(root1 == root2)
                return root1;
            
            //Union by rank: shorter tree under taller tree
            if(rank[root1] < rank[root2])
            {
                std::swap(root1, root2);
            }

            parent[root2] = root1;

            // If the ranks are equal, increment the rank of the new root
            if(rank[root1] == rank[root2])
                rank[root1]++;
            
            return root1;
        }
};   
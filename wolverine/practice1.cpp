#include<iostream>
#include<unordered_map>
#include<string>
class PriceDivergenceMonitor {
    public:
    
    std::unordered_map<std::string, std::string> registeredPairs;

    PriceDivergenceMonitor(int threshold) {

    }

    void RegisterPair(const std::string& a, const std::string& b) {
        registeredPairs.insert_or_assign(a, b);
    }

    void UpdatePrice(const std::string& ticker, int price)    
    {
        registeredPairs.insert_or_assign(ticker, std::to_string(price));
    }
};
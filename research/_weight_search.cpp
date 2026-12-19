// Fast search for long/cash forecast weights; invoked by weight_training.py.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

struct Data {
    int64_t n, nd;
    std::vector<double> gross;
    std::vector<int32_t> day;
    std::vector<uint8_t> code;

    template<class T> void read(std::ifstream& in, std::vector<T>& x) {
        x.resize(n);
        in.read(reinterpret_cast<char*>(x.data()), n * sizeof(T));
        if (!in) throw std::runtime_error("Truncated input");
    }
    explicit Data(const char* path) {
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char*>(&n), sizeof(n));
        in.read(reinterpret_cast<char*>(&nd), sizeof(nd));
        if (!in || n <= 0 || nd <= 0) throw std::runtime_error("Invalid input dimensions");
        read(in, gross); read(in, day); read(in, code);
        for (int64_t i=0; i<n; ++i) {
            if (!(gross[i] > 0) || !std::isfinite(gross[i]) ||
                day[i] < 0 || day[i] >= nd || code[i] > 7 ||
                (i && day[i] < day[i-1]))
                throw std::runtime_error("Invalid price, timestamp, or signal");
        }
    }
};

// One continuous simulation per candidate, from cash. Signals encode the
// three bullish/bearish states available BEFORE the execution close.
// Rebalance only if the exposure deviation meets the fixed threshold.
// Calculate the fee on the actual traded notional, including weight drift.
void simulate(const Data& data, const std::array<int,3>& w,
              double fee, double threshold, std::vector<double>& daily) {
    double targets[8];
    for (int c=0; c<8; ++c)
        targets[c] = double((c&1 ? w[0] : 0) +
                            (c&2 ? w[1] : 0) +
                            (c&4 ? w[2] : 0)) / 100.0;
    daily.assign(data.nd,0.0);
    double cash=1.0, asset=0.0, previous=1.0;
    int d=0;
    for (int64_t i=0; i<data.n; ++i) {
        if (data.day[i] != d) {
            double wealth=asset+cash;
            daily[d]=wealth/previous-1.0;
            previous=wealth;
            d=data.day[i];
        }
        asset*=data.gross[i];
        double wealth=cash+asset;
        double target=(i == data.n-1) ? 0.0 : targets[data.code[i]];
        double difference=target*wealth-asset;
        if (std::abs(difference) >= threshold*wealth || i == data.n-1) {
            double delta=difference/(difference >= 0 ? 1.0+fee*target : 1.0-fee*target);
            wealth-=fee*std::abs(delta);
            asset=target*wealth;
            cash=wealth-asset;
        }
    }
    daily[d]=(asset+cash)/previous-1.0;
}

double sharpe(double sum,double sq,int n) {
    double mean=sum/n;
    double variance=(sq-n*mean*mean)/(n-1);
    // Retain the previous direct-window search convention for zero variance.
    return variance>1e-24 ? mean/std::sqrt(variance)*std::sqrt(365.0) : 0.0;
}

int main(int argc,char** argv) {
    try {
        if(argc!=6) throw std::runtime_error("Usage: weight_search input output days fee threshold");
        Data data(argv[1]);
        int window=std::stoi(argv[3]);
        double fee=std::stod(argv[4]), threshold=std::stod(argv[5]);
        if(window<2 || data.nd<window || fee<0 || fee>=1 || threshold<=0 || threshold>1)
            throw std::runtime_error("Invalid search settings or insufficient days");
        int nw=static_cast<int>(data.nd-window+1);
        std::vector<std::array<int,3>> weights;
        for(int a=0;a<=100;a++)
            for(int b=0;b<=100-a;b++)
                weights.push_back({a,b,100-a-b});
        std::vector<double> scores(weights.size()*nw);
        int completed=0;
        std::cerr << "Evaluating " << weights.size() << " weight combinations across "
                  << nw << " rolling windows\n";
        #pragma omp parallel
        {
            std::vector<double> daily,prefix(data.nd+1),squares(data.nd+1);
            #pragma omp for schedule(dynamic)
            for(int k=0;k<static_cast<int>(weights.size());++k) {
                simulate(data,weights[k],fee,threshold,daily);
                for(int d=0;d<data.nd;d++){
                    prefix[d+1]=prefix[d]+daily[d];
                    squares[d+1]=squares[d]+daily[d]*daily[d];
                }
                for(int j=0;j<nw;++j)
                    scores[static_cast<size_t>(k)*nw+j]=sharpe(
                        prefix[j+window]-prefix[j],squares[j+window]-squares[j],window);
                #pragma omp critical
                {
                    ++completed;
                    if(completed%500==0 || completed==static_cast<int>(weights.size()))
                        std::cerr<<"  "<<completed<<"/"<<weights.size()<<"\n";
                }
            }
        }
        std::ofstream out(argv[2]);
        if(!out) throw std::runtime_error("Cannot write search results");
        out<<std::setprecision(17)
           <<"start_day,end_day,weight_1,weight_2,weight_3,best_net_sharpe,tied_grid_points\n";
        for(int j=0;j<nw;++j) {
            double best=-std::numeric_limits<double>::infinity();
            for(size_t k=0;k<weights.size();++k) best=std::max(best,scores[k*nw+j]);
            std::array<double,3> avg{0,0,0};
            int ties=0;
            for(size_t k=0;k<weights.size();++k) {
                if(std::abs(scores[k*nw+j]-best)<=1e-10) {
                    ++ties;
                    for(int i=0;i<3;++i) avg[i]+=weights[k][i]/100.0;
                }
            }
            if(ties==0) throw std::runtime_error("No valid optimum");
            out<<j<<","<<j+window-1<<","<<avg[0]/ties<<","<<avg[1]/ties<<","
                <<avg[2]/ties<<","<<best<<","<<ties<<"\n";
        }
    } catch (const std::exception& e) {
        std::cerr << "Weight search error: " << e.what() << "\n";
        return 1;
    }
}

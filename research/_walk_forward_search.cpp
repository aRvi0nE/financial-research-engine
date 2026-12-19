// Exact expanding-prefix version of the original weight search.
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

double sharpe(double sum,double sq,int n) {
    double mean=sum/n;
    double variance=(sq-n*mean*mean)/(n-1);
    // Retain the previous direct-window search convention for zero variance.
    return variance>1e-24 ? mean/std::sqrt(variance)*std::sqrt(365.0) : 0.0;
}

// Simulate each fixed candidate continuously. At every day-end record what
// its final return WOULD be if the original trainer liquidated there instead
// of rebalancing. Ordinary returns are never affected by these hypothetical
// liquidations. Thus each historical training prefix is reproduced exactly.
void simulate_prefixes(const Data& data, const std::array<int,3>& w,
                       double fee, double threshold, std::vector<double>& daily,
                       std::vector<double>& terminal) {
    double targets[8];
    for(int c=0;c<8;++c)
        targets[c]=double((c&1?w[0]:0)+(c&2?w[1]:0)+(c&4?w[2]:0))/100.0;
    daily.assign(data.nd,0.0);
    terminal.assign(data.nd,0.0);
    double cash=1.0, asset=0.0, previous=1.0;
    for(int64_t i=0;i<data.n;++i) {
        const int d=data.day[i];
        const bool last=(i==data.n-1 || data.day[i+1]!=d);
        asset*=data.gross[i];
        double wealth=cash+asset;
        if(last) {
            // Same as the original trainer's forced target=0 at final close.
            const double delta=-asset;
            const double closed=wealth-fee*std::abs(delta);
            terminal[d]=closed/previous-1.0;
        }
        const double target=targets[data.code[i]];
        const double difference=target*wealth-asset;
        if(std::abs(difference)>=threshold*wealth) {
            const double delta=difference/(difference>=0?1.0+fee*target:1.0-fee*target);
            wealth-=fee*std::abs(delta);
            asset=target*wealth;
            cash=wealth-asset;
        }
        if(last) {
            wealth=asset+cash;
            daily[d]=wealth/previous-1.0;
            previous=wealth;
        }
    }
}

using Weight=std::array<double,3>;
Weight mean_winner(const std::vector<double>& scores, int stride, int col,
                   const std::vector<std::array<int,3>>& weights) {
    double best=-std::numeric_limits<double>::infinity();
    for(size_t k=0;k<weights.size();++k) best=std::max(best,scores[k*stride+col]);
    Weight avg{0,0,0};
    int ties=0;
    for(size_t k=0;k<weights.size();++k) {
        if(std::abs(scores[k*stride+col]-best)<=1e-10) {
            ++ties;
            for(int i=0;i<3;++i) avg[i]+=weights[k][i]/100.0;
        }
    }
    if(!ties) throw std::runtime_error("No valid optimum");
    for(double& x:avg) x/=ties;
    return avg;
}

int main(int argc,char** argv) {
    try {
        if(argc<7) throw std::runtime_error(
            "Usage: walk_forward_search input output window fee threshold cutoff_days...");
        Data data(argv[1]);
        const int window=std::stoi(argv[3]);
        const double fee=std::stod(argv[4]), threshold=std::stod(argv[5]);
        if(window<2 || data.nd<window || !std::isfinite(fee) || fee<0 || fee>=1 ||
           !std::isfinite(threshold) || threshold<=0 || threshold>1)
            throw std::runtime_error("Invalid training settings");
        std::vector<int> cuts;
        for(int i=6;i<argc;++i) {
            int c=std::stoi(argv[i]);
            if(c<window || c>data.nd || (!cuts.empty() && c<=cuts.back()))
                throw std::runtime_error("Invalid training cutoff");
            cuts.push_back(c);
        }
        if(cuts.back()!=data.nd) throw std::runtime_error("Missing full-sample parity cutoff");
        std::vector<int> count(data.nd,0);
        for(int32_t d:data.day) ++count[d];
        for(int n:count) if(!n) throw std::runtime_error("A full UTC day is missing");
        const int nw=static_cast<int>(data.nd-window+1), nc=cuts.size();
        std::vector<std::array<int,3>> weights;
        for(int a=0;a<=100;++a)
            for(int b=0;b<=100-a;++b) weights.push_back({a,b,100-a-b});
        const int N=weights.size();
        std::vector<double> ordinary(static_cast<size_t>(N)*nw);
        std::vector<double> ends(static_cast<size_t>(N)*nc);
        int completed=0;
        std::cerr<<"Evaluating "<<N<<" weight combinations in one pass\n";
        #pragma omp parallel
        {
            std::vector<double> daily,terminal,prefix(data.nd+1),squares(data.nd+1);
            #pragma omp for schedule(dynamic)
            for(int k=0;k<N;++k) {
                simulate_prefixes(data,weights[k],fee,threshold,daily,terminal);
                for(int d=0;d<data.nd;++d) {
                    prefix[d+1]=prefix[d]+daily[d];
                    squares[d+1]=squares[d]+daily[d]*daily[d];
                }
                for(int j=0;j<nw;++j)
                    ordinary[static_cast<size_t>(k)*nw+j]=sharpe(
                        prefix[j+window]-prefix[j],squares[j+window]-squares[j],window);
                for(int f=0;f<nc;++f) {
                    int c=cuts[f], j=c-window;
                    double r=terminal[c-1];
                    // Replace only the final day by the liquidated daily return.
                    ends[static_cast<size_t>(k)*nc+f]=sharpe(
                        (prefix[c-1]+r)-prefix[j],
                        (squares[c-1]+r*r)-squares[j],window);
                }
                #pragma omp critical
                {
                    ++completed;
                    if(completed%500==0 || completed==N)
                        std::cerr<<"  "<<completed<<"/"<<N<<"\n";
                }
            }
        }
        // Prefix sums of the ordinary window winners, same tie rule as the
        // original trainer. For each training prefix replace its LAST winner
        // by the winner with terminal liquidation at that prefix's endpoint.
        std::vector<Weight> cumulative(nw+1,Weight{0,0,0});
        for(int j=0;j<nw;++j) {
            Weight w=mean_winner(ordinary,nw,j,weights);
            for(int i=0;i<3;++i) cumulative[j+1][i]=cumulative[j][i]+w[i];
        }
        std::ofstream out(argv[2]);
        if(!out) throw std::runtime_error("Cannot write results");
        out<<std::setprecision(17)<<"training_days,number_of_windows,weight_1,weight_2,weight_3\n";
        for(int f=0;f<nc;++f) {
            int n=cuts[f]-window+1;
            Weight last=mean_winner(ends,nc,f,weights);
            out<<cuts[f]<<","<<n;
            for(int i=0;i<3;++i) out<<","<<(cumulative[n-1][i]+last[i])/n;
            out<<"\n";
        }
        if(!out) throw std::runtime_error("Write failed");
        return 0;
    } catch (const std::exception& e) {
        std::cerr<<"Walk-forward weight search error: "<<e.what()<<"\n";
        return 1;
    }
}

// PBO diagnostic. Data, simulate and sharpe are unchanged from _weight_search.cpp.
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

constexpr int S=16, H=20;
constexpr double TOL=1e-10;
struct Block {
    double sum=0, sq=0;
};
struct Split {
    double train_sharpe=0, test_sharpe=0, percentile=0, failure=0;
    int ties=0;
    std::array<double,H> hist{};
};
int main(int argc,char** argv) {
    try {
        if(argc!=6) throw std::runtime_error("Usage: pbo_search input splits histogram fee threshold");
        Data data(argv[1]);
        const double fee=std::stod(argv[4]), threshold=std::stod(argv[5]);
        const int length=data.nd/S, discard=data.nd%S;
        if(length<2 || !std::isfinite(fee) || fee<0 || fee>=1 ||
           !std::isfinite(threshold) || threshold<=0 || threshold>1)
            throw std::runtime_error("Invalid settings or too few days");
        std::vector<std::array<int,3>> weights;
        for(int a=0;a<=100;++a)
            for(int b=0;b<=100-a;++b)
                weights.push_back({a,b,100-a-b});
        const int N=weights.size();
        std::vector<std::array<Block,S>> stats(N);
        int completed=0;
        std::cerr<<"Simulating "<<N<<" fixed weight combinations (training data only)\n";
        #pragma omp parallel
        {
            std::vector<double> daily;
            #pragma omp for schedule(dynamic)
            for(int k=0;k<N;++k) {
                simulate(data,weights[k],fee,threshold,daily);
                for(int d=discard;d<data.nd;++d) {
                    Block& b=stats[k][(d-discard)/length];
                    b.sum+=daily[d]; b.sq+=daily[d]*daily[d];
                }
                #pragma omp critical
                {
                    ++completed;
                    if(completed%500==0 || completed==N)
                        std::cerr<<"  "<<completed<<"/"<<N<<"\n";
                }
            }
        }
        // Every selection of eight blocks; complementary masks are also tested.
        std::vector<unsigned> masks;
        for(unsigned m=0;m<(1u<<S);++m)
            if(__builtin_popcount(m)==S/2) masks.push_back(m);
        std::vector<Split> results(masks.size());
        const int n=length*(S/2);
        std::cerr<<"Evaluating "<<masks.size()<<" complementary train/test splits\n";
        #pragma omp parallel
        {
            std::vector<double> in(N),out(N),sorted(N);
            #pragma omp for schedule(dynamic)
            for(int j=0;j<(int)masks.size();++j) {
                const unsigned mask=masks[j];
                double best=-std::numeric_limits<double>::infinity();
                for(int k=0;k<N;++k) {
                    Block a,b;
                    for(int s=0;s<S;++s) {
                        Block& to=(mask&(1u<<s))?a:b;
                        to.sum+=stats[k][s].sum; to.sq+=stats[k][s].sq;
                    }
                    in[k]=sharpe(a.sum,a.sq,n);
                    out[k]=sharpe(b.sum,b.sq,n);
                    best=std::max(best,in[k]);
                }
                sorted=out;
                std::sort(sorted.begin(),sorted.end());
                Split& r=results[j];
                r.train_sharpe=best;
                // Give tied in-sample winners equal probability in each split.
                // Average OOS ranks for tied scores; low ranks are worse.
                for(int k=0;k<N;++k) {
                    if(std::abs(in[k]-best)>TOL) continue;
                    auto lo=std::lower_bound(sorted.begin(),sorted.end(),out[k]-TOL);
                    auto hi=std::upper_bound(sorted.begin(),sorted.end(),out[k]+TOL);
                    double rank=double(lo-sorted.begin())+(double(hi-lo)+1.0)/2.0;
                    double relative=rank/(N+1.0);
                    ++r.ties;
                    r.test_sharpe+=out[k];
                    r.percentile+=relative;
                    // PBO uses non-positive logit, i.e. rank <= median.
                    r.failure+=(relative<=0.5);
                    r.hist[std::min(H-1,int(relative*H))]+=1.0;
                }
                if(r.ties) {
                    r.test_sharpe/=r.ties; r.percentile/=r.ties; r.failure/=r.ties;
                    for(double& h:r.hist) h/=r.ties;
                }
            }
        }
        std::ofstream out(argv[2]), hist(argv[3]);
        if(!out || !hist) throw std::runtime_error("Cannot write PBO outputs");
        out<<std::setprecision(17)
           <<"training_block_mask,training_best_sharpe,mean_winner_oos_sharpe,mean_winner_oos_percentile,tied_winners,failure_fraction\n";
        std::array<double,H> counts{};
        for(size_t j=0;j<results.size();++j) {
            const Split& r=results[j];
            if(!r.ties) throw std::runtime_error("No valid winner");
            out<<masks[j]<<","<<r.train_sharpe<<","<<r.test_sharpe<<","
                <<r.percentile<<","<<r.ties<<","<<r.failure<<"\n";
            for(int h=0;h<H;++h) counts[h]+=r.hist[h];
        }
        hist<<std::setprecision(17)<<"left,right,probability\n";
        for(int h=0;h<H;++h)
            hist<<double(h)/H<<","<<double(h+1)/H<<","<<counts[h]/results.size()<<"\n";
        if(!out || !hist) throw std::runtime_error("PBO output write failed");
        return 0;
    } catch(const std::exception& e) {
        std::cerr<<"PBO error: "<<e.what()<<"\n";
        return 1;
    }
}

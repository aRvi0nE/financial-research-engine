// Fit convex forecast weights using rolling windows of continuous backtests.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using I = int64_t;
struct Data {
    I n, days, m, patterns, candidates;
    std::vector<double> gross, elapsed, values, weights;
    std::vector<int32_t> day, code;
    template<class T> void read(std::ifstream& in, std::vector<T>& x, I count) {
        x.resize(count);
        in.read(reinterpret_cast<char*>(x.data()), count*sizeof(T));
        if(!in) throw std::runtime_error("Truncated input");
    }
    Data(const char* path) {
        std::ifstream in(path,std::ios::binary);
        in.read(reinterpret_cast<char*>(&n),sizeof(n));
        in.read(reinterpret_cast<char*>(&days),sizeof(days));
        in.read(reinterpret_cast<char*>(&m),sizeof(m));
        in.read(reinterpret_cast<char*>(&patterns),sizeof(patterns));
        in.read(reinterpret_cast<char*>(&candidates),sizeof(candidates));
        if(!in || n<2 || days<2 || m<2 || patterns<1 || candidates<1)
            throw std::runtime_error("Invalid dimensions");
        read(in,gross,n); read(in,elapsed,n); read(in,day,n); read(in,code,n);
        read(in,values,patterns*m); read(in,weights,candidates*m);
        for(I i=0;i<n;++i)
            if(!std::isfinite(gross[i]) || gross[i]<=0 || !std::isfinite(elapsed[i])
               || elapsed[i]<0 || day[i]<0 || day[i]>=days || code[i]<0
               || code[i]>=patterns || (i && day[i]<day[i-1]))
                throw std::runtime_error("Invalid input row");
    }
};

// Match unlevered execution.py: same self-financing fee, rebalancing,
// short financing and observed-close liquidation. Empty days have zero
// return. A liquidated candidate cannot qualify for subsequent windows.
I simulate(const Data& d,I k,double fee,double threshold,double apr,
           double maintenance,std::vector<double>& daily,std::vector<double>& targets) {
    daily.assign(d.days,0.);
    targets.resize(d.patterns);
    for(I i=0;i<d.patterns;++i) {
        double s=0.;
        for(I j=0;j<d.m;++j) s+=d.values[i*d.m+j]*d.weights[k*d.m+j];
        targets[i]=std::clamp(s,-1.,1.);
    }
    double cash=1., asset=0., previous=1.;
    I day=d.day[0];
    for(I i=0;i<d.n;++i) {
        if(d.day[i]!=day) {
            double wealth=cash+asset;
            daily[day]=wealth/previous-1.;
            previous=wealth;
            day=d.day[i];
        }
        if(asset<0.) cash+=asset*apr*d.elapsed[i];
        asset*=d.gross[i];
        double wealth=cash+asset;
        if(!std::isfinite(wealth)) {
            daily[day]=std::numeric_limits<double>::quiet_NaN();
            return day;
        }
        if(wealth<=0. || (asset<0. && wealth<=maintenance*std::abs(asset))) {
            // Preserve the closing loss for the PBO diagnostic. The original
            // rolling fitting rule still excludes this day and later days.
            daily[day]=std::max(0.,wealth-fee*std::abs(asset))/previous-1.;
            return day;
        }
        double target=i==d.n-1?0.:targets[d.code[i]];
        double diff=target*wealth-asset;
        if(std::abs(diff)>=threshold*wealth || i==d.n-1) {
            double delta=diff/(diff>=0?1.+fee*target:1.-fee*target);
            wealth-=fee*std::abs(delta);
            asset=target*wealth;
            cash=wealth-asset;
        }
    }
    daily[day]=(asset+cash)/previous-1.;
    return d.days;
}

int main(int argc,char** argv) {
    try {
        if(argc!=9) throw std::runtime_error("Usage: search input output window fee threshold apr margin pbo_stats");
        Data d(argv[1]);
        I w=std::stoll(argv[3]);
        double fee=std::stod(argv[4]),threshold=std::stod(argv[5]),
               apr=std::stod(argv[6]),maintenance=std::stod(argv[7]);
        if(w<2 || d.days<w || fee<0 || fee>=1 || threshold<=0 ||
           threshold>1 || apr<0 || maintenance<0 || maintenance>=1)
            throw std::runtime_error("Invalid search options");
        constexpr I S=16, F=2*S+2;
        I length=d.days/S, discard=d.days%S;
        if(length<2) throw std::runtime_error("Too few days for PBO");
        std::vector<double> pbo(d.candidates*F,0.);
        I nw=d.days-w+1;
        double invalid=-std::numeric_limits<double>::infinity();
        std::vector<double> scores(d.candidates*nw,invalid);
        std::cerr<<"Training "<<d.candidates<<" combinations across "<<nw<<" windows\n";
        #pragma omp parallel
        {
            std::vector<double> daily,targets,prefix(d.days+1),squares(d.days+1);
            #pragma omp for schedule(dynamic)
            for(I k=0;k<d.candidates;++k) {
                I valid=simulate(d,k,fee,threshold,apr,maintenance,daily,targets);
                double* stats=pbo.data()+k*F;
                for(I j=discard;j<d.days;++j) {
                    I b=(j-discard)/length;
                    stats[2*b]+=daily[j];
                    stats[2*b+1]+=daily[j]*daily[j];
                }
                stats[2*S]=valid<d.days?1.:0.;
                stats[2*S+1]=valid<d.days && daily[valid]<=-1.?1.:0.;
                // Mark nonfinite paths even when the bad day was discarded.
                if(valid<d.days && !std::isfinite(daily[valid]))
                    stats[0]=std::numeric_limits<double>::quiet_NaN();
                for(I j=0;j<valid;++j) {
                    prefix[j+1]=prefix[j]+daily[j];
                    squares[j+1]=squares[j]+daily[j]*daily[j];
                }
                for(I j=0;j+w<=valid;++j) {
                    double sum=prefix[j+w]-prefix[j], sq=squares[j+w]-squares[j];
                    double mean=sum/w, variance=(sq-w*mean*mean)/(w-1);
                    scores[k*nw+j]=variance>1e-24?mean/std::sqrt(variance)*std::sqrt(365.):0.;
                }
            }
        }
        std::ofstream pb(argv[8],std::ios::binary);
        pb.write(reinterpret_cast<const char*>(pbo.data()),pbo.size()*sizeof(double));
        pb.close();
        if(!pb) throw std::runtime_error("Cannot write PBO statistics");
        std::ofstream out(argv[2]);
        if(!out) throw std::runtime_error("Cannot write weight results");
        out<<std::setprecision(17)<<"start_day,end_day,best_net_sharpe,tied_grid_points";
        for(I i=0;i<d.m;++i) out<<",weight_"<<i+1;
        out<<"\n";
        for(I j=0;j<nw;++j) {
            double best=invalid;
            for(I k=0;k<d.candidates;++k) best=std::max(best,scores[k*nw+j]);
            I ties=0;
            std::vector<double> avg(d.m,0.);
            if(std::isfinite(best)) {
                for(I k=0;k<d.candidates;++k)
                    if(std::abs(scores[k*nw+j]-best)<=1e-10) {
                        ++ties;
                        for(I l=0;l<d.m;++l) avg[l]+=d.weights[k*d.m+l];
                    }
            }
            // A window with no surviving candidate is excluded by Python.
            out<<j<<","<<j+w-1<<",";
            if(ties) out<<best;
            out<<","<<ties;
            for(I l=0;l<d.m;++l) out<<","<<(ties?avg[l]/ties:1./d.m);
            out<<"\n";
        }
    } catch(const std::exception& e) {
        std::cerr<<"Weight training: "<<e.what()<<"\n";
        return 1;
    }
}

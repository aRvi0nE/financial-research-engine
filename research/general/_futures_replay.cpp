// Scalar contract accounting, parallel across independent target portfolios.
// Same operation order as the Python reference. No fast-math.
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <omp.h>
extern "C" int replay_contracts(
    const double* price, const double* cost, const uint8_t* roll,
    const double* next_price, const double* next_cost, const uint8_t* force,
    const double* target, const int64_t* ends, double* output, uint8_t* flags,
    int64_t n, int64_t k, int64_t m, double capital, double multiplier,
    double initial_margin, double maintenance_margin,
    int max_contracts, int long_cash, int liquidate) {
    #pragma omp parallel for schedule(static) num_threads(std::min<int64_t>(k,omp_get_max_threads()))
    for (int64_t c=0;c<k;++c) {
        double equity=capital, mark=price[0];
        int pos=0; bool stopped=false, liquidated=false, ruined=false; int64_t e=0;
        for (int64_t j=0;j<n;++j) {
            equity+=pos*multiplier*(price[j]-mark);
            bool bad=equity<=0 || (pos!=0 && equity<maintenance_margin*std::abs(pos));
            if (bad) {
                liquidated |= pos!=0;
                equity-=std::abs(pos)*cost[j];
                pos=0; stopped=true;
            }
            double t=target[c*n+j];
            int desired=(t>0?1:t<0?-1:0)*static_cast<int>(std::floor(std::abs(t)*max_contracts+.5));
            if (long_cash) desired=std::max(desired,0);
            if (stopped || force[j] || (liquidate && j==n-1)) desired=0;
            // Clamping the cap before converting prevents overflow for huge capital.
            double capd=std::floor(std::max(equity-std::abs(pos)*cost[j],0.)/
                                    (initial_margin+(roll[j]?next_cost[j]:cost[j])));
            int cap=static_cast<int>(std::min(capd,static_cast<double>(max_contracts)));
            desired=std::max(-cap,std::min(cap,desired));
            if (roll[j]) {
                equity-=std::abs(pos)*cost[j]+std::abs(desired)*next_cost[j];
                mark=next_price[j];
            } else {
                equity-=std::abs(desired-pos)*cost[j];
                mark=price[j];
            }
            pos=desired;
            if (equity<=0) { stopped=true; ruined=true; pos=0; equity=0.; }
            if (e<m && j==ends[e]) output[e++*k+c]=std::max(equity,0.)/capital;
        }
        flags[2*c]=liquidated; flags[2*c+1]=ruined;
    }
    return 0;
}

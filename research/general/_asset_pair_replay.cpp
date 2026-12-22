// One net alt/BTC pair per asset portfolio. Orders only on changes in
// combined target or forced exits; both legs marked on the native clock.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
using I=int64_t;
struct Mat {
    const void* p;
    I rs,cs;
    template<class T> T get(I i,I j) const {
        return static_cast<const T*>(p)[i*rs+j*cs];
    }
};
extern "C" int replay_asset(const Mat* a,I n,double cost,double maintenance,I last_trade,
    I proxy,const I* first,I deadline,double* curve,I* counts,double* stats,I* missing,I* bad,I* error_bar) {
    // a: prices, signed target fractions (BTC, alt), rates, seen, fresh, zero-volume.
    double q[2]={0.,0.}, last[2]={NAN,NAN}, previous[2]={0.,0.};
    I lastbar[2]={-1,-1};
    double eq=1.,grossp=0.,tc=0.,fund=0.,turnover=0.,peak=0.,staleamount=0.;
    I entries=0,exits=0,resizes=0,orders=0,stale=0,stalefund=0,maxage=0;
    bool ruined=false;
    for(I i=0;i<n;++i) {
        *error_bar=i;
        bool held=q[0]!=0.||q[1]!=0.;
        if(held&&i>=deadline) {bad[1]=1;return 1;}
        double pnl=0.,px[2]; bool ok[2];
        for(I j=0;j<2;++j) {
            px[j]=a[0].get<double>(i,j);ok[j]=std::isfinite(px[j])&&px[j]>0;
            if(ok[j]) {
                if(std::isfinite(last[j])) pnl+=q[j]*(px[j]-last[j]);
                last[j]=px[j];lastbar[j]=i;
            }
        }
        eq+=pnl;grossp+=pnl;
        double gross=0.;
        if(held) {
            if(!ok[0]||!ok[1]) ++stale;
            for(I j=0;j<2;++j) if(q[j]!=0.) {
                if(!a[4].get<uint8_t>(i,j)) {bad[j]=1;return 2;}
                if(a[3].get<uint8_t>(i,j)&&!ok[j]) {
                    bool z=a[5].get<uint8_t>(i,j);
                    if(!(proxy||z)||lastbar[j]<0) {bad[j]=1;return 3;}
                    ++stalefund;if(!z) ++missing[j];
                    maxage=std::max(maxage,i-lastbar[j]);
                    staleamount+=std::abs(q[j]*last[j]*a[2].get<double>(i,j));
                }
                double paid=q[j]*last[j]*a[2].get<double>(i,j);
                fund+=paid;eq-=paid;gross+=std::abs(q[j]*last[j]);
            }
            peak=std::max(peak,gross/std::max(eq,1e-12));
            if(eq<=maintenance*gross) ruined=true;
        }
        if(eq<=0.) ruined=true;
        bool force=ruined||i>=last_trade;
        double target[2]={force?0.:a[1].get<double>(i,0),force?0.:a[1].get<double>(i,1)};
        if(i>=deadline) target[0]=target[1]=0.;
        bool changed=std::abs(target[0]-previous[0])>1e-12||std::abs(target[1]-previous[1])>1e-12;
        if(changed||(force&&held)) {
            if(!ok[0]||!ok[1]) {
                if(force&&held) return 4;
            } else {
                bool opening=target[0]!=0.||target[1]!=0.;
                if(opening) {
                    for(I j=0;j<2;++j) {
                        if(i<first[j]||!a[4].get<uint8_t>(i,j)) {bad[j]=1;return 5;}
                    }
                }
                double old[2]={q[0]*px[0],q[1]*px[1]};
                // Unit target gross <= post-cost equity; exact fee-aware
                // scale solves scale + cost*turnover(scale) = pre-trade eq.
                double scale=std::max(0.,eq);
                if(opening) {
                    double lo=0.,hi=scale;
                    for(int iter=0;iter<54;++iter) {
                        double mid=(lo+hi)*.5;
                        double fee=cost*(std::abs(mid*target[0]-old[0])+std::abs(mid*target[1]-old[1]));
                        if(mid+fee>eq) hi=mid; else lo=mid;
                    }
                    scale=lo;
                } else scale=0.;
                double next[2]={scale*target[0],scale*target[1]};
                double amount=std::abs(next[0]-old[0])+std::abs(next[1]-old[1]);
                if(amount>0.) {
                    ++orders;
                    bool after=next[0]!=0.||next[1]!=0.;
                    bool reversal=old[1]*next[1]<0.;
                    if(held&&(!after||reversal)) ++exits;
                    if(after&&(!held||reversal)) ++entries;
                    if(held&&after&&!reversal) ++resizes;
                    tc+=amount*cost;turnover+=amount;eq-=amount*cost;
                    for(I j=0;j<2;++j) q[j]=next[j]/px[j];
                }
                previous[0]=target[0];previous[1]=target[1];
            }
        }
        if(force&&(q[0]!=0.||q[1]!=0.)) return 4;
        if(ruined) eq=std::max(0.,eq);
        curve[i]=std::max(0.,eq);
    }
    counts[0]=entries;counts[1]=exits;counts[2]=resizes;counts[3]=orders;
    counts[4]=stale;counts[5]=stalefund;counts[6]=maxage;counts[7]=ruined;
    stats[0]=grossp;stats[1]=tc;stats[2]=fund;stats[3]=staleamount;stats[4]=peak;stats[5]=turnover;
    return 0;
}

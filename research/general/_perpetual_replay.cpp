// Native equivalent of perpetual_sleeves.replay_pairs. No fast-math.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
using I = int64_t;
struct Mat {
    const void* p;
    I rs,cs; // element strides
    template<class T> T get(I i,I j) const {
        return static_cast<const T*>(p)[i*rs+j*cs];
    }
};
extern "C" int replay(const Mat* a,I n,I m,I side,I slots,double cost,double maintenance,
        I last_trade,I proxy,const I* first,const I* deadline,double* curve,
        I* counts,double* stats,I* missing,I* bad,I* error_bar) {
    // a: prices,event,active,beta,rate,seen,fresh,zero_volume
    std::vector<double> qa(m,0.),qb(m,0.),last(m+1,std::numeric_limits<double>::quiet_NaN()),
        px(m+1),delta(m+1);
    std::vector<I> lastbar(m+1,-1);
    std::vector<uint8_t> ok(m+1),pending(m,0),held(m),close(m);
    double eq=1.,grossp=0.,tc=0.,fund=0.,peak=0.,staleamount=0.;
    I entries=0,exits=0,missed=0,stale=0,unavail=0,stalefund=0,maxage=0;
    bool liquidated=false;
    for(I i=0;i<n;++i) {
        *error_bar=i;
        bool any=false,expired=false;
        for(I j=0;j<m;++j) {
            held[j]=qa[j]!=0.; any|=held[j];
            if(held[j] && i>=deadline[j]) {bad[j+1]=1;expired=true;}
        }
        if(expired) return 1;
        for(I j=0;j<=m;++j) {
            px[j]=a[0].get<double>(i,j); ok[j]=std::isfinite(px[j])&&px[j]>0;
            delta[j]=ok[j]&&std::isfinite(last[j])?px[j]-last[j]:0.;
            if(ok[j]) {last[j]=px[j]; lastbar[j]=i;}
        }
        double altp=0.,btcq=0.;
        for(I j=0;j<m;++j) {
            altp+=qa[j]*delta[j+1];btcq+=qb[j];
            if(held[j]&&(!ok[j+1]||!ok[0])) ++stale;
        }
        double pnl=altp+btcq*delta[0];eq+=pnl;grossp+=pnl;
        double altgross=0.,btcabs=0.;
        if(any) {
            bool lack=false;
            for(I j=0;j<=m;++j) if((j==0||held[j-1])&&!a[6].get<uint8_t>(i,j)) {bad[j]=1;lack=true;}
            if(lack) return 2;
            bool invalid=false;
            double sfalt=0.,sfbtc=0.,paidalt=0.;
            for(I j=0;j<=m;++j) {
                if(j>0&&!held[j-1]) continue;
                if(a[5].get<uint8_t>(i,j)&&!ok[j]) {
                    bool z=a[7].p&&a[7].get<uint8_t>(i,j);
                    if(!(z||proxy)||!std::isfinite(last[j])||last[j]<=0||lastbar[j]<0) {
                        bad[j]=1;invalid=true;
                    } else {
                        ++stalefund;if(!z) ++missing[j];maxage=std::max(maxage,i-lastbar[j]);
                        if(j==0) sfbtc=std::abs(last[0]*a[4].get<double>(i,0));
                        else sfalt+=std::abs(qa[j-1]*last[j]*a[4].get<double>(i,j));
                    }
                }
                if(j>0) {
                    paidalt+=qa[j-1]*last[j]*a[4].get<double>(i,j);
                    altgross+=std::abs(qa[j-1])*last[j];btcabs+=std::abs(qb[j-1]);
                }
            }
            if(invalid) return 3;
            staleamount+=sfalt+btcabs*sfbtc;
            double paid=paidalt+btcq*last[0]*a[4].get<double>(i,0);
            eq-=paid;fund+=paid;
        }
        double gross=any?altgross+btcabs*last[0]:0.;
        if(gross>0) peak=std::max(peak,gross/std::max(eq,1e-12));
        // Preserve the reference's discrete decisions at floating-point ties.
        // NumPy/BLAS and scalar summation can differ by a few ulps.
        if(any && std::abs(eq-maintenance*gross)<=1e-11*std::max({std::abs(eq),std::abs(gross),1.})) return 6;
        if(any&&eq<=maintenance*gross) liquidated=true;
        double closealt=0.,closebtc=0.;I closed=0;
        for(I j=0;j<m;++j) {
            pending[j] |= held[j]&&(!a[2].get<uint8_t>(i,j)||a[1].get<uint8_t>(i,j)||i>=last_trade||liquidated);
            close[j]=held[j]&&pending[j]&&ok[j+1]&&ok[0];
            if(close[j]) {closealt+=std::abs(qa[j])*px[j+1];closebtc+=std::abs(qb[j]);++closed;}
        }
        if(closed) {
            double c=(closealt+closebtc*px[0])*cost;eq-=c;tc+=c;exits+=closed;
            for(I j=0;j<m;++j) if(close[j]) {qa[j]=qb[j]=0.;pending[j]=0;}
        }
        if(i>=last_trade||liquidated) {
            for(I j=0;j<m;++j) if(qa[j]!=0.) return 4;
        }
        if(!liquidated && std::abs(eq)<=1e-11) return 6;
        if(liquidated||eq<=0.) {liquidated=true;eq=std::max(0.,eq);}
        if(i<last_trade&&!liquidated) {
            // Fixed asset ordering and fixed hedge quantities match reference.
            for(I j=0;j<m;++j) {
                if(!a[1].get<uint8_t>(i,j)||!a[2].get<uint8_t>(i,j)||qa[j]!=0.||i>=deadline[j]) continue;
                double b=a[3].get<double>(i,j);
                if(!ok[0]||!ok[j+1]||!std::isfinite(b)||b<=0.) {++missed;continue;}
                if(i<first[0]||i<first[j+1]) {++unavail;++missed;continue;}
                if(!a[6].get<uint8_t>(i,0)||!a[6].get<uint8_t>(i,j+1)) {
                    bad[0]=bad[j+1]=1;return 5;
                }
                double al=0.,bt=0.;
                for(I k=0;k<m;++k) if(qa[k]!=0.) {al+=std::abs(qa[k])*last[k+1];bt+=std::abs(qb[k]);}
                double current=al+bt*last[0];
                if(std::abs(eq-current)<=1e-11*std::max({std::abs(eq),std::abs(current),1.})) return 6;
                double ge=std::min(eq/slots,std::max(0.,(eq-current)/(1+cost)));
                if(ge<=0.) {++missed;continue;}
                qa[j]=side*ge/(1+b)/px[j+1];qb[j]=-side*ge*b/(1+b)/px[0];
                eq-=ge*cost;tc+=ge*cost;++entries;
            }
        }
        curve[i]=std::max(0.,eq);
    }
    counts[0]=entries;counts[1]=exits;counts[2]=missed;counts[3]=unavail;
    counts[4]=stale;counts[5]=stalefund;counts[6]=maxage;counts[7]=liquidated;
    stats[0]=grossp;stats[1]=tc;stats[2]=fund;stats[3]=staleamount;stats[4]=peak;
    return 0;
}

// The same orbit; the rounding rule: half away from zero (f64::round, the spike) against half to even (rint).
#include <stdio.h>
#include <math.h>
static const double G0=9.818, RH=6371200.0, DT=0.02;
int main(void){
  double GM=G0*RH*RH, r=RH+400000.0, speed=sqrt(GM/r), period=2*M_PI*sqrt(r*r*r/GM);
  long per=(long)llround(period/DT);
  const char* names[]={"half away from zero (the spike's f64::round)","half to even (rint)"};
  for(int mode=0;mode<2;mode++){
    printf("%s\n",names[mode]);
    for(int ph=0;ph<4;ph++){
      double a0=2*M_PI*ph/12+0.1234*ph, inc=0.3*ph;
      double ux[3]={cos(a0),sin(a0)*cos(inc),sin(a0)*sin(inc)}, uy[3]={-sin(a0),cos(a0)*cos(inc),cos(a0)*sin(inc)};
      double x[3],v[3]; for(int i=0;i<3;i++){x[i]=r*ux[i]; v[i]=speed*uy[i];}
      double e0=0.5*speed*speed-GM/r; long ties=0, n=0;
      int mark[]={1,4,16,64,256}; int mi=0;
      printf("   start %d:",ph);
      for(long k=1;k<=per*256;k++){
        double r2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2], kk=-GM/(r2*sqrt(r2));
        for(int i=0;i<3;i++) v[i]+=kk*x[i]*DT/2;
        for(int i=0;i<3;i++) x[i]+=v[i]*DT;
        r2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]; kk=-GM/(r2*sqrt(r2));
        for(int i=0;i<3;i++) v[i]+=kk*x[i]*DT/2;
        for(int i=0;i<3;i++){
          double qx=x[i]/1e-6, qv=v[i]/1e-9;
          if(fabs(qx-floor(qx)-0.5)==0.0) ties++; if(fabs(qv-floor(qv)-0.5)==0.0) ties++; n+=2;
          x[i]=(mode? rint(qx):round(qx))*1e-6; v[i]=(mode? rint(qv):round(qv))*1e-9;
        }
        if(k==per*mark[mi]){ double e1=0.5*(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])-GM/sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);
          double ang=k*DT/period*2*M_PI, d2=0; for(int i=0;i<3;i++){ double w=r*(cos(ang)*ux[i]+sin(ang)*uy[i]); d2+=(x[i]-w)*(x[i]-w);} 
          printf(" [%d turns: energy %+.2e, place %.3f m]",mark[mi],(e1-e0)/fabs(e0),sqrt(d2)); mi++; if(mi==5) break; }
      }
      printf(" exact ties: 1 in %.0f\n",(double)n/ties);
    }
  }
  return 0;
}

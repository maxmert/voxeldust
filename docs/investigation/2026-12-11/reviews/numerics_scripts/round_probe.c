// Why does the energy drift with the record's rounding? Signed errors, first-order sums, dither, and the order of rounding.
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
static const double G0=9.818, RH=6371200.0, DT=0.02;
static double GM;
static unsigned long long s=88172645463325252ULL;
static double urand(void){ s^=s<<13; s^=s>>7; s^=s<<17; return (double)(s>>11)/9007199254740992.0; }
static double rnd(double a,double g,int dither){ return dither? floor(a/g+urand())*g : round(a/g)*g; }
int main(void){
  GM=G0*RH*RH; double r=RH+400000.0, speed=sqrt(GM/r), period=2*M_PI*sqrt(r*r*r/GM);
  long per=(long)llround(period/DT);
  const char* names[]={"round to nearest (the spike)","dithered rounding","nearest; place rounded BEFORE the second half kick"};
  for(int mode=0;mode<3;mode++){
    printf("%s\n",names[mode]);
    for(int ph=0;ph<4;ph++){
      double a0=2*M_PI*ph/12+0.1234*ph, inc=0.3*ph;
      double ux[3]={cos(a0),sin(a0)*cos(inc),sin(a0)*sin(inc)}, uy[3]={-sin(a0),cos(a0)*cos(inc),cos(a0)*sin(inc)};
      double x[3],v[3]; for(int i=0;i<3;i++){x[i]=r*ux[i]; v[i]=speed*uy[i];}
      double e0=0.5*speed*speed-GM/r, sumx=0,sumv=0;
      printf("   start %d: signed relative energy error after 1,4,16,64 turns:",ph);
      int mark[]={1,4,16,64}; int mi=0;
      for(long k=1;k<=per*64;k++){
        double r2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2], kk=-GM/(r2*sqrt(r2));
        for(int i=0;i<3;i++) v[i]+=kk*x[i]*DT/2;
        for(int i=0;i<3;i++) x[i]+=v[i]*DT;
        if(mode==2){ for(int i=0;i<3;i++){ double n=rnd(x[i],1e-6,0); x[i]=n; } }
        r2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]; kk=-GM/(r2*sqrt(r2));
        for(int i=0;i<3;i++) v[i]+=kk*x[i]*DT/2;
        for(int i=0;i<3;i++){
          double nx = (mode==2)? x[i] : rnd(x[i],1e-6,mode==1), nv=rnd(v[i],1e-9,mode==1);
          sumx += -kk*x[i]*(nx-x[i]);   // +(GM/r^3) x . dx
          sumv += v[i]*(nv-v[i]);
          x[i]=nx; v[i]=nv;
        }
        if(k==per*mark[mi]){ double e1=0.5*(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])-GM/sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);
          printf(" %+.2e (first-order sums: place %+.2e, velocity %+.2e)",(e1-e0)/fabs(e0),sumx/fabs(e0),sumv/fabs(e0)); mi++; if(mi==4) break; }
      }
      printf("\n");
    }
  }
  return 0;
}

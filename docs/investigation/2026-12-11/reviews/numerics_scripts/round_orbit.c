// The lone body's split step (KDK; the pull alone) on a circular orbit at 400 km, with the record's grids
// applied at each tick's end. Mirrors the spike's lone(): R_HOME 6371200, G0 9.818, dt 0.02.
#include <stdio.h>
#include <math.h>
#include <stdlib.h>
static const double G0=9.818, RH=6371200.0, DT=0.02;
static double GM;
static void step(double x[3], double v[3], double dt){
  double r2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2], k=-GM/(r2*sqrt(r2));
  for(int i=0;i<3;i++) v[i]+=k*x[i]*dt/2;
  for(int i=0;i<3;i++) x[i]+=v[i]*dt;
  r2=x[0]*x[0]+x[1]*x[1]+x[2]*x[2]; k=-GM/(r2*sqrt(r2));
  for(int i=0;i<3;i++) v[i]+=k*x[i]*dt/2;
}
static double rnd(double a,double g){ return round(a/g)*g; }
int main(void){
  GM=G0*RH*RH; double r=RH+400000.0, speed=sqrt(GM/r), period=2*M_PI*sqrt(r*r*r/GM);
  long per=(long)llround(period/DT);
  int turns[]={1,4,16,64,256}; int nt=5;
  // mode 0: f64; 1: both grids (1 um, 1 nm/s); 2: place grid only; 3: velocity grid only; 4: 1 um and 1 um/s (the told row's grid)
  const char* names[]={"f64","1 um + 1 nm/s","1 um only","1 nm/s only","1 um + 1 um/s"};
  int nph=12;
  printf("period %.3f s, %ld ticks a turn; %d start angles; place off the closed form after k turns (m): median and worst over the start angles; relative energy error: median |.|\n",period,per,nph);
  for(int mode=0;mode<5;mode++){
    for(int it=0;it<nt;it++){
      double offs[64], ens[64];
      for(int ph=0;ph<nph;ph++){
        double a0=2*M_PI*ph/nph+0.1234*ph, inc=0.3*ph;
        // start on a tilted circle so the three axes all round
        double ux[3]={cos(a0),sin(a0)*cos(inc),sin(a0)*sin(inc)};
        double uy[3]={-sin(a0),cos(a0)*cos(inc),cos(a0)*sin(inc)};
        double x[3],v[3];
        for(int i=0;i<3;i++){x[i]=r*ux[i]; v[i]=speed*uy[i];}
        long n=per*turns[it];
        for(long k=0;k<n;k++){
          step(x,v,DT);
          if(mode==1||mode==2||mode==4) for(int i=0;i<3;i++) x[i]=rnd(x[i],1e-6);
          if(mode==1||mode==3) for(int i=0;i<3;i++) v[i]=rnd(v[i],1e-9);
          if(mode==4) for(int i=0;i<3;i++) v[i]=rnd(v[i],1e-6);
        }
        double ang=n*DT/period*2*M_PI, d2=0;
        for(int i=0;i<3;i++){ double w=r*(cos(ang)*ux[i]+sin(ang)*uy[i]); d2+=(x[i]-w)*(x[i]-w); }
        offs[ph]=sqrt(d2);
        double e0=0.5*speed*speed-GM/r, e1=0.5*(v[0]*v[0]+v[1]*v[1]+v[2]*v[2])-GM/sqrt(x[0]*x[0]+x[1]*x[1]+x[2]*x[2]);
        ens[ph]=fabs((e1-e0)/e0);
      }
      // median and max
      for(int a=0;a<nph;a++) for(int b=a+1;b<nph;b++){ if(offs[b]<offs[a]){double t=offs[a];offs[a]=offs[b];offs[b]=t;} if(ens[b]<ens[a]){double t=ens[a];ens[a]=ens[b];ens[b]=t;} }
      printf("  %-16s %4d turns: place median %.4f m, worst %.4f m; energy median %.2e, worst %.2e\n",names[mode],turns[it],offs[nph/2],offs[nph-1],ens[nph/2],ens[nph-1]);
    }
  }
  return 0;
}

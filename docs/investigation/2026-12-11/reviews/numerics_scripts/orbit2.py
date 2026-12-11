from math import *
from orbit import *
def kep(st):
    x,y,z,u,v,w=st; return 0.5*(u*u+v*v+w*w)-GM/sqrt(x*x+y*y+z*z)
def perigees(mode,rp,e,inc,argp,n,h=1.0):
    st,a=start(rp,e,inc,argp); E0=kep(st); out=[]; rv_prev=0.0; E_prev=E0; t=0.0
    # step off the perigee first
    while len(out)<n:
        st=rk4(mode,st,h); t+=h
        rv=st[0]*st[3]+st[1]*st[4]+st[2]*st[5]; E=kep(st)
        if rv_prev<0.0<=rv:
            f=-rv_prev/(rv-rv_prev); out.append((t-h+f*h, E_prev+f*(E-E_prev)-E0))
        rv_prev=rv; E_prev=E
    return E0,out
rp=R+400e3
print("== Kepler energy at successive perigees (perigee 400 km, e 0.1, i 45, argp 45): change from the start, J/kg")
for mode in ('none','design','full','today'):
    E0,out=perigees(mode,rp,0.1,radians(45),radians(45),5)
    print("   %-6s"%mode," ".join("%+.3f"%d for (_,d) in out),"  period %.2f s"%(out[1][0]-out[0][0]), " per turn / |E|: %.2e"%((out[-1][1]-out[0][1])/4/abs(E0)))
print("== circular start at 400 km, i 45: radius and Kepler-energy range within the first turn")
for mode in ('none','design','full','today'):
    st,a=start(rp,0.0,radians(45),0.0); T=2*pi*sqrt(a**3/GM); E0=kep(st); rmin=rmax=rp; emin=emax=0.0
    for j in range(int(T)):
        st=rk4(mode,st,1.0); r=sqrt(st[0]**2+st[1]**2+st[2]**2); rmin=min(rmin,r); rmax=max(rmax,r); d=kep(st)-E0; emin=min(emin,d); emax=max(emax,d)
    print("   %-6s radius %+.1f .. %+.1f m; Kepler energy %+.1f .. %+.1f J/kg (%.1e of |E|)"%(mode,rmin-rp,rmax-rp,emin,emax,(emax-emin)/abs(E0)))
print("== equatorial circular orbit at 400 km under the full quadrupole: period change")
v2=GM/rp-0.5*O2*R**5/rp**3; print("   circular speed %.3f m/s (Kepler %.3f), period %.3f s (Kepler %.3f)"%(sqrt(v2),sqrt(GM/rp),2*pi*rp/sqrt(v2),2*pi*rp/sqrt(GM/rp)))
print("== G-ENTRY: Allen-Eggers against a numeric run (flat ground, isothermal air H 7160 m, rho0 1.186)")
def entry(v0,gam,z0,beta,grav,H=7160.0,rho0=1.186,h=0.002):
    vx=v0*cos(gam); vz=-v0*sin(gam); z=z0; peak=0.0; vpk=0.0; zpk=0.0
    def f(z,vx,vz):
        v=sqrt(vx*vx+vz*vz); d=0.5*rho0*exp(-z/H)*v/beta
        return vz, -d*vx, -d*vz-grav
    while z>0 and (vx*vx+vz*vz)>100.0:
        k1=f(z,vx,vz); k2=f(z+0.5*h*k1[0],vx+0.5*h*k1[1],vz+0.5*h*k1[2]); k3=f(z+0.5*h*k2[0],vx+0.5*h*k2[1],vz+0.5*h*k2[2]); k4=f(z+h*k3[0],vx+h*k3[1],vz+h*k3[2])
        z+=h*(k1[0]+2*k2[0]+2*k3[0]+k4[0])/6; vx+=h*(k1[1]+2*k2[1]+2*k3[1]+k4[1])/6; vz+=h*(k1[2]+2*k2[2]+2*k3[2]+k4[2])/6
        v=sqrt(vx*vx+vz*vz); dec=0.5*rho0*exp(-z/H)*v*v/beta
        if dec>peak: peak,vpk,zpk=dec,v,z
    return peak,vpk,zpk
ae=7000**2*sin(radians(45))/(2*e*7160) if False else 7000**2*sin(radians(45))/(2*exp(1)*7160)
print("   closed form: %.1f m/s2 at %.1f m/s"%(ae,7000/sqrt(exp(1))))
for beta in (150.0,2000.0):
    for z0 in (120e3,80e3,50e3):
        for grav in (0.0,9.818):
            pk,vpk,zpk=entry(7000.0,radians(45),z0,beta,grav)
            print("   beta %6.0f kg/m2, start %5.0f km, gravity %5.3f: peak %.1f m/s2 (%+.2f %%) at %.0f m/s, height %.1f km"%(beta,z0/1e3,grav,pk,(pk/ae-1)*100,vpk,zpk/1e3))
vneed=sqrt(13.5*9.818*2*exp(1)*7160/sin(radians(5)))
print("   13.5 g at 5 deg, H 7160 needs v = %.0f m/s; orbit speed at ladder R + 400 km = %.0f"%(vneed,sqrt(GM/(6341670.0+4e5))))

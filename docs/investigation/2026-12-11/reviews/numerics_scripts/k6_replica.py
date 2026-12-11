# Replica of the spike's K6 for a FREE body: the engine = n substeps of "velocity += a*h; place += velocity*h" with a tick-constant force.
from math import *
G0=9.818; R_HOME=6371200.0; GM=G0*R_HOME*R_HOME
def add(a,b): return (a[0]+b[0],a[1]+b[1],a[2]+b[2])
def sub(a,b): return (a[0]-b[0],a[1]-b[1],a[2]-b[2])
def mul(a,s): return (a[0]*s,a[1]*s,a[2]*s)
def norm(a): return sqrt(a[0]*a[0]+a[1]*a[1]+a[2]*a[2])
class Law:
    def __init__(s,gm,w,push,k,pushfn=None): s.gm=gm; s.w=w; s.push=push; s.k=k; s.pushfn=pushfn; s.t=0.0
    def acc(s,x):
        r=norm(x); p=s.push if s.pushfn is None else s.pushfn(s.t)
        g=mul(x,-s.gm/(r*r*r)) if s.gm else (0.0,0.0,0.0)
        return (g[0]+p[0]+s.w*s.w*x[0], g[1]+p[1]+s.w*s.w*x[1], g[2]+p[2])
    def kick(s,x,v,h): return add(v,mul(s.acc(x),h))
    def turn(s,v,h):
        if s.w==0.0: return v
        th=-2.0*s.w*h; c,sn=cos(th),sin(th); return (c*v[0]-sn*v[1], sn*v[0]+c*v[1], v[2])
    def drag(s,v,h): return mul(v,1.0/(1.0+s.k*norm(v)*h))
    def first(s,x,v,dt): return s.drag(s.turn(s.kick(x,v,dt/2),dt/2),dt/2)
    def second(s,x,v,dt): return s.kick(x,s.turn(s.drag(v,dt/2),dt/2),dt/2)
    def step(s,x,v,dt):
        v1=s.first(x,v,dt); x1=add(x,mul(v1,dt)); s.t+=dt; r=(x1,s.second(x1,v1,dt)); return r
    def between(s,x,v,dt): return s.first(x,s.second(x,v,dt),dt)
def own(law,x,v,ticks,dt):
    law.t=0.0
    for _ in range(ticks): x,v=law.step(x,v,dt)
    return x,v
def engine(law,x,v,ticks,dt,n=4,half=True):
    law.t=0.0; lag=1.0/(2*n); h=dt/n
    if half: v=sub(v,mul(sub(law.between(x,v,dt),v),lag))
    for _ in range(ticks):
        a=mul(sub(law.between(x,v,dt),v),1.0/dt)
        for _ in range(n):
            v=add(v,mul(a,h)); x=add(x,mul(v,h))
        law.t+=dt
    if half: v=add(v,mul(sub(law.between(x,v,dt),v),lag))
    return x,v
high=((R_HOME+2000.0,0.0,0.0),(-20.0,150.0,30.0))
cases=[("the pull alone",lambda: Law(GM,0.0,(0,0,0),0.0),high),
       ("pull+turn+push 5+drag 0.002",lambda: Law(GM,2.42036e-5,(0.0,3.0,4.0),0.002),high),
       ("stress: station 0.1 rad/s, push 30, drag 0.01",lambda: Law(0.0,0.1,(0.0,18.0,24.0),0.01),((500.0,0.0,0.0),(-20.0,30.0,10.0)))]
print("== replica of K6 at the spike's tick (compare: 1.070e-4/2.380e-5, 8.715e-4/1.475e-4, 3.326e-2/5.089e-3; plain 2.452e-1, 2.833e-1, 1.336e-1)")
for name,mk,(x0,v0) in cases:
    x,v=own(mk(),x0,v0,500,0.02)
    xe,ve=engine(mk(),x0,v0,500,0.02); xp,vp=engine(mk(),x0,v0,500,0.02,half=False)
    print("   %-45s ForceHalf place %.3e m, velocity %.3e m/s; ForcePlain place %.3e m"%(name,norm(sub(xe,x)),norm(sub(ve,v)),norm(sub(xp,x))))
print("== order in the tick (10 s; n = 4 substeps; reference = own step at dt/64 of the smallest tick)")
for name,mk,(x0,v0) in cases:
    xr,vr=own(mk(),x0,v0,500*64*4,0.02/256)
    row=[]
    for d in (1,2,4):
        dt=0.02/d; x,v=own(mk(),x0,v0,500*d,dt); xe,ve=engine(mk(),x0,v0,500*d,dt)
        row.append((norm(sub(x,xr)),norm(sub(xe,x)),norm(sub(xe,xr))))
    print("   %-45s own step vs reference: %s"%(name," ".join("%.3e"%r[0] for r in row)))
    print("   %-45s engine (ForceHalf) vs own step: %s"%(""," ".join("%.3e"%r[1] for r in row)))
    print("   %-45s engine (ForceHalf) vs reference: %s"%(""," ".join("%.3e"%r[2] for r in row)))
print("== the pull alone: longer time in the engine (ForceHalf against own step)")
for secs in (10,30,100,300):
    name,mk,(x0,v0)=cases[0]; N=int(secs/0.02)
    x,v=own(mk(),x0,v0,N,0.02); xe,ve=engine(mk(),x0,v0,N,0.02)
    a0=mk().acc(x0); aN=mk().acc(x)
    print("   %4d s: place %.3e m, velocity %.3e m/s; (3/8)*dt*|a_in - a_now| = %.3e m/s"%(secs,norm(sub(xe,x)),norm(sub(ve,v)),0.375*0.02*norm(sub(a0,aN))))
print("== substep counts (the pull alone, 10 s): the lag factor (n-1)/(2n)")
for n in (1,2,4,8):
    name,mk,(x0,v0)=cases[0]
    x,v=own(mk(),x0,v0,500,0.02); xe,ve=engine(mk(),x0,v0,500,0.02,n=n)
    print("   n=%d: place %.3e m, velocity %.3e m/s; predicted velocity %.3e"%(n,norm(sub(xe,x)),norm(sub(ve,v)),(n-1)/(2.0*n)*0.02*3.173e-3))
print("== a push that changes while the body is in the engine: hover (push = -pull) for 2 s, then the push is cut, 8 s more")
def pushfn(t): return (G0*(R_HOME/(R_HOME+2000.0))**2,0.0,0.0) if t<2.0-1e-9 else (0.0,0.0,0.0)
mk=lambda: Law(GM,0.0,(0,0,0),0.0,pushfn)
x0=(R_HOME+2000.0,0.0,0.0); v0=(0.0,0.0,0.0)
x,v=own(mk(),x0,v0,500,0.02); xe,ve=engine(mk(),x0,v0,500,0.02); xp,vp=engine(mk(),x0,v0,500,0.02,half=False)
# exact: hover 2 s then free fall 8 s (the field changes by 2g/R*314 m: small)
print("   own step: fell %.4f m; engine ForceHalf: place off own step %.4f m, velocity off %.4f m/s; ForcePlain: %.4f m, %.4f m/s"%(x0[0]-x[0],norm(sub(xe,x)),norm(sub(ve,v)),norm(sub(xp,x)),norm(sub(vp,v))))
print("== the same with a 30 m/s2 push that starts at 2 s (a burn), 8 s more")
def pushfn2(t): return (0.0,0.0,0.0) if t<2.0-1e-9 else (0.0,30.0,0.0)
mk=lambda: Law(GM,0.0,(0,0,0),0.0,pushfn2)
x,v=own(mk(),x0,v0,500,0.02); xe,ve=engine(mk(),x0,v0,500,0.02); xp,vp=engine(mk(),x0,v0,500,0.02,half=False)
print("   engine ForceHalf: place off own step %.4f m, velocity off %.4f m/s; ForcePlain: %.4f m, %.4f m/s"%(norm(sub(xe,x)),norm(sub(ve,v)),norm(sub(xp,x)),norm(sub(vp,v))))

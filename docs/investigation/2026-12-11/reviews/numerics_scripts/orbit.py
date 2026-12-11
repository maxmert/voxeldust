# Orbit under the design's level term (sideways part only), the full quadrupole, today's fold, and no term.
# Inertial frame: the pull + the level term (the term is axisymmetric, so it has one form in both frames).
from math import *
import sys
g=9.818; R=6370747.0; GM=g*R*R; Om=2*pi/259597.0; O2=Om*Om
def acc(mode,x,y,z):
    r2=x*x+y*y+z*z; r=sqrt(r2); k=-GM/(r2*r)
    ax,ay,az=k*x,k*y,k*z
    if mode=='none': return ax,ay,az
    s=z/r; rx,ry,rz=x/r,y/r,z/r
    if mode=='today':            # unconditional fold: minus the sideways centrifugal at r
        f=O2*r
        return ax+f*s*(0-s*rx), ay+f*s*(0-s*ry), az+f*s*(1-s*rz)
    f=O2*R*(R/r)**4
    if mode=='design':           # sideways part only, (R/r)^4
        return ax+f*s*(0-s*rx), ay+f*s*(0-s*ry), az+f*s*(1-s*rz)
    if mode=='full':             # gradient of U = (O2 R^5/3) P2(s)/r^3
        c=(5*s*s-1)/2
        return ax+f*(0-c*rx), ay+f*(0-c*ry), az+f*(s-c*rz)
    raise SystemExit(mode)
def Vq(x,y,z):
    r=sqrt(x*x+y*y+z*z); s=z/r
    return -(O2*R**5/(3*r**3))*(1.5*s*s-0.5)
def rk4(mode,st,h):
    x,y,z,u,v,w=st
    a1=acc(mode,x,y,z)
    x2,y2,z2=x+0.5*h*u,y+0.5*h*v,z+0.5*h*w; u2,v2,w2=u+0.5*h*a1[0],v+0.5*h*a1[1],w+0.5*h*a1[2]
    a2=acc(mode,x2,y2,z2)
    x3,y3,z3=x+0.5*h*u2,y+0.5*h*v2,z+0.5*h*w2; u3,v3,w3=u+0.5*h*a2[0],v+0.5*h*a2[1],w+0.5*h*a2[2]
    a3=acc(mode,x3,y3,z3)
    x4,y4,z4=x+h*u3,y+h*v3,z+h*w3; u4,v4,w4=u+h*a3[0],v+h*a3[1],w+h*a3[2]
    a4=acc(mode,x4,y4,z4)
    return (x+h*(u+2*u2+2*u3+u4)/6, y+h*(v+2*v2+2*v3+v4)/6, z+h*(w+2*w2+2*w3+w4)/6,
            u+h*(a1[0]+2*a2[0]+2*a3[0]+a4[0])/6, v+h*(a1[1]+2*a2[1]+2*a3[1]+a4[1])/6, w+h*(a1[2]+2*a2[2]+2*a3[2]+a4[2])/6)
def elements(st):
    x,y,z,u,v,w=st
    r=sqrt(x*x+y*y+z*z); v2=u*u+v*v+w*w
    E=0.5*v2-GM/r; a=-GM/(2*E)
    hx,hy,hz=y*w-z*v, z*u-x*w, x*v-y*u; hh=sqrt(hx*hx+hy*hy+hz*hz)
    inc=acos(hz/hh); node=atan2(hx,-hy)
    rv=x*u+y*v+z*w
    ex=((v2-GM/r)*x-rv*u)/GM; ey=((v2-GM/r)*y-rv*v)/GM; ez=((v2-GM/r)*z-rv*w)/GM
    e=sqrt(ex*ex+ey*ey+ez*ez)
    nx,ny=cos(node),sin(node)
    argp=atan2(ez/sin(inc) if sin(inc)>1e-12 else 0.0, ex*nx+ey*ny) if e>1e-9 else 0.0
    return E,a,e,inc,node,argp,hz
def start(rp,e,inc,argp,node=0.0):
    a=rp/(1-e); vp=sqrt(GM*(1+e)/rp)     # at perigee
    # perifocal -> inertial
    cO,sO,ci,si,cw,sw=cos(node),sin(node),cos(inc),sin(inc),cos(argp),sin(argp)
    P=(cO*cw-sO*sw*ci, sO*cw+cO*sw*ci, sw*si)
    Q=(-cO*sw-sO*cw*ci, -sO*sw+cO*cw*ci, cw*si)
    return (rp*P[0],rp*P[1],rp*P[2],vp*Q[0],vp*Q[1],vp*Q[2]), a
def run(mode,rp,e,inc,argp,turns,h=1.0,report=True):
    st,a=start(rp,e,inc,argp); T=2*pi*sqrt(a**3/GM)
    E0,a0,e0,i0,n0,w0,hz0=elements(st); Et0=E0+(Vq(*st[:3]) if mode=='full' else 0.0)
    nst=int(round(T/h)); hh=T/nst
    out=[]; worstEt=0.0
    for k in range(turns):
        for j in range(nst):
            st=rk4(mode,st,hh)
            if mode=='full':
                worstEt=max(worstEt,abs((0.5*(st[3]**2+st[4]**2+st[5]**2)-GM/sqrt(st[0]**2+st[1]**2+st[2]**2)+Vq(*st[:3])-Et0)/E0))
        E,a1,e1,i1,n1,w1,hz=elements(st)
        out.append((k+1,E-E0,a1-a0,e1-e0,degrees(i1-i0),degrees(n1-n0),degrees(w1-w0),(hz-hz0)/hz0))
    if report:
        for row in out:
            if row[0] in (1,2,5,10,20,50,100,200) or row[0]==turns:
                print("   %-6s turn %3d: dE %+.4e J/kg (%.2e of |E|)  da %+9.3f m  de %+.3e  di %+.5f deg  dnode %+.5f deg  dargp %+.5f deg  dLz/Lz %+.1e"%(mode,row[0],row[1],row[1]/abs(E0),row[2],row[3],row[4],row[5],row[6],row[7]))
        if mode=='full': print("   full: worst |E_total - E_total0|/|E| over the run %.2e"%worstEt)
    return st,T,out,E0
if __name__=="__main__":
    rp=R+400e3
    print("== eccentric inclined orbit: perigee 400 km, e 0.1, i 45 deg, argp 45 deg; RK4 h~1 s; sampled after each Kepler period")
    a=rp/0.9; p=a*(1-0.01)
    est=(3*pi/4)*O2*R**5*0.01*sin(radians(45))**2*sin(radians(90))/p**3
    print("   first-order estimate of the sideways-only term's work a turn: %.2f J/kg; orbital |E| %.4e J/kg; ratio %.2e"%(est,GM/(2*a),est/(GM/(2*a))))
    for mode in ('none','design','full','today'):
        run(mode,rp,0.1,radians(45),radians(45),20)
    print("== the same with argp 135 deg (the estimate changes sign)")
    run('design',rp,0.1,radians(45),radians(135),5)
    print("== the same with argp 0 deg (the estimate is zero)")
    run('design',rp,0.1,radians(45),radians(0),5)
    print("== circular orbit 400 km, i 45 deg (start at the node)")
    for mode in ('none','design','full','today'):
        st,T,out,E0=run(mode,rp,0.0,radians(45),0.0,5)
    print("== circular 400 km, one Kepler period: place against the Kepler circle's place (start at the node, i 45 and i 90 and i 0)")
    for inc in (45,90,0):
        ref,T,_,_=run('none',rp,0.0,radians(inc),0.0,1,report=False)
        for mode in ('design','full','today'):
            st,T,_,_=run(mode,rp,0.0,radians(inc),0.0,1,report=False)
            d=sqrt(sum((st[k]-ref[k])**2 for k in range(3))); dv=sqrt(sum((st[k]-ref[k])**2 for k in range(3,6)))
            print("   i %2d %-6s after one turn (%.1f s): place off %.1f m, velocity off %.4f m/s"%(inc,mode,T,d,dv))

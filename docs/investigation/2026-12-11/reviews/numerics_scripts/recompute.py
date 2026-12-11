# Independent recomputation of the design's closed-form figures (review_numerics).
from math import *
g=9.818; R=6370747.0; Rl=6341670.0; GM=g*R*R; day=259597.0; Om=2*pi/day
p0=101409.0; T0=288.0; mu=0.028; Rg=8.314462618; rb=30127e3; dt=0.02; n=4; h=dt/n
P=lambda *a: print(*a)
P("GM",GM,"Omega",Om,"Omega^2 R",Om*Om*R)
P("--- 3.2 tide: needs GM*/d^3 =",2.4e-6/(2*rb),"(radial 2GMr/d^3); Sun@1AU:",1.32712e20/(1.495979e11)**3,"-> tide",2*1.32712e20*rb/(1.495979e11)**3)
P("--- 3.3 drive unit dv",1e-6*dt,"cells at um/s",1e-6*dt/1e-6,"cells at nm/s",1e-6*dt/1e-9)
P("--- 4.1 pull at ladder radius",g*(R/Rl)**2,"pct over",(g*(R/Rl)**2/g-1)*100,"R-Rl",R-Rl)
d=10e3
P("    10 km depth: point mass vs uniform sphere pct",((R/(R-d))**2/((R-d)/R)-1)*100,"vs constant g pct",((R/(R-d))**2-1)*100,"(ladder R):",((Rl/(Rl-d))**2/((Rl-d)/Rl)-1)*100)
P("--- 4.2 sideways centrifugal at 45deg ground mm/s2",0.5*Om*Om*R*1e3,"(ladder)",0.5*Om*Om*Rl*1e3)
fold_b=0.5*Om*Om*rb; pull_b=GM/rb**2
P("    fold at bound",fold_b,"pull at bound",pull_b,"pct",fold_b/pull_b*100,"x tide",fold_b/2.4e-6,"bend 100s m",0.5*fold_b*1e4)
P("    (R/r)^4 at 400km",(R/(R+400e3))**4,"(ladder)",(Rl/(Rl+400e3))**4,"at bound",(R/rb)**4)
P("    residual level term at bound, 45deg",0.5*Om*Om*R*(R/rb)**4,"vs tide 2.4e-6 ratio",0.5*Om*Om*R*(R/rb)**4/2.4e-6)
P("    cure at 400 km vs TODAY's fold at 400 km (0.5 Om^2 r):",(0.5*Om*Om*R*(R/(R+4e5))**4)/(0.5*Om*Om*(R+4e5)))
m=Om*Om*R**3/GM; J2=-m/3
P("    m=Om^2R^3/GM",m,"equivalent J2 = -m/3",J2,"(Earth +1.0826e-3)")
r=R+400e3; nmean=sqrt(GM/r**3); inc=radians(45)
nod=-1.5*J2*nmean*(R/r)**2*cos(inc)
P("    node rate rad/s at 400km i=45",nod,"per turn rad",nod*2*pi/nmean,"deg/turn",degrees(nod*2*pi/nmean),"km at node/turn",nod*2*pi/nmean*r/1e3,"deg/day(86400s)",degrees(nod*86400))
P("    full-J2 radial part on ground: equator",-Om*Om*R*(-0.5),"pole",-Om*Om*R*1.0,"g_eff equator fold-only",g-Om*Om*R,"with full law",g-1.5*Om*Om*R)
cp=3.5*Rg/mu; lapse=0.666*g/cp
P("--- 4.3 cp",cp,"dry",g/cp*1e3,"lapse K/km",lapse*1e3)
ex=g*mu/(Rg*lapse); Tt=T0*(1e4/p0)**(1/ex); zt=(T0-Tt)/lapse
P("    exponent",ex,"tropopause T",Tt,"z km (geopotential)",zt/1e3,"geometric km",zt/(1-zt/R)/1e3,"p check",p0*(Tt/T0)**ex)
P("    rho sea",p0*mu/(Rg*T0),"rho trop",1e4*mu/(Rg*Tt),"scale height m",Rg*Tt/(mu*g),"with g at 16km",Rg*Tt/(mu*g*(R/(R+zt))**2))
P("--- 4.7 atan mu deg",degrees(atan(0.85)),"a42",g*(sin(radians(42))-0.85*cos(radians(42))),"a45",g*(sin(radians(45))-0.85*cos(radians(45))),"a60",g*(sin(radians(60))-0.85*cos(radians(60))))
P("--- 5.1 euler 1 s error m",g*1*dt/2,"k v dt",0.25*300*dt,"explicit factor",1-0.25*300*dt)
P("--- 5.3 a h/2",9.8*h/2,"after 10 s",9.8*h/2*10,"with g:",g*h/2,g*h/2*10,"kick-entry a dt/2 *10",g*dt/2*10)
P("--- 6.2 spin clamp",pi/4/dt,"sleep test speed",2*0.05)
P("--- 9 coriolis",2*Om*1.4,"tide 100 m radial",2*g/R*100,"lateral",g/R*100)
ge=g-Om*Om*R
P("--- 13 G-FALL g_eff",ge,"t",sqrt(200/ge),"| at ladder radius: pull",GM/Rl**2,"g_eff",GM/Rl**2-Om*Om*Rl,"t",sqrt(200/(GM/Rl**2-Om*Om*Rl)))
P("    G-CORIOLIS 100 m equator drift m",2/3*Om*sqrt(2*100**3/ge))
for (lab,rr) in (("stated R+400",R+4e5),("ladder R+400",Rl+4e5),("spike 6371200+400",6371200.0+4e5)):
    GMx=GM if "spike" not in lab else g*6371200.0**2
    P("    G-ORBIT",lab,"T",2*pi*sqrt(rr**3/GMx),"v",sqrt(GMx/rr))
P("    G-TERMINAL CdA=0.60:",sqrt(2*90*g/(1.186*0.60)),"Cd needed for 49.8 with A=0.6:",2*90*g/(1.186*0.60*49.8**2),"at g 9.908:",sqrt(2*90*9.908/(1.186*0.6)))
rho54=1.186*(49.83/54)**2; zz=(1-(rho54/1.186)**(1/(ex-1)))*T0/lapse
P("    54 m/s needs rho",rho54,"home column height km",zz/1e3)
e=exp(1)
for (v,gam,H) in ((7000,45,7160),(7000,5,7160),(7672,5,7160),(7000,5,5605)):
    a=v*v*sin(radians(gam))/(2*e*H); P("    G-ENTRY v",v,"gamma",gam,"H",H,"peak m/s2",a,"g(9.818)",a/g,"g(9.80665)",a/9.80665,"v at peak",v/sqrt(e))
P("    gravity share at 45deg",g*sin(radians(45))/890.1*100,"%")
P("--- mu_eff from measured a (clustering off, mesh)")
def mueff(th,a): t=radians(th); return tan(t)-a/(g*cos(t))
for lab,th,a in (("crate",42,0.4391),("crate",45,1.1062),("crate",60,4.3590),("box5t",42,0.4455),("box5t",45,1.1514),("box5t",60,4.4157),("hull",45,1.1264),("hull",60,4.4129),("hull 40.8 by 2s/t2",40.8,2*9.637791/100)):
    m_=mueff(th,a); P("   ",lab,th,"mu_eff %.5f low %.2f %% hold angle %.2f"%(m_,(1-m_/0.85)*100,degrees(atan(m_))))
P("--- mu_eff (clustering on, mesh)")
for lab,th,a in (("crate",42,0.3735),("crate",45,1.0425),("hull",45,1.0419),("hull",60,4.3384),("hull 40.8 by 2s/t2",40.8,2*6.417482/100)):
    m_=mueff(th,a); P("   ",lab,th,"mu_eff %.5f low %.2f %%"%(m_,(1-m_/0.85)*100))
P("    law slide 40.8 deg 10 s mm",0.5*g*(sin(radians(40.8))-0.85*cos(radians(40.8)))*100*1e3)
P("--- fall through: sym-Euler substeps, first tick mm",g*h*h*10*1e3,"g dt^2 mm",g*dt*dt*1e3,"drop 0.3 m time ticks",sqrt(2*0.3/g)/dt)
P("--- fine cell mm",1000/1024)

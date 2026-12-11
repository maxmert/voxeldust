# Check of the level field: the quadrupole that makes the sphere r = R a level surface under the turn.
# R is the LEVEL's radius: the sea level that the realm states (the ladder's datum plus the sea's height).
# G*M comes from the charter's gravity word and the realm's STATED radius, as the shard computes it today.
import math, random
g0 = 9.818; R_STATED = 6_370_747.3; day = 259_597.0
GM = g0 * R_STATED * R_STATED
R = 6_341_670.0 + 3_660.0
Om = 2 * math.pi / day
w = (0.0, 0.0, 1.0)
def dot(a, b): return sum(x*y for x, y in zip(a, b))
def add(a, b): return tuple(x+y for x, y in zip(a, b))
def mul(a, k): return tuple(x*k for x in a)
def norm(a): return math.sqrt(dot(a, a))
def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
def point(r): 
    d = norm(r); return mul(r, -GM / d**3)
def centrifugal(r):
    W = mul(w, Om); return mul(cross(W, cross(W, r)), -1.0)
def level(r):
    d = norm(r); rh = mul(r, 1/d); s = dot(rh, w)
    k = Om*Om*R*(R/d)**4
    return add(mul(w, k*s), mul(rh, -k*0.5*(5*s*s-1)))
def V2(r):
    d = norm(r); s = dot(r, w)/d
    return -(Om*Om*R**5/3) * (3*s*s-1)/2 / d**3
print("level radius", R, "GM", GM, "Omega", Om, "Omega^2 R", Om*Om*R, "m", Om*Om*R**3/GM, "J2", -Om*Om*R**3/(3*GM))
# 1. on the sphere the sum is radial
worst = 0.0
for lat in range(-90, 91, 5):
    p = math.radians(lat)
    r = (R*math.cos(p), 0.0, R*math.sin(p)); rh = mul(r, 1/R)
    a = add(add(point(r), centrifugal(r)), level(r))
    side = add(a, mul(rh, -dot(a, rh)))
    worst = max(worst, norm(side))
    if lat in (0, 45, 90):
        today = dot(add(point(r), mul(rh, dot(centrifugal(r), rh))), rh)
        print(f"lat {lat:3d}: radial {dot(a, rh):.6f} m/s2 (today's fold {today:.6f}; closed form {-(GM/(R*R) - Om*Om*R*(3-5*math.sin(p)**2)/2):.6f}); weight change {100*(dot(a,rh)/today-1):+.4f} %; sideways {norm(side):.2e}")
print("worst sideways part on the sphere:", worst)
# 2. the field is minus the gradient of V2 (numerical gradient)
random.seed(1); err = 0.0
for _ in range(200):
    r = tuple(random.uniform(-3, 3)*R for _ in range(3))
    if norm(r) < R: continue
    h = 1.0
    grad = tuple((V2(add(r, mul(e, h))) - V2(add(r, mul(e, -h))))/(2*h) for e in ((1,0,0),(0,1,0),(0,0,1)))
    a = level(r)
    err = max(err, norm(add(a, grad))/max(norm(a), 1e-30))
print("largest relative difference between the field and -grad V2:", err)
# 3. sizes
for name, d in (("400 km", R+400e3), ("the bound", 30_127e3)):
    k = (R/d)**4
    print(f"{name}: (R/r)^4 = {k:.5f}; the level field at most {Om*Om*R*k:.3e} m/s2 (pole), at 45 deg {norm(level((d*math.cos(math.pi/4),0,d*math.sin(math.pi/4)))):.3e}; local pull {GM/d**2:.4f}; today's folded part at 45 deg {0.5*Om*Om*d:.3e}")
# 4. the node's rate at 400 km
a = R + 400e3; n = math.sqrt(GM/a**3); J2 = -Om*Om*R**3/(3*GM)
rate = -1.5*n*J2*(R/a)**2
print(f"n {n:.6e} rad/s, period {2*math.pi/n:.1f} s, speed {math.sqrt(GM/a):.1f} m/s; node rate {rate:.4e} rad/s x cos i = {math.degrees(rate*86400):.3f} deg per 86 400 s x cos i")
# 5. a numerical orbit with the level field: energy and the node's rate (inertial frame, the field is axisymmetric)
def acc(r): return add(point(r), level(r))
def energy(r, v): return 0.5*dot(v, v) - GM/norm(r) + V2(r)
inc = math.radians(45.0)
r = (a, 0.0, 0.0); vc = math.sqrt(GM/a); v = (0.0, vc*math.cos(inc), vc*math.sin(inc))
dt = 1.0; E0 = energy(r, v)
def node(r, v):
    h = cross(r, v); return math.atan2(h[0], -h[1])
N0 = node(r, v); T = 20*2*math.pi/n; t = 0.0; Emax = 0.0; rmin = rmax = norm(r)
A = acc(r)
while t < T:
    v = add(v, mul(A, dt/2)); r = add(r, mul(v, dt)); A = acc(r); v = add(v, mul(A, dt/2)); t += dt
    Emax = max(Emax, abs(energy(r, v)/E0 - 1)); d = norm(r); rmin = min(rmin, d); rmax = max(rmax, d)
print(f"20 turns at 45 deg: energy holds to {Emax:.2e}; radius {rmin-a:+.1f} .. {rmax-a:+.1f} m; node moved {math.degrees(node(r,v)-N0):.4f} deg, closed form {math.degrees(rate*math.cos(inc)*t):.4f} deg")
# 6. today's rule (radial part of the centrifugal only), inertial view: extra force = minus the sideways centrifugal
def today_extra(r):
    c = centrifugal(r); rh = mul(r, 1/norm(r)); return mul(add(c, mul(rh, -dot(c, rh))), -1.0)
for ecc in (0.0, 0.1, 0.3):
    aa = (R+400e3)/(1-ecc); rp = aa*(1-ecc); vp = math.sqrt(GM*(1+ecc)/rp)
    argp = math.radians(45.0)
    # perigee direction at argument 45 deg in a plane inclined 45 deg
    ex = (math.cos(argp), math.sin(argp)*math.cos(inc), math.sin(argp)*math.sin(inc))
    ey = (-math.sin(argp), math.cos(argp)*math.cos(inc), math.cos(argp)*math.sin(inc))
    r = mul(ex, rp); v = mul(ey, vp)
    E0 = 0.5*dot(v, v) - GM/norm(r); P = 2*math.pi*math.sqrt(aa**3/GM); t = 0.0; dt = 0.5
    A = add(point(r), today_extra(r))
    while t < P:
        v = add(v, mul(A, dt/2)); r = add(r, mul(v, dt)); A = add(point(r), today_extra(r)); v = add(v, mul(A, dt/2)); t += dt
    E1 = 0.5*dot(v, v) - GM/norm(r)
    print(f"today's rule, e {ecc}: Kepler energy changes by {E1/E0-1:+.3e} in one turn")

# 7. off the level sphere the level surfaces are not spheres: the sideways rest at 45 deg, at a height h over the sea
for h in (-7_000.0, -3_660.0, 1_000.0, 5_000.0, 9_000.0):
    d = R + h; p = math.radians(45.0)
    r = (d*math.cos(p), 0.0, d*math.sin(p)); rh = mul(r, 1/d)
    a = add(add(point(r), centrifugal(r)), level(r))
    side = add(a, mul(rh, -dot(a, rh)))
    print(f"height {h:+8.0f} m over the level, 45 deg: sideways rest {norm(side):.3e} m/s2 (first order 5*Om^2*|h|*s*c = {5*Om*Om*abs(h)*0.5:.3e}); the whole centrifugal's sideways part there {Om*Om*d*0.5:.3e}")
# 8. a start with the point mass's circular speed at 400 km: the place after one Kepler period against Kepler's circle
for inc_deg in (0.0, 45.0, 90.0):
    inc = math.radians(inc_deg); a0 = R + 400e3; vc = math.sqrt(GM/a0); P = 2*math.pi*math.sqrt(a0**3/GM)
    r = (a0, 0.0, 0.0); v = (0.0, vc*math.cos(inc), vc*math.sin(inc))
    steps = int(round(P/0.5)); dt = P/steps; A = acc(r); rmin = rmax = a0
    for _ in range(steps):
        v = add(v, mul(A, dt/2)); r = add(r, mul(v, dt)); A = acc(r); v = add(v, mul(A, dt/2))
        d = norm(r); rmin = min(rmin, d); rmax = max(rmax, d)
    off = norm(add(r, (-a0, 0.0, 0.0)))
    print(f"inclination {inc_deg:4.0f} deg: after one Kepler period the hull is {off/1000:.2f} km from the circle's place; radius {rmin-a0:+.1f} .. {rmax-a0:+.1f} m")

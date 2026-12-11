# The arithmetic behind the examples of the physics design (Revision 3): the gates of section 13, the air
# column of section 4.3 and the small figures of sections 4, 9 and 11. No engine and no game code runs here.
# Run: python3 gates_check.py
import math

# The home planet's pinned words (crates/bins/tests/home_body_pin.rs) and the radii of section 4.
G0 = 9.818                    # the charter's gravity word, m/s2
R_STATED = 6_370_747.3        # the realm's stated radius, m
DATUM = 6_341_670.0           # the ladder's radius: the ground's datum, m
SEA = DATUM + 3_660.0         # the sea level that the realm states, m
BOUND = 30_127e3              # the realm's bound, m
DAY = 259_597.0               # the sidereal day, s
YEAR = 34_727_239.0           # the charter's year, s
P0 = 101_409.0                # surface pressure, Pa
T0 = 288.0                    # surface air temperature, K
MU = 0.028                    # molar mass, kg/mol
T_EQ = 236.8                  # equilibrium temperature, K
F_MOIST = 0.666               # the climate's moist share (a named Earth calibration)
RGAS = 8.314462618
TICK = 0.02

GM = G0 * R_STATED ** 2
OM = 2 * math.pi / DAY

def pull(r): return GM / (r * r)

print("== section 4.1: the pull")
print(f"G*M {GM:.6e}; Omega {OM:.6e} rad/s")
print(f"pull at the datum {pull(DATUM):.4f}; at the sea {pull(SEA):.4f} ({100*(pull(SEA)/G0-1):+.2f} % against the charter's word); at the stated radius {pull(R_STATED):.4f}")
print(f"pull at the bound {pull(BOUND):.5f}")
n_year = 2 * math.pi / YEAR
tide = 2 * n_year ** 2 * BOUND
print(f"the star's tide at the bound 2n^2r = {tide:.4e} m/s2")
fold_step = 0.5 * OM ** 2 * BOUND
print(f"the fold's step at the bound at 45 deg {fold_step:.4e} = {fold_step/tide:.0f} tides = {100*fold_step/pull(BOUND):.2f} % of the pull; bend in 100 s {0.5*fold_step*100**2:.1f} m")
for rel in (6.6e-5, 1.0e-4):
    print(f"two G*M that differ by {rel:.1e}: a step of {rel*pull(BOUND):.2e} m/s2 at the bound = {rel*pull(BOUND)/tide:.1f} tides")
r_in = SEA - 10_000.0
print(f"10 km under the sea level: the point mass law reads {100*(pull(r_in)/pull(SEA)-1):.2f} % over the surface's pull, {100*(pull(r_in)/(pull(SEA)*r_in/SEA)-1):.2f} % over a uniform sphere's")

print("== section 13: the gates' examples (the sea's sphere, the equator)")
cf = OM ** 2 * SEA
g_fold = pull(SEA) - cf                      # today's fold: the centrifugal's radial part only
g_level = pull(SEA) - cf * 1.5               # with the level field of section 4.2 (equator: -Om^2 r0 (3 - 0)/2)
for name, g in (("today's fold", g_fold), ("the level field", g_level)):
    h = 100.0
    t = math.sqrt(2 * h / g)
    east = (2.0 / 3.0) * OM * math.sqrt(2 * h ** 3 / g)
    print(f"{name}: g_eff {g:.4f} m/s2; G-FALL 100 m: {t:.4f} s; G-CORIOLIS eastward drift for 100 m: {east*1000:.2f} mm")
print(f"the pull changes over 100 m by {100*2*100/SEA:.4f} %: the fall's time changes by {1000*math.sqrt(2*100/g_fold)*100/SEA/2:.3f} ms")
a = SEA + 400e3
n = math.sqrt(GM / a ** 3)
J2 = -OM ** 2 * SEA ** 3 / (3 * GM)
print(f"G-ORBIT, 400 km over the sea: period {2*math.pi/n:.1f} s, speed {math.sqrt(GM/a):.1f} m/s, J2 {J2:.4e}")
for ecc, inc in ((0.0, 45.0), (0.1, 45.0), (0.1, 63.0)):
    aa = a / (1 - ecc); p = aa * (1 - ecc ** 2); nn = math.sqrt(GM / aa ** 3); ci = math.cos(math.radians(inc))
    node = -1.5 * nn * J2 * (SEA / p) ** 2 * ci
    peri = 0.75 * nn * J2 * (SEA / p) ** 2 * (5 * ci * ci - 1)
    print(f"  perigee 400 km, e {ecc}, i {inc}: node {math.degrees(node)*86400:+.4f} deg and perigee {math.degrees(peri)*86400:+.4f} deg in 86 400 s; period {2*math.pi/nn:.1f} s")
rho0 = P0 * MU / (RGAS * T0)
for name, g in (("the sea, today's fold", g_fold),):
    v = math.sqrt(2 * 90.0 * g / (rho0 * 0.60))
    print(f"G-TERMINAL: 90 kg, C_d*A 0.60 m2, rho {rho0:.4f}: {v:.2f} m/s ({name})")

print("== section 4.3: the air column (the climate's laws, the charter's gravity word)")
cp = 3.5 * RGAS / MU
lapse = F_MOIST * G0 / cp
t_trop = T_EQ / 2 ** 0.25
h_trop = (T0 - t_trop) / lapse                       # geopotential metres
z_trop = SEA * h_trop / (SEA - h_trop)
expo = G0 * MU / (RGAS * lapse)
p_trop = P0 * (t_trop / T0) ** expo
rho_trop = p_trop * MU / (RGAS * t_trop)
H = RGAS * t_trop / (MU * G0)
print(f"c_p {cp:.2f}; lapse {lapse*1000:.4f} K/km; sea-level density {rho0:.4f} kg/m3")
print(f"tropopause (skin law): {t_trop:.2f} K at {h_trop/1000:.3f} km geopotential ({z_trop/1000:.3f} km of height); {p_trop/1000:.2f} kPa; {rho_trop:.4f} kg/m3; scale height above {H:.0f} m")
def below(depth):
    t = T0 + lapse * depth
    return (t / T0) ** expo * T0 / t
print(f"a basin 7 km under the sea level: the pressure law gives {below(7000.0):.2f} times the sea-level density")
print(f"a column whose zero stands at the stated radius: {below(R_STATED-SEA):.2f} times too dense at the sea, {below(R_STATED-DATUM):.2f} times at the datum")
print(f"the column with the sea's own pull ({pull(SEA):.4f}) in place of the charter's word: scale height {RGAS*t_trop/(MU*pull(SEA)):.0f} m ({100*(G0/pull(SEA)-1):+.2f} %)")

print("== G-ENTRY: Allen and Eggers 1958, an air of one scale height, no gravity, flat ground")
for v, gam, hh in ((7000.0, 45.0, H), (7000.0, 45.0, 7160.0),
                   # The overview's "13.5 g at 5 deg" (PH10, C5): it holds for Earth's scale height only.
                   (7690.0, 5.0, 7160.0), (7690.0, 5.0, H), (7000.0, 5.0, 7160.0), (7000.0, 5.0, H)):
    peak = v * v * math.sin(math.radians(gam)) / (2 * math.e * hh)
    print(f"  {v:.0f} m/s, {gam:.0f} deg, H {hh:.0f} m: peak {peak:.1f} m/s2 ({peak/G0:.1f} g) at {v/math.sqrt(math.e):.1f} m/s")

print("== small figures")
print(f"G-COULOMB: hold angle {math.degrees(math.atan(0.85)):.4f} deg; slide at 42 deg {g_fold*(math.sin(math.radians(42))-0.85*math.cos(math.radians(42))):.4f}, at 45 deg {g_fold*(math.sin(math.radians(45))-0.85*math.cos(math.radians(45))):.4f} m/s2 (g_eff {g_fold:.4f})")
print(f"free fall in one tick: {0.5*G0*TICK:.4f} m/s half kick; {0.5*G0*TICK**2*1000:.3f} mm; after 1 s semi-implicit Euler is {0.5*G0*TICK:.4f} m off")
print(f"the gap at a crossing, four ticks: {pull(BOUND)*4*TICK:.4f} m/s at the bound; {pull(SEA)*4*TICK:.3f} m/s at the sea")
print(f"inside a hull: Coriolis at 1.4 m/s {2*OM*1.4:.3e} m/s2; the pull's change over 100 m {2*pull(SEA)/SEA*100:.3e} m/s2")
print(f"the rest rule: one fine cell in 1 s = {1000/1024:.4f} mm/s")
print(f"buoyancy: 20 x 8 x 30 m in air: {4800*rho0/1000:.2f} t = {100*4800*rho0/200000:.2f} % of 200 t; in water of 1 025 kg/m3 it floats {200000/(1025*20*30):.3f} m deep")
mu_g = 0.85 * g_fold
t_stop = 30.0 / mu_g
print(f"a skid from 30 m/s on level ground: {30**2/(2*mu_g):.1f} m in {t_stop:.2f} s; a friction force 4.2 deg off gives {mu_g*math.sin(math.radians(4.2)):.2f} m/s2 sideways and {0.5*mu_g*math.sin(math.radians(4.2))*t_stop**2:.1f} m")
print(f"Boris' turn: (Omega*dt/2)^2/3 = {(OM*TICK/2)**2/3:.1e} on the home planet, {(0.1*TICK/2)**2/3:.1e} at 0.1 rad/s")
print(f"an f64 step at 6.4e6 m: {math.ulp(6.4e6):.2e} m; at 1.57e11 m: {math.ulp(1.57e11):.2e} m; a micrometre holds to {2**53*1e-6:.2e} m")

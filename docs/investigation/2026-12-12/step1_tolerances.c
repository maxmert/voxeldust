// The error budgets behind the tolerances of the physics track's step 1 (physics_step1_plan.md).
// A model of the design's split step (physics_design.md section 5.1) in the home planet's own turning frame,
// with the level field of PH-Q2 (section 4.2), the record's grids of PH-Q4 (a micrometre, a nanometre per second,
// half to even) and Boris' turn. No game code and no engine runs here. The gates themselves run on the game's code.
// Build and run: cc -O2 -o step1_tolerances step1_tolerances.c -lm && ./step1_tolerances
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// The home planet's pinned words (crates/bins/tests/home_body_pin.rs) and the radii of the design's section 4.
static const double G0 = 9.818, R_STATED = 6370747.3, DATUM = 6341670.0, DAY = 259597.0;
static double SEA, GM, OM;

typedef struct { double x[3], v[3]; } St;

static double dot(const double *a, const double *b) { return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]; }

// The field of the body (the point mass and the level part V2) plus the centrifugal term, in the turning frame.
// The turn's axis is +z. `level` 0 drops V2 (the pure point mass, for the checks only).
static void accel_place(const double *r, int level, double *a) {
    double rr = sqrt(dot(r, r)), s = r[2] / rr, k = -GM / (rr * rr * rr);
    for (int i = 0; i < 3; i++) a[i] = k * r[i];
    if (level) {
        double q = OM * OM * SEA * pow(SEA / rr, 4.0), c = 0.5 * (5.0 * s * s - 1.0);
        for (int i = 0; i < 3; i++) a[i] += q * (-c * r[i] / rr);
        a[2] += q * s;
    }
    a[0] += OM * OM * r[0];
    a[1] += OM * OM * r[1];
}

// The potential of accel_place's field (with the centrifugal), for the Jacobi integral.
static double potential(const double *r, int level) {
    double rr = sqrt(dot(r, r)), s = r[2] / rr, p = -GM / rr;
    if (level) p += -(OM * OM * pow(SEA, 5.0) / 3.0) * 0.5 * (3.0 * s * s - 1.0) / (rr * rr * rr);
    return p - 0.5 * OM * OM * (r[0] * r[0] + r[1] * r[1]);
}

static double jacobi(const St *s, int level) { return 0.5 * dot(s->v, s->v) + potential(s->x, level); }

// Boris' turn of the velocity for the Coriolis term -2 Om x v over a time h: the four operations and a root-free form.
static void boris(double *v, double h) {
    double t = OM * h, sfac = 2.0 * t / (1.0 + t * t);   // b = 2 Om z^, t = b h / 2
    double vp0 = v[0] + v[1] * t, vp1 = v[1] - v[0] * t;  // v' = v + v x t  (t along +z)
    v[0] = v[0] + vp1 * sfac;                              // v+ = v + v' x s
    v[1] = v[1] - vp0 * sfac;
}

// One split step: half kick, half turn, drift, half turn, half kick. `push` is the body's own push.
static void split_step(St *s, double dt, int level, const double *push) {
    double a[3];
    accel_place(s->x, level, a);
    for (int i = 0; i < 3; i++) s->v[i] += 0.5 * dt * (a[i] + push[i]);
    boris(s->v, 0.5 * dt);
    for (int i = 0; i < 3; i++) s->x[i] += dt * s->v[i];
    boris(s->v, 0.5 * dt);
    accel_place(s->x, level, a);
    for (int i = 0; i < 3; i++) s->v[i] += 0.5 * dt * (a[i] + push[i]);
}

// The record's grids (PH-Q4) in the game's own arithmetic (`law::MotionRecord::write`): the place as an integer cell of
// 2^-10 m and a micrometre offset inside it, the velocity in nanometres per second; each number multiplied onto its grid,
// rounded half to even (rint in the default mode), and divided back. The control rounds half away from zero (round).
// The place as the game's record holds it: an integer cell of 2^-10 m and a micrometre offset inside it.
static const double EDGE = 1.0 / 1024.0;
static double place_on_grid(double x, double (*rnd)(double)) {
    double cell = floor(x / EDGE), off = x - cell * EDGE;
    return cell * EDGE + rnd(off * 1e6) / 1e6;
}
static void to_record(St *s) {
    for (int i = 0; i < 3; i++) { s->x[i] = place_on_grid(s->x[i], rint); s->v[i] = rint(s->v[i] * 1e9) / 1e9; }
}
static void to_record_away(St *s) {
    for (int i = 0; i < 3; i++) { s->x[i] = place_on_grid(s->x[i], round); s->v[i] = round(s->v[i] * 1e9) / 1e9; }
}

// The reference: classic RK4 on the whole law (Coriolis included) at a small step, no rounding.
static void deriv(const St *s, int level, const double *push, St *d) {
    double a[3];
    accel_place(s->x, level, a);
    a[0] += 2.0 * OM * s->v[1] + push[0];   // -2 Om z^ x v = (2 Om v_y, -2 Om v_x, 0)
    a[1] += -2.0 * OM * s->v[0] + push[1];
    a[2] += push[2];
    memcpy(d->x, s->v, sizeof d->x);
    memcpy(d->v, a, sizeof d->v);
}
static void rk4(St *s, double h, int level, const double *push) {
    St k1, k2, k3, k4, t;
    deriv(s, level, push, &k1);
    for (int i = 0; i < 3; i++) { t.x[i] = s->x[i] + 0.5*h*k1.x[i]; t.v[i] = s->v[i] + 0.5*h*k1.v[i]; }
    deriv(&t, level, push, &k2);
    for (int i = 0; i < 3; i++) { t.x[i] = s->x[i] + 0.5*h*k2.x[i]; t.v[i] = s->v[i] + 0.5*h*k2.v[i]; }
    deriv(&t, level, push, &k3);
    for (int i = 0; i < 3; i++) { t.x[i] = s->x[i] + h*k3.x[i]; t.v[i] = s->v[i] + h*k3.v[i]; }
    deriv(&t, level, push, &k4);
    for (int i = 0; i < 3; i++) {
        s->x[i] += h / 6.0 * (k1.x[i] + 2*k2.x[i] + 2*k3.x[i] + k4.x[i]);
        s->v[i] += h / 6.0 * (k1.v[i] + 2*k2.v[i] + 2*k3.v[i] + k4.v[i]);
    }
}

// G-FALL and G-CORIOLIS: a body at rest 100 m over the sea's sphere at latitude `lat` falls to the sphere.
// The landing time comes from a linear reading inside the last tick; the eastward drift is read at the landing.
static void fall(double lat_deg, double dt, int rounded, int reference, double *t_out, double *east_out) {
    double phi = lat_deg * M_PI / 180.0, h = 100.0, push[3] = {0, 0, 0};
    St s = {{(SEA + h) * cos(phi), 0.0, (SEA + h) * sin(phi)}, {0, 0, 0}};
    double t = 0.0;
    for (;;) {
        St prev = s;
        if (reference) rk4(&s, dt, 1, push); else split_step(&s, dt, 1, push);
        if (rounded) to_record(&s);
        t += dt;
        double r1 = sqrt(dot(s.x, s.x));
        if (r1 <= SEA) {
            // The reading inside the last tick: the cubic through both ends' places and velocities (Hermite), so
            // a uniform pull is read exactly; the radius is found on it by bisection.
            double lo = 0.0, hi = 1.0, rad0 = sqrt(dot(prev.x, prev.x));
            double u0 = dot(prev.v, prev.x) / rad0, u1 = dot(s.v, s.x) / r1;   // radial speeds
            for (int it = 0; it < 200; it++) {
                double f = 0.5 * (lo + hi), h00 = 2*f*f*f - 3*f*f + 1, h10 = f*f*f - 2*f*f + f, h01 = -2*f*f*f + 3*f*f, h11 = f*f*f - f*f;
                double rr = h00 * rad0 + h10 * dt * u0 + h01 * r1 + h11 * dt * u1;
                if (rr > SEA) lo = f; else hi = f;
            }
            double f = 0.5 * (lo + hi), h00 = 2*f*f*f - 3*f*f + 1, h10 = f*f*f - 2*f*f + f, h01 = -2*f*f*f + 3*f*f, h11 = f*f*f - f*f;
            *t_out = t - dt + f * dt;
            *east_out = h00 * prev.x[1] + h10 * dt * prev.v[1] + h01 * s.x[1] + h11 * dt * s.v[1];   // east is +y at longitude 0
            return;
        }
    }
}

// The osculating node and argument of perigee in the inertial frame (the turning frame turned by Om t).
static void elements(const St *s, double t, double *node, double *peri) {
    double c = cos(OM * t), sn = sin(OM * t), r[3], v[3], vr[3];
    vr[0] = s->v[0] - OM * s->x[1]; vr[1] = s->v[1] + OM * s->x[0]; vr[2] = s->v[2];   // v + Om x r
    r[0] = c * s->x[0] - sn * s->x[1]; r[1] = sn * s->x[0] + c * s->x[1]; r[2] = s->x[2];
    v[0] = c * vr[0] - sn * vr[1]; v[1] = sn * vr[0] + c * vr[1]; v[2] = vr[2];
    double hvec[3] = {r[1]*v[2] - r[2]*v[1], r[2]*v[0] - r[0]*v[2], r[0]*v[1] - r[1]*v[0]};
    double nvec[3] = {-hvec[1], hvec[0], 0.0}, rr = sqrt(dot(r, r)), vv = dot(v, v), rv = dot(r, v), e[3];
    for (int i = 0; i < 3; i++) e[i] = ((vv - GM / rr) * r[i] - rv * v[i]) / GM;
    *node = atan2(nvec[1], nvec[0]);
    double nn = sqrt(dot(nvec, nvec)), ee = sqrt(dot(e, e)), cw = dot(nvec, e) / (nn * ee);
    if (cw > 1) cw = 1; if (cw < -1) cw = -1;
    *peri = acos(cw);
    if (e[2] < 0) *peri = 2 * M_PI - *peri;
}

// A draw of the rounding for G-ORBIT's spread: the start moved by a few millimetres (nought for the main run).
static double ORBIT_SHIFT[3] = {0, 0, 0};

static St orbit_start(double perigee_alt, double ecc, double inc_deg) {
    double rp = SEA + perigee_alt, vp = sqrt(GM * (1 + ecc) / rp), i = inc_deg * M_PI / 180.0;
    St s = {{rp + ORBIT_SHIFT[0], ORBIT_SHIFT[1], ORBIT_SHIFT[2]}, {0, vp * cos(i), vp * sin(i)}};   // inertial at t = 0
    s.v[0] -= -OM * s.x[1]; s.v[1] -= OM * s.x[0];            // v_turning = v_inertial - Om x r
    return s;
}

// A least-squares slope of an angle against time (unwrapped), summed on the fly.
typedef struct { double n, st, st2, sy, sty, last, off; int started; } Fit;
static void fit_add(Fit *f, double t, double y) {
    if (f->started) { double d = y + f->off - f->last; if (d > M_PI) f->off -= 2*M_PI; if (d < -M_PI) f->off += 2*M_PI; }
    y += f->off; f->last = y; f->started = 1;
    f->n += 1; f->st += t; f->st2 += t * t; f->sy += y; f->sty += t * y;
}
static double fit_slope(const Fit *f) { return (f->n * f->sty - f->st * f->sy) / (f->n * f->st2 - f->st * f->st); }

static void g_orbit(double dt, int rounded, int level, double secs, double *djac_max, double *node_deg, double *peri_deg) {
    St s = orbit_start(400e3, 0.1, 45.0);
    double push[3] = {0, 0, 0}, c0 = jacobi(&s, level), dmax = 0.0, t = 0.0;
    Fit fn = {0}, fp = {0};
    long n = (long)llround(secs / dt), every = (long)llround(1.0 / dt);
    for (long k = 1; k <= n; k++) {
        split_step(&s, dt, level, push);
        if (rounded) to_record(&s);
        t = k * dt;
        if (k % every == 0) {
            double d = fabs(jacobi(&s, level) - c0) / fabs(c0);
            if (d > dmax) dmax = d;
            double nd, pd; elements(&s, t, &nd, &pd);
            fit_add(&fn, t, nd); fit_add(&fp, t, pd);
        }
    }
    *djac_max = dmax;
    *node_deg = fit_slope(&fn) * 86400.0 * 180.0 / M_PI;
    *peri_deg = fit_slope(&fp) * 86400.0 * 180.0 / M_PI;
}

// G-STEP: the place after one Kepler period against the same step at 1/64 of the tick.
static double place_after(double dt, double secs) {
    St s = orbit_start(400e3, 0.1, 45.0);
    double push[3] = {0, 0, 0};
    long n = (long)llround(secs / dt);
    for (long k = 0; k < n; k++) split_step(&s, dt, 1, push);
    static St ref; static int have = 0; static double ref_secs = -1;
    if (!have || ref_secs != secs) {
        ref = orbit_start(400e3, 0.1, 45.0);
        double h = 0.02 / 64.0; long m = (long)llround(secs / h);
        for (long k = 0; k < m; k++) split_step(&ref, h, 1, push);
        have = 1; ref_secs = secs;
    }
    double d[3] = {s.x[0] - ref.x[0], s.x[1] - ref.x[1], s.x[2] - ref.x[2]};
    return sqrt(dot(d, d));
}

// G-ROUND's spread over the rounding's draws: `variant` moves each of the twelve starts by a few millimetres (the orbit is
// the same to 10^-9; the rounding's draws differ), `mode` 1 rounds half to even, 2 half away from zero. It prints the
// median and the worst place against the unrounded path, the worst energy, and how many starts gained energy.
// Run: for v in $(seq 0 23); do echo "$v 1"; done | xargs -P 12 -n 2 ./step1_tolerances spread
static int g_round_spread(int variant, int mode) {
    double rp = SEA + 400e3, vp = sqrt(GM / rp), period = 2 * M_PI * sqrt(rp * rp * rp / GM);
    long n = (long)llround(256 * period / 0.02);
    double worst_place = 0, worst_jac = 0, med[12]; int gained = 0;
    for (int ph = 0; ph < 12; ph++) {
        double a0 = 2 * M_PI * ph / 12 + 0.1234 * ph, inc = 0.3 * ph, push[3] = {0, 0, 0};
        St s = {{rp * cos(a0) + variant * 1.37e-3, rp * sin(a0) * cos(inc) + variant * 0.71e-3, rp * sin(a0) * sin(inc) + variant * 0.53e-3},
                {-vp * sin(a0), vp * cos(a0) * cos(inc), vp * cos(a0) * sin(inc)}};
        s.v[0] -= -OM * s.x[1]; s.v[1] -= OM * s.x[0];
        St u = s;
        double c0 = jacobi(&s, 1);
        for (long k = 0; k < n; k++) {
            split_step(&s, 0.02, 1, push);
            split_step(&u, 0.02, 1, push);
            if (mode == 1) to_record(&s); else to_record_away(&s);
        }
        double d[3] = {s.x[0] - u.x[0], s.x[1] - u.x[1], s.x[2] - u.x[2]}, dp = sqrt(dot(d, d));
        double dj = (jacobi(&s, 1) - c0) / fabs(c0);
        if (dj > 0) gained++;
        med[ph] = dp;
        if (dp > worst_place) worst_place = dp;
        if (fabs(dj) > worst_jac) worst_jac = fabs(dj);
    }
    for (int i = 0; i < 12; i++) for (int j = i + 1; j < 12; j++) if (med[j] < med[i]) { double t = med[i]; med[i] = med[j]; med[j] = t; }
    printf("mode %d variant %2d: median %.2f m, worst %.2f m, energy worst %.3e, gained %d of 12\n",
           mode, variant, 0.5 * (med[5] + med[6]), worst_place, worst_jac, gained);
    return 0;
}

int main(int argc, char **argv) {
    SEA = DATUM + 3660.0;
    GM = G0 * R_STATED * R_STATED;
    OM = 2.0 * M_PI / DAY;
    if (argc == 4 && strcmp(argv[1], "spread") == 0) return g_round_spread(atoi(argv[2]), atoi(argv[3]));
    // G-ORBIT's spread: `./step1_tolerances orbit <variant> <dt>`, on the record's grids, the level field.
    if (argc == 4 && strcmp(argv[1], "orbit") == 0) {
        int v = atoi(argv[2]);
        double dt = atof(argv[3]), dj, nd, pd;
        ORBIT_SHIFT[0] = v * 1.37e-3; ORBIT_SHIFT[1] = v * 0.71e-3; ORBIT_SHIFT[2] = v * 0.53e-3;
        g_orbit(dt, 1, 1, 86400.0, &dj, &nd, &pd);
        printf("orbit variant %2d dt %.2f on the record's grids: Jacobi max |dC/C| %.3e, node %+.5f deg, perigee %+.5f deg\n",
               v, dt, dj, nd, pd);
        return 0;
    }
    double J2 = -OM * OM * SEA * SEA * SEA / (3.0 * GM);
    printf("G*M %.6e, Om %.6e, sea %.0f m, J2 %.4e\n", GM, OM, SEA, J2);

    // The field's own check: radial on the sea's sphere, and the gradient of the potential.
    {
        double r[3] = {SEA * cos(0.7), 0.3 * SEA * sin(0.7), SEA * sin(0.7)}, rr = sqrt(dot(r, r));
        for (int i = 0; i < 3; i++) r[i] *= SEA / rr;
        double a[3]; accel_place(r, 1, a);
        double ar = dot(a, r) / SEA, side[3];
        for (int i = 0; i < 3; i++) side[i] = a[i] - ar * r[i] / SEA;
        double hstep = 10.0, worst = 0;
        for (int i = 0; i < 3; i++) {
            double rp[3] = {r[0], r[1], r[2]}, rm[3] = {r[0], r[1], r[2]};
            rp[i] += hstep; rm[i] -= hstep;
            double g = -(potential(rp, 1) - potential(rm, 1)) / (2 * hstep);
            if (fabs(g - a[i]) > worst) worst = fabs(g - a[i]);
        }
        printf("field check: sideways on the sea's sphere %.2e m/s2; gradient against the field %.2e m/s2\n",
               sqrt(dot(side, side)), worst);
    }

    printf("\n== G-FALL and G-CORIOLIS, 100 m onto the sea's sphere\n");
    for (int li = 0; li < 2; li++) {
        double lat = li ? 45.0 : 0.0, phi = lat * M_PI / 180.0;
        double r[3] = {SEA * cos(phi), 0, SEA * sin(phi)}, a[3];
        accel_place(r, 1, a);
        double h_fall = 100.0, geff = sqrt(dot(a, a)), tc = sqrt(200.0 / geff), ec = (2.0/3.0) * OM * cos(phi) * sqrt(2.0 * 1e6 / geff);
        double tr, er; fall(lat, 1e-4, 0, 1, &tr, &er);
        printf("lat %2.0f: g_eff %.5f; closed form t %.6f s, east %.4f mm; reference (RK4, 0.1 ms) t %.6f s, east %.4f mm\n",
               lat, geff, tc, ec * 1e3, tr, er * 1e3);
        printf("        the closed form's own error: %.1f us, %.4f mm (%.3f %%)\n", (tr - tc) * 1e6, (er - ec) * 1e3, 100 * (er - ec) / ec);
        double gam = 2.0 * GM / (SEA * SEA * SEA), tg = acosh(1.0 / (1.0 - gam * h_fall / geff)) / sqrt(gam);
        printf("        with the pull's gradient (gamma = 2GM/r0^3 = %.4e /s2): t %.6f s; its own error %.2f us\n", gam, tg, (tr - tg) * 1e6);
        double dts[2] = {0.02, 0.01};
        for (int d = 0; d < 2; d++) for (int rd = 0; rd < 2; rd++) {
            double t, e; fall(lat, dts[d], rd, 0, &t, &e);
            printf("        split step dt %.2f %s: t %.6f s (%+.1f us from the reference), east %.4f mm (%+.4f mm)\n",
                   dts[d], rd ? "on the record's grids" : "unrounded            ", t, (t - tr) * 1e6, e * 1e3, (e - er) * 1e3);
        }
    }

    printf("\n== G-ORBIT: perigee 400 km over the sea, e 0.1, 45 deg, 86 400 s, the level field\n");
    {
        double aa = (SEA + 400e3) / 0.9, p = aa * (1 - 0.01), nn = sqrt(GM / (aa * aa * aa)), ci = cos(M_PI / 4);
        double node_c = -1.5 * nn * J2 * pow(SEA / p, 2) * ci * 86400 * 180 / M_PI;
        double peri_c = 0.75 * nn * J2 * pow(SEA / p, 2) * (5 * ci * ci - 1) * 86400 * 180 / M_PI;
        printf("closed forms: node %+.5f deg, perigee %+.5f deg in 86 400 s; period %.1f s\n", node_c, peri_c, 2 * M_PI / nn);
        double runs[3][2] = {{0.02, 0}, {0.02, 1}, {0.01, 0}};
        for (int k = 0; k < 3; k++) {
            double dj, nd, pd; g_orbit(runs[k][0], (int)runs[k][1], 1, 86400.0, &dj, &nd, &pd);
            printf("dt %.2f %s: Jacobi max |dC/C| %.2e; node %+.5f deg (%+.3f %%), perigee %+.5f deg (%+.3f %%)\n",
                   runs[k][0], runs[k][1] ? "on the record's grids" : "unrounded            ", dj, nd, 100 * (nd / node_c - 1), pd, 100 * (pd / peri_c - 1));
        }
        double dj, nd, pd; g_orbit(0.02, 1, 0, 86400.0, &dj, &nd, &pd);
        printf("the pure point mass on the grids (a control: no turn of the plane): Jacobi %.2e, node %+.5f deg, perigee %+.5f deg\n", dj, nd, pd);
        double period = llround(2 * M_PI / nn / 0.02) * 0.02, e1 = place_after(0.02, period), e2 = place_after(0.01, period), e4 = place_after(0.005, period);
        printf("G-STEP, the place after one period against dt/64: %.3f mm at 0.02 s, %.3f mm at 0.01 s, %.3f mm at 0.005 s; ratios %.3f, %.3f\n",
               e1 * 1e3, e2 * 1e3, e4 * 1e3, e1 / e2, e2 / e4);
    }

    printf("\n== the rounding over 16 turns of a 400 km circle at 45 deg (the bias gate)\n");
    {
        double rp = SEA + 400e3, vp = sqrt(GM / rp), i = M_PI / 4, period = 2 * M_PI * sqrt(rp * rp * rp / GM);
        for (int mode = 0; mode < 3; mode++) {
            St s = {{rp, 0, 0}, {0, vp * cos(i), vp * sin(i)}};
            s.v[1] -= OM * s.x[0];
            double push[3] = {0, 0, 0}, c0 = jacobi(&s, 1);
            long n = (long)llround(16 * period / 0.02);
            for (long k = 0; k < n; k++) {
                split_step(&s, 0.02, 1, push);
                if (mode == 1) to_record(&s);
                if (mode == 2) to_record_away(&s);
            }
            const char *names[] = {"unrounded", "half to even", "half away from zero"};
            printf("%-20s: Jacobi after 16 turns %+.3e\n", names[mode], (jacobi(&s, 1) - c0) / fabs(c0));
        }
    }

    printf("\n== G-ROUND: 256 turns of a 400 km circle from 12 starts (the numerics review's starts), the level field\n");
    {
        double rp = SEA + 400e3, vp = sqrt(GM / rp), period = 2 * M_PI * sqrt(rp * rp * rp / GM);
        long n = (long)llround(256 * period / 0.02);
        for (int mode = 1; mode < 3; mode++) {
            double worst_place = 0, worst_jac = 0, med[12];
            for (int ph = 0; ph < 12; ph++) {
                double a0 = 2 * M_PI * ph / 12 + 0.1234 * ph, inc = 0.3 * ph, push[3] = {0, 0, 0};
                St s = {{rp * cos(a0), rp * sin(a0) * cos(inc), rp * sin(a0) * sin(inc)},
                        {-vp * sin(a0), vp * cos(a0) * cos(inc), vp * cos(a0) * sin(inc)}};
                s.v[0] -= -OM * s.x[1]; s.v[1] -= OM * s.x[0];
                St u = s;
                double c0 = jacobi(&s, 1);
                for (long k = 0; k < n; k++) {
                    split_step(&s, 0.02, 1, push);
                    split_step(&u, 0.02, 1, push);
                    if (mode == 1) to_record(&s);
                    else to_record_away(&s);
                }
                double d[3] = {s.x[0] - u.x[0], s.x[1] - u.x[1], s.x[2] - u.x[2]}, dp = sqrt(dot(d, d));
                double dj = fabs(jacobi(&s, 1) - c0) / fabs(c0);
                med[ph] = dp;
                if (dp > worst_place) worst_place = dp;
                if (dj > worst_jac) worst_jac = dj;
            }
            for (int i = 0; i < 12; i++) for (int j = i + 1; j < 12; j++) if (med[j] < med[i]) { double t = med[i]; med[i] = med[j]; med[j] = t; }
            printf("%-20s: the place against the unrounded path, median %.2f m, worst %.2f m; Jacobi worst %.2e\n",
                   mode == 1 ? "half to even" : "half away from zero", 0.5 * (med[5] + med[6]), worst_place, worst_jac);
        }
    }

    printf("\n== G-HOVER: the push equal to the reverse of the effective pull, on the drive grid (1e-6 m/s2)\n");
    {
        double phi = M_PI / 4, h = 100.0, push[3];
        St s = {{(SEA + h) * cos(phi), 0, (SEA + h) * sin(phi)}, {0, 0, 0}};
        double a[3]; accel_place(s.x, 1, a);
        for (int i = 0; i < 3; i++) push[i] = -rint(a[i] / 1e-6) * 1e-6;
        double r0 = sqrt(dot(s.x, s.x)), worst = 0, x0[3] = {s.x[0], s.x[1], s.x[2]};
        for (long k = 1; k <= 3000; k++) {
            split_step(&s, 0.02, 1, push); to_record(&s);
            double d[3] = {s.x[0] - x0[0], s.x[1] - x0[1], s.x[2] - x0[2]}, dd = sqrt(dot(d, d));
            if (dd > worst) worst = dd;
        }
        printf("after 60 s: height change %.4f mm; the largest move from the start %.4f mm\n", (sqrt(dot(s.x, s.x)) - r0) * 1e3, worst * 1e3);
        printf("the bound from the drive grid alone: 0.5 * (sqrt(3)/2 * 1e-6) * 60^2 = %.4f mm\n", 0.5 * sqrt(3) / 2 * 1e-6 * 3600 * 1e3);
    }
    return 0;
}

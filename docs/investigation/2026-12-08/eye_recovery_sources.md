# The eye's recovery after a bright view: research (2026-12-08)

The owner's ruling: "Research the recovery". Read-only research: no code was changed, built or run. It builds on
`docs/investigation/2026-12-01/eye_adaptation_sources.md` (the 12-01 study) and does not repeat it. The numbers come from a
small script that evaluates the published formulas (`scratchpad/eye_recovery/{calc,path}.py`). Each source is tagged:
**[src]** read in the paper; **[abstract]** only the abstract read (PubMed, Crossref or the publisher's page);
**[restated]** taken from a later paper that restates it; **[unverified]** from memory.

## 0. The case and the answer in brief

**The case.** The view's log-average is about 5 000 cd/m². A snow ridge fills half the view for 0.5 s, which raises the
log-average about 2.2× (1.14 stops). It then falls back. Today's law (one exponential, τ = 0.1 s in daylight) moves the
exposure as follows. By the time the ridge leaves, the exposure is 1.13 stops down. After the ridge leaves, 0.52 stop of
that dip remains at +0.1 s, 0.22 at +0.2 s and 0.08 at +0.3 s. That recovery is the light-up the owner saw.

1. **No published photopic law makes this recovery slow.** Every fast process measured in daylight completes within
   0.01–0.3 s in both directions: sensitivity is at the new Weber level 100–200 ms after a moderate decrement (Poot et al.
   1997); the multiplicative gain changes in ~50 ms when the light rises and over 200 ms when it falls (Hayhoe et al.
   1987); the cone model takes ~50 ms rising and 70–95 ms falling (van Hateren 2006). Where they differ by direction, it
   is by a factor of about 2–4, and the sources disagree on which direction is slower. The large asymmetries (pigment
   regeneration in minutes, rod dark adaptation in tens of minutes) need long or very bright exposures. A 0.5 s
   exposure moves the cone pigment by about 0.3 %.
2. **What the published models do change for this case is how much of the gain is fast.** Today: 100 % (Durand & Dorsey
   2000; Krawczyk 2005). Snippe, Poot & van Hateren 2000, fitted to this very regime: **half** of the log-gain (the fast
   loop's steady state is a square root), the rest in a loop "considerably larger than 1 s"; Reeves et al. 1998 measured
   that half still in place 0.2–1.6 s after a field went off. Irawan et al. 2005: only 1–8 % at 1 000–11 000 cd/m². A
   0.5 s exposure moves only the fast share, so both the dip and the light-up shrink by the slow share.
3. **The pupil is small and slow here.** It carries 7–33 % of a 2.2× step at 1 000–10 000 cd/m². Its latency is about
   0.15 s and its time constant about 1 s, and it dilates about 3× slower than it constricts. If the neural gain adapts
   to the light that reaches the retina, the pupil cancels out of the steady state.
4. **The cause is spatial (a reading only, B334).** Cones adapt "strictly localized" (van Hateren 2006). The steady
   adapting pool measured by Vangorp et al. 2015 has σ 0.08–0.43°. In the eye, a ridge that covers half the view never
   dims the other half. A whole-view exposure must either dim it or lag behind. No speed law removes that.

## 1. Sources

### 1.1 Poot, Snippe & van Hateren 1997, "Dynamics of adaptation at high luminances: adaptation is faster after luminance decrements than after luminance increments", JOSA A 14(9) 2499–2508 [abstract]
- **Claim:** "at high photopic luminances the situation is exactly opposite" to the familiar slow dark adaptation.
  "Light adaptation is nearly complete within 100 ms after luminance decrements but takes much longer after luminance
  increments."
- **Pulses:** after equally visible pulses or steps, detectability is "initially the same but recovers much faster for
  pulses than for increment steps". The initial threshold rise is caused by the temporal contrast of the step itself.
- **Conditions,** from the publisher's abstract page (table captions; not read in full): adaptation levels of 700, 3 220,
  5 600 and 6 300 Td, and pulse durations of 7.5–500 ms.
- **Holds for:** high photopic, foveal, small test flashes, steps of 4–16×, and pulses up to 0.5 s. This is the owner's
  regime.

### 1.2 Snippe, Poot & van Hateren 2000, "A temporal model for early vision that explains detection thresholds for light pulses on flickering backgrounds", Visual Neuroscience 17, 449–462 [src]
- **Model.** Divisive light adaptation is two feedback loops.
  - **The fast loop:** the input in Td is divided by a low-pass of the output, with **τ₁ = 10 ms**. Its steady state is
    **y = √x**. A 250 ms loop was tried and failed: "a faster adaptation appears necessary".
  - **The slow loop:** an exponential feedback nonlinearity, k = 2.6, with a nearly logarithmic steady state (eq. 2:
    kz + ln z = ln y). Its time constant τ₂ is **not specified**: "considerably larger than 1 s", "many seconds".
  - **After the divisive stages:** an arctan saturation NL1, a fractional high-pass for the subtractive adaptation
    (exponent 0.6), an asymmetric saturation NL2 (k₁ 1.3, k₂ 0.8) and a contrast gain control.
  - Fitted at 1 500–13 500 Td around 7 500 Td.
- **Restating Poot 1997:**
  - After 4× increments, thresholds stay "substantially elevated … 250–800 ms after the background step".
  - 100–200 ms after a 4× decrement they are "nearly identical to the steady-state Weber level".
  - Only 16× decrements leave a lasting elevation.
- **Why decrements look fast** (the model's own explanation). The slow divisive signal is still too high after a
  decrement, but the release of NL1's saturation almost exactly compensates for it at threshold. **So the gain itself is
  not complete in 100 ms. Only the threshold is.** This reconciles Poot with Hayhoe (§1.3).
- **Reeves, Wu & Schirillo 1998** (Vision Res 38, 691) [restated]: 0.2–1.6 s after a photopic field goes off, thresholds
  are independent of the delay and **∝ √(adapting illuminance) over ~10–10 000 Td**. In other words, the fast half of the
  log-gain has left, and the slow half remains for at least 1.6 s.

### 1.3 Hayhoe, Benimoff & Hood 1987, Vision Res 27, 1981–1996; Hayhoe, Levin & Koshel 1992, Vision Res 32, 323–333 [abstract]
- **1987** (foveal cones): the multiplicative change happens "within about 50 msec" of field onset. The subtractive change
  is mostly fast but "takes several sec to complete". "At the offset of the field, the multiplicative process takes over
  200 msec to recover … a consequence of receptoral persistence."
- **1992** (low to mid photopic): there is no subtractive change for several hundred ms after onset, then the process
  takes **10–15 s** to reach steady state.
- **Note on today's law.** Durand & Dorsey's τ_C = 0.1 s is cited to Adelson 1982 and Hayhoe 1987 for *light*
  adaptation (12-01 study §2.4). Hayhoe's own abstract gives the *offset* as more than twice as slow. So today's use of
  0.1 s for falling light lies outside what its cited source states.

### 1.4 van Hateren 2006, "Encoding of high dynamic range video with a model of human cones", ACM TOG 25(4), 1380–1399 [src]; van Hateren & Snippe 2007, JOV 7(4):1 [abstract]
- **The cone model** (van Hateren 2005, validated at about 0.5–2 000 Td): τ_R 3.4 ms, τ_E 8.7 ms, τ_C 3 ms, τ_m 4 ms,
  τ_is 90 ms; c_β 2.8·10⁻³ ms⁻¹, k_β 1.6·10⁻⁴ ms⁻¹ Td⁻¹. The integration time **τ_X = 1/β** follows the current light:
  about 300 ms at 1 Td and 6 ms at 1 000 Td.
- **The model's own asymmetry.** On a scene cut, a bright scene replaces a dark one in about 50 ms, and a dark scene
  replaces a bright one in 70–95 ms. A dark pixel has a small β, so its τ_X is large.
- **Locality.** The cones "both transduce the light and adapt to it, strictly localized".
- **Pupil.** It is "relatively slow (with a time constant in the order of a second)". In daylight it gives no more than
  "a factor of two or three" in retinal illuminance (Westheimer 1986).
- **Bleaching.** It matters above "several thousand troland" and regenerates with "a time constant in the order of a
  minute". The author's suggestion of "a few seconds … as a compromise between realism and perceptibility" for video is an
  artistic reading, **not a law**.
- **2007:** the model is extended from 1 Td to full bleach with pigment bleaching (constants not read).

### 1.5 Irawan, Ferwerda & Marschner 2005, "Perceptually based tone mapping of high dynamic range image streams", EGSR 2005, 231–242 [src]
- **Four mechanisms:** pupil (omitted "because of its relatively small effect"), pigment bleaching, slow neural and fast
  neural; σ(L_a) = σ_b·σ_c·σ_n.
- **Pigment.** σ_b = 1/p, p(L) = I₀/(I₀+L), with **I₀ ≈ 10⁴ cd/m²** [their attribution to Hood & Finkelstein 1986].
  Its time course is eq. 14: p = p(L_a) + (p₀ − p(L_a))·e^(−t/(t₀·p(L_a))), with **t₀ = 110 s for cones and 400 s for
  rods** (Alpern; Hollins & Alpern 1973). Bleaching is faster than regeneration.
- **Fast neural.** It is "symmetric", with t₀ = **0.08 s for cones and 0.15 s for rods** (after Pattanaik 2000).
- **Slow neural.** Its constants were "determined … by matching the model to published dark adaptation data [Haig 1941]".
  **The value is not stated in the paper.**
- **How the gain is split.** "Half of the remaining adaptation" is assigned to each neural mechanism, which is the
  authors' own assumption. Eqs. 10–11 for cones:
  - log σ_n = 2.027 L^0.6406/(L^0.6406 + 5.859^0.6406) + 0.01711
  - log σ_c = 1.929 L^0.8471/(L^0.8471 + 1048^0.8471) + 0.0182
- **Shares at 1 000–11 000 cd/m²** (evaluated with the script): the fast neural term is saturated and carries **1–8 %**
  of a step; the slow neural term carries 24–75 %; the pigment carries 17–74 %.
- **The adapting luminance** is "the arithmetic mean of the foveal image", i.e. Ward's image of 1° pixels: the whole view,
  unweighted.
- **Partial adaptation during fixations:** t_f = 1/3 s.

### 1.6 The pigment for a 0.5 s exposure
- **Eq. 14 at I₀ = 10⁴ cd/m²:** a 0.5 s step from 5 000 to 11 000 cd/m² changes p by −0.0018. That is 0.27 % of the gain
  (0.004 stop). **The pigment plays no part in the case.**
- **Mahroo & Lamb 2004,** J Physiol 554, 417–437 [abstract]: cone pigment regeneration is *rate-limited*. The initial
  rate after a total bleach is about 50 % of the pigment per minute, half-maximal at about 20 % residual pigment, and
  recovery takes about 4 min.
- **Two models disagree on the half-bleach level.** Pattanaik 2000's B_cone = 2·10⁶/(2·10⁶+A) (12-01 study §2.5) puts it
  about 200× higher than Irawan's, so it gives no cone bleaching in daylight. Van Hateren's "several thousand troland"
  supports Irawan's order of magnitude.

### 1.7 The pupil: Pamplona, Oliveira & Baranoski 2009, ACM TOG 28(4), article 106 [the model read in Pamplona's 2008 UFRGS thesis, src; the TOG paper not read]
- **Model.** Longtin & Milton's delay-differential equation, fitted to Moon & Spencer:
  dM/dD·dD/dt + 2.3026·atanh((D−4.9)/3) = 5.2 − 0.45·ln(φ(t−τ)/φ̄), with φ̄ = 4.8118·10⁻¹⁰ lm.
- **Latency.** Link & Stark 1988 [restated]: τ = 253 − 14 ln L_fL + 70R − 29R ln L_fL ms. That gives **140–160 ms** at
  2 200–11 000 cd/m².
- **Direction.** "Constriction velocity is approximately 3× faster than (re)dilation velocity (Ellis 1981; Bergamin et al.
  1998)". The model applies this as a time step of dt/S for constriction and dt/(3S) for dilation. S is an individual
  constant given **no value**.
- **Ellis 1981's regressions,** as transcribed in the thesis (BJO 65, 754 [abstract]), have an ambiguous intensity unit
  and are not used.
- **Steady share of a 2.2× step** (the script):

  | Luminance (cd/m²) | Moon & Spencer 1944: D (mm) / share | de Groot & Gebhard 1952: D (mm) / share |
  |---|---|---|
  | 1 000 | 2.40 / 12 % | 2.39 / 28 % |
  | 5 000 | 2.20 / 8 % | 1.90 / 32 % |
  | 10 000 | 2.14 / 7 % | 1.70 / 33 % |

  From 100 to 10 000 cd/m² the pupil area changes 1.9× (Moon & Spencer) or 3.5× (de Groot & Gebhard), against the light's
  100×. The two steady laws disagree by a factor of 4 at these luminances.

### 1.8 The classical recovery studies: located, not read in full
**Crawford 1947** (Proc R Soc B 134, 283–302) [abstract via Crossref]: the threshold "begins to rise 0·1 sec. before" the
conditioning stimulus, and recovery after brief conditioning stimuli was measured under many conditions; the abstract has
no numbers (Pattanaik's 80/150 ms are a fit to Crawford). **Baker 1949** (JOSA 39, 172) and **Baker 1963** (JOSA 53, 98,
"Initial stages of dark and light adaptation") were located only; **Baker 1953** (JOSA 43) is listed as showing a very
rapid first drop after darkness [unverified]. **Hood & Finkelstein 1986** (Handbook ch. 5) was not reachable.

### 1.9 Reading only (B334): which field drives adaptation

| Source | Adapting field | Status |
|---|---|---|
| Durand & Dorsey 2000 | centre-weighted (Nikon: 75 % in the central 12 mm), "generally used" | 12-01 study |
| Pattanaik 2000 | 1° foveal weighting (tunnel), or white/5 | 12-01 study |
| Irawan 2005 | arithmetic mean of the 1°-pixel image (whole view), plus partial local adaptation per fixation (1/3 s) | [src] |
| van Hateren 2006 | each cone adapts locally; global curve by choice | [src] |
| Vangorp, Myszkowski, Graf & Mantiuk 2015, "A model of local adaptation", ACM TOG 34(6) | steady pool: Gaussian mixture σ 0.428° + 0.0824° (best model), or one σ 0.131°; "the eye cannot adapt to small highlights"; time course not modelled | [src] |

No source states a whole-view or a centre weighting as a law of the eye. The physiology is local (≲ 1°). A global
exposure is a display convention in every one of these papers. Nothing here changes B334's target.

## 2. The sources for this case in one table

| Process (photopic) | Rising light | Falling light | Share of a 2.2× step at ~5 000 cd/m² | Moved by a 0.5 s exposure? |
|---|---|---|---|---|
| Cone transduction (van Hateren 2006) | ~50 ms | 70–95 ms | inside the fast loop | yes |
| Fast divisive loop (Snippe 2000) | τ₁ 10 ms (state² exponential, 5 ms) | same | ½ of the log-gain (√ steady state) | yes |
| Multiplicative gain (Hayhoe 1987) | ~50 ms | > 200 ms | not stated | yes |
| Slow divisive loop (Snippe 2000; Reeves 1998) | ≫ 1 s | ≫ 1 s (> 1.6 s) | ½ of the log-gain | 2–27 % of it (τ₂ 30–1.6 s) |
| Subtractive (Hayhoe 1992) | 10–15 s to steady | not stated | not a gain (threshold) | little |
| Pigment, cones (Irawan; Mahroo & Lamb) | t₀·p ≈ 70 s | 110 s (rate-limited, ~4 min) | 54 % of Irawan's σ (slope 0.33 of 0.62; I₀ 10⁴) | 0.3 % |
| Pupil (Pamplona; Link & Stark; van Hateren) | latency ~0.15 s, then ~1 s | about 3× slower | 7–33 % of retinal light; cancels in steady state | barely |

## 3. THE LAW TO BENCH

**The form: Snippe, Poot & van Hateren 2000's two divisive loops, applied to B334's adapting luminance.** It is the one
published model fitted to this exact regime: high photopic light, increments and decrements, and pulses of 7.5–500 ms
(Poot 1997). An independent measurement supports its split of the gain (Reeves 1998: the √ law across 10–10 000 Td).

- **What stays.** The target x(t) is unchanged: the whole view's log-average true luminance (B334). The steady law d(L_a)
  and gain() are unchanged.
- **The fast state F(t)** is the first loop as published: z′ = (x/z − z)/τ₁, with **τ₁ = 10 ms** (Snippe 2000). Written
  as F = z², the loop is exactly F′ = 2(x − F)/τ₁. That is an exact exponential of the linear luminance toward x with a
  time constant of **τ₁/2 = 5 ms** in both directions. In stops, falling light is slightly slower, as in today's filter:
  95 % takes 13 ms rising and 17 ms falling for a 2.2× step.
- **The slow state S(t)** is the second loop: a low-pass of time constant **τ₂** in its feedback path, steady at x. As a
  small-signal form, it is an exact exponential of S toward x at τ₂. Its published exponential feedback (k = 2.6) can be
  run as stated, in Td through the pupil law, as a check.
- **The adapting luminance** fed to gain() becomes **L_a(t) = √(F·S)**. The first loop's square-root steady state is
  exactly half of the log-gain, and the slow loop removes the rest. In steady state F = S = x, so **every still picture,
  capture and frozen reference is unchanged**. Only transients differ.
- **What it replaces in adapt().** The single state and its τ(target) = σ·0.4 + (1−σ)·0.1 s are replaced by the pair
  (F, S), each stepped exactly over dt. Durand & Dorsey's rod term stays where the cones' model does not hold (below about
  10 Td, roughly 1 cd/m²). The hand-over between the two is open (§4).
- **The constant no source states: τ₂.** Its published bounds: more than 1.6 s (Reeves 1998); "considerably larger than
  1 s" (Snippe 2000: unmodulated at 0.4 Hz); a different, subtractive process reaches steady state in 10–15 s (Hayhoe
  1992). **For this case the prediction barely depends on τ₂.** The bench runs τ₂ at 1.6 s, 5 s and 30 s and reports all
  three. Shipping the law would need τ₂ bound by a published measurement first; the bench ships nothing.

**What it predicts for the ridge.** Exposure in stops from the steady exposure at 5 000 cd/m² (the script; C∞'s drift of
≤ 0.03 stop over this range is ignored):

| t (s) | today (τ 0.1 s) | two loops, τ₂ 1.6 s | τ₂ 5 s | τ₂ 30 s |
|---|---|---|---|---|
| 0.015 (ridge in) | −0.22 | −0.56 | −0.55 | −0.55 |
| 0.1 | −0.81 | −0.62 | −0.59 | −0.57 |
| 0.5 (ridge leaves) | −1.13 | −0.77 | −0.65 | −0.58 |
| 0.515 | −1.02 | −0.24 | −0.12 | −0.06 |
| 0.6 | −0.52 | −0.19 | −0.08 | −0.01 |
| 0.8 | −0.08 | −0.17 | −0.07 | −0.01 |
| 2.5 | 0.00 | −0.06 | −0.05 | −0.01 |

- **Its path.** When the ridge enters, the exposure steps down by half the step (0.55 stop) within about 15 ms. During the
  ridge it drifts a further 0.03–0.2 stop. When the ridge leaves, it steps back up by about 0.5 stop within about 15 ms.
  The slow remainder (0.01–0.19 stop) returns over τ₂, which is seconds and below the eye's notice.
- **Against today's.** The light-up is **about half as large and is no longer a 0.3 s glow**. Its fast part coincides
  with the ridge's own exit. At that moment Poot 1997 finds sensitivity lowered by the step's own temporal contrast. Whether
  that masks the step is for the bench to show; it is not a stated law.
- **The bench rows:** today's law (the control); the two loops at the three τ₂ values; and, as a reading, Irawan's
  decomposition with its slow neural τ left open (a dip of ≤ 0.2 stop, resting on the authors' assumed half split and on
  Haig's rod data).
- **Outside the case (the price).** A sustained change no longer settles in 0.5 s (B335's approved look). In a dive from
  5 000 to 330 cd/m², half of the 3.9 stops is immediate and the rest lingers for τ₂: the view stands 1.9 stops short at
  0.05 s, 1.2 at 2 s and 0.35 at 5 s (τ₂ 1.6 s), or 1.7 at 2 s and 0.8 at 10 s (τ₂ 5 s). This is the published
  entering-a-dim-room effect, and it changes an approved look; the owner rules on it from renders.

## 4. What remains uncertain

1. **τ₂ has no published value**, only bounds. The case is insensitive to it; dives, caves and leaving a snow field are
   not.
2. **The fast/slow split is model-dependent.** It is ½ in log in Snippe 2000 (with Reeves 1998 as data) and 1–8 % fast in
   Irawan 2005 (an assumption of the authors). The sources agree only that daylight adaptation is **not** all fast.
3. **Gain versus threshold.** Poot's "decrements faster" concerns thresholds. Reading it as a gain needs Snippe's model,
   and mapping the eye's divisive gain onto one display exposure is the same interpretive step B334 takes with Durand &
   Dorsey.
4. **Calibration range.** Snippe's model was fitted at 1 500–13 500 Td. The case is at about 19 000 Td (5 000 cd/m²
   through a 2.2 mm pupil) to 36 000 Td (the snow), where cone bleaching starts. Bleaching would add a third share in
   minutes, and the two pigment laws disagree 200× on where it starts. The joining with the rods' range below ~10 Td is
   not published in this form.
5. **The pupil laws disagree 4× on its share** (Moon & Spencer against de Groot & Gebhard), and Pamplona's speed constant S
   has no value. The pupil is left out of the law; its steady effect cancels.
6. **The fast step remains a whole-picture step.** No published global law removes it, because its cause is that
   adaptation is local (§1.9). B27's flight gate may read a 0.5-stop global step as a pop, even though it coincides with
   the scene's own change.
7. **Not read in full** (the [abstract] and "located" rows of §5), Poot 1997 above all: its fitted recovery curves
   (Table 1) are the measurement that could bind the increment side.

## 5. Where each source was read

| Source | URL / identifier | Status |
|---|---|---|
| Poot, Snippe & van Hateren 1997 | https://doi.org/10.1364/JOSAA.14.002499 (PMID 9291617) | [abstract] |
| Snippe, Poot & van Hateren 2000 | https://pure.rug.nl/ws/files/3118722/2000VisNeurosciSnippe.pdf | [src] |
| Reeves, Wu & Schirillo 1998, Vision Res 38, 691–703 | via Snippe 2000 | [restated] |
| Hayhoe, Benimoff & Hood 1987; Hayhoe, Levin & Koshel 1992 | PMID 3447351; PMID 1574848 | [abstract] |
| van Hateren 2006, ACM TOG 25(4) | https://pure.rug.nl/ws/files/2867050/2006ACMTransGraphvHateren.pdf | [src] |
| van Hateren & Snippe 2007, JOV 7(4):1 | https://doi.org/10.1167/7.4.1 (PMID 17461685) | [abstract] |
| Irawan, Ferwerda & Marschner 2005 | https://www.cs.cornell.edu/~srm/publications/EGSR05-hdr.pdf | [src] |
| Pamplona 2008 thesis (the model of Pamplona, Oliveira & Baranoski 2009) | https://lume.ufrgs.br/bitstream/handle/10183/15309/000677246.pdf | [src] |
| Moon & Spencer 1944; de Groot & Gebhard 1952; Link & Stark 1988; Ellis 1981 | via the Pamplona thesis; Ellis PMID 7326222 | [restated] / [abstract] |
| Mahroo & Lamb 2004, J Physiol 554 | PMID 14594984 | [abstract] |
| Crawford 1947, Proc R Soc B 134 | https://doi.org/10.1098/rspb.1947.0015 | [abstract] |
| Vangorp et al. 2015, ACM TOG 34(6) | https://www.cl.cam.ac.uk/~rkm38/pdfs/vangorp2015local_adapt.pdf | [src] |
| Baker 1949 (JOSA 39, 172), 1963 (JOSA 53, 98) | Crossref records | located only |

## 6. τ₂ AT SOURCE (2026-12-08, B369)

The owner's ruling: "Research τ₂, then adopt". Read-only research again; "our fit" and "our check" are small scripts
(`scratchpad/tau2_scripts/{baker_fit,price,loop2}.py`). Tags as at the top, plus **[tables]**: the publisher's abstract page
shows the paper's data tables in full, its text unread.

**What a measurement must give.** The bench's slow state S follows the view as an exact exponential at τ₂, so a measured
e-folding time of the slow phase binds τ₂ directly. In Snippe 2000's loop τ₂ is instead the low-pass inside the feedback
(z = y·e^(−k·u), τ₂·u′ = z − u). Linearised, that loop settles at τ₂/(1 + k·z₀), with z₀ = 1.30–1.69 over 1 500–19 000 Td;
our check, stepping a 2.2× step through the loop, gives τ₂/5.1–6.3. Snippe's filter constant is thus about five times the
e-folding a measurement shows. A measured e-folding entered as Snippe's filter constant would settle five times too slowly.

### 6.1 The sources
- **Reeves, Wu & Schirillo 1998, "The effect of photon noise on the detection of white flashes", Vision Res 38, 691–703
  [abstract, PMID 9604100].** White foveal flashes after a white field goes off (~10–10 000 Td per Snippe). Thresholds "drop
  abruptly within 0.2 sec" by ∝ √I, then are "stable out to 1.6 sec for 200 msec tests, or recover only slightly for 20 msec
  tests". No form fitted; the authors reject gains that "recover exponentially in the dark" and read the drop as lost photon
  noise, "leaving visual responsivity virtually unaltered". **Mapping:** a bound — either reading leaves the slow stage
  unmoved for ~1.4 s, so τ₂ ≫ 1.4 s. (§1.2's reading is Snippe's; Reeves's own is that no gain recovers at all.)
- **Hayhoe, Benimoff & Hood 1987, Vision Res 27, 1981–1996 [abstract, PMID 3447351; restated by Hood, Graham, von Wiegand
  & Chase 1997, Vision Res 37, 1177–1191, src].** Foveal cones, probe flashes at a field's onset and offset. The
  multiplicative gain is "complete within 25–50 msec" at onset and takes "well over 200 msec" at offset; the subtractive
  change is mostly fast but "takes several sec to complete". **Mapping:** here no gain stage is slow; the slow stage
  subtracts (the model dependence of §4 item 2).
- **Hayhoe, Levin & Koshel 1992, "Subtractive processes in light adaptation", Vision Res 32, 323–333 [abstract, PMID
  1574848; the publisher refused the text, 403].** Background steps, "low to mid photopic" (levels and fitted form not in the
  abstract). No subtractive change for several hundred ms, then "10–15 sec to reach steady state". **Mapping:** the only
  achromatic STEP followed past 1.6 s. If "steady" is 3–5 e-foldings, the e-folding is ~2–5 s (our inference, not their
  number), below the case's ~19 000 Td.
- **Snippe, Poot & van Hateren 2000 [src], read again.** "We do not specify the exact value of the time constant t2";
  "considerably larger than 1 s"; "slow (many seconds)". Their support is photoreceptor adaptation in other species (Baylor
  & Hodgkin 1974; Laughlin & Hardie 1978; Normann & Perlman 1979 — turtle cones settle "after about 2–3 min" of background,
  J Physiol 286, 491 [abstract]; Valeton & van Norren 1983), none human psychophysics. Their threshold recovery after
  increments is carried by the subtractive fractional high-pass (q = 0.6) while the slow loop stays frozen.
- **Poot, Snippe & van Hateren 1997, JOSA A 14, 2499–2508 [tables].** The equation's text is not visible, but the four tables
  fix its form: Δ = k·C^γ·t^(−α), with Δ = T/T_ss − 1, C the step's contrast (3 for 4×), t the delay in s; k 0.33–0.36,
  γ 0.57–0.59, α 0.40–0.46. It reproduces Table 4's predictions (13, 4.4, 50, 17) to rounding, and Table 3's 250 ms
  thresholds after a 700 → 5 600 Td step (1.9–2.9× steady) for two observers of three. Fitted at ~0.06–0.8 s, 700–6 300 Td.
  **Mapping:** a power law has no time constant (its local e-folding is t/α: 1.2 s at 0.5 s). In Snippe 2000 this decay is
  the subtractive stage, so τ₂ is not bound by it.
- **Baker 1949, "The course of foveal light adaptation measured by the threshold intensity increment", JOSA 39, 172–179
  [tables, https://opg.optica.org/josa/abstract.cfm?uri=josa-39-2-172].** Increment thresholds 3–5 s to ~920 s after a field
  comes on to a dark-adapted eye, through an artificial pupil (0.856 mm²: no pupil effect). Fields of 5–5 000 "photons" (the
  troland's old name; the headings' 0.58–580 mL convert to 1.6–1 580 Td, so the page's two units disagree by ~3×). After the
  fast loss at onset the threshold falls 0.2–0.6 log unit to a minimum at 1–3 min; at 5 000 it then rises 0.17–0.23 log over
  15 min. Baker fits no constant. **Our fit**, log T = c + b·e^(−t/τ) on the falling limb (t ≤ 110 s and ≤ 230 s; rms
  0.006–0.03 log), in the table. **Mapping:** the falling limb is the slow phase after the fast one, achromatic, pupil-free:
  τ₂'s kind (by Snippe, NL1's saturation relieved as the slow loop catches up; by Hayhoe, the slow subtraction). No trend with
  level, and the 5–50 Td rows rule out bleaching. **Caveats:** a step from DARK, not a daylight step; the fit is ours.

  | Observer | 5 | 50 | 500 | 5 000 "photons" |
  |---|---|---|---|---|
  | D.Y. | 22–23 s | 13–17 s | 18 s | 21–24 s |
  | A.B. | 24–25 s | 12–14 s | 29–31 s | 43–57 s |

- **Rinner & Gegenfurtner 2000, "Time course of chromatic adaptation for color appearance and discrimination", Vision Res
  40, 1813–1826 [src, https://www.allpsych.uni-giessen.de/karl/pdf/30.cadap.pdf].** Isoluminant red–green and blue–yellow
  steps of a large field (a CRT plus a 45×64° wall) at 26.0 cd/m² (~200 Td through de Groot & Gebhard's 3.2 mm pupil, our
  estimate); thresholds and achromatic matches 25 ms–121 s after the step. **Slow phase:** a first-order exponential over
  1–121 s ("an almost perfect model"), half-life 18.4 ± 1.8 s (discrimination) and 19.6 ± 0.8 s (appearance), individuals
  15–25 s, the same in every colour direction: τ 26.5 and 28.3 s. **Fast phase:** half-life 40–70 ms, "about 50 % of total
  adaptational effects on discrimination"; appearance adds an instantaneous step (≤ 25 ms, ~60 %). **Mapping:** the only
  PUBLISHED fitted constant of a slow photopic stage after a step on a light-adapted eye, with the two loops' structure (half
  fast, half slow). But the quantity is the percentage of adaptation, not a luminance, and the stage is chromatic, placed
  after the cones ("retino-geniculate or an early cortical level"). Using it for a luminance step assumes the same slow stage
  serves the luminance channel.
- **Fairchild & Reniff 1995, JOSA A 12, 824–833 [abstract, PMID 7730950; restated by Rinner 2000].** Achromatic matching
  through six chromaticity changes at constant luminance: two exponentials, "a few seconds" (Rinner: τ ~1 s) and
  "approximately 1 min" (Rinner: half-life ~30 s); 90 % complete at ~60 s. Chromatic.
- **Against a slow luminance gain at the retina's output [all abstract].** Yeh, Lee & Kremers 1996 (Vision Res 36, 913):
  macaque MC/PC ganglion cells adapt to a luminance change "largely complete within 100 msec or less" (seconds to tens of
  seconds only after chromatic changes). Lee, Dacey, Smith & Pokorny 2003 (JOV 3(7):5): horizontal-cell gain controls done in
  ~10–20 ms at 1 000 Td. Kilpeläinen, Nurminen & Donner 2011 (PLoS ONE 6:e17200): after 7× steps between 185 and 1 295 Td,
  the effect on perceived contrast is gone within 400 ms. Pokorny, Sun & Smith 2003 (JOV 3(6):3): 8 % steps at 163 Td,
  thresholds back within 100 ms.
- **No time constant [abstract].** Stockman et al. 2006 (JOV 6(11):5): steady state only ("at high light levels, visual
  sensitivity is maintained mainly by photopigment bleaching"). Graham & Hood 1992, Wilson 1997, Hood 1998: models on Hayhoe
  1987's three processes. Baker 1963: the onset overshoot, no numbers. Geisler 1981: only 500 ms after extinction. van
  Hateren & Snippe 2007: bleaching. Not reachable: Hood & Finkelstein 1986, Geisler 1978.

### 6.2 What the sources agree on
1. **For luminance, the gain at the retina's output is fast** (≤ 100 ms: Hayhoe 1987, Yeh 1996, Lee 2003).
2. **A slow photopic stage follows in human psychophysics**, and every source that tracks it past 1.6 s puts it at seconds
   to tens of seconds: Hayhoe 1992 (achromatic steps, low–mid photopic) steady in 10–15 s; Baker 1949 (from dark) e-folding
   12–57 s, median ~22 s (our fit); Rinner & Gegenfurtner 2000 (chromatic steps) half-life 18–20 s, τ 26–28 s; Fairchild &
   Reniff 1995 (chromatic) half-life ~30 s.
3. **They disagree by 5–10×**: Hayhoe's achromatic steps (inferred 2–5 s) are faster than Baker's and Rinner's. None settles
   whether the stage divides (Snippe) or subtracts (Hayhoe).

### THE VALUE
**No source measures τ₂ for the case**: the e-folding of the slow half of the log-gain after an achromatic 2–15× step at
100–10 000 Td. **The tightest published bounds:** τ₂ > ~1.6 s (Reeves 1998: no recovery 0.2–1.6 s at 10–10 000 Td);
"considerably larger than 1 s" (Snippe 2000); and, if Hayhoe 1992's slow process is this stage and exponential, its
"10–15 sec to reach steady state" puts the e-folding at ~2–5 s (inference, abstract only).

**The nearest measured constant** is the only published fitted exponential of a slow photopic stage after a step: Rinner &
Gegenfurtner 2000's half-life 19.6 s (appearance), applied as stated **τ₂ = 19.6 s / ln 2 = 28 s** (discrimination: 26.5 s).
It holds for isoluminant chromatic steps on a light-adapted eye at 26 cd/m² (~200 Td), over 1–121 s. Baker's achromatic
tables agree in order (median ~22 s); Hayhoe 1992's abstract (2–5 s inferred) does not.

**Its effect** (our check). The ridge case is §3's τ₂ 30 s column: −0.58 stop at the ridge's exit, a 0.06 stop light-up. The
price outside it: a dive from 5 000 to 330 cd/m² stays 1.9 stops dark at 2 s, 1.7 at 10 s, 1.3 at 30 s and 0.7 at 60 s; the
climb back is 1.5 stops bright at 2 s, 0.8 at 10 s and 0.3 at 30 s.

**For the owner, two ways:** (1) adopt 28 s, marked as a chromatic calibration applied to luminance; or (2) first read Hayhoe,
Levin & Koshel 1992 in full (paywalled), the one achromatic step followed past 1.6 s — a fitted constant there would bind the
achromatic case and may be 5–10× shorter.

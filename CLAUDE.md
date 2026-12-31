# Voxeldust — Greenfield Rebuild (transfer-first)

Multiplayer voxel planet MMO — "Star Citizen meets Minecraft". Spherical voxel planets,
player-built ships you walk inside while flying, Newtonian physics, distributed shard
architecture. **This worktree is the approved total-greenfield rebuild** (June 2026);
since 2026-09-07 `main` IS this tree (fast-forwarded from the `warp` worktree at Step 25); since 2026-10-14 `main` is fast-forwarded from the `game` worktree and THE WORK CONTINUES IN THE MAIN CHECKOUT (dev-cluster slot 52); the old code lives on `ecs-system` as reference/spec ONLY.

## THE binding specs — read before designing anything

- `docs/design/PLAN.md` — the approved plan: context, 6 hard rules, unified architecture, P0–P11 roadmap.
- `docs/design/*.md` — the hardened subsystem designs (connection_plane, transfer_protocol,
  test_harness, identity_persistence, generic_transfer, sealed_shards, coverage_e2e).
- `docs/design/integration.json` — 19 binding cross-design conflict resolutions + glossary.
- `docs/design/owner_decisions_*.md` — ★ THE BINDING RULINGS, and **the NEWEST FILE WINS**. Read the
  newest one BEFORE relaying any plan or design content: these are later than every design doc, and a plan
  agreeing with itself proves nothing. Newest first:
  - `owner_decisions_2026-12-11_physics.md` — ★ THE PHYSICS (2026-12-11; for the physics this file wins; between it
    and a B-ruling the later date wins). PH0 LAW BASED ONLY, no leak between realms, the planet realm first, an earlier
    plan is not fixed. ★★ PH1 THE GENERIC RULE (owner: "Same goes for the player, same goes for planets. This is generic
    rule"): THE REALM THAT CONTAINS A THING CALCULATES ITS MOTION — the thing states what it DOES (push, turn) and what
    it IS (facts); no kind of thing or realm is named. ★ PH2 THE ENGINE ("Yes, this split"): RAPIER DOES THE COMPLEX
    PHYSICS OF A BODY NEAR SOMETHING (collisions, stacks, friction, joints, wheels); OUR CODE ADDS THE WORLD'S FORCES AND
    MOVES A BODY THAT IS ALONE; THE SAVE AND A CROSSING HOLD OUR OWN RECORD, never the engine's data (amends PLAN's
    "rapier state is checkpoint-carried", P5's "exact rapier state", D-19/SPIKE-6a). ★ PH3 THE INSIDE OF A HULL FEELS
    WHAT THE HULL FEELS (the parent states one acceleration down; closes the "inherit" idea; R-20's rule ruled, its cost
    gate kept; the last step). ★ PH4 THE PARENT CALCULATES A LANDING (the hull states its outer shape, centre of mass and
    inertia on change) — IN PRINCIPLE, the SL6 word owed on measured sizes (amends R-6). ★ PH5 THE PLAYER'S PHYSICS BODY
    NOW (amends B146 for the body; the model and the animation stay on the characters' track). ★ PH6 THE ORDER, PLANET
    FIRST: 0 design + spike → 1 every body under the one law → 2 the air → 3 ground contact + engine → 4 water → 5 wings
    + entry heat → 6 the inside of a hull. ★ PH7 ITS OWN TRACK in its own worktree, merged into `perf` on the owner's
    word (a physics track only; B105/B215). PH8 step 0 started; PH9 the questions NOT ruled. ★ THE FILE'S LAST
    SECTION — CORRECTIONS, NOT RULED (C1–C6, the owner's word owed on each): NO ROW OF A BODY IS STORED (PH2's
    example said more than the ruling; `WHY_NO_POSITION` stands), PH3's statement is ON CHANGE (never each tick), PH9
    items 4 and 5 and the volume ask WITHDRAWN (the parent computes; the medium never crosses), PH10's figures, the
    level rule's new form (the design's Q2). The design — REVISION 3, the answers to three reviews; nobody reviewed
    it. ★★ THE OWNER ANSWERED ITS 18 QUESTIONS ONE BY ONE (PH-Q1–PH-Q18 in the rulings file): RAPIER 0.36.1 GO (the
    feature OFF, the shard only); the true LEVEL FIELD; REST BY LAW (PARKED deleted); the record's form; one `G·M`; the
    crossing's gap by the ordinary step ON THE CONDITION OF A SEAMLESS CROSSING; the physical air by law under the sea;
    the tropopause follows the weather; friction on a mesh measured at step 3 WITH ITS CAUSE; tiles; rest 1 s and
    0.977 mm/s; the realm's own frame; the upright actuator; tolerances before each run; each SL6 row with its size; no
    ghost collider; the client's laws moved, THE TREES' AND ROCKS' LAWS IN INTEGER FORM; one medium:
    `docs/investigation/2026-12-11/physics_design.md`; the reviews: `docs/investigation/2026-12-11/reviews/`; the
    spike: `docs/design/spikes/physics-rapier/` (the engine's determinism feature OFF); the registry: D-PHYS-1.
    ★ PH11 (2026-12-12, "Please proceed … Maybe window?"): STEP 1's PLAN ACCEPTED as written
    (`docs/investigation/2026-12-12/physics_step1_plan.md`); S1.1 run, every gate green; S1.2 built (the level field in
    the game); THE OWNER WANTS TO TEST THE PHYSICS IN THE WINDOW — which slices end with a window session is PROPOSED
    (S1.5 and S1.6 first), the owner's word owed.
    ★ PH12 (2026-12-12, "Agree"): A BODY PAST THE LADDER'S EDGE (radius over ~42 700 km) STANDS LEVEL AT ITS DRAWN
    RADIUS (`body_start::realm_level`; a still hull on a giant's drawn sphere feels no sideways push); built and gated;
    its gate found the home system's only such body at 4 kg/m³ — a taxonomy defect, D-TAXON-1, the owner's word owed.
    ★ PH13 (2026-12-12, "Agree"): EVERY BODY WITH NO SOLID SURFACE STANDS LEVEL AT ITS DRAWN RADIUS, under the ladder's
    edge too (the told charter's solid-surface word decides, `body_start::solid_surface`; the three smaller gas planets
    no longer lean up to 3.7 mm/s² on their cloud tops); built and gated.
    ★ PH14 (2026-12-12, "Proceed with the plan. Agree on the window after 1.6"): STEP 1 CONTINUES IN ITS ORDER (S1.3
    next); THE FIRST WINDOW SESSION COMES AFTER S1.6 and shows S1.5's falling hull and S1.6's legs and suit together.
    ★ PH15 (2026-12-12, "If in your recommendation the realm or body doesn't calculate it's own position, then I'd
    agree"): ONE EXACT `G·M` FOR EACH BODY — the star system states it once as a charter word (`gm_m3_s2`, whole m³/s²,
    SL6 YES); the body's realm and the star system's field read it bit for bit; the closed forms keep `G × mass`; the
    terrain keeps the gravity word; the word is what a body IS, never where it is (its place stays the parent's).
    ★ PH16 (2026-12-12, "Realm counts only it's children. Star System should not count it's position"): A REALM COUNTS
    THE PULL OF ITS CHILDREN ONLY, each at the place it authors for it; a body's realm pulls its occupants with the body
    it IS at its own centre; a star system is empty space — its star is a child (built: the star a fixed child in the
    field, no mass of the star system's own); the step at an edge accepted (an occupant crosses only through the parent;
    inside a realm only its own pull acts); G-SEAM rewritten (no jump of place or speed past the gap's step; the step is
    exactly the uncounted pull; its size reported).
    ★ PH17 (2026-12-12, "Proceed with all"): S1.4 BUILT AS DESCRIBED AND RUN — the fence (the law's names refused in the
    crossing code, the narrow book `MovingChildren`), a driven child's motion on the record (`AuthoredMotion`), the split
    step (`split_step_between`, the contact rule, the time factor dilates the step, never the clock), one step length;
    G-IDENTICAL bit for bit, G-HOVER (open loop) and every gate passes; HR5's coverage and the cluster gates owed; S1.5 next.
    ★ PH18 (2026-12-12, "Commit and proceed"): S1.5 BUILT BY ITS PLAN AND RUN — REST BY LAW, PARKED deleted in a realm
    with ground (a parked child enters the law when its realm can answer its support; in the air it falls; it rests after
    1 s under 0.977 mm/s; no pass visits it at rest; a push wakes it, facts do not; a floor change carries it over the
    ramp); G-REST −0.041/+0.153 µs against 1 µs, the rest exact; 2 400 hulls at rest cost the law nothing; the writer's row
    walk (160.7 µs at 2 400) registered; HR5's coverage and the cluster gates owed; S1.6 next, then the window (PH14).
    ★ PH19 (2026-12-12, "Commit and proceed with the next step"): S1.6 BUILT BY ITS PLAN AND RUN — THE WALKER'S BODY UNDER
    THE LAW (the body and login suit records in `vd_core::occupant`; `stub::walker::step_walkers`: the legs push only on
    the floor, the suit fires on `Space` and at birth or arrival and stops at the touch, its software holds the pull
    first; the speed law retired; the window at the full stick, `Shift` the boost bit); G-LEGS, G-SUIT, the cases and
    G-IDENTICAL pass on the first run; FOUR DECISIONS NOT RULED (§3.24; decision 1's hold RULED BY PH26, its fire rule
    reopened, then answered by PH27–PH28: the switch is the engagement — the login suit's switch OPEN; decision 2 RULED
    BY PH28; decision 3 RULED BY PH29; decision 4 RULED BY PH30); the tangent-plane drift on a curved floor (the
    1 µm place grid) registered; ★ A DEFECT FOUND AFTER THE RUN: THE WALKER CANNOT WALK DOWNHILL (the floor step holds a
    body on the floor where its step starts, within 1 mm; it glides at 0.54 m/s down 10 % and never stops) — its cure
    (a contact along the ground's slope) needs its own plan and blocks the window session — THE PLAN WRITTEN (§3.25 of the
    step 1 plan, NOT RULED: the shard's ground is also a staircase of 1 m cells; the floor between the cells, the contact
    along it, the legs hold the slope first, the hulls share it; three questions owed); HR5's coverage and the
    cluster gates owed.
    ★ PH20 (2026-12-13, "Agree, but can we do that depends on the type of the ground?" → "Proceed with the cure"): THE
    LEGS HOLD THE SLOPE'S PULL FIRST, their rating the change of speed along the ground; THE GRIP IS THE GROUND'S FACT
    (`Ground::grip`, Byerlee's 0.85 on every ground now; amends B144 item 2) — THE GRIP BY THE GROUND'S KIND (mud, snow,
    ice, the sole) its own slice AFTER THE FIRST WINDOW SESSION; THE CURE BUILT AND RUN (§3.25 item 8): the floor between
    the cells (`vd_seed::bend::between_cells`, read by the shard's ground), the contact along it (the floor's own normal,
    the end read, the follow rule), the hulls share it; G-SLOPE 1–7, G-REST-SLOPE, G-IDENTICAL and every older gate pass;
    HR5's coverage and the cluster gates owed; committed locally ("Please commit"); the window session next (PH14).
    ★ PH21 (2026-12-13, "Works. What's next in our plan?"): THE FIRST WINDOW SESSION GIVEN (the stored home planet, the
    track rebased onto the remote `perf`); the next items ONE BY ONE — the floor's cure first; the four S1.6 decisions
    discussed one at a time; ★ S1.7 NOT NOW ("Autopilot should be part of the ship, so we don't touch it for now at
    all"); THE GRIP BY THE GROUND'S KIND agreed; S1.8, S1.9 and step 2 discussed before any build.
    ★ PH22 (2026-12-13, "We wait for the final ground to be loaded"): A BODY WAITS FOR THE FINAL GROUND — a parked child
    stands or enters the law, and a walker born at login moves, only where the ground under its footprint is final (the
    16 m tile; the rows on a body with no fine level); the loader stays until the fine ground is held; during play the
    fine ground loads fast enough where the player is; a body in flight and an arrival never wait (the rows its safety
    net, registered). Measured first (the step 1 plan's §3.26): the rows' octaves stood ~420 m over the row; a body on
    the rows moved 301 m at the median when the fine ground came, on the far copy 4.8 m, on the 128 m tile 0.3 m.
    BUILT AND RUN: `Ground::final_at`, the waits, a body in the law only when the stand entered it, a push woke it, a
    crossing brought it or the law moved it (`DrivenChild::in_law`); G-FINAL 1–4 and 6–9 pass in vd-sim; in the game the
    hull fell once and rests (runs 3 and 4), but the stand came first in both (the planet's long start tick), so the
    facts-first order is shown in vd-sim only; the walker's two clauses FAIL as written (the loader at frame 1; the
    footprint rule on a slope — CORRECTED by PH23's re-read: half of the step is the footprint, half the shard's curve
    between the cells over the cell's own height).
    ★ PH23 (2026-12-13, "Agree and proceed. In your builds and decisions make sure we are fully lawful and generic and
    don't building the sim"): THE WALKER'S CLAUSE READS THE WALKER RULE'S OWN FLOOR (the eye 1.80 ± 0.10 m over the
    highest ground under its footprint; ★ RULED BY PH25: that ground is the shard's curve, not `vdctl`'s cell height,
    0.075 m apart at the stand) — re-read on the fourth run: 1.8000 m over the curve, 1.706 m over the highest cell, PASS; the
    clause's other part (no change after the loading screen) stays FAILED (the loader at frame 1); THE OWNER'S CONDITION
    ON EVERY BUILD AND DECISION: fully lawful, generic, never a sim (PH21's one-by-one order stays).
    THE GROUND THAT COMES (the track's decision under PH23's condition; RULED AS BUILT BY PH24): a body realm holds `GroundComing`
    from its boot until its charter says it has no solid surface or its ground is armed; while it comes a facts-opened
    body and a newborn walker wait (the told turn before the charter moved a hull 2.7 mm into the law); G-FINAL 10–12 pass;
    its cost: where the ground never comes (a held solve), a login walker never moves. G-FINAL 5's fifth run in the
    game: the three lines in order, the walker bit for bit at its login pose until its release, the hull and the
    walker by PH23 PASS; the loading-screen clause FAILED again (the loader at frame 1); the stand came first again.
    ★ PH24 (2026-12-13, "(a) and please commit. What is next?"): THE GROUND THAT COMES IS RULED AS BUILT; A HELD SOLVE
    IS GROUND THAT COMES (the run's hold never states "no ground comes"; a login walker and a parked hull there wait for
    the whole run, the cost accepted); one local commit of PH22–PH24; NEXT the clause's ground (PH23 item 1, RULED BY PH25).
    ★ PH25 (2026-12-13, "(a)"): THE WALKER'S CLAUSE MEASURES FROM THE GROUND THE WALKER STANDS ON — the shard's curve
    between the cells (`vd_seed::bend::between_cells`, the floor `stand::floor_under` reads); `vdctl`'s cell height a
    reading only; the tolerance unchanged; the fifth run 1.8000 m, PASS; the loading-screen part stays FAILED; told with
    it, NOT MEASURED: the client's trees and rocks stand on a straight four-cell blend (`drawn_between_m`, D-PHYS-1 (f));
    no commit asked; NEXT S1.6's decision 1, when the suit pushes (§3.24).
    ★ PH26 (2026-12-13, "I think (a), but … this behaviour should be attached to the suite object … should be
    transferrable. Ideally we should have jump"): DECISION 1's HOLD RULED — an engaged suit holds the walker still at a
    released key; THE BEHAVIOUR BELONGS TO THE SUIT (not the walker's step, not a shard; suits differ, a player may wear
    none); WHAT S1.6 BUILT FOR THE SUIT MOVES ONTO ITS OWN RECORD (facts, software, state; the track's reading of
    "transferrable", NOT RULED); A JUMP where the self-support is not engaged or no suit is worn (a direction, not a build
    order); the fire rule NOT RULED again; NOT BUILT (no word to build); no commit asked; NEXT what switches the
    self-support on and off (★ RULED BY PH27), then decision 2 (the hold-first, a fact of the same record).
    ★ PH27 (2026-12-13, "(b), which turns on (a) behaviour … Take the best possible key combination, considering future
    on foot controls"): A SEPARATE SWITCH TURNS ON THE SUIT'S SELF-SUPPORT (the track's reading of the switched-on
    behaviour — `Space` by where the walker is — ★ CORRECTED BY PH28); THE KEY `X` (the track's choice: Space Engineers' jetpack switch, free of the
    on-foot set; today the throwaway throttle swap, which moves to `\` at the build; `Z` kept for a hold switch); the
    lane's form proposed, NOT RULED (a held bit on the existing mask, the suit's software turns its own state over on the
    rising edge; against "no world-changing action rides the lossy lane" — the bit accepted as part of the stick, or the
    reliable arm D-39.1, an SL6 ask — the owner's word at the build); OPEN: the switch's state at login and at an arrival (PH19 fires the suit there);
    NOT BUILT; no commit asked; NEXT decision 2 (★ RULED BY PH28).
    ★ PH28 (2026-12-13, "Let's do the same for the suite. When the switch is off … nothing happens. When switch is on, the
    suite immediately pull and keep on the same level"): THE SWITCH IS THE SUIT'S ENGAGEMENT (PH26, PH27 and PH28 read
    together; CORRECTS PH27's reading) — OFF, THE SUIT DOES NOTHING (`Space` jumps, holding it adds nothing, off a ledge
    the walker falls); ON, THE SUIT HOLDS THE WALKER'S LEVEL AT ONCE (`Space` lifts, no jump; a released key holds still;
    off a ledge the walker does not fall; on the floor the legs walk — the track's reading, NOT RULED; the hold stops the
    walker where it stops, it does not return it); DECISION 2 RULED — THE HOLD-FIRST IS THE SUIT'S OWN, acting while the
    switch is on; registered for the build: decision 1's case 2 and S1.6's 72-step fall hold with the switch off only;
    OPEN: the login suit's switch (the track proposes on; case 4 needs it); NOT BUILT; no commit asked; NEXT decision 3
    (★ RULED BY PH29).
    ★ PH29 (2026-12-13, "Agree with your recommendation"): DECISION 3 RULED — ONE CONTACT LAW FOR A WALKER AND A HULL: a
    walker whose feet slide is braked by the floor step's Coulomb friction at the ground's grip (`Ground::grip`, about
    8.35 m/s² on the home planet); below the legs' run the legs walk as today (their push IS the contact's friction while
    the feet hold: no double brake); THE SLIDE RULE the track's own, NOT a published law (the feet slide above the run,
    6 m/s), its tolerance written before its run (it sits on G-LEGS's 6 m/s: the margin stated first); the track's reading,
    NOT RULED: the run is the body's fact, never the held `Shift`, and the legs give no push while they slide; a touch at
    15 m/s on the plain stops in about 17 m (37.5 m before); NOT BUILT; no commit asked; NEXT decision 4 (the window's
    stick; ★ RULED BY PH30).
    ★★ PH30 (2026-12-13, "Don't ask me each step build with your recommendations. Keys are not that important at that
    point. Just think about the best playability"): THE TRACK BUILDS BY ITS OWN RECOMMENDATIONS, no question at each
    step; THE BEST PLAYABILITY DECIDES (keys not important now); DECISION 4 (a) — the full stick at start, `Shift` the
    boost bit, the ladder a temporary test tool for a hull's pilot until a hull has its own controls (amends B145 for that
    time); STANDS: PH23's condition, the hard rules and standing laws (SL6 still asks), no commit or push without the
    owner's word, B74's targeted tests only, PH-Q14; each choice recorded as "the track's decision under PH30".
    ★ PH30's FIRST BUILD (2026-12-13; the step 1 plan's §3.27–§3.28; NOT A RULING; committed and pushed, `ae1cb2d8`):
    THE SUIT'S OWN RECORD (`vd_core::occupant::Suit`: rating, switch, software); THE SWITCH SET BY THE SUIT'S FIRST
    STEP — off on a floor, on in the air (closes PH28's open item by the track's decision); THE SWITCH'S LANE one action
    bit, the parity of the `X` presses (`SUIT_SWITCH_INDEX`; no wire arm, no SL6 ask; PH27's form taken under PH30); the
    ladder's swap on `\`; THE JUMP the body's take-off speed 2.906 m/s (a named Earth calibration, Yingling et al. 2018's
    flight-time 43.05 cm), in one step; THE SLIDE past `top + push·dt` (PH29's brake CORRECTED to 8.41 m/s²); G-JUMP,
    G-SLIDE, G-SWITCH 1–8, G-IDENTICAL and the older gates of vd-core and vd-sim PASS; vd-client's one failing test (the
    water sheet's glint, the terrain track's shelter law) and the clippy lints in untouched files are the terrain
    track's; owed: HR5's coverage, the cluster gates (the window session skipped by PH31).
    ★ PH31 (2026-12-13, "Let's skip window. Proceed with 1.9, but please make sure that you understand the seamless
    requirements … Did we miss something there?"): THE WINDOW SESSION SKIPPED; S1.9 PROCEEDS UNDER THE SEAMLESS LAWS
    (POSE-CONTINUITY, M-A, PH-Q6, PH16's G-SEAM); THE CHECK: the crossing's machinery works, but the law does not cross
    with the body (the source shipped a walker one tick old, the gap was not stepped by the law, an arrival with no stick
    hung). ★ PH31's BUILD — S1.9 PART 1, THE GAP BY THE LAW (2026-12-14; the step 1 plan's §3.29–§3.30; NOT A RULING; no
    new data, no wire arm; COMMITTED LOCALLY on PH32's word, `70d877c3`, pushed by PH41): the source ships after its
    step; THE HOLD RULE (amends the design's §11 for a walker: over a hand-over the suit holds the speed and the pull,
    the legs the pace; a hull's push stays nought); the destination steps the gap tick by tick by its own law
    (`step_walkers`, `placement::live_arrivals`), bounded by the ledger's window; G-SEAM-GAP 1–4, G-SEAM-PICTURE (no
    jump at the promote, bit for bit) and the hand-over's G-IDENTICAL (HR4) PASS; ★ G-SEAM FAILED IN THE CRUISE (the
    stick's target turns with the facing's twist about the up, `orient_in_frame`; the tolerance counts only the level's
    turn; along the meridian it holds; NOT widened) — the owner's word owed, the track recommends the twist's cure first
    (shard only: the window's camera keeps its frame from the scene swap; the twist acts at every walker step: 16.3°/s
    at a walk 10 m from the realm's −Y point, on the home planet the equator at 90° W); NOT seamless until part 2 (the
    records cross, an SL6 ask): a faller with the switch off (the destination's suit holds it: it hovers), a hull that
    holds itself; owed: HR5's coverage, the cluster gates, a hull's hand-over G-IDENTICAL.
    ★ PH32 (2026-12-14, "Commit before you proceed … shard should not give the suit to a player … if player jumps from
    the hull with suit on, but it was not switched on and player didn't press space, then player should just fall. 2. We
    definitely need to fix this. 3. … fixing the law to make proper calculations, do it"): THE SUIT IS THE PLAYER'S OWN
    ITEM, A SHARD NEVER GIVES ONE (the characters' ECS will hold the items; the login stays B145's interim); THE LAWFUL
    FALL through a crossing; THE TWIST AND THE HOLD'S TURN CURED BY THE LAW. ★ PH32's BUILD — S1.9 PART 2 (2026-12-14;
    the step 1 plan's §3.31–§3.32; NOT A RULING; COMMITTED LOCALLY with PH33, pushed by PH41): THE RECORDS CROSS
    (`vd_core::occupant::Records`: the body, the suit with its switch, the switch key's parity; the existing `state`
    bytes, the kind's TLV schema, 104 bytes with a suit and 78 without, once a crossing, no wire arm; the destination
    refuses unreadable records, never a default; the input slot and a re-home's orphan hold `Walker::placeholder`, no
    suit — CHANGED BY PH33: no stand-in; the parity crosses, CORRECTING §3.27); THE TWIST CURED (the yaw takes
    `kinematics::twist_between`); THE HOLD FOLLOWS THE LEVEL (`kinematics::carry` between the up here and one step
    ahead); AN ARRIVAL TAKES THE REALM'S UP (V11); G-HEADING, G-LOOK-ARRIVAL, G-SEAM-LEVEL, G-SEAM-FALL (bit for bit),
    G-RECORDS and G-SEAM PASS, G-IDENTICAL with a fourth case; the 15 named older tests CORRECTED; ★ THE ONE QUESTION
    OWED (SL6 and the wire ledger): the records as measured (104 / 78 bytes) at each crossing (built) and at each
    re-home through one new generic arm (the pose and the flushed bytes of any kind; today a re-homed player on a fresh
    target wears no suit), recorded as wire minor 50 for the shards only — no shard link negotiates a minor (the
    ledger's note at minor 3), so the floor stays and `PROTO_MINOR` stays 49 until the owner's word (CHANGED BY PH33:
    minor 50); registered: D-31's floor at PREPARE (HR2's letter: any refusal after the commit strands), `carry` for
    opposite ups, an e2e G-SEAM across two fields, HR5's coverage, the cluster gates. ★ ANSWERED BY PH33.
    ★ PH33 (2026-12-14, "The player should be transferred or restored … We can't build the player and give something to
    it. So the player should be just an any other object that we're passing between realms, and those mechanisms should
    not really care what that it, as there are too many variations"): A PLAYER IS TRANSFERRED OR RESTORED, NEVER BUILT; THE
    TRANSFER DOES NOT CARE WHAT A THING IS (HR2's own text); read by the track as the YES to PH32's one question on that
    condition (the re-home's new field; wire minor 50 cited to PH33, the floor 49). ★ PH33's BUILD (2026-12-14; the step 1
    plan's §3.33–§3.34; NOT A RULING; COMMITTED LOCALLY with part 2, pushed by PH41): ONE TABLE OF KINDS
    (`vd_sim::stub::kinds`: the receiver's one call `kinds::land`; a player lands from its records, a hull from its
    exterior bytes; a kind with no row refused and counted, `crossing_kind_refused`; the interim form of HR2's
    `TransferableKind`, D-31); NO SHARD BUILDS A THING (`Dot.walker` an `Option`, `None` at the input slot until the
    bytes land; `Walker::placeholder` deleted; the law never steps a thing with no state); THE RE-HOME RESTORES FROM THE
    BYTES (`ReHomeState::PoseAndState`; a pose alone onto a thing with no state refused; every re-home lands as a
    crossing's promote does, bit for bit: within the ledger's window it steps its gap, past it the thing resumes from
    its flushed place); G-KIND-FENCE (the eleven crossing modules name no kind and no thing's own state),
    G-NO-BUILT-THING, G-REHOME-RESTORE a–g (f and g on two shard kinds), G-KIND-ROUTE and G-IDENTICAL PASS (three tests
    FAILED at the first run, CORRECTED, §3.34); vd-sim 771, vd-core 418, vd-node 212, vd-wire 109 + 7, 16 scenario files
    pass; the crash matrix's real re-home read (the source flipped its ghost with the bytes, a 38-tick gap stepped); the
    login still makes a player (B145) until P7; registered: a hull's re-home (its realm key, D-37), A KIND WITH NO ROW
    STRANDS (refused after the commit; the refusal belongs at PREPARE, D-31), a real re-home's gap past the window when
    the death comes after the flush (60 ticks of confirmation + a 24-tick abort budget, not measured in a process
    cluster), a refused re-home strands the thing (re-driven without end); minor 50 rests on the track's reading of PH33
    point 1 as the SL6 YES (committed on "Commit and proceed", not a ruling on the minor).
    ★ PH34 (2026-12-14, "Commit and proceed. Then please give me the plan on all the fixes and on remaining physics
    work"): S1.9 part 2 and PH33 COMMITTED LOCALLY (`20667c02`, pushed by PH41); ★ PH34's BUILD (the step 1 plan's
    §3.35–§3.36; NOT A RULING; COMMITTED LOCALLY on PH36's word, pushed by PH41): A KIND WITH NO ROW NEVER STARTS A
    DURABLE CROSSING — the source asks the table (`kinds::crosses`) before it requests, keeps the thing whole and counts
    it (`crossing_kind_held`); the receiver's refusal stays; D-31's floor for mixed builds owed (SL6); G-KIND-HELD a/b,
    G-KIND-BOTH-SIDES and G-IDENTICAL PASS, the control FAILED as it must; vd-sim 773 pass. ★ THE PLAN
    (`docs/investigation/2026-12-14/physics_plan.md`, the track's, NOT A RULING): close step 1 (S1.8 loose things, its
    law step outside the fenced `transient.rs`; S1.9 part 3 the band follows the thing's own motion through the table of
    kinds; one cluster session; the owed runs; one window session; S1.7 stays parked; THE GRIP BY THE GROUND'S KIND
    moves beside step 3, because the wet ground and the gully snow are the client's own code today), then steps 2–6 in
    PH6's order, each with its owed items first; THE FIXES ordered by whether they can happen today — FIRST THE HULL'S
    RE-HOME (by a reading of the code, NOT RUN: one shard death strands a crossing hull; the red test first; three
    parts: the orchestrator's unused gate `rehome.rs:41`, the target's arm, the table's child row; no wire change), then
    the re-home's gap past the ledger's window, then THE CAMERA'S HEIGHT OVER A WALKER (about 3.4 m: the camera adds
    `EYE_HEIGHT_M` 1.6 m over an eye the shard stands at 1.8 m; found in PH21's session, read again before its cure);
    ONE QUESTION OWED: A0's size (104 / 78 bytes) and wire minor 50 (★ ANSWERED BY PH35).
    ★ PH35 (2026-12-14, "Yes, let's keep what we have today. Player durability in the shard is another topic that we
    will tackle later. Please proceed with your plan … Remember that all should be durable and performant, as we will
    need to support a lot of players"): A0 RULED — a player's records cross BY VALUE at their measured size (104 / 78
    bytes) at each crossing and each re-home, wire minor 50 for the shard links (the floor 49; the ledger cites PH33 and
    PH35); NO POINTER in place of the bytes (the plan's §7.1: the crossing keeps them — the reliable `Saga` lane, the
    orchestrator's redb snapshot, the re-drive; a pointer needs a shared store that HR1 and the one-writer store refuse;
    a hull is already the pointer model); A THING AT REST (its records only in its shard's memory, lost with the shard
    until P7's `player_ckpt`) IS THE OWNER'S LATER TOPIC (D-PHYS-1 (cc)); THE PLAN PROCEEDS in its order (F1, the
    hull's re-home, first); ★★ THE OWNER'S CONDITION ON EVERY BUILD: DURABLE AND PERFORMANT FOR MANY PLAYERS (each
    build states what a crash of each machine loses and its cost per thing per tick at a realm's count, SL9; measured
    where it adds a per-tick path); §3.35's commit waited for the owner's word (PH36).
    ★ PH35's BUILD — F1, THE HULL'S RE-HOME (2026-12-14; the step 1 plan's §3.37–§3.39; NOT A RULING; COMMITTED LOCALLY
    on PH36's word, pushed by PH41): the red run first (the new parent's shard died after the commit: no live shard held
    the hull for 1 500 steps; the source releases it at the demote, CORRECTING the plan's "frozen ghost"); FOUR PARTS —
    the orchestrator builds the hull's re-home from its `Ship` key (`crossing::subject_entity`), the saga machine ends
    an exterior walk's re-home at the target's ack, the target lands a `Ship` key as its child by the table of kinds
    (`kinds::re_home_child`), and NO CROSSING STARTS TOWARD A LATCHED-DEAD DESTINATION (`crossing_dest_dead`; else the
    old parent sends the hull out again without end); no wire change; G-HULL-REHOME (i)/(ii) PASS (back at System 7 in
    34–36 steps, 32–34 with no live holder), gates 2–5 PASS, each part off fails (the control); no per-tick path;
    UPWARD, while the destination stays dead past the budget (RUN) — a downward crossing whose destination dies stays
    STUCK, not lost (read in the code, NOT RUN; D-PHYS-1 (dd)); registered (ee)–(hh) (a loss path older than F1: an
    exterior refused after the commit is held nowhere); ★ FOUND AFTER THE RUN (read in the code, NOT RUN; (ii)): a realm
    that comes back from its file re-plants a hull that the directory names elsewhere and keeps a STALE COPY for ever
    (both ways in older than F1; with F1 the copy duplicates a live hull; a realm cut off but alive keeps one in RAM,
    inferred) — its cure F1b, the track's proposal.
    ★ PH36 (2026-12-14, "Commit please. But hull rehome successfully worked before. Why did you need to build something
    new?"): §3.35's fix, PH35's records and F1 COMMITTED LOCALLY in one commit, pushed by PH41; THE QUESTION ANSWERED
    (not a ruling): the hull's ORDINARY CROSSING worked before and F1 leaves it unchanged; F1 makes the ONE re-home
    machinery (D-37), which brought back a player only, bring back a hull when its new parent's shard dies during the
    crossing (no test ran it for a hull; the red run, §3.38: no live shard held the hull for 1 500 steps); no second
    machinery, no wire change.
    ★ PH37 (2026-12-14, "Got it. Please proceed"): THE PLAN PROCEEDS (not a commit word) — ★ PH37's BUILD, F1b, THE
    STALE COPY OF A HULL (the step 1 plan's §3.40–§3.44; NOT A RULING; COMMITTED LOCALLY on PH38's word, pushed by
    PH41): a realm that comes back from its file releases a re-planted hull when it did not hold its lease, holds its
    own realm head, and the directory names another node with no lock at a fence past the larger of the berth row's
    fence and `GENESIS.next()` (`exterior::settle_berth_at_head`); at its own lease it writes the head's fence into the
    berth row (the re-stamp), so its own restart never releases its hull; G-STALE-HULL rows 1–15 PASS on two shard
    kinds, each control fails, G-BERTH-READ 5.5 µs a read at the median (the tolerance 20 µs); ★ CORRECTED BY
    §3.43–§3.44 after a review (the re-stamp committed once a hull, and the store's commit waits for the batch before
    it): the re-stamp only at a lease newly given, no write where both fences read the same, one commit a drain;
    rows 16–18 PASS, each control fails, G-RESTAMP-WRITE 1.33 ms for 100 re-stamps (the tolerance 5 ms; the old
    form 405 ms); no wire change; no per-tick path in a steady state; registered (D-PHYS-1 (jj)–(mm)): the fence starts
    again after a revoke, a dead static node's keys stay, a realm cut off but alive keeps its copy (D-3's self-fence
    does not release it; F1c proposed), the crash windows; a real restart owed in the cluster session.
    ★ PH38 (2026-12-14, "Commit please. What is next in the plan?"): F1b AND ITS CORRECTION COMMITTED LOCALLY in one
    commit, pushed by PH41; THE ANSWER (the track's, from the plan's section 5; not a ruling): S1.8 loose things next,
    then S1.9 part 3 (the band follows the thing's own motion); the cluster session, the owed runs and the window
    session on the owner's word; S1.8 starts at the owner's next word (the question is not a "proceed").
    ★ PH39 (2026-12-14, "Proceed"): S1.8 LOOSE THINGS STARTS (the plan's item 3, with the riders (s) and (e)); its
    design and gates written first (the step 1 plan's §3.45; NOT A RULING): one law and no kind (a debris, a projectile,
    a dropped block and a rocket all fall), a point body, the walker's gap rule, rest by law with the hull's one rest
    test, a thing at rest in the book's second part (no walk over the moving map reads it), the wake by the stand's
    changed patches, no ground kept for a loose thing; not a commit word. ★ PH39's BUILD (the step 1 plan's §3.47; NOT A
    RULING; COMMITTED AND PUSHED on PH41's word): S1.8 BUILT AND RUN, every gate PASS except one clause: THE p3 SCENARIO
    TEST FAILED AS WRITTEN (6.375 µm against 1 µm: the record's grids round a steady step one way, a hull alike since
    S1.4), its known answer on those grids the track's PROPOSED CORRECTION (★ KEPT BY PH40); the interest fold's n² walk
    cured (2 400 things at rest 2.11 → 0.25 ms a tick); the riders (s) and (e) built and run; the put-back after a gap
    over no ground 5.35 m at the window's 52 ticks (registered).
    ★ PH40 (2026-12-15, "If your math and checks produce close to reality, believable and seamless experience, keep
    it"): THE p3 CORRECTION KEPT — the track's judgment that the owner's condition holds, not a ruling on PH-Q4's grid
    (a cure of its drift still changes PH-Q4's form, the owner's word); the p3 known answer CORRECTED on PH40's word,
    the true-line bound ADDED; THE CLAIM IS THE GRID'S BOUND: a coasting thing at most 0.5 µm a step off its true line
    on each axis at any speed (its speed off by at most 25 µm/s at 50 Hz, its place by at most 90 mm in one hour); the
    law's fall times within 0.21 µs (RUN); an exact replay of the record's arithmetic outside the repo, anchored on p3's
    own 6.375 µm (RUN), gives examples only: 0.003–0.31 µm a step at the sampled speeds from 1.4 to 20 m/s (at most
    55 mm in one hour) and 0.48 µm at its worst sample; a thing at rest exact; a crossing bit for bit (RUN); THE LIMITS
    REGISTERED (D-PHYS-1 (vv)): a coast under 25 µm/s on an axis does not move (open space only: rest by law starts at
    0.977 mm/s), a pull under 2.5 × 10⁻⁸ m/s² changes no speed (read in the code, NOT RUN); the 5.35 m put-back ((ss))
    NOT covered; not a commit word.
    ★ PH41 (2026-12-15, "Commit and push please"): S1.8 WITH PH40's p3 CORRECTION COMMITTED in one commit (`67edfaa1`);
    THE TRACK'S BRANCH PUSHED with the four local commits before it (`70d877c3`, `20667c02`, `75e3368f`, `ab4a81ae`),
    forward from `ae1cb2d8` with no rebase, its base the remote `perf` (`0e30ec77`); each older "not pushed" now reads
    "pushed by PH41" (three in the rulings file and the plan's section 6 CORRECTED after the push); not a "proceed":
    S1.9 part 3 (the band follows the thing's own motion) starts at the owner's next word.
    ★ PH42 (2026-12-15, "ok, pelase go. But please test on real player/objects/other-shards-li-ship-shard crossings, so
    we are sure that it all works for all the cases and very generic"): S1.9 PART 3 STARTS with its riders (t), (x) and
    PH30's (i); THE OWNER'S CONDITION: real things cross by the shipped path (a logged-in player by its own stick, a
    loose thing by the law, a flying hull) between real shard kinds, a ship shard included; THE ORDER (the track's
    decision under PH30): the design and the gates first (the step 1 plan's §3.48), the matrix of real crossings run on
    today's code first (a red cell there is an older defect), then the build and the same matrix again; not a commit
    word. ★ PH42's BUILD (2026-12-15; the step 1 plan's §3.48–§3.53; NOT A RULING; COMMITTED AND PUSHED on PH43's word):
    THE MATRIX OF REAL CROSSINGS (`tests/tests/crossing_matrix_e2e.rs`, ten cells: a player by its stick, a loose thing
    by the law, a hull flown by its pilot, between a planet's, a star system's, a galaxy's and a ship's shard) on
    `67edfaa1` 3 PASS and 7 FAILED (each an older defect; the worst a return stranded by a held delete); THE COPY AT THE
    SEAM FOLLOWS THE THING'S OWN REACH (`law::window_travel_m`; the owner's leaving ends it; a late delete refused by
    the fence); THE INTEREST PAD FOLLOWS EACH OBSERVER'S OWN SPEED; THE RIDERS (t), (x) and PH30's (i) built; after the
    build the matrix 9 PASS and M4 (f) FAILED as predicted (the seam that left: a pilot states no reach); every unit
    gate PASS, each red run FAILED as predicted; vd-sim 809, vd-core 423, vd-harness 98, vd-node 215; all 20 files of
    vd-tests ran (18 pass whole, `frame_conversion_e2e`'s 2 registered reds, the matrix as above); no wire change, no
    SL6 ask; a hull and a loose thing make no copy, so part 3 acts on a player's copy only; after a review: the take-up
    step turns the forward, but no window draws the facing before it (read in the code; (fff) the two exceptions), and
    THE RIDERS THROUGH THE GATEWAY are NOT RUN (the switch bits need a harness change; a look cell is owed); registered
    D-PHYS-1 (ww)–(fff), among them a return that lands on the login copy drops its inputs until the promote (older,
    NOT RUN); owed: HR5's coverage, the cluster gates, M5's correction (PH40's grid bound; ★ ANSWERED BY PH44).
    ★ PH43 (2026-12-15, "Please commit and push"): S1.9 PART 3 (PH42's build, with the review's corrections and the
    records corrected after `67edfaa1`) COMMITTED in one commit (`4afae407`) and PUSHED, forward from `67edfaa1` with no
    rebase, its base the remote `perf` (`0e30ec77`); each "not committed" of PH42's build now reads "committed and
    pushed on PH43's word"; not a "proceed": the plan's next item (one cluster session, B74) waits for the owner's word,
    and M5's correction (PH40's grid bound) waited for it (★ ANSWERED BY PH44).
    ★ PH44 (2026-12-15, "I accept if that will not break any ground rules we have, that it will be seamless and close to
    reality experience even when they cross the realms boundaries, if it's generic enough, meaning that the changes can
    and will be applied to any crossings, even other realms like Ships, etc."): PH40's GRID BOUND IS THE CHECK OF EVERY
    CROSSING, on three conditions (no ground rule breaks; seamless and close to reality across a realm's edge; generic,
    a ship's realm included); it answers the owed word on M5's correction; PH-Q4's grid stays (a cure of its drift needs
    the owner's word); not a commit word. ★ PH44's BUILD (2026-12-15; the step 1 plan's §3.54–§3.55; NOT A RULING;
    COMMITTED LOCALLY on PH45's word): `law::record_drift_bound_m` and `record_velocity_bound_mps` (half a grid unit a
    write); THE ONE CHECK `vd_tests::coast` (a true line carried through truth books by the one conversion; the count of
    writes: a seed, a step, a hop, a carrier's writes; the gates T1–T5; a negative control; ★ T6 ONE HOLDER AT EACH
    TICK, ADDED after the third run: HR2's two per-tick laws of the harness and, for a carrier, SL1's one parent), which
    names no kind of thing or realm; M3a (e) and M5 (e) ADDED, M10–M14 NEW (a loose thing through a still hull, out of a
    moving hull turned 30°, through a planet's realm whose centre is off the grid; a player with no suit through the
    galaxy into System 8; a hull's own rows into the galaxy): 6 of 7 PASS, ★ M10 FAILED AT T6 — AN OLDER DEFECT,
    D-PHYS-1 (jjj): A LOOSE THING THAT LEAVES ONE REALM A SECOND TIME EXISTS TWICE (a batch's id is
    `crossing_transfer_id(the thing, the source realm's fence, 0)`, one id at each hand-over within one lease; the
    source's second release finds its first and does nothing, and its acknowledgement still lets the galaxy take the
    thing up; 37 of 426 ticks with two holders; noted in C-6c, which avoided it in its test, now reproduced; NOT CURED,
    its cure a design first); the worst leg 0.803 of its bound, the seam's own step 0 µm for a loose thing (8 hops) and
    at most 1.523 µm for a player over its 3-tick gap, at most 0.55 mm after 97 s at 20 m/s through two hops, a static
    row exact; the first run's 4 reds and M13's speed on the grid were defects of the test, CORRECTED (a record speaks
    at the writer's last pass, one tick before the clock a test reads); the whole matrix 13 PASS, M10 at T6, M4 (f) as
    registered; no line of the game changed, no SL6 ask; THE CONDITIONS JUDGED WITH THEIR LIMITS (no turning frame and
    no player in a ship's realm RUN); registered D-PHYS-1 (ggg)–(iii) (a turning frame, a player through a hull, the
    velocity's top; NOT RUN); owed: HR5's coverage run, the cluster session and its gates; next (the track's): (jjj)'s
    cure, then a turning frame.
    ★ PH45 (2026-12-16, "Commit and proceed"): PH44's BUILD COMMITTED LOCALLY in one commit, with M10 red and (jjj)
    registered; PUSHED BY PH47 (PH45 named no push); each "not committed" of PH44's build now reads "committed locally
    on PH45's word"; PROCEED: (jjj)'s cure starts, its design first (the step 1 plan's §3.56; M10 its red test), then
    the coast check in a turning frame ((ggg)). ★ PH45's WORK (2026-12-16; the step 1 plan's §3.56–§3.57; NOT A RULING;
    COMMITTED AND PUSHED on PH47's word): THE DEFECT HAS THREE FORMS, ALL RUN — two things (M10), A THING THAT NEVER
    CROSSES (R1, out, back and out again: System 7 keeps it), A LOST THING (R2, System 7 → galaxy → System 8 → galaxy:
    no shard holds it); R1 and R2 FAILED at leg 3 as predicted, C-6c's own round trip PASS; THE RECOMMENDED CURE (a) THE
    STAY'S OWN ID (each copy records the id of the hand-over that began its stay, the request carries it, the
    orchestrator mints the next id from the thing, the source realm, its fence and the stay, the source refuses another
    stay's grant; no clock and no cost a tick; ★ CORRECTED before any build from the stay's instant, which can repeat: a
    shard's universe tick is 0 before its first clock sync and moves only when a sync arrives); (b)–(e) refused;
    registered (kkk)–(mmm) (the ledgers keep every row: a bound owed before many players); a condition of the cure,
    (nnn): a new thing never takes an earlier thing's id; ★ THE ONE QUESTION OWED (SL6): the request's new field `stay`
    (wire minor 51, the floor 49); no build before the owner's word (★ ANSWERED BY PH46).
    ★ PH46 (2026-12-16, "Will that solution work on scale, on the high load?" → "Build it please"): THE ANSWER (not a
    ruling; MEASURED outside the repo): the cure's own cost does not grow with the load, but the two ledgers ((mmm))
    drop no row — about 53 bytes a journal row and 63 a go-token, so 1 000 crossings a second add about 570 MB an hour
    to the shards' RAM and 230 MB an hour to the orchestrator's; a bound needs the cure (one id for each hand-over);
    ★ SL6 YES: the request's new field `stay` (wire minor 51, the floor 49); ★ BUILD the cure and the limit on the two
    records in one step, in two slices (the cure first, green on its gates and red cells; then the limit, its design and
    gates before its code; (lll)'s end with it); a limit that needs another new message or field is asked first; no
    commit or push in the word. ★ PH46's BUILD, SLICE 1 (2026-12-16; the step 1 plan's §3.58; NOT A RULING;
    COMMITTED AND PUSHED on PH47's word): (jjj) CURED (the stay, `transient_batch_id`, minor 51); a red cell of the cure
    itself RUN (R2 and C-6c at leg 3: a refused emit shipped nothing and its saga waited; leg 4 then LOST the thing) →
    THE END OF A HAND-OVER THAT MOVES NO THING (no new message, arm or field): E-1 a refused emit ships its batch with
    no item and the thing takes its id, E-2 a thing at rest takes its own stay's grant (★ NARROWED before any code to
    that one arm), E-3 the destination acknowledges a kept id at each tick until its promote or discard; the four end
    gates FAILED before and PASS after, the control FAILED, M10, R1, R2 and C-6c PASS, the older gates as before;
    registered (ooo), the sagas that wait outside the end, and (ppp), each hand-over step walks the whole moving map
    (older); ★ THE QUESTION OWED (SL6): the thing's key and the saga's own destination on the re-solicit (a new arm,
    minor 52), so a live source ends a waiting saga (★ ANSWERED BY PH47); NEXT slice 2 (the limit, (lll)'s end, the
    re-grant echo).
    ★ PH47 (2026-12-16, "Please commit and push. I agree with your recommendation while it's robust, scalable and going
    along with the ground rules and laws. Also it should be generic and support everything that can cross"): PH45's WORK
    AND PH46's SLICE 1 COMMITTED in one commit and PUSHED with PH44's build (`db8fc1f3`), forward from `4afae407` with
    no rebase; ★ SL6 YES for the re-solicit's new arm (the thing's key and the hand-over's own destination; wire minor
    52, the floor 49) ON FOUR CONDITIONS: robust (no thing lost or doubled), scalable (no walk over things, sagas or
    children; a bound on each ledger), lawful (the hard rules and the standing laws), generic (everything that can
    cross; no kind of thing or realm named) (★ CORRECTED after the push: the glosses are the track's reading, NOT RULED,
    and slice 2's acceptance criteria, not met by slice 1; robust means no loss or double beyond what a crash of the
    holding shard loses today, PH35; the batch row's bound is an SL6 ask first); the track's reading, NOT RULED: the
    generic condition binds slice 2 as a whole (the limit and the ends act on every crossing, durable and loose, through
    the one machinery); NEXT slice 2's design and gates first (the step 1 plan's §3.59).
    ★ PH48 (2026-12-16, "Ok, agree with the recommendation. Please make sure that we're durable and scalable with that
    approach. Proceed with th eimplementations"): CHOICE (a) — THE LIMIT ON THE ROWS (D3: a shard drops a hand-over's
    rows W ticks after its last step there) WITH THE ADOPT'S OWN ID (D10: each adopt of a batch gets an id that never
    repeats across the shard's lives, so a late copy never makes a second holder, G-LATE-7); ★ SL6 YES for D10's data
    (the id, 8 bytes, on four new arms: the acknowledgement, the promote, the promote's proof with one byte of its
    outcome, the discard of one copy; wire minor 53, after D5's 52; the floor 49); THE CONDITION durable and scalable
    (the track's reading, NOT RULED: no loss or double beyond PH35's, no id repeated across lives, no pass over things,
    rows, sagas or children, a bound on each kept set, each cost stated); slice 2's build proceeds by the step 1 plan's
    §3.60, 2b first; not a commit word. ★ PH48's BUILD, 2b AND 2c (the step 1 plan's §3.61–§3.63; NOT A RULING;
    COMMITTED LOCALLY on PH49's word, pushed by PH50): 2b — D1 the state guard (`Authority::step_is_late`), D2a the saga
    stored before
    its grant, D2b the promote alone (`PromoteAlone`); 2c — D10's ids on minor 53's four arms (a life's draw at each
    shard's boot, never 0), D5's re-solicit (minor 52), the promote answered by the thing's state ("promoted", "ended",
    "no copy"), the query (id 0), the request that proves a lost promote, the discard of one copy, an index by stay;
    (www) CURED (G-LATE-7 PASS); E-3 AGAIN, found at the build: a batch with no item whose keep ended unseen is kept
    again with a new id (else its rebuilt saga re-solicited without end; G-END-AGAIN PASS, its control FAILED); vd-sim
    837 PASS and G-LATE-8 red, vd-node 228 PASS, then both G-END-AGAIN gates PASS; vd-harness 98, vd-wire 117, vd-tests
    as before; G-LATE-8 and G-COUNT red for 2d and 2e as predicted; registered D-PHYS-1 (yyy), (zzz); owed: HR5's
    coverage, the cluster gates; NEXT 2d (D3), its red test first. ★ AFTER A REVIEW OF 2c (§3.64; COMMITTED LOCALLY on
    PH49's word, pushed by PH50): THE GUARD — one batch, one id at one shard (E-3 again's first form kept a batch with
    no item beside
    the thing's waiting copy, so the discard of that copy removed the thing; G-ONE-ID); RULE R1 — a refused re-ship of a
    thing that the hand-over shipped ships nothing (E-1 took it back, a second holder beside a late copy); the
    destination's gates on both shard kinds (HR4); E-3 again end to end through an orchestrator kill (G-END-AGAIN-KILL);
    each red FAILED before its cure, each control FAILED; vd-sim 839 PASS and G-LATE-8 red, vd-node 229 PASS in one run;
    registered (aaaa) the anchor after a real restart (a predicted red of the harness's check), (bbbb) R1's wait can
    strand a thing where its destination moved away (read in the code; its end a 2d design item).
    ★ PH49 (2026-12-17, "Commit and proceed"): PH48's BUILD (2b and 2c with the review's cures, the step 1 plan's
    §3.61–§3.64) COMMITTED LOCALLY in one commit, PUSHED BY PH50 (PH49 named no push); each "not committed" of PH48's
    build now reads "committed locally on PH49's word"; HR5's coverage stays owed (the word names no coverage run, B74);
    NEXT 2d (D3, the limit on the rows): its design and gates first (the step 1 plan's §3.65, with limit 11.1, limit (b)
    and the end of R1's wait, (bbbb)), then its red test. ★ PH49's BUILD, 2d (2026-12-17; the step 1 plan's §3.65–§3.70;
    NOT A RULING; COMMITTED AND PUSHED on PH50's word; no new field or arm): 2d-1, A STEP THAT PLACES A THING (a hull's
    envelope, a re-home) with no row and no state waits for the directory's head of its thing, sent right after the step
    (two older second holders cured: a late hull's envelope, a late re-home); limit 11.1 and (bbbb)'s end; 2d-2, THE
    LIMIT: all rows of one hand-over leave a shard W = 256 ticks after the last new one, and the thing's own state
    answers a late copy (`stub/lives.rs`, one rule for the rows and the two waits; 0.01–0.02 µs a tick at rest, 17–20 µs
    at 1 000 hand-overs a second on one shard); ★ TWO OLDER FAULTS FOUND BY READING AND CURED: A LATE REQUEST of a
    player or a hull started its finished crossing again (refused now, `crossing_request_late`); A LATE FLUSH took a
    hull's engine away (A HAND-OVER HOLDS A THING ONLY WHILE ITS CROSSING IS IN FLIGHT THERE, `RequestInFlight::names`);
    G-RETIRED: a player, a crate and a flown hull cross out, back and out, every step comes a second time after the rows
    left, and nothing changes bit for bit (it FAILED without each of the two cures, as predicted); ★ AFTER A REVIEW: the
    guard's own fault CURED (a hull at a lowered lease was stuck in its parent; the refusal now answers with the hull's
    head), and AN OLDER FAULT RUN AND PINNED, NOT CURED (D-36, D-PHYS-1 (kkkk): a player that a re-home brought back has
    no stick, because the gateway still sends it to the dead shard, and flies straight on until it leaves the realm
    again; the cure needs no new arm, proposed as F4 after slice 2); registered D-PHYS-1 (cccc)–(kkkk), among them the
    late pair of a loose thing (a second holder after two restarts; its cure an SL6 question, not asked). ★ SLICE 2's
    PART 2e (PH46, PH48; the step 1 plan's §3.71–§3.72; NOT A RULING; COMMITTED AND PUSHED on PH50's word; no new field
    or arm): A GO-TOKEN LIVES EXACTLY AS LONG AS ITS HAND-OVER (the step that removes the saga removes the token, one
    write deletes both records; a boot removes a token with no live saga); the harness asserts it after each step of
    each orchestrator; ★ G-COUNT PASSES as a whole for the first time (nothing of an ended hand-over stays at a shard or
    at the orchestrator); registered (mmmm), the token as a reading of its saga (the owner's word, with G-BURST's
    numbers), and (nnnn). ★ SLICE 2's PART 2f (PH46–PH48; the step 1 plan's §3.73–§3.74; NOT A RULING; COMMITTED AND
    PUSHED on PH50's word; no new field or arm): ONE ID, ONE DESTINATION, ONE BATCH — R2, a batch that leaves with no
    item spends its id (the cure of a hole that 2d opened in the work tree only: a crate whose grant was lost was LOST);
    THE ECHO, a live hand-over answers each request of its id with its own destination ((kkk) CURED); ★ AN OLDER FAULT
    CURED: a crate that flew toward a dead galaxy was destroyed in its living star system, now it stays there and
    crosses when the galaxy's shard is back; the old question's arm a tombstone; G-SPENT-ID, G-LOST-GRANT, G-ECHO,
    G-LOOSE-DEAD-DEST FAILED before and PASS after, each control FAILED; registered (oooo), the abandon at a living
    source (D-7d's LOCKED choice 1, the owner's word; recommended). ★ SLICE 2's PART 2g, THE ACCEPTANCE (PH46–PH48; the
    step 1 plan's §3.75–§3.76; NOT A RULING; COMMITTED AND PUSHED on PH50's word; no new field or arm), SLICE 2's BUILD
    COMPLETE: NO STEP OF A LOOSE THING'S HAND-OVER WALKS THE SHARD'S THINGS (the book's own module `stub/loose_book.rs`,
    one index by hand-over; a no-walk fence lists the three modules that may pass over the book; the harness checks each
    index after each step of each shard); G-BURST: 100 crates cross each way between System 7 and the galaxy in one
    tick, none lost or doubled, nothing left after the rows' life, bit for bit as alone; MEASURED: 100 of each step in a
    tick beside 10 000 moving things 0.31–0.70 ms (3.7–3.9 before), a tick with none 0.1 µs (34–39 before); G-INDEX
    FAILED before and PASSES after, both controls FAILED; (ppp) CURED; (mmmm) DECIDED by its written rule (the separate
    go-token stays); registered (pppp) with (qq) (two passes a tick over each thing at rest, 2.6 ms at 10 000; older;
    proposed as F5) and (qqqq); owed: HR5's coverage of 2b–2g, the cluster gates, the window session; NEXT (the
    track's): F4 (a re-homed player's stick), then one move onto the new `perf`.
    ★ PH50 (2026-12-17, "Please do commit and push to remote (use the same branch name). Then continue with the plan"):
    SLICE 2's PARTS 2d TO 2g COMMITTED in one commit and PUSHED with PH49's commit (`2890088d`) to the track's own
    branch, forward from `7e3a06e7` with no rebase (one commit, so no commit holds the hole that 2d opened and 2f
    cured); each "not committed" of those parts now reads "committed and pushed on PH50's word"; CONTINUE WITH THE PLAN:
    F4 next, THE STICK OF A PLAYER THAT A RE-HOME BROUGHT BACK (its design and gates first, the step 1 plan's §3.77; no
    new field or arm); the word answers neither (oooo) nor the data for (cccc), asked each alone; HR5's coverage of
    2b–2g, the cluster gates, the window session and the merge of the new `perf` wait for their own words.
    ★ PH50's BUILD, F4 (2026-12-17; the step 1 plan's §3.77–§3.80; NOT A RULING; COMMITTED AND PUSHED on PH51's word;
    the commit of 2d–2g is `94af5bab`; no new field or arm): WHOEVER A COMMIT TOLD WHERE A THING WENT IS TOLD WHERE ITS
    RE-HOME TOOK IT — the orchestrator sends the gateway the directory's head of the player at the re-home and at each
    re-drive; the gateway moves the stick and the picture by the commit's own step (`move_to_holder`), believes a head
    by its fence only, and hears "the player is here" from the route's own shard only; THE JOIN (the input slot takes
    the body that landed with no client: one player, one body); a hull's note names the parent that holds it; D-36's
    wedge after a re-home and
    (kkkk) CURED: back after 35 ticks, the stick answers in 3 ticks, the hand-over ends after 38 (before: never); the
    gates on two pairs of realms FAILED before and PASS, each of the 17 controls fails a gate; ★ FIVE OLDER FAULTS FOUND
    BY THE RED RUNS AND A REVIEW'S CELLS: A LATE PROMOTE STOPPED THE GALAXY'S SHARD (part 2b's guard did not know a body
    owned at an older fence; CURED, G-OLDER-BODY); a body with no client asked for a crossing (CURED, G-NO-CLIENT); AN
    OLD CROSSING REQUEST WAS SAID AGAIN after the thing came back inside (CURED: A REQUEST IS SAID AGAIN ONLY WHILE IT
    IS TRUE, G-TRUE-REQUEST, §3.79); THE FROZEN PICTURE (a shard that starts again under its own number counts its
    frames from 0, and each client dropped them for as long as the old process had run; CURED: THE ORDER OF A
    SUBSCRIPTION'S FRAMES, the universe tick first, then the count, `FrameOrder`, the one gate of every client, no new
    data; G-NEW-SHARD, §3.80); a hull has two lifecycle rows after each ordinary crossing (NOT CURED, (xxxx): its cure
    touches the ruling of 2026-08-15 item 11, the owner's word); the matrix 44 PASS and M4 (f) as registered; registered
    D-PHYS-1 (rrrr)–(zzzz), among them a log-out in an outage (the hand-over stays open, the body flies on) and the late
    second holder of a cut-off shard, proposed as one later fix, F6; owed: HR5's coverage, the cluster gates, the window
    session; NEXT (the track's): one move onto the new `perf`.
    ★ PH51 (2026-12-17, "Agree, proceed"): F4 COMMITTED in one commit and PUSHED to the track's own branch, forward from
    `94af5bab` with no rebase, with the two things outside F4 that the question named (the order of a subscription's
    frames in the shared wire crate and in the game's client; a note in the connection plane's design); each "not
    committed" of F4 now reads "committed and pushed on PH51's word"; the merge of the new `perf` waits for its own word
    (the report said that the track asks for it separately); PROCEED: F5 starts, THE THINGS AT REST (D-PHYS-1 (pppp) and
    (qq)), its design and gates first (the step 1 plan's §3.81).
    ★ PH51's BUILD, F5's PART A AND ITEM 4 (2026-12-17; the step 1 plan's §3.81–§3.82; NOT A RULING; COMMITTED AND
    PUSHED on PH53's word; the commit of F4 is `ee27210b`; no new field or arm): A THING AT REST COSTS THE CONTAINMENT
    NOTHING (the scan keeps no row of it: 10 000 crates 0.62 ms → 0.08 µs a tick; (pppp) CURED) and THE REALM READS ITS
    OCCUPANCY FROM THE BOOK TOO (the beat before the empty return; no byte changes today); the pass
    `StillThings::walk_at_rest` and a fence that lists the fold alone; G-REST-ROWS, G-REST-DWELL and G-REST-EDGE FAILED
    on `ee27210b` as predicted and PASS, G-OCCUPIED and its control, the older gates as before; THE PRODUCT MEASURED
    (G-PARKED: 0.08–0.14 µs a pair, 10 000 observers beside 100 parked hulls 0.13–0.14 s a tick; the prediction FAILED
    low at 1 and 10 hulls); THE TRIAL OF FORM 2 (work tree only): 133 ms → 23 µs, a parked hull's demand ends at the
    last crate's rest, vd-sim 882 and G-COUNT pass, a destination that stops NOT RUN (no test topology stops a realm,
    (aaaaa)); registered (aaaaa)–(ccccc); ★ THE ONE QUESTION OWED: form 1 or form 2 of the fold (§3.81 item 5; the track
    recommends form 2).
    ★ PH52 (2026-12-17, "I think Form 2 would be good, but in that case the occupant (crate) should be absolutely stale
    for quite some time, and we should have the guarantee that it will be there when the shard is booted again"; "With
    players we should not kill shard, even if they are stale"): FORM 2 ON TWO CONDITIONS — A THING AT REST STOPS LOOKING
    ONLY AFTER A DWELL (the track proposes 60 s, NOT RULED), AND ITS ROW IS ON THE DISK OF ITS REALM'S OWN STORE BEFORE
    THAT, SO IT COMES BACK WHEN THE REALM BOOTS AGAIN; A REALM THAT HOLDS A PLAYER NEVER STOPS (the track's reading,
    NOT RULED: a realm whose only things are dormant may stop; today's `speaks_for` already counts each player, a gate
    proves it); the design and gates first (the step 1 plan's §3.83: the row follows the rest, the proof by the store's
    block-on-prior commit, the pin, the boot's one scan); no new field or arm; F5 stayed not committed until PH53's
    word.
    ★ PH52's BUILD (2026-12-18; the step 1 plan's §3.84; NOT A RULING; COMMITTED AND PUSHED on PH53's word; no new field
    or arm): FORM 2 ON THE OWNER'S TWO CONDITIONS — a thing at rest stops looking only after its dwell (60 s, NOT RULED)
    AND its row's proof on the disk of its realm's own store (`stub/rest_rows.rs`: one row a thing, tag 22; the proof by
    the store's block-on-prior commit; a woken thing pinned until its delete is on the disk); THE BOOT WAITS FOR ITS
    WRITER (`Store::flush`), THEN READS THE ROWS IN ONE SCAN, each thing back at its place; a player keeps its realm
    awake (G-PLAYER-STAYS); TWO DEFECTS FOUND BY READING AND CURED (a row read at a boot proven by the life's first
    commit; the production store's read sees only the written batches, so the boot waits first); 13 gates PASS on both
    shard kinds, each control FAILED as predicted, vd-sim 895 PASS; 10 000 dormant crates beside 100 parked hulls
    20.12 µs a tick (133 ms after F5's Part A), a burst of 10 000 rests 14.58 ms once, a boot of 10 000 rows 12.78 ms
    once; registered (ddddd)–(hhhhh) (no real restart RUN; A REALM THAT BOOTS ON ANOTHER NODE STARTS WITH NO ROWS, so
    the guarantee holds on the same node; a restored thing wakes when its fine ground loads).
    ★ PH53 (2026-12-18, "Commit and push please"; "… in the future, would it be possible to scale horizontally while
    keeping world persistance?"): F5 AND PH52 COMMITTED in one commit and PUSHED to the track's own branch, forward from
    `ee27210b` with no rebase; each "NOT COMMITTED" of F5 and PH52 now reads "committed and pushed on PH53's word"; THE
    QUESTION ANSWERED (the track's answer, NOT A RULING): YES, because one writer holds each realm (the lease and its
    fence), the durable rows pass one seam (`Store`), and the design puts each realm's database on a persistent volume
    keyed by the realm (`identity_persistence.md` §5.1 and §9); so a store that every machine can reach is a new
    implementation of `Store`, with no change in the game's code; that store must refuse a commit at an old fence (§1's
    rule 1 at the store); its form is P7's (a network volume for a group of realms, a replicated database with the fence
    in each commit (the track's recommendation), or each batch in an object store); one crowded realm on many machines
    is a larger change that the design defers (§5.1); D-PHYS-1 (eeeee); FOUND AT THE FETCH: the remote `perf` is at
    `e2e78889`, and its B403 builds a part of step 2, the air (a realm's medium in the drag of a driven child); the
    dwell stays the track's 60 s (PH30); not a "proceed".
    ★ PH54 (2026-12-18, "Agree, please roceed."): THE MOVE ONTO THE NEW `perf` IS ONE MERGE IN THE WORK TREE (the step 1
    plan's §3.85; NOT A RULING; COMMITTED AND PUSHED on PH55's word): the remote `perf` at `e2e78889` merged over
    `63454aa3` (not a rebase); five files in conflict cured by the track's decisions under PH30 (the law keeps both
    sides; the realm's store keeps tag 21, the far words, and 22, the things at rest; THE REALM'S MEDIUM JOINS
    `RealmFacts`; the track's split step takes B403's air); B403's AIR IN THE TRACK'S EXACT STEP (the drag acts on the
    velocity relative to the air, `vd_core::law::drag_over_in`, the exact solution in a steady wind; the air read once a
    step); THE WIRE: `perf`'s 49 (the far words) stays, the track's 49 to 53 become 50 to 54, `PROTO_MINOR` 54, the
    floor 50 ((llll) closed); `perf`'s medium test CORRECTED to the exact drag (0.012039 against 0.012054 m/s, within
    one write of the velocity grid); TWO PREDICTIONS FAILED AS WRITTEN: 17 tests on test worlds built by hand with no
    medium (cured in the fixtures, then PASS) and 3 tests of the client's disk cache, `perf`'s own since B399 (D-PHYS-1
    (lllll), the terrain track's); the other targeted runs PASS, the matrix 44 PASS and M4 (f) as registered, clippy
    clean; registered (iiiii) a walker and a loose thing feel no air, (jjjjj) a change of the air wakes no body at rest,
    (kkkkk) the air read once a step; owed: HR5's coverage, the cluster gates.
    ★ PH55 (2026-12-18, "Yes, go. Then proceed according to the plan please. Remember, all only based on laws, extremely
    generic, so it can be applied on any planet to any object, including realms (like falling ship realm, landing,
    etc)"): THE MERGE COMMITTED in one commit and PUSHED to the track's own branch, forward from `63454aa3` with no
    rebase; each "NOT COMMITTED" of PH54 now reads "committed and pushed on PH55's word"; ★★ THE OWNER'S CONDITION ON
    EVERY BUILD: ONLY BY LAW, EXTREMELY GENERIC — any planet, any object, a realm included (a ship realm that falls, a
    landing); the track's reading, NOT RULED: no step names a kind of thing, a kind of realm or a body; a law reads only
    what a thing states about itself and what its realm is told (a body's constants from its told charter, an Earth
    number only as a named calibration); a hull falls, lands, rests and crosses by the same code as a walker and a
    crate; (iiiii) is the gap under it (the drag's law is generic, but only a hull states drag facts), cured in step 2;
    PROCEED BY THE PLAN: F6, THE OPEN ENDS OF A HAND-OVER IN AN OUTAGE (the physics plan's section 4.1), its design and
    gates first (the step 1 plan's §3.86), its cures by the crossing's own facts for every thing that crosses.
    ★ PH55's BUILD, F6-1 (2026-12-18; the step 1 plan's §3.86 items 1–4; NOT A RULING; COMMITTED LOCALLY on PH56's word,
    pushed by PH57; no new field or arm): THE LATE SECOND HOLDER CURED (D-PHYS-1 (uuuu)) — EACH COMMIT THAT MOVES A
    THING AWAY FROM A SHARD ORDERS THAT SHARD TO DEMOTE at the commit's fence; a re-home's commit also orders the first
    destination and the holder that the directory named before (`SagaAction::DemoteFormer`, again at each re-drive);
    only the promoter's `PromoteAck` moves a promoting hand-over; A SHARD FENCES A COPY THAT NEVER SIMULATED THERE (a
    held promote of the older fence comes late); A HOLD ONLY AT THE SOURCE; a player and a hull run its gates
    (G-DEMOTE-FIRST, six cases on two shard kinds; G-DEMOTE-FORMER; G-OWN-PROMOTE-ACK; G-FORMER-HOLDER with no ghost;
    G-FORMER-HOLDER b; G-FORMER-HULL); each of the eight controls FAILED as predicted; vd-sim 899, vd-node 246, the
    matrix 45 and M4 (f) as registered; nothing a tick; registered D-PHYS-1 (mmmmm)–(ppppp); owed: HR5's coverage, the
    cluster gates; NEXT F6-2 ((rrrr), the log-out after the commit), its red run first.
    ★ PH56 (2026-12-18, "COmmit and proceed"): F6-1 COMMITTED LOCALLY in one commit, pushed by PH57 (PH56 named no
    push); each "NOT COMMITTED" of F6-1 now reads "committed locally on PH56's word"; PROCEED: F6-2, the log-out after
    the commit (D-PHYS-1 (rrrr); the step 1 plan's §3.86 item 5), its red run first.
    ★ PH56's BUILD, F6-2 (2026-12-18; the step 1 plan's §3.86 item 5; NOT A RULING; COMMITTED AND PUSHED on PH57's word;
    no new field or arm): THE LOG-OUT AFTER THE COMMIT CURED (D-PHYS-1 (rrrr)) — A HAND-OVER WHOSE SESSION HAS NO HEAD
    AT A DEADLINE ENDS AS A LOG-OUT ENDS (`SagaEvent::SessionEnded`: before the commit it aborts and clears its lock,
    after it it is done); the orchestrator revokes the record at the hand-over's fence and sends the head with no record
    to each shard that the hand-over named (`SagaAction::EndSession`); A HEAD WITH NO RECORD REMOVES EACH GRANTED COPY
    AND EACH ADOPTING SLOT of the thing (a login before its grant stays); a hull and a loose thing name no session;
    G-LOG-OUT-OUTAGE (four cells on two pairs of realms; nothing left 6–25 ticks after the log-out), G-NONE-HEAD (six
    cases on two shard kinds) and G-SESSION-ENDED PASS; each of the three controls FAILED as predicted; two predictions
    FAILED AS WRITTEN (fixtures with no head of the session, cured in the fixtures); vd-sim 908, vd-node 252, the matrix
    52 and M4 (f) as registered; nothing a tick; registered D-PHYS-1 (qqqqq)–(vvvvv); owed: HR5's coverage, the cluster
    gates; NEXT the owner's word on F6-2's commit, then F6-3 ((yyyy), the quick turn), its red run first.
    ★ PH57 (2026-12-18, "Commit, push, proceed with the fixes. Please make it robust once and for all. We need to go to
    the physics, i do understand that it's all are prerequisits"): F6-2 COMMITTED in one commit and PUSHED with F6-1
    (`c3a640a6`) to the track's own branch, forward from `c5b5556d` with no rebase; each "NOT COMMITTED" of F6-2 now
    reads "committed and pushed on PH57's word"; PROCEED: THE FIXES, ROBUST ONCE AND FOR ALL (the track's reading,
    NOT RULED: the list of every open end of a hand-over, classed by what it can do to a player; each item that can lose
    or double a thing, strand a hand-over or a stick, or cost a pass at each tick built, its red run first; THE CLOSING
    GATE a sweep of random faults over the real crossing path that checks HR2's laws at each tick; an item that needs a
    later phase or the owner's word stays registered with its reason; the design first, the step 1 plan's §3.87); THEN
    THE PHYSICS (step 1's close, then step 2).
    ★ PH57's BUILD, F6-3 (2026-12-18; the step 1 plan's §3.86 item 6; NOT A RULING; COMMITTED AND PUSHED on PH58's word;
    no new field or arm): THE FLUSH ASKS THE SCAN'S OWN QUESTION AGAIN — a flush whose crossing is not true any more is
    answered at once (`Rejected` at the flush's step; `stub::saga_arms::answer_not_true`); a hull's flush asks its LED
    point on both sides; the orchestrator cancels only on the source's refusal while no flush landed
    (`flush_refusal_cancels`); the kept flush of D-TERRAIN-5 item 15, its retry and its three counters gone; (yyyy)
    CURED: a player's quick turn open 8 ticks (32 before), its stick stops it 4 ticks after it is let go (28 before), a
    hull's late request makes no new head; G-FLUSH-NOT-TRUE, G-FLUSH-REJECT, the quick turns and G-LATE-REQUEST PASS,
    each of the three controls FAILED as predicted; vd-sim 907, vd-node 255, the matrix 54 and M4 (f) as registered; one
    clause FAILED AS WRITTEN (the abort's reply waits for its 8-tick cadence from the rig's tick 0; the test corrected);
    registered (wwwww), a gentle turn still crosses twice; owed: HR5's coverage, the cluster gates; NEXT S0, the sweep's
    tool (§3.87).
    ★ PH58 (2026-12-18, "Please commit and push. What;s next?"): F6-3 AND §3.87's DESIGN COMMITTED in one commit and
    PUSHED to the track's own branch, forward from `8cca8d20` with no rebase; each "NOT COMMITTED" of F6-3 and of §3.87
    now reads "committed and pushed on PH58's word"; THE ANSWER (the track's, §3.87's order; not a ruling): S0, the
    sweep of random faults over the real crossing path (G-SWEEP), and its first run on the code after F6-3; then the
    cures in reach by class, each with its red run first (class 1 F7-1; class 2 F7-2 to F7-5; class 3 F6-5, F7-6, F7-7,
    F7-8 and F6-4; class 4 F7-9); the close (four runs of new seeds pass); the owner's questions Q1 to Q4 together; then
    the physics (step 1's close, then step 2, the air, with (iiiii) first); PH57's PROCEED STANDS (the track's reading,
    NOT RULED: PH57 asked for the whole list of the fixes, and S0 is a part of it), so S0 starts.
    ★ PH58's BUILD, S0 (2026-12-18; the step 1 plan's §3.88; NOT A RULING; COMMITTED AND PUSHED on PH59's word; test and
    harness code only, no new field or arm): THE SWEEP OF RANDOM FAULTS OVER THE REAL CROSSING PATH (G-SWEEP) BUILT AND
    RUN 13 TIMES — 600 seeds of two rigs (a walker, a crate and a flown hull through System 7, System 8, the galaxy, a
    hull's realm and a planet), six fault classes (a fault at a hand-over's step among them), HR2's laws at each tick
    and after the tape; the rigs run the shipped re-dials and cloud D-3 set at 20 Hz (H20, H21; the reaper off); 22
    corrections of the tool (H1 to H22); run 13: 349 red seeds, each with an item; (aaaa) SETTLED, (ppppp) closed for
    the sweep; TWELVE NEW ITEMS, D-PHYS-1 (xxxxx) to (jjjjjj): class 1 N3, N5 (a promote acknowledged with no hull, no
    player), N6 (the reaper of a dead shard), N8 (a realm's self-fence drops its loose things); class 2 N1 (a restarted
    shard mints old player ids), N10 (a false death promotes while the source runs); class 3 N7, N9 (the dead-shard
    rules read a pulse: no re-home fires), N11 (the gateway fences a session for good), N12 (a held stick never
    expires); class 4 N2, N4; ★ AN ORCHESTRATOR OUTAGE OF ABOUT 2.5 s FENCES THE WHOLE CLUSTER (with N8 and N11 a loss;
    the track's conclusion, NOT RULED: a self-fence must be a pause); control (2) HOLDS, control (1) shows nothing until
    N9's cure; 13 of 14 pins red by design; NEXT (the track's): N9's cure first, then the classes in order (§3.88
    section 9), the pause a design first; owed: HR5's coverage, the cluster gates.
    ★ PH59 (2026-12-19, "Proceed"): the word answers the one question that the report asked, so the track reads it as
    the yes to that question (the track's reading, NOT RULED; as PH51's "Agree, proceed"): S0 COMMITTED in one commit
    and PUSHED to the track's own branch, forward from `c37ca685` with no rebase, with its 13 red pins and its six parts
    red by design; each "NOT COMMITTED" of S0 now reads "committed and pushed on PH59's word"; PROCEED: F8-1, N9's cure
    (D-PHYS-1 (gggggg): the dead-shard rules of a hand-over read the latch, never the pulse), its design and gates first
    (the step 1 plan's §3.89), then its red run; S0's control (1) again after it; FOUND AT THE FETCH: the remote `perf`
    is at `8f40f7cb` (B407 to B409, the weather's drawing; no file of the crossing or of the law).
    ★ PH59's BUILD, F8-1 (2026-12-19; the step 1 plan's §3.89; NOT A RULING; COMMITTED AND PUSHED on PH60's word; no new
    field or arm): THE DEAD-SHARD RULES OF A HAND-OVER READ THE LATCH, PAST D-3's REASSIGN HORIZON — each rule reads the
    orchestrator's latch of a death (the pulse gone) and acts only past `F + lease_ttl + max` (F the first notice of the
    latching run; 0 where the renewals are off), as D-3's reaper; N9 (gggggg) CURED: every unit gate and both N9 pins
    PASS, each of the three controls FAILED as predicted; the sweep's run 14 (run 13's 600 seeds) 313 red, none with N9,
    each with a registered item; a hand-over toward a dead shard ends 148 to 155 ticks after the death's first held
    message; control (1) HOLDS now (the re-home fires); one prediction FAILED AS WRITTEN (an older test with an order
    the runtime never runs, corrected); H23 (B_end 639); registered (llllll), (mmmmmm); (mmmmm) and N6's loss RUN; owed:
    HR5's coverage, the cluster gates; NEXT F7-1 with N3 and N5.
    ★ PH60 (2026-12-19, "Yes, then proceed"): F8-1 COMMITTED in one commit and PUSHED to the track's own branch, forward
    from `a5cfb0f0` with no rebase, with the two N9 pins green; each "NOT COMMITTED" of F8-1 now reads "committed and
    pushed on PH60's word"; a count CORRECTED before the commit (9 of run 13's 10 seeds with N10 lose their N10 line on
    F8-1's build, not 7); PROCEED: class 1's F7-1 with N3 and N5 (D-PHYS-1 (ff), (zzzzz) and (bbbbbb): a promote is
    acknowledged only by a shard that holds the thing, and a refusal after the commit brings the thing back), its design
    and gates first (the step 1 plan's §3.90), then its red run; FOUND AT THE FETCH: the remote `perf` is at `a27c3f7f`
    (B410 to B412, the weather's drawing; no file of the crossing or of the law).
    ★ PH60's BUILD, F7-1 (2026-12-19; the step 1 plan's §3.90; NOT A RULING; COMMITTED AND PUSHED on PH61's word; no new
    field or arm): A PROMOTE IS ACKNOWLEDGED ONLY BY A SHARD THAT HOLDS THE THING — a shard answers each other promote
    "no copy" (the loose lane's `PromoteProof`, minor 54); a hull's envelope journals its adopt ((ff) CURED); A RUN OF
    "NO COPY" ANSWERS AS OLD AS THE ABORT BUDGET LANDS THE THING FROM ITS BYTES at the live owner of the realm of its
    flushed place (its source when it goes up, its destination when it goes down: CORRECTED after the runs; a silence
    ends the run); PART (d), THE OVERTAKEN END: an acknowledged hand-over whose thing's head names a newer fence ends at
    its next deadline; N3 (zzzzz) and N5's acknowledgement forms (bbbbbb) CURED, (ssss)'s wait without end too; every
    gate PASSES, each red run FAILED as predicted; the pins 7 pass (3 before); the sweep's run 16 306 red (313 in run
    14), no new red seed, each with a registered item; two predictions FAILED AS WRITTEN (C-b's first form; C-c's pins:
    rule (b) alone cures N3) and one older cell NOT PREDICTED; the orchestrator takes the build before the shards; H24;
    registered D-PHYS-1 (nnnnnn) to (rrrrrr), among them the loop behind a cut gateway and the picture's catch-up after
    a gap with no holder; owed: HR5's coverage, the cluster gates; NEXT: N6's cure (F8-2), then the pause (F8-3).
    ★ PH61 (2026-12-19, "How much work is need to be done in the fixes of the sharding?" → "Proceed with the fixes. We
    need to have a robust and scalable solution"; asked whether that word names F7-1's commit: "Commit and push
    (Recommended)"): THE ANSWER (the track's, NOT A RULING): 17 parts are left (F8-2 to F8-8, F7-2 to F7-9, F6-4, F6-5),
    then the close and the questions Q1 to Q4, about 7 to 11 days at the week's pace; run 16's red seeds by the fix that
    each needs (the pause 104, F8-4 115 more, F8-7 66 more, F8-8 9 more, the rest 10; 2 stay red, (eeeee), P7); F7-1
    COMMITTED in one commit and PUSHED to the track's own branch, forward from `2bb1529a` with no rebase; each
    "NOT COMMITTED" of F7-1 now reads "committed and pushed on PH61's word"; THE FULL LIST (the track's reading, NOT
    RULED: the whole of §3.88 section 9, each part robust and scalable by the conditions of PH47 and PH48); PROCEED:
    class 1's F8-2, N6 (D-PHYS-1 (cccccc): a reaper keeps a key that a live hand-over owns), its design and gates first
    (the step 1 plan's §3.91), then the pause (F8-3); FOUND AT THE FETCH: the remote `perf` is at `fb66e7fe` (B413, the
    dust; no file of the crossing or of the law).
    ★ PH61's BUILD, F8-2 (2026-12-19; the step 1 plan's §3.91; NOT A RULING; COMMITTED AND PUSHED on PH62's word; no new
    field or arm): A REAPER LEAVES A KEY THAT A LIVE HAND-OVER OWNS (one index of the live hand-overs by their thing,
    `LiveSagas`; the launcher's reaper, the sweep's spare and D-3's reaper read it) AND THE LAUNCHER'S WORD IS A DEATH
    THAT THE HAND-OVER READS (a retired party latched at the first deadline); N6 (cccccc) CURED: the N6 pin PASSES (the
    re-home lands the hull at the spare at tick 977); every gate PASSES, both controls FAILED as predicted; the sweep's
    run 17 305 red seeds (306 in run 16), each with a registered item; the pins 8 pass; three predictions FAILED AS
    WRITTEN; FOUND IN THE BUILD and cured: the demand-spawning orchestrator sweeps its reconciler at each tick, and the
    first form read the index for every key (5.6 to 6.5 ms a pass at 100 000 keys; the form kept 2.05 to 2.70 ms, the
    older pass itself); a loose hand-over's test fixture named a realm's key (corrected); registered (ssssss), (tttttt)
    (the older pass at each tick, F8-9 proposed), (llllll) amended; owed: HR5's coverage, the cluster gates; NEXT: the
    pause (F8-3), its design first.
    ★ PH62 (2026-12-19, "Yes, proceed with the fixes"): F8-2 COMMITTED in one commit and PUSHED to the track's own
    branch, forward from `2d38240f` with no rebase; each "NOT COMMITTED" of F8-2 now reads "committed and pushed on
    PH62's word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 1's F8-3, THE PAUSE (N8
    (ffffff), N10 (hhhhhh), N11 (iiiiii)), its design and gates first (the step 1 plan's §3.92), with D-7's declared
    drop and D-37's cell 1 read again (the owner's word where either is a ruling).
    ★ PH62's BUILD, F8-3 (2026-12-19; the step 1 plan's §3.92; NOT A RULING; COMMITTED LOCALLY on PH63's word, pushed by
    PH64; no new field or arm): THE PAUSE — A REALM WHOSE LEASE IS NOT CONFIRMED PAST THE GRACE PAUSES AND KEEPS ITS
    THINGS (each copy of a player `Paused` at its fence, each hull's lease in the paused set, each loose thing in its
    book; nothing steps, no owner act leaves), THE REALM'S OWN HEAD RESUMES IT OR RELEASES IT (the loose things dropped
    only where another holder took the realm), EACH PAUSED THING'S OWN HEAD RESUMES IT, FENCES IT OR KEEPS IT, no thing
    catches up the paused time, and THE GATEWAY PAUSES A SESSION THE SAME WAY (its own head resumes it or closes the
    client); N8 (ffffff), N10 (hhhhhh) and N11 (iiiiii) CURED: run 18 (the same 600 seeds) 205 red seeds against 305,
    none with N8, N10 or N11, each with a registered item ("at most 201" FAILED AS WRITTEN); 5 of the 6 pause pins PASS,
    the planet N11 pin red by N4 (an older item that the old fence hid); TWO FAULTS FOUND AND CURED (a late demote
    released a paused hull: one guard reads the paused lease too; the resume told every client that each paused player
    left: THE PICTURE RESUMES WITH ITS COPIES, one cadence at most); G-PAUSE-COST's first form FAILED AS WRITTEN (the
    test's own check; the vanish), corrected, then PASS; D-7's drop and D-37's cell 1 read again, no ruling covers them;
    registered (uuuuuu) to (yyyyyy) (among them the liveness signal of transfer_protocol §4.3, not built); owed: HR5's
    coverage, the cluster gates; NEXT: F8-4 (N1).
    ★ PH63 (2026-12-19, "Commit and proceed"): F8-3 COMMITTED LOCALLY in one commit, forward from `6a90fd74` with no
    rebase (PH63 named no push; PUSHED BY PH64); each "NOT COMMITTED" of F8-3 now reads "committed locally on PH63's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 2's F8-4, N1 ((xxxxx), a shard that
    starts again mints the player ids of its first life), its design and gates first (the step 1 plan's §3.93), then its
    red run.
    ★ PH63's BUILD, F8-4 (2026-12-19; the step 1 plan's §3.93; NOT A RULING; COMMITTED AND PUSHED on PH64's word; no new
    field or arm): EACH MINT OF A LIFE STARTS AT THE LIFE'S OWN DRAW — `LifeDraw` (`vd_sim::io`, D10's `AdoptLife`
    renamed), drawn from the operating system at each boot of a shard and now of a gateway: a shard's player ids (the
    seq starts at the draw and wraps at 2^64) and a gateway's session ids (`session_seed` XOR the draw); only a
    constructor that takes the draw builds a mint; N1 (xxxxx) CURED: the two N1 pins and N5's System 7 pin PASS (the
    pins 16 pass, 6 red by design), the sweep's run 19 has no N1 line (110 red seeds against 205; "87" FAILED AS
    WRITTEN: in 23 seeds N1 hid a later registered item); ★ G-GATEWAY-RESTART RAN AN OLDER TAKEOVER FIRST: after a
    gateway's restart a new login took the player of another account (the session id came again), now a new session and
    a new player; G-MINT-LIFE, G-MINT-WRAP, G-MINT-RANGES (its prediction corrected before its run), G-MINT-SIZE and
    G-SESSION-LIFE PASS; the three controls FAILED as predicted; registered (mmmmm) amended (a stale input slot after a
    re-home), (rrrrr) RUN, (zzzzzz) (the session's two checks that remain); owed: HR5's coverage, the cluster gates;
    NEXT: class 2's F7-2 ((ll)), its design first.
    ★ PH64 (2026-12-19, "Commit, push and proceed"): F8-4 COMMITTED in one commit and PUSHED with F8-3 (`7dc4ecd0`) to
    the track's own branch, forward from `6a90fd74` with no rebase; each "NOT COMMITTED" of F8-4 now reads "committed
    and pushed on PH64's word", and each "committed locally on PH63's word" of F8-3 adds "pushed by PH64"; PROCEED (the
    track's reading, NOT RULED: PH61's full list stands): class 2's F7-2, (ll) (F1c: a realm that fences itself stops
    each child that it holds by a lease), its design and gates first (the step 1 plan's §3.94), which reads first what
    F8-3's pause already does for a child that a realm holds by a lease; then its red run.
    ★ PH64's BUILD, F7-2 (2026-12-19; the step 1 plan's §3.94; NOT A RULING; COMMITTED AND PUSHED on PH65's word; no new
    field or arm): (ll) CURED — F8-3's PAUSE ALREADY STOPS EACH CHILD WHOSE LEASE A REALM HOLDS (the red run: F7-2's own
    example, the source of a hull's crossing cut off while the hull flies out, PASSES on `c9f901b4` as the new pin
    G-LL-SOURCE, with the three older pins of (ll)'s forms), AND AT A RELEASE EACH PAUSED THING READS ITS OWN HEAD:
    where the realm's head names another holder, each paused copy and each paused hull reads its own key's head
    (`ask_at_release`, `RealmPause.asking`), asks again at each recheck until its answer comes, and ends where another
    holder has a newer fence (a ghost, a released hull); any other head keeps it paused, the only copy
    (`release_heads_kept`); (wwwwww) ANSWERED; G-RELEASE-HEADS (two shard kinds), G-RELEASE-KEEPS and
    G-RELEASE-ASKS-AGAIN FAILED before and PASS (ASKS-AGAIN's answers corrected before the build's run, its counters
    added after its first run); both controls FAILED as predicted; the pins 17 pass and 6 red by design; the sweep's run
    20 the same 110 red seeds and items as run 19, as predicted; registered (aaaaaaa) to (ddddddd) (among them a paused
    thing whose head names the released shard stays there: D-37's Slice 4 with P7); owed: HR5's coverage, the cluster
    gates; NEXT: class 2's F7-3 ((jj), (hhhh), (mm)), its design first.
    ★ PH65 (2026-12-19, "Commit, push and proceed"): F7-2 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `c9f901b4` with no rebase; each "NOT COMMITTED" of F7-2 now reads "committed and pushed on PH65's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 2's F7-3, (jj), (hhhh) and (mm) (a
    revoke keeps the key's fence: the directory's next grant of a key with no record starts past the largest fence that
    it gave that key), its design and gates first (the step 1 plan's §3.95), then its red run; FOUND AT THE FETCH: the
    remote `perf` is at `bb601bdd` (B414 to B416, the far canopy and the coast's ring; no file of the crossing or of the
    law).
    ★ PH65's BUILD, F7-3 (2026-12-19; the step 1 plan's §3.95; NOT A RULING; COMMITTED AND PUSHED on PH66's word; no new
    field or arm): A REVOKE KEEPS THE KEY'S FENCE — THE DIRECTORY'S WATER: `DirectoryCore` keeps one value, the largest
    fence that a revoke took, and the first grant of a key with no record starts past it; the orchestrator's store
    writes it as one record (the family 8, `DirectoryWater`) in the commit of its revoke, and a restart restores it; A
    SESSION THAT WAITS FOR ITS MINT TAKES THE GRANTED FENCE of a head that names its gateway; so a key's fence never
    comes again (the fence's own rule); (jj) and (hhhh) CURED, (mm)'s false keep CURED; G-WATER-SEAM,
    G-LATE-AFTER-REVOKE, G-JJ (two shard kinds), G-GATEWAY-GRANTED-FENCE and G-LOGIN-AFTER-LOGOUT (the real path through
    a gateway and a shard) FAILED before and PASS, with G-WATER; the three controls FAILED as predicted (control 3's
    number FAILED AS WRITTEN); one older gateway test FAILED, NOT PREDICTED (it asserted the rule that F7-3 replaces),
    CORRECTED; the pins 17 pass and 6 red by design; the sweep's run 21 the same 110 red seeds and items as run 20, as
    predicted; the cost one comparison at each revoke and first grant and one record of 2 to 11 bytes in a commit that
    the tick writes anyway; registered (eeeeeee) (after a revoke the first realm that asks still takes the key: the
    older copy alone, F7-8), (fffffff) and (ggggggg); owed: HR5's coverage, the cluster gates; NEXT: class 2's F7-4
    ((ooooo)), its design first.
    ★ PH66 (2026-12-19, "Commit, push, proceed"): F7-3 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `48995629` with no rebase; each "NOT COMMITTED" of F7-3 now reads "committed and pushed on PH66's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 2's F7-4, (ooooo) (the two windows
    of F6-1's order to demote: an order that comes to a former destination past the life of its hand-over's rows, and an
    orchestrator that dies after the hand-over ended but before its order reaches the former destination), its design
    and gates first (the step 1 plan's §3.96), which reads the two windows in the code first; then its red run; FOUND AT
    THE FETCH: the remote `perf` is still at `bb601bdd`.
    ★ PH66's BUILD, F7-4 (2026-12-20; the step 1 plan's §3.96; NOT A RULING; COMMITTED AND PUSHED on PH67's word; no new
    field or arm): A COPY KNOWS THE HAND-OVER THAT PLACED IT (`Dot::placed_by`, set at a promote and at a re-home's
    landing; an order's test of its source has no W) AND A REFUSED RENEWAL GETS THE KEY'S HEAD (D-3's net, moved from
    F7-6; the existing reply); THE STALE HOLDER (`stub/stale.rs`): a shard that holds a thing at an older fence than a
    head of another holder stops holding it (a player's owned copy becomes a ghost, a hull is released), except where
    its crossing from that shard is in flight; a ghost of a newer holder renews no lease; a head that names the shard
    never lowers a held lease; (ooooo), (sssss) and (eeee) (the lowered lease) CURED; every gate FAILED on `e99c7fdc` as
    predicted and PASSES (G-ORDER-PAST-W, G-STALE-COPY, G-STALE-LEASE (renamed; its case (d) for the guard),
    G-RENEW-SET, G-RENEW-ANSWER, G-NET-END, G-NET-QUIET); F1b's row 11 FAILED, NOT PREDICTED, CORRECTED; the matrix's
    G-LOWERED-LEASE FAILED, NOT PREDICTED (an older head lowers the lease no more), CORRECTED; the five controls FAILED
    as predicted, four results NOT PREDICTED; THE TRAFFIC MOVES THE TIMING (the fabric draws each delivery from one
    seeded stream): N7's pin PASSED, NOT PREDICTED, and is re-aimed (H27), then the pins 17 pass and 6 red; the sweep's
    run 22 has 110 red seeds, 4 new and 4 gone, each new one green with the answer and the renewal set off; the cost 16
    bytes a copy and 0 to 2 answers over 11 to 12 crossings (294 with the old renewal set); registered (hhhhhhh) (A
    LOOSE THING THAT LEAVES A HULL'S REALM BEFORE THAT REALM HEARS ITS NEW PARENT IS LOST; older; class 1; F8-10
    proposed), (iiiiiii) and (jjjjjjj); owed: HR5's coverage, the cluster gates; NEXT: class 2's F7-5 ((ww)), its design
    first.
    ★ PH67 (2026-12-20, "Commit, push, and proceed"): F7-4 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `e99c7fdc` with no rebase; each "NOT COMMITTED" of F7-4 now reads "committed and pushed on PH67's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 2's F7-5, (ww) (a registration of a
    copy at the seam is one per entity: a player that walks from realm A to B, to C and back to B before the chain's
    delete overwrites B's registration toward A, and A keeps a copy of the player at its seam), its design and gates
    first (the step 1 plan's §3.97), which reads the registration of a copy at the seam in the code first; then its red
    run; FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
    ★ PH67's BUILD, F7-5 (2026-12-20; the step 1 plan's §3.97; NOT A RULING; COMMITTED AND PUSHED on PH68's word; no new
    field or arm): ONE ENTRY FOR EACH COPY AT THE SEAM — the book of copies (`GhostColliderRegistration`) is keyed by
    the thing and the node that keeps the copy (its calls `register`, `get`, `of`, `of_mut`); a promote or a re-home
    from another node adds its entry beside the older one, from the same node it replaces that node's entry; the sweep
    ends each entry with its own delete; the join moves each entry of the thing; (ww) CURED, and ★ ITS CLASS CORRECTED
    to 4 (the kept copy is not drawn, holds nothing and renews nothing; it costs its realm's passes at each tick);
    G-COPY-SOURCES and M15 (a player dips from the galaxy into System 8 and back, then logs out) FAILED on `5cd65fde` as
    predicted and PASS; G-COPY-SAME-SOURCE, G-COPY-JOIN and G-IDENTICAL PASS; the three controls FAILED as predicted;
    vd-sim 943, the matrix 55 and M4 (f) as registered; vd-node 287, vd-harness 122 and vd-connection-plane 311 PASS;
    the pins 17 PASS and 6 red by design; the sweep's run 23 the same 110 red seeds and items as run 22, seed for seed;
    vd-tests whole 205 PASS and 13 red by design; clippy clean; the sweep's cost of a copy the same before and after
    (34.834 against 35.333 µs a tick at 2 400 copies, within the noise); two predictions FAILED AS WRITTEN (a count, and
    two copies of one thing cost less); owed: HR5's coverage, the cluster gates; NEXT: class 3's F6-5 ((ssss), (tttt),
    (wwww)), the red runs first.
    ★ PH68 (2026-12-20, "Commit, pish and proceed"; the track reads "pish" as "push"): F7-5 COMMITTED in one commit and
    PUSHED to the track's own branch, forward from `5cd65fde` with no rebase; each "NOT COMMITTED" of F7-5 now reads
    "committed and pushed on PH68's word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 3's
    F6-5, (ssss), (tttt) and (wwww) (the overtaken hand-over; a destination that starts again under its own number
    inside a hand-over; the stick's window when the orchestrator dies 2 ticks after a re-home), the red run of each one
    first, then its design (the step 1 plan's §3.98); FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
    ★ PH68's BUILD, F6-5 (2026-12-20; the step 1 plan's §3.98; NOT A RULING; COMMITTED AND PUSHED on PH69's word; no new
    field or arm): EACH OPEN HAND-OVER KEEPS ITS OWN PROGRESS AT THE GATEWAY (`Session::earlier`, the progress's
    `source`; a prepare keeps a newest progress past its commit) AND ENDS BY ITS OWN RELEASE (the overtaken end of a
    hand-over with a session is a release; where the session ended, the session's end stands); AN END KEEPS EACH PICTURE
    THAT ANOTHER OPEN HAND-OVER OF THE SESSION NAMES (rule (d)); THE HEAD GOES WITH EACH RELEASE
    (`SagaAction::HeadToGateway`: the thing's head on the saga lane before the release, so a restored release first
    moves the stick to the holder); (ssss) and (wwww) CURED, (tttt) cured by F7-1's part (c) and F4 (no build), D-34's
    A1 closed; G-STICK-WINDOW, G-OVERTAKEN a and b FAILED on `c19c2eac` as predicted and PASS, G-DEST-RESTART a and b
    PASS before and after; the five controls FAILED as predicted (the control script's stale build after a restore
    CORRECTED, controls 2, 4 and 5 run again); vd-sim 945, vd-node 288, vd-connection-plane 316 and vd-harness 122 PASS;
    the pins 17 PASS and 6 red by design; the sweep's run 24 has 111 red seeds, each one with a registered item, and its
    one new seed is moved by the head's extra message, not by its content; vd-tests whole 210 PASS and 13 red by design;
    clippy clean after one finding in the new cells was corrected; the head 26 to 31 bytes in its frame (50 with a lock;
    MEASURED); registered (kkkkkkk) to (mmmmmmm) (among them the chain of a session's realms after a holder's word that
    never came, older, NOT CURED); owed: HR5's coverage, the cluster gates; NEXT: class 3's F8-5 (N7), its design first.
    ★ PH69 (2026-12-20, "Commit, push and proceed"): F6-5 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `c19c2eac` with no rebase; each "NOT COMMITTED" of F6-5 now reads "committed and pushed on PH69's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 3's F8-5, N7 ((dddddd): a new life
    of a realm's shard plants a hull again from its file but owes it no lineage, so it refuses each drive of its pilot
    as misrouted and the stick never moves the hull again; the cure: a new life owes the lineage of each child that it
    plants again from its file), its pin its red run (red by design, H27), its design and gates first (the step 1 plan's
    §3.99); FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
    ★ PH69's BUILD, F8-5 (2026-12-20; the step 1 plan's §3.99; NOT A RULING; COMMITTED AND PUSHED on PH70's word; no new
    field or arm): A LEASE NEWLY GIVEN OWES THE CHILD ITS LINEAGE (a `Ship` head that gives a realm a child's lease that
    it did not hold reads the child's realm head, and the reply states the lineage; the realm's own lease states each
    owed child; `lineage::owed_at_lease`, `state_owed_at_affirm`), ONLY A STATEMENT THAT NAMES THIS REALM PAYS THE DEBT
    (`lineage::heard_by`), A MISROUTED LIVE BIT OF AN OWED CHILD READS ITS HEAD AGAIN, AND THE APPLY STATES THE REACH
    AGAIN; N7 (dddddd) CURED: G-N7-STICK (the real path; its crash aimed by H28 at the tick after the hull's return) and
    the four unit gates FAILED on `1b5e51e4` as predicted and PASS (the new life refused 13 drives, then the stick moves
    the hull from tick 91; before: 2 036 refusals and no move); the N7 pin PASSES (the pins 18 PASS and 5 red by
    design); the aim's prediction FAILED AS WRITTEN (tick 67, not 684); the five controls FAILED as predicted; vd-sim
    949, vd-node 288, vd-harness 122 and vd-connection-plane 316 PASS; the sweep's run 25 has 112 red seeds (111 ± 8),
    each one with a registered item, its four new seeds green with the parts off; vd-tests whole 212 PASS and 12 red by
    design; clippy clean, the format CORRECTED (NOT PREDICTED); THE COST MEASURED: about 2.2 messages more for each
    adoption of a hull, none at each tick; registered (nnnnnnn) (a child that sends nothing waits for its lineage and
    its facts) and (ooooooo) (the child does not check the statement's fence; older); owed: HR5's coverage, the cluster
    gates; NEXT: class 3's F8-6 (N12), its red run first.
    ★ PH70 (2026-12-20, "Commit, push and proceed"): F8-5 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `1b5e51e4` with no rebase; each "NOT COMMITTED" of F8-5 now reads "committed and pushed on PH70's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 3's F8-6, N12 ((jjjjjj): a shard
    keeps a session's last stick with no age bound, so a thing whose input stops coming moves on at the last push; the
    cure: a stick has an age bound, past which the shard takes it as released, SL1 clause 6's principle), its red run
    first, then its design and gates (the step 1 plan's §3.100); FOUND AT THE FETCH: the remote `perf` is still at
    `bb601bdd`.
    ★ PH70's BUILD, F8-6 (2026-12-20; the step 1 plan's §3.100; NOT A RULING; COMMITTED AND PUSHED on PH71's word; no
    new field or arm): A STICK LIVES FOR TWO OF THE INPUT LANE'S PERIODS AND ONE TICK, AND A STALE STICK READS AS
    RELEASED (`Dot::stick_at`, `stick_life_ticks`: 3 ticks at 20 Hz, 7 at 50 Hz; the lane's rate `INPUT_LANE_HZ` in
    vd-wire; the walker's step and the realm's push read a stick past its life as released, so the realm's own law steps
    the thing: a walker stands or its suit holds it, a hull coasts; the realm counts each stale read, SL1 clause 6); N12
    (jjjjjj) CURED: the five unit gates and the two real-path cells FAILED on `66426685` as predicted and PASS (a walker
    whose link is cut walks 0.300 m and stands, 6.000 m before; a hull's velocity changes by 0.500 m/s over the cut,
    6.000 before); the three controls FAILED as predicted, but control (3)'s `ship_flight_e2e` PASSED (NOT PREDICTED);
    NOT PREDICTED and CORRECTED: G-PAUSE-RESUME's first correction and the band-exit gate of `p2_transfer_gates` (its
    quiesce had walked the walker on its last stick; its bound 100 ticks); THE N4 PIN TURNED GREEN (NOT PREDICTED: its
    path went through N12), and H29 re-pins it on a tape where N4 comes with fresh input; vd-sim 954, vd-wire 119,
    vd-node 288, vd-harness 122 and vd-connection-plane 316 PASS; the pins 19 PASS and 4 red by design; the sweep's run
    26 has 111 red seeds (112 ± 8), each one with a registered item (N4 11 → 5 seeds), and the sweep with the life off
    is run 25 seed for seed; vd-tests whole 216 PASS and 10 red by design; clippy clean; THE COST MEASURED: about 0.5 ns
    a walker a tick and 8 bytes a slot, no message; (xxxxxx) AMENDED (the resume's jump 0.550 m in the N4 pin's first
    tape, 16.700 m before); owed: HR5's coverage, the cluster gates; NEXT: class 3's F7-6 ((rrrrr)), its design first.
    ★ PH71 (2026-12-20, "Commit, push and proceed"): F8-6 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `66426685` with no rebase; each "NOT COMMITTED" of F8-6 now reads "committed and pushed on PH71's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 3's F7-6, (rrrrr) (a player outside
    a hand-over whose gateway dies keeps its body in its realm with no client; the cure: a session whose head the reaper
    revokes ends as a log-out ends it, F6-2's end, and the gateway's own self-fence ends the same sessions at the
    gateway), its design and gates first (the step 1 plan's §3.101), then its red run; FOUND AT THE FETCH: the remote
    `perf` is still at `bb601bdd`.
    ★ PH71's BUILD, F7-6 (2026-12-20; the step 1 plan's §3.101; NOT A RULING; COMMITTED AND PUSHED on PH72's word; no
    new field or arm): A COPY WHOSE INPUT STOPS ASKS FOR ITS SESSION'S HEAD (`stub/silent_copy.rs`: at each renewal beat
    a copy that is owned, granted, not departing, has a client, is in no crossing here and whose stick is past its life
    asks `HeadRead { Session }` when it is due; a head with no record ends it as a log-out ends it; a record holds the
    next ask to the row's own reassign deadline; ★ CORRECTED before the build: a body that a re-home landed with no
    client asks nothing), THE DIRECTORY ASKS A HOLDER ABOUT A ROW THAT IT STOPPED RENEWING (the reaper's sweep sends a
    lapsed `Session` row's head to a live holder once each reassign horizon, `probe_due`) AND A GATEWAY RELEASES A ROW
    THAT IT DOES NOT HOLD (`release_unheld`); (rrrrr) CURED: gates 1 to 7 FAILED on the scaffold as predicted and PASS
    (a player's body leaves 145 ticks after its gateway dies, the bodies of a gateway's earlier life 145 ticks after its
    restart, and a copy cut from its gateway for 20 s stays and asks 3 times); gates 3 and 8 FAILED AS WRITTEN (an ask
    at the first beat, before the first input), CORRECTED; the four controls FAILED as predicted; part (b)'s simpler
    form after the controls (the sweep's own test reads the holder's liveness); vd-sim 958, vd-node 292, vd-harness 122
    and vd-connection-plane 318 PASS (one older gateway test FAILED, NOT PREDICTED, CORRECTED); the pins 19 PASS and 4
    red by design; the sweep's run 27 has 113 red seeds, each one with a registered item, and with part (a) off it is
    run 26 seed for seed; vd-tests whole 219 PASS and 10 red by design; clippy's first run FAILED on 12 `kind.clone()`
    calls in the new test file (NOT PREDICTED), CORRECTED; clippy clean; THE COST MEASURED: 3.5 to 4.5 ns a copy at each
    renewal beat, at most 2.0 to 7.7 ns a row in the reaper's sweep, a burst of 50 000 heads 7.4 to 8.6 ms once, 8 bytes
    a copy, no message in the steady state; registered (ppppppp) (a body with no client whose gateway dies before its
    join; its cure an SL6 question); owed: HR5's coverage, the cluster gates; NEXT: class 3's F7-7 ((dd), (uuuuu)), its
    design first.
    ★ PH72 (2026-12-20, "Commit, push, and proceed"): F7-6 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `956bd85d` with no rebase; each "NOT COMMITTED" of F7-6 now reads "committed and pushed on PH72's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 3's F7-7, (dd) and (uuuuu) (a
    hand-over whose destination's shard dies after the commit waits for the realm's next owner, and nothing resumes it
    there; the scan reads a missing record as the hand-over's first destination; the cure: when the directory's head of
    the destination realm names a new live shard, the waiting hand-over sends its re-home there with the bytes, and a
    missing record reads as no owner), its design and gates first (the step 1 plan's §3.102), which reads first what
    F7-1's part (c) and F8-1 already do for such a hand-over; then its red run; FOUND AT THE FETCH: the remote `perf` is
    still at `bb601bdd`.
    ★ PH72's BUILD, F7-7 (2026-12-20; the step 1 plan's §3.102; NOT A RULING; COMMITTED AND PUSHED on PH73's word; no
    new field or arm): THE DESIGN FOUND THE RESUME BUILT ALREADY (D-37's cell 2 with F7-1's frame, F8-1's latch and
    F8-2's kept key; part (a) no build), AND THE GAP ANOTHER ONE: a dead realm comes back only where something wants it,
    and the arrival shield (56 ticks at 20 Hz) ends before the latch of a later death; so A HAND-OVER THAT WAITS FOR THE
    OWNER OF ITS THING'S REALM WANTS THAT REALM ALIVE (`SagaRuntimeRes::wanted_realms`: in the walk that builds the
    arrival set, a hand-over in `Promoting` with a flushed place whose thing's record names a dead holder, latched or
    retired, wants the realm of its flushed place; no age bound; the gauge `arrival_waits_gauge`) AND A MISSING RECORD
    READS AS NO OWNER (the deadline scan's holder an `Option`); (dd) and (uuuuu) CURED: gates 1 to 3 FAILED on the
    scaffold as predicted and PASS (the planet starts again 1 tick after the latch, the player re-homes to its new shard
    28 ticks after it; before: never); gate 2's case (h) ADDED before the first run; gate 5 FAILED AS WRITTEN on the
    scaffold (the run's end, not the re-home: the walker crosses back into System 7), CORRECTED, then PASSES (the
    re-home lands the walker at the spare at tick 257); the two controls FAILED as predicted; vd-sim 958, vd-node 296,
    vd-harness 122 and vd-connection-plane 318 PASS; the pins 19 PASS and 4 red by design; the sweep's run 28 is run 27
    seed for seed (113 red seeds, each one with a registered item); vd-tests whole 223 PASS and 10 red by design;
    clippy's first run FAILED on one `Instant::now` in the new cost reading (NOT PREDICTED), CORRECTED; clippy clean;
    THE COST MEASURED: about 30 to 35 ns for each hand-over in `Promoting` with a flushed place at each sweep of the
    reconciler (0.3 to 0.35 ms a tick at 10 000), no message; read in the code, NOT RUN: the leak bound's end now
    completes (a killed destination comes back, and the thing re-homes there); registered (qqqqqqq) (the cell after an
    orchestrator's restart) and (rrrrrrr) (a thing that no receiver lands makes its realm boot again at each cycle; a
    mixed build only); owed: HR5's coverage, the cluster gates; NEXT: class 3's F7-8 ((kk), (eeeeeee), (fffffff)), its
    design first.
    ★ PH73 (2026-12-20, "Commit, push and proceed."): F7-7 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `5db556c5` with no rebase; each "NOT COMMITTED" of F7-7 now reads "committed and pushed on PH73's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 3's F7-8, (kk) with (eeeeeee) and
    (fffffff) (the keys of a node that dies for good stay for ever, so no shard can hold its hulls again, and their rows
    cost a read at each tick; after a reaper's revoke the first realm that asks takes the key, also with an older row; a
    crash window can release the only row of a hull whose key stays with a dead node; the cure: the force-reap of a dead
    node revokes each key that it held, with F7-3's kept fence, and the grant after such a revoke goes to the realm that
    held the key), its design and gates first (the step 1 plan's §3.103), which reads first whether a static node exists
    in a real cluster and what F8-2's launcher's reaper already revokes; then its red run; FOUND AT THE FETCH: the
    remote `perf` is still at `bb601bdd`.
    ★ PH73's BUILD, F7-8 (2026-12-20; the step 1 plan's §3.103; NOT A RULING; COMMITTED AND PUSHED on PH74's word; no
    new field or arm): THE DESIGN READ THE THREE REAPERS (the launcher's reaper takes each `Realm` and `Ship` key of a
    node that it minted and that runs no more; the force-reap takes a dead holder's realm head only; D-3's reaper leaves
    both kinds) and FOUND THAT NO SHIPPED SHAPE REACHES (kk) (a demand-spawning launcher beside a static forest is
    refused) but the rigs do; THE FORCE-REAP TAKES EACH OTHER KEY OF THE DEAD HOLDER WITH IT (in the sweep in which a
    force-reap's revoke of a realm head lands, the reconciler revokes each other `Realm` and `Ship` key of that holder,
    except a key that a live hand-over owns, in the same commit and before any `SpinUp`; `revoke_force_reaped_keys`, the
    count `force_reap_keys_revoked`); (kk) and (fffffff) CURED: gates 1 and 3 FAILED on the scaffold as predicted and
    PASS, gate 2 PASSED as predicted and PASSES, gate 4 FAILED at (ii) and (iii) as predicted and PASSES (the planet
    starts again 1 tick after the latch, and its new shard takes the parked hull's key at fence 6; before: the key named
    the dead shard for ever); the three controls FAILED as predicted (control 2 changed two more values, NOT PREDICTED
    by name); vd-node 299, vd-sim 958, vd-harness 122 and vd-connection-plane 318 PASS; the pins 19 PASS and 4 red by
    design; the sweep's run 29 is run 28 seed for seed (113 red seeds, each one with a registered item); vd-tests whole
    224 PASS and 10 red by design; clippy's first run FAILED on one complex type in gate 4's test (NOT PREDICTED),
    CORRECTED; clippy clean; THE COST MEASURED: 1.55 to 2.25 ms for one sweep with a force-reap over 100 000 keys (the
    prediction 1.5 to 4 ms), only in a sweep that a death causes, no message; (eeeeeee) NOT CURED (it needs new data, an
    SL6 question, or P7's store); registered (sssssss) (the shards of k3d have no realm store: no berth row and no row
    of a thing at rest there; its cure a change of the deployment) and (ttttttt) (the force-reap of an anchor comes at
    the latch, before D-3's horizon; no shipped shape); owed: HR5's coverage, the cluster gates; NEXT: class 3's F6-4
    ((vvvv), with N5's watermark), its design first.
    ★ PH74 (2026-12-21, "Commit, push and proceed"): F7-8 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `4fca3082` with no rebase; each "NOT COMMITTED" of F7-8 now reads "committed and pushed on PH74's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 3's F6-4, (vvvv) with N5's watermark
    (a hand-over counts its picture as delivered when every session that watches the destination's shard got a frame,
    not when its own player's session did, so another player's frames can pass the release and one player with no frame
    yet holds it back; and the wait passes over all sessions for each open hand-over at each tick; the cure: the wait
    asks about the crossing session's own subscription, with an index of the sessions in a hand-over and no pass over
    all sessions), its design and gates first (the step 1 plan's §3.104), which reads first the gateway's delivery
    watermark and what the other watchers of the destination need; then its red run; FOUND AT THE FETCH: the remote
    `perf` is still at `bb601bdd`.
    ★ PH74's BUILD, F6-4 (2026-12-21; the step 1 plan's §3.104; NOT A RULING; COMMITTED AND PUSHED on PH75's word; no
    new field or arm): THE WAIT FOR THE PICTURE ASKS ABOUT ITS OWN SESSION (each open hand-over holds one flag,
    `TransferProgress::own_picture_seen`, set where the session's own picture of its destination forwards an accepted
    frame after its commit; only that flag reports it; a re-home's move clears it) AND NO PASS OVER ALL SESSIONS (the
    set `GatewaySessions::own_pictures_seen`; the old high-water mark and its predicate deleted); THE OTHER WATCHERS
    NEED NOTHING FROM THE WAIT (the release closes only the player's own pictures); (vvvv) and N5's watermark form
    CURED: gates 1 to 4 and the real-path G-OWN-PICTURE-E2E (two pairs of realms, a watcher in the destination, the
    destination's link to the gateway held for 2 s: before, the player held no picture for 1.65 s; after, it keeps its
    picture of the source and the hand-over ends 5 ticks after the heal) FAILED on the scaffold as predicted and PASS;
    the two re-home gates PASS before and after; the four controls FAILED as predicted (control (2), restated before its
    run, also failed gate 2: its restated prediction FAILED AS WRITTEN); three older tests CORRECTED (one NOT PREDICTED
    by name); vd-connection-plane 323, vd-node 299, vd-sim 958 and vd-harness 122 PASS; the pins 19 PASS and 4 red by
    design; the sweep's run 30 is run 29 seed for seed (113 red seeds, each one with a registered item); vd-tests whole
    226 PASS and 10 red by design; clippy's first run FAILED on one `Instant::now` in the new cost reading (NOT
    PREDICTED), CORRECTED; clippy clean; THE COST MEASURED: 6.3 to 27.8 µs a pass with 10 000 sessions and 100 reported
    hand-overs (3.07 to 3.32 ms before; the prediction of 10 to 50 ms before FAILED AS WRITTEN), no message beyond the
    reports; nothing new registered; owed: HR5's coverage, the cluster gates; NEXT: class 4's F7-9 ((vvvvv), (qqqq),
    (mmmmm)), its design first.
    ★ PH75 (2026-12-21, "Commit, push and proceed"): F6-4 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `1f2b54ac` with no rebase; each "NOT COMMITTED" of F6-4 now reads "committed and pushed on PH75's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 4's F7-9, (vvvvv), (qqqq) and
    (mmmmm), NO PASS OVER ALL AT EACH TICK (a copy that waits for the directory is asked again at each tick, with one
    message each tick also while the orchestrator's link is cut; a step of a player's hand-over searches the shard's
    players; a fenced copy that never simulated stays as a tombstone in each pass over the copies; the cure: an index of
    the copies that wait, each asked again after a retry interval; an index by the thing in the session's book; a fenced
    copy that never simulated leaves at the rows' life W), its design and gates first (the step 1 plan's §3.105), which
    reads first what the later fixes changed in these paths; then its red run; FOUND AT THE FETCH: the remote `perf` is
    still at `bb601bdd`.
    ★ PH75's BUILD, F7-9 (2026-12-21; the step 1 plan's §3.105; NOT A RULING; COMMITTED AND PUSHED on PH76's word; no
    new field or arm): THE COPIES THAT WAIT ASK AT A CADENCE (`stub/waiting.rs`: one index of the copies that wait for
    the directory, each with the tick of its next ask, in the book's own resource, `Dots`'s second field; the pass at
    each tick visits the due entries alone, and a copy that still waits asks again one retry interval later,
    `StubConfig::realm_recheck_interval`; the attach asks once; the harness checks after each step of each shard that
    each waiting copy is in the index) AND A TOMBSTONE LEAVES AFTER THE ROWS' LIFE (a copy that holds nothing of its
    thing, made by the stale rule, the rule at a paused copy's own head, the order to a former holder, or an input slot
    whose own head names another holder, leaves W ticks later where its state is the same and no crossing of its thing
    is in flight here; ★ CORRECTED after the first runs by two defects found by reading, each with its red run first: a
    head locked by a hand-over in flight ends a slot's life, and the rule at a paused copy's own head reads the latch);
    (vvvvv) and (mmmmm) CURED: gates 1 to 7 on the scaffold as predicted, then PASS; the six controls FAILED as
    predicted (control (2) NOT PREDICTED by name in three gates); G-TOMB-PAUSED's first run FAILED, NOT PREDICTED, by
    the rig's pause (the test CORRECTED); vd-sim 966, vd-node 299, vd-harness 123 and vd-connection-plane 323 PASS; the
    pins 19 PASS and 4 red by design; the sweep's runs 31 and 32 have 105 red seeds (113 in run 30), each one with a
    registered item, and (mmmmm)'s three seeds are green; vd-tests whole 227 PASS and 9 red by design (the prediction of
    226 and 10 FAILED AS WRITTEN: a debug part of the sweep turned green); clippy's first run FAILED on two findings in
    the new code (NOT PREDICTED), CORRECTED; clippy clean; THE COST MEASURED: 0.042 to 0.083 µs a pass beside 10 000
    granted copies (30.2 to 34.1 µs before), no new message; (qqqq) stays registered: F7-9b, the book's index by the
    thing, designed and NOT BUILT; owed: HR5's coverage, the cluster gates; NEXT: F7-9b.
    ★ PH76 (2026-12-21, "Commit, push and proceed"): F7-9 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `29904abd` with no rebase; each "NOT COMMITTED" of F7-9 now reads "committed and pushed on PH76's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands): class 4's F7-9b, (qqqq), THE BOOK'S INDEX
    BY THE THING (each step of a player's hand-over searches the shard's whole book of copies for the thing's copy: one
    demote 1.0 to 1.3 µs beside 1 000 players; the cure: an index from each thing to its copies, exact at every change,
    read by each search and checked by the harness after each step of each shard), its design and gates first (the step
    1 plan's §3.106, from §3.105 item 3 (c)), then its red run; FOUND AT THE FETCH: the remote `perf` is still at
    `bb601bdd`.
    ★ PH76's BUILD, F7-9b (2026-12-21; the step 1 plan's §3.106; NOT A RULING; COMMITTED AND PUSHED on PH77's word; no
    new field or arm): THE BOOK'S INDEX BY THE THING (`stub/copy_book.rs`: `CopyBook`, the first field of `Dots`, keeps
    the map of the copies and an index of one pair, the thing and the session, for each copy, both private; only the
    book's own methods change its keys, and each one keeps the index; a read goes through `Deref` to the map, read-only;
    the thirteen searches by the thing read `copies_of`, in the order of the old pass, so each one finds the same copy;
    the rig checks the index after each tick, the harness after each step of each shard, and a text fence refuses a
    production line that writes a copy's thing); (qqqq)'s first part CURED: gates 1, 2 and 4 FAILED on the scaffold as
    predicted and PASS, gate 9 PASSES; ★ G-THING-COST FAILED AS WRITTEN on its rule's second part (0.024, 0.046 and
    0.134 µs beside 100, 1 000 and 10 000 copies, 5.894 µs on the scaffold; the tolerance NOT widened); G-DEMOTE-COST
    1.441 µs beside 10 000 players (12.075 µs on the scaffold), G-BOOK-CHANGE-COST 0.213 µs a pair (0.151 before) and
    G-QUIET-TICK PASS; the four controls FAILED as predicted (control (3)'s form NOT PREDICTED); vd-sim 968, vd-node
    299, vd-harness 124 and vd-connection-plane 323 PASS; the pins 19 PASS and 4 red by design; the sweep's run 33 is
    run 32 seed for seed and line for line (105 red seeds, each one with a registered item); vd-tests whole 228 PASS and
    9 red by design, test for test; clippy and rustfmt clean at their first run; no message; (qqqq)'s second part stays
    with (qq); owed: HR5's coverage, the cluster gates; NEXT: class 4's F8-7 (N2, (yyyyy)), its design first.
    ★ PH77 (2026-12-21, "What is left in fixing and making the cluster robust?" → "Commit, push and proceed"): THE
    ANSWER (the track's, NOT A RULING): four named parts (F8-7 for N2, in 98 of run 33's 105 red seeds; F8-8 for N4, 5
    seeds; F8-9 for (tttttt) and F8-10 for (hhhhhhh), both proposed), about 14 registered items that the close's rule
    (b) also needs (a cure written: (zzzzzz), (ccccccc), (kkkkkkk), (vvvvvv), (iiiiiii), (ttttttt); a design first:
    (nnnnnn), (qqqqqqq), (bbbbbbb), (mmmmmmm), (nnnnnnn), (oooooo) with (qqqqqq), (uuuuuu); (xxxxxx) measured at the
    close), then the close (its rule (a) stays red by (eeeee) until P7: the owner's word at the close), then Q1 to Q4:
    about 3 to 6 days; the cluster session, (sssssss), HR5's coverage and (ppppppp) on the owner's word; THE ORDER after
    F8-7 and F8-8 by class, a loss first (the step 1 plan's §3.88 section 9 item 6, amended); F7-9b COMMITTED in one
    commit and PUSHED to the track's own branch, forward from `408f4ce5` with no rebase; each "NOT COMMITTED" of F7-9b
    now reads "committed and pushed on PH77's word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands,
    with the close's rule (b)): class 4's F8-7, N2 ((yyyyy): a picture copy stays after its owner went down; the cure: a
    picture copy retires when its source goes silent), its design and gates first (the step 1 plan's §3.107), then its
    red run; FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
    ★ PH77's BUILD, F8-7 (2026-12-21; the step 1 plan's §3.107; NOT A RULING; COMMITTED AND PUSHED on PH78's word; no
    new field or arm): A PICTURE COPY WHOSE REGISTRAR CAN END IT NO MORE BECOMES A TOMBSTONE (`stub/stale_picture.rs`:
    at the renewal beat a picture copy, a retained ghost that its hold draws no more, asks for its thing's head once in
    each period of the max grace, with no state; at a head with no lock that names another holder, (b1) a newer fence or
    (b2) its own fence past the reassign deadline starts its life as a tombstone, which F7-9's end removes after W; A
    CROSSING THAT LANDS ON A COPY ENDS ITS LIFE AS A TOMBSTONE; H30, the sweep's check of N2 reads a copy that a live
    holder registered at its fence as lawful); N2 ((yyyyy)) CURED in its three forms (a lost registrar, a re-home at a
    newer fence, the registrar's new life): the first red run FAILED, NOT PREDICTED, by a defect of the test's rig (its
    demote met no crossing in flight, so F7-9's rule made a tombstone), CORRECTED; then each gate and pin FAILED or
    PASSED on the scaffold as predicted, and after the build all PASS; the pins 24 PASS and N4's pin red by design;
    ★ THE SWEEP's RUN 34: 8 red seeds (N4 in 5, N3 in 3; 105 before), no N2 line, each one with a registered item; the
    six controls FAILED as predicted (two more failures NOT PREDICTED by name); vd-sim 974, vd-node 299, vd-harness 124
    and vd-connection-plane 323 PASS; vd-tests whole 235 PASS and 4 red by design (228 and 9 before); the matrix 62 PASS
    and M4 (f) (its written count 55 FAILED AS WRITTEN); clippy and rustfmt clean; THE COST MEASURED: 3.10 ns a copy at
    a beat with nothing due (9.50 ns with all due), no byte a copy, one ask a picture copy in each 5 s; the design's "in
    the pass that the beat makes already" CORRECTED (a pass of its own); registered (uuuuuuu) (the beat passes over the
    book three times); owed: HR5's coverage, the cluster gates; NEXT: F8-8 (N4, (aaaaaa)), its design first.
    ★ PH78 (2026-12-21, "Commit, push and proceed"): F8-7 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `61235d27` with no rebase; each "NOT COMMITTED" of F8-7 now reads "committed and pushed on PH78's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): class 4's F8-8,
    N4 ((aaaaaa): a cut holds a player's crossing, the player crosses late, far past the seam, and the shard that the
    player left keeps its picture copy far from its seam; the registered cure: the band's anchor at the seam), its
    design and gates first (the step 1 plan's §3.108), which reads first where the band's anchor is set and what F8-6
    and F8-7 already do for such a copy; then its red run; FOUND AT THE FETCH: the remote `perf` is still at `bb601bdd`.
    ★ PH78's BUILD, F8-8 (2026-12-21; the step 1 plan's §3.108; NOT A RULING; COMMITTED AND PUSHED on PH79's word; no
    new field or arm): THE LANDING STATES HOW FAR PAST ITS CROSSING LINE IT STANDS (`conversion::past_the_line_m`, read
    before the conversion while the pose's frame names the seam: up out of a child, the band's own distance from its
    bound less the outset; down into the realm, its distance inside its own bound less the inset; ★ CORRECTED BEFORE ANY
    RUN: the band's own distance, `vd_core::geometry::Boundary::band_distance`, a box's largest excess on one axis,
    since the metric distance read an on-time crossing at a box's corner 74 m late), THE DOT AND THE REGISTRATION KEEP
    IT (`Dot::late_m`, `GhostNeighbor::late_m`; a re-home measures its own pose), AND AT THE FIRST WATCH A COPY WHOSE
    LANDING STOOD FARTHER PAST THE LINE THAN ITS THING'S REACH GOES (`ghost::late_past_reach`, `ghost_band_late`); every
    on-time copy keeps today's band; N4 ((aaaaaa)) CURED: the red run on the scaffold as predicted; after the build
    G-LATE-UP and G-LATE-DOWN FAILED AS WRITTEN in one clause (the first watch came a tick after the promote: the vd-sim
    rig's clock stands at the crossing's stamp, so the arrival's gap is zero steps), CORRECTED, then G-BAND-DISTANCE,
    G-LATE-LINE, G-LATE-UP, G-LATE-DOWN and G-LATE-REHOME PASS on two shard kinds with the same bits, and the N4 pin
    PASSES (the pins 25 PASS); the four controls FAILED as predicted (control (3)'s stop at (a) NOT PREDICTED by name);
    ★ THE SWEEP's RUN 35: 3 red seeds (N3 in 3; 8 before), no N4 line, each one with a registered item; vd-sim 978,
    vd-node 299, vd-harness 124 and vd-connection-plane 323 PASS; vd-tests whole 236 PASS and 3 red by design; the
    matrix 62 PASS and M4 (f) as registered; clippy's first run FAILED on one complex type in the new test file (NOT
    PREDICTED), CORRECTED; clippy and rustfmt clean; THE COST (read in the code, NOT MEASURED): one region lookup and
    one distance at each landing and re-home, 16 bytes a copy and a registration, no path at each tick, no message;
    nothing new registered; owed: HR5's coverage, the cluster gates; NEXT: class 1's F8-10 ((hhhhhhh)), its design
    first.
    ★ PH79 (2026-12-21, "Commit, push and proceed"): F8-8 COMMITTED in one commit and PUSHED to the track's own branch,
    forward from `71ac36de` with no rebase; each "NOT COMMITTED" of F8-8 now reads "committed and pushed on PH79's
    word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): class 1's
    F8-10, (hhhhhhh) (a loose thing that leaves a hull's realm before that realm hears its new parent is lost: the
    hull's realm names its parent from its own lineage until the new parent's statement lands, so the thing goes to the
    old parent, which cannot place it, and the hull's realm drops it; the registered cures: the destination's refusal of
    an item keeps the thing at its source, as for a player, or a loose thing's hand-over starts only toward the holder
    of its realm's exterior), its design and gates first (the step 1 plan's §3.109), which reads first how a hull's
    realm learns its new parent and what E-1, E-3 and R1 already do for a refused item; then its red run; FOUND AT THE
    FETCH: the remote `perf` is still at `bb601bdd`.
    ★ PH79's BUILD, F8-10 (2026-12-21; the step 1 plan's §3.109; NOT A RULING; COMMITTED AND PUSHED on PH80's word; no
    new field or arm): A BATCH THAT ITS DESTINATION CANNOT PLACE KEEPS ITS THING AT ITS SOURCE (part (a): a destination
    that can place no item of a batch, and holds nothing of it, writes no row, keeps nothing and answers `Rejected` at
    the batch's step; part (b): the orchestrator moves the hand-over to the new phase `KeepAtSource`, tells the source
    to keep the thing with the existing `CrossingAborted`, and ends at its acknowledgement; part (c): the source's copy
    goes back to `Held` with the refused hand-over's id as its stay, so its next try has a new id; part (d): a dead
    destination does not end the keep, a dead source ends it with the counted loss); (hhhhhhh) CURED: the pin's first
    tape PASSED on the scaffold (no window), so the red run is the matrix's new cell M16 (a crate leaves a hull flying
    from System 7 into the galaxy while the galaxy's link to the hull's shard is cut for 400 ticks): RED on the scaffold
    (no shard held the crate for 930 ticks), GREEN after the build (the hull's realm keeps it, the galaxy takes it after
    the lineage lands, the seam's own step 0 µm); every gate PASSES (the shard's gates on both shard kinds with the same
    bits); G-END-ACK FAILED, NOT PREDICTED by name, and the p3 misframed batch as predicted, each CORRECTED; the four
    controls FAILED, control (3)'s M16 at T3, not at its predicted claim (FAILED AS WRITTEN); a fault of the control
    script (its restore kept old file times) voided one control run, CURED and run again; the sweep's run 36 has 3 red
    seeds (N3), the same as run 35, and no (hhhhhhh) line; vd-sim 983, vd-node 302, vd-harness 124, vd-connection-plane
    323 and vd-wire 119 PASS; vd-tests whole 237 PASS and 3 red by design; the matrix 63 PASS and M4 (f); clippy and
    rustfmt clean; THE COST MEASURED: in M16's 400-tick cut the crate tried 60 times, about 6 messages a try, no pass at
    each tick; registered (vvvvvvv) (a new parent's statements of a lineage stack on a cut link: 101 in a 400-tick cut)
    and (wwwwwww) (a batch that a re-solicit ships again landed one tick off its line, under control (3)); owed: HR5's
    coverage, the cluster gates; NEXT: class 2's (zzzzzz) and (nnnnnn).
    ★ PH80 (2026-12-21, "Commit, psuh and proceed"; the track reads "psuh" as "push"): F8-10 COMMITTED in one commit and
    PUSHED to the track's own branch, forward from `f6413526` with no rebase; each "NOT COMMITTED" of F8-10 now reads
    "committed and pushed on PH80's word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the
    close's rule (b)): class 2's F8-11, (zzzzzz) and (nnnnnn) (a shard answers the attach of a session that has a body
    with that body's player and compares no account, so a session id that comes again takes another account's player; a
    delayed promote that the orchestrator sent before a re-home can flip the first destination's copy until the order to
    demote at the re-home's fence lands), its design and gates first (the step 1 plan's §3.110), which reads first what
    F8-4, F6-1 and F7-4 already do there; then its red runs; FOUND AT THE FETCH: the remote `perf` is at `5350ac7e`
    (B417 to B425, the clouds; no file of the crossing or of the law).
    ★ PH80's BUILD, F8-11 (2026-12-21; the step 1 plan's §3.110; NOT A RULING; COMMITTED AND PUSHED on PH81's word; no
    new field or arm): THE TARGET OF A RE-HOME BY A RUN OF "NO COPY" ANSWERS ADOPTS ONLY WHEN THE FIRST DESTINATION IS
    FENCED (part A: the event `ReHomeAfterDemote`, the states `ReHomingAfterDemote` and `ReHomeDemoting`; after the
    commit the first destination is ordered to demote, and the target adopts at that shard's own `DemoteAck`, another
    node's counted (`demote_acks_foreign`), or past D-3's reassign horizon of its death) AND THE WORD OF A SESSION NAMES
    ITS ACCOUNT (part B: at an attach and at an input slot a copy of another account is an earlier life's; the word
    answers nothing, `session_words_other_account`; a granted copy departs, a copy never granted goes); (zzzzzz) and
    (nnnnnn) CURED: G-REHOME-FENCED, G-ACCOUNT-ATTACH, G-ACCOUNT-SLOT, G-ACCOUNT-OLDER, G-ACCOUNT-E2E and the matrix's
    new cell M17 FAILED on the scaffold as predicted and PASS; ★ M17's FIRST TAPE FAILED ON THE BUILD, NOT PREDICTED: it
    ran the test profile, where the leases are inert, the horizon 0 and no shard pauses, so the death rule ended the
    wait 8 ticks after the commit while the cut-off galaxy still simulated (D-3's note: the test profile has no
    protection against two holders); M17 now runs on the shipped cloud D-3 set, and M17b is ADDED (a cut past the
    horizon: the galaxy paused first, System 7 took the player 153 ticks after the commit, one holder at each tick); the
    four controls FAILED as predicted; vd-sim 991, vd-node 305, vd-harness 124 and vd-connection-plane 323 PASS;
    vd-tests whole 240 PASS and 3 red by design; the matrix 65 PASS and M4 (f); the sweep's run 37 has run 36's 3 red
    seeds (N3), each with a registered item; clippy and rustfmt clean; registered (xxxxxxx) (the rest of a session id
    that comes again, by chance only), (qqqqqq) amended; owed: HR5's coverage, the cluster gates; NEXT: class 3's
    (qqqqqqq), its design first.
    ★ PH81 (2026-12-21, "Please commit, push and proceed"): F8-11 COMMITTED in one commit and PUSHED to the track's own
    branch, forward from `95815390` with no rebase; each "NOT COMMITTED" of F8-11 now reads "committed and pushed on
    PH81's word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): class
    3's F8-12, (qqqqqqq) (the reconciler's ledger starts empty after an orchestrator's restart, and F7-7's want holds
    only the realm's id, so a dead realm that a hand-over waits for, and that nothing else demands, does not start again
    until a demand makes its cell: the player waits until it logs out), its design and gates first (the step 1 plan's
    §3.111), which reads first how a cell is made and what F7-7's want and D-6's restore hold; then its red run; FOUND
    AT THE FETCH: the remote `perf` is still at `5350ac7e`.
    ★ PH81's BUILD, F8-12 (2026-12-21; the step 1 plan's §3.111; NOT A RULING; COMMITTED AND PUSHED on PH82's word; no
    new field or arm): A WAITED REALM WITH NO CELL TAKES ITS LINEAGE FROM THE LEDGER (the want names its hand-over's
    other side, `WantedRealms::waited`; in a sweep where a hand-over waits for a dead holder, the reconciler finds the
    waited realm's lineage in one pass over its cells, `DemandLedger::lineages_of`: its own, else its side's and its own
    level, as the ruler switch derives a child's coord; then it makes the empty cell of the realm and of each realm
    above it that has none, `DemandLedger::ensure_chain`, so a dead realm above it starts again too; the counters
    `want_cells_made` and `want_cells_unnamed`); (qqqqqqq) CURED: G-LINEAGE-NAMED, G-ENSURE-CHAIN, G-WANT-SIDE,
    G-WANT-CELL, G-RESTART-WAIT and G-RESTART-WAIT-BOTH FAILED on the scaffold as predicted and PASS (after the
    orchestrator's restart the planet starts again 1 tick after the latch of its death, and the player re-homes 30 ticks
    after it; with the system dead too, both start in one tick; before: never); the three controls FAILED as predicted
    (control (2)'s prediction restated before its run); vd-sim 993, vd-node 307, vd-harness 124 and vd-connection-plane
    323 PASS; vd-tests whole 242 PASS and 3 red by design; the matrix 65 PASS and M4 (f); the sweep's run 38 has run
    37's 3 red seeds (N3), each with a registered item; clippy clean at its first run, rustfmt clean after its layout;
    THE COST MEASURED: at most 0.25 µs a sweep in the steady state, 0.073 to 0.087 ms a sweep at 10 000 cells with one
    waited realm (0.24 to 0.34 ms with 100), no message and no row; registered (yyyyyyy) (a wait that no cell names: the
    side and all realms under it dead; class 3) and (zzzzzzz) (a hull's realm that moved in the window keeps a stale row
    until its next crossing; class 4); owed: HR5's coverage, the cluster gates; NEXT: class 4's F8-9 ((tttttt)), its
    design first.
    ★ PH82 (2026-12-21, "Commit, push and proceed."): F8-12 COMMITTED in one commit and PUSHED to the track's own
    branch, forward from `f34b7f44` with no rebase; each "NOT COMMITTED" of F8-12 now reads "committed and pushed on
    PH82's word"; PROCEED (the track's reading, NOT RULED: PH61's full list stands, with the close's rule (b)): class
    4's F8-9, (tttttt) (the launcher's reaper passes over every key of the directory at each tick to find a dead holder,
    2.05 to 2.70 ms a tick at 100 000 keys, and the reconcile kernel walks its ledger twice at each tick; the registered
    cure: the directory keeps its keys by holder, the reaper reads only the keys of a node that the launcher retired,
    and the kernel's walks are paced by their own changes), its design and gates first (the step 1 plan's §3.112), which
    reads first each pass of the orchestrator over all keys or all cells at each tick; then its red run; FOUND AT THE
    FETCH: the remote `perf` is still at `5350ac7e`.
    ★ PH82's BUILD, F8-9 (2026-12-21; the step 1 plan's §3.112; NOT A RULING; COMMITTED AND PUSHED on PH83's word; no
    new field or arm): THE ORCHESTRATOR READS ITS KEYS BY THEIR HOLDER (measured first: at 100 000 keys and 10 000
    realms about 45 ms of each tick went to passes that find no change; `HolderIndex` in the directory, kept at each
    grant, commit and revoke, built by a restore: each node's realm and hull keys, its count of realms and of sessions),
    THE LAUNCHER'S REAPER READS ONLY THE KEYS OF A NODE THAT RETIRED (a node that left the live set, one that the sweep
    before stopped, one that took a key since), THE SHARD ROSTER IS READ ONLY WHERE IT CAN CHANGE, THE ADMIN SNAPSHOT IS
    BUILT ONLY AFTER A READER ASKS (`AskedSnapshot`), THE LAUNCHER IS ASKED FOR ITS LIVE SET ONCE A SWEEP; (tttttt)
    CURED IN ITS FIRST PART; two faults of the first form found by reading before any run and cured (a node that the
    sweep itself stopped kept its parked hulls' keys for ever; a force-reaped node stayed in the clock's peers); the red
    run on the scaffold as predicted, then each of the 16 new tests PASSES (the 16th, the orchestrator's own program,
    ADDED before its run); the seven controls FAILED exactly their predicted gates; vd-sim 995, vd-node 316, vd-harness
    125, vd-io-prod 179 and vd-connection-plane 323 PASS; vd-tests whole 242 PASS and 3 red by design, the matrix 65
    PASS and M4 (f); the sweep's run 39 is run 38 seed for seed and line for line (3 red seeds, N3); rustfmt and clippy
    FAILED at their first runs (NOT PREDICTED: the layout of two files, one comment that a wrap had broken, and six
    findings in the terrain track's `column_bench.rs`, not changed here), CORRECTED, then clean; THE COST MEASURED: a
    tick with no change loses about 34 to 38 ms at 100 000 keys and 10 000 realms, the realm manager's sweep no longer
    grows with the keys (0.63 to 0.69 ms at 1 000 realms, 3.27 to 3.41 before), a snapshot 23.5 to 25.7 ms at a reader's
    ask alone; ★ THE SPLIT: the reconcile kernel's walk (about 8 ms at 10 000 realms) is F8-9b, the next part, because a
    second reading changed its design; registered (aaaaaaaa) (the renew traffic), (bbbbbbbb) (the gateway's readiness
    pass) and (cccccccc) (the process launcher's probe), class 4; owed: HR5's coverage, the cluster gates; NEXT: F8-9b
    (the kernel decides only what changed), its design first.
    ★ PH83 (2026-12-21, "Commit, push and proceed with all fixes and optimisations. We need robust and scalable
    solutions, but at the same time the one that doesn't break ground rules and laws."): F8-9 COMMITTED in one commit
    and PUSHED to the track's own branch, forward from `261bda9d` with no rebase; each "NOT COMMITTED" of F8-9 now reads
    "committed and pushed on PH83's word"; PROCEED WITH ALL FIXES AND OPTIMISATIONS (the track's reading, NOT RULED:
    PH61's full list stands, with the close's rule (b), and class 4's costs are in it by name, (uuuuuuu) and (aaaaaaaa)
    to (cccccccc); the track goes on from part to part, and each commit and each push still waits for its own word);
    ★ THE OWNER'S CONDITION: ROBUST AND SCALABLE, AND NO GROUND RULE OR LAW BROKEN (a cure that would break a hard rule
    or a standing law is refused, whatever it saves; a cure that needs new data asks SL6 first); NEXT: class 4's F8-9b,
    (tttttt)'s second part (the reconcile kernel passes over every cell of its ledger at each tick, about 8 ms at 10 000
    realms; the cure: the kernel decides only the cells that a change touched), its design and gates first (the step 1
    plan's §3.113), then its red run; FOUND AT THE FETCH: the remote `perf` is still at `5350ac7e`.
    ★ PH83's BUILD, F8-9b (2026-12-22; the step 1 plan's §3.113; NOT A RULING; COMMITTED AND PUSHED on PH84's word; no
    new field or arm): THE RECONCILE KERNEL DECIDES ONLY WHAT CHANGED (`vd_sim::rlm::pace`: each event names its realms:
    a change of a row, a realm key that changes its holder, a latch set or cleared, a launch, an arrival; each row waits
    for the next tick at which a test of time can change its decision; the ancestor closure is a count of the desired
    rows at and under each path) AND THE AUDIT KEEPS THE LEVEL TRIGGER (each sweep decides the next 64 paths with no
    event; a decision that only the audit changed is a correction, which the harness refuses after each step of each
    orchestrator); THE OLD KERNEL STAYS AS THE SPECIFICATION (each debug build compares the two at each sweep); (tttttt)
    CURED IN ITS SECOND PART, so it is CURED: gates 1 to 9 FAILED on the scaffold as predicted; after the build gates 1
    to 7 and 9 PASSED at the first run, and G-PACE-CHAIN FAILED AS WRITTEN in its own count of cases only (the test
    CORRECTED), then PASSES; the seven controls FAILED as predicted, one more failure NOT PREDICTED by name, one
    prediction for an older gate FAILED AS WRITTEN; vd-sim 1002, vd-node 318, vd-harness 126, vd-io-prod 179 and
    vd-connection-plane 323 PASS; vd-tests whole 242 PASS and 3 red by design, the matrix 65 PASS and M4 (f); the
    sweep's run 40 is run 39 seed for seed and line for line (3 red seeds, N3); clippy's first run FAILED on seven list
    items of the new module's comments (NOT PREDICTED), CORRECTED, then clippy and rustfmt clean; THE COST MEASURED: one
    sweep with its gauges at 10 000 realms 0.18 ms in the mean (11.9 ms for the old kernel in the same runs), 6.4 ms
    where all 10 000 rows come due in one sweep, the realm manager's steady sweep 0.04 to 0.05 ms (7.9 to 8.7 before);
    registered (dddddddd) (a realm walks its built children at each tick to find those with no lease) and (eeeeeeee)
    (two small sets after a restart), class 4; owed: HR5's coverage, the cluster gates; NEXT: the rest of class 4, its
    design first.
    ★ PH83's BUILD, F8-13 (2026-12-22; the step 1 plan's §3.114; NOT A RULING; COMMITTED AND PUSHED on PH84's word; no
    new field or arm): THE SHARD's LAST COSTS OF CLASS 4, SIX PARTS — (a) the leases that a realm waits for ask at a
    cadence from an index, no walk of the built children (`stub/lease_asks.rs`; the harness checks the index after each
    step of each shard); (b) after a resume the window frames and the relay wait for the paused children's own heads, at
    most one cadence, and A PAUSED PLAYER COUNTS AS AN OBSERVER (PH52); (c) one pass over the copies at the renewal beat
    (`stub/beat.rs`); (d) the berth row follows the lease; (e) an owed lineage is said again at a cadence that grows;
    (f) ★ A STATEMENT IS COMPARED WITHOUT ITS TICK: the static roster and the relay to the parent went out at each tick
    while the clock ran, since S10 (found by the build's own gate 5, NOT PREDICTED), and now they go out on a change,
    the relay again at each beat; (ccccccc), (dddddddd), (iiiiiii), (uuuuuuu), (vvvvvv) and (vvvvvvv) CURED, with the
    new (ffffffff) and (hhhhhhhh); three rounds of runs: two gates FAILED, NOT PREDICTED, in their own first form,
    CORRECTED; in the third round every gate PASSES on two shard kinds, and the scaffold and the thirteen controls
    FAILED as predicted; ON THE REAL PATH (the matrix's new cells M16b and M18) a new parent states a hull's lineage 7
    times in a cut of 400 ticks (41 before), and beside a parked ship the galaxy states 0 rosters (200 before) and
    System 7 40 relays (200 before) over 200 ticks, the client's row of the ship as old as before; ★ A REVIEW OF THE
    CODE FOUND SIX DEFECTS, each one CURED with its gate red first (§3.114 item 9): a berth row compared with the row on
    the disk (since F1b, (rrrrrrrr)), a moved realm's quiet picture one beat late, a quiet row with a velocity that ran
    away, less time left at a stop (a held picture lives three beats and a tick now), a new name that could wait 5 s,
    and "somebody is here" one beat late after a pause (since F8-3, (ssssssss)); M18's flight CORRECTED (it could not
    fail) and the new cell M19 (a parked ship stays in the picture while its star system's computer stops for 0.9 s);
    ★ A SECOND READER of the cures found six points more, each one CURED, four with a gate red first (item 9 (g) to
    (m)): the first new picture after a stop took the old one away, a late answer of another node took a held lease and
    a ship that came in then had no berth row (older, (wwwwwwww)), each ship that crossed cost its own commit (older,
    (xxxxxxxx)), an older name could replace a newer one, the harness could not see a missing row, and a pixel gate was
    looser than its law; vd-sim 1 023, vd-node 318, vd-harness 128, vd-io-prod 179, vd-connection-plane 325 PASS;
    vd-tests whole 245 PASS and 3 red by design, the matrix 68 PASS and M4 (f); four older tests FAILED on the way, NOT
    PREDICTED, each CORRECTED (the seal gate read a test file as production code; two gates stated the older rule about
    a late answer; SL4's text fence refused a comment); the sweep's runs 41 to 43 have 2 red seeds (N3; 3 in run 40),
    none new; clippy FAILED on two findings of form and on the size of one enum (NOT PREDICTED), CORRECTED; clippy and
    rustfmt clean; THE COST MEASURED: 0.04 µs a tick for the leases beside 10 000 built children (0.98 ms before), 0.095
    ms a beat beside 10 000 copies (0.124 before); registered (gggggggg), (iiiiiiii), (jjjjjjjj), (qqqqqqqq),
    (yyyyyyyy), class 4; owed: HR5's coverage, the cluster gates; NEXT: F8-14, the orchestrator's items of class 4, its
    design first.
    ★ PH83's BUILD, F8-14a (2026-12-22; the step 1 plan's §3.115; NOT A RULING; COMMITTED AND PUSHED on PH84's word; no
    new field or arm): ONE ROW FOR ONE REALM, AT THE PLACE THAT THE DIRECTORY GIVES — the holder of a hull's exterior
    key is its parent's shard, so the realm manager reads a hull's place in the directory (`vd_sim::rlm::place`) and
    never from the order of the messages: each demand goes into the realm's one row there, no demand is refused (the
    ruling of 2026-08-15 item 11 read as kept, the track's reading, NOT RULED); A MOVE WAITS UNTIL IT CAN LAND and takes
    everything under the hull (the rows, the launches in flight, the streaks, the launch records in one commit); A REALM
    THAT HEARS A NEW ANCESTRY TELLS THE CHILDREN THAT IT LEASES; after a restart of the orchestrator the first tick
    tells each session gateway where each running hull stands; (xxxx), (zzzzzzz) and (vvvvvvvv) CURED, with the new
    (aaaaaaaaa) (that note died with the orchestrator); the red run FAILED as predicted but for gate 2's first form (it
    FAILED for another reason: the hull's realm does stop, the OLD STAR SYSTEM runs on; (xxxx) CORRECTED); the matrix's
    new cells M20 (one row at each tick through three crossings) and M21 (the orchestrator dies 2 ticks after a hull's
    commit, and the pilot's chain names the galaxy 2 s after its restart) PASS; a review of the code found ten points,
    each true one CURED with its gate red first; the twelve controls FAILED as predicted; vd-sim 1 026, vd-node 323,
    vd-harness 129, vd-io-prod 179, vd-connection-plane 325 PASS, the matrix 70 PASS and M4 (f); the sweep's run 47 has
    run 43's 2 red seeds (N3), after H31, a correction of the tool (run 45's new red seed was a hull that crossed
    lawfully just before the count, NOT PREDICTED); clippy and rustfmt clean; THE COST MEASURED: 6.6 to 7.5 µs for each
    hull that moves, 0.014 µs a tick with no move; registered (kkkkkkkk) to (pppppppp), (tttttttt), (uuuuuuuu),
    (zzzzzzzz) (about 500 starts use up the launcher's ports, class 3) and (bbbbbbbbb); owed: HR5's coverage, the
    cluster gates; NEXT: F8-14b, the launcher off the orchestrator's tick (§3.116).
    ★ PH83's BUILD, F8-14b AND F8-14c (2026-12-22; the step 1 plan's §3.116–§3.117; NOT A RULING; COMMITTED AND PUSHED
    on PH84's word; no new field or arm; one commit): THE LAUNCHER WORKS OFF THE ORCHESTRATOR'S TICK — the tick gives
    orders and reads words, one thread of the launcher starts, asks and stops the processes (`vd_bins::proc_launch`), a
    start leaves only when the disk has its record; ONLY A CERTAIN WORD GIVES A SHARD UP (PH52): each shard holds the
    lock of its own file while it runs (`vd_bins::launched`), so a shard that repairs its store is never called dead
    after a restart; A STOP IS A ROW AND NEVER LOST, A REALM HAS ONE PROCESS, a shard that closes has 30 s, each wait
    for a word ends in a report; F8-14c: a realm is taken from a shard that the launcher did not start only past D-3's
    horizon, the tracker knows nothing about a process that ended, a hand-over reads the launcher's word (a player
    re-homes 6 s sooner), the clock's message is encoded once a tick; (cccccccc), (eeeeeeee), (kkkkkkkk), (llllllll),
    (mmmmmmmm), (oooooooo), (ttttttt), (tttttttt), (uuuuuuuu), D-RLM-5 and the new (eeeeeeeee) (in a pod no soft signal
    reached a shard) CURED; the red runs FAILED with the predicted numbers (150 of 288 restarts of the older code end
    wrong); ★ AN INDEPENDENT READER of the code found thirteen points, all true, each CURED with its gate red first
    (§3.116 item 8): THE LAUNCHER'S RECORDS STAND ON TWO DISKS (a lost `launch.redb` gives up no running shard), ONE
    STOP FOR A WHOLE CLUSTER (`stop_every_shard`; `down` keeps the folder where an end is not certain), ONE RULE FOR A
    REFUSED STORE (a refusal leaves the shards with their players, a wipe ends them first), the limit of open files
    raised; the track's decision, NOT RULED: `libc` (B91) also for the signals, a process's start and that limit; vd-sim
    1 029, vd-node 348, vd-harness 129, vd-io-prod 182, vd-connection-plane 325 PASS, the matrix 70 PASS and M4 (f); the
    sweep's run 48 has run 47's 2 red seeds (N3); the 34 controls each FAILED a gate of their part; clippy and rustfmt
    clean; THE COST MEASURED: eight orders 0.27 ms on the tick (2.115 s before), one commit a tick with orders and none
    in a quiet one; registered (ccccccccc), (ddddddddd), (fffffffff); owed: HR5's coverage, the cluster gates, a run in
    a pod; NEXT: F8-15, the gateway's and the mesh's items of class 4, its design first.
    ★ PH83's BUILD, F8-15a AND F8-15b (2026-12-22; the step 1 plan's §3.118–§3.119; NOT A RULING; COMMITTED AND PUSHED
    on PH84's word; no new field, arm or minor; one commit; the handshake's tag names who dials and which node, so the
    whole cluster and its clients restart once): THE LINK BETWEEN TWO COMPUTERS (`vd-io-prod`'s
    `mesh/{link,peer,lane,serve}.rs`, `trust.rs`) — each direction is one dialed lane for the life of the two programs
    (the learned lane is gone), a cut loses and doubles no reliable word inside a stated bound (4 MiB a class, then
    4 096 staged frames a computer, about seven minutes at a frame a tick), a client is answered over its own connection
    and leaves nothing behind it, each class has its own task, and THE GROUND GOES ON `Bulk` BEHIND EVERY WORD AND WAITS
    FOR THE LINE (`Transport::waiting`; at most 2.5 MiB ahead of a player; over 10 Mbit/s the oldest pose 0.063 s late,
    2.235 s before), A SILENT COMPUTER IS NOTICED (measured before: 170 s of silence, not one notice; now 5.35 s,
    latched at 6.55 s, its realm taken at about 12.4 s in the cloud set); A RUNNING SHARD IS STOPPED ONLY AT D-3's
    HORIZON (amends F8-14c) and AN ORCHESTRATOR THAT HEARS NOBODY JUDGES NOBODY (`LivenessTracker::judge_own_link`); a
    client that loses its connection says why, in its window until the player closes it; a notice is taken back where
    the computer answers again; F8-15b: WHOEVER LOST A COMPUTER ASKS, AND THE LAUNCHER'S ANSWER DECIDES
    (`vd_node::peer_book`; "it ended" is the port 0; `Transport::{peer_link, take_lost_links, forget_peer}`,
    `EndedPeers`), the launcher's ports go round their band, only the orchestrator that the boot names drives a node's
    clock; (pppppppp), (zzzzzzzz), [H1→R-5'] and the new (ggggggggg) to (yyyyyyyyy), (dddddddddd), (eeeeeeeeee) and
    (iiiiiiiiii) to (llllllllll) CURED, among them a crash test that F8-9 had broken; the red runs FAILED as predicted,
    with the exceptions that the two items 7 name; H32 (the sweep's network says the shipped link's silence: the first
    notice at 107 ticks, a dead-shard rule from 247 on); each closing run is as predicted: the unit tests of every crate
    that changed, mesh_cut_link 17, the matrix with M4 (f) alone as registered, the sweep's run 50 with two red seeds
    (N3, registered), every process program, and each of the 56 controls FAILED at a gate, three of them only after a
    gate was added; six of the seven demand-login tests FAIL with the older programs too (S1.6); ★ TWO INDEPENDENT
    READERS: ten faults, the worst one this build's own (the ground lost its only brake for a slow line), nine CURED
    before any commit, the tenth in F8-16; registered (zzzzzzzzz) to (cccccccccc) and (ffffffffff) to (hhhhhhhhhh) (an
    orchestrator that hears one computer alone needs a quorum; a cut of minutes between two living computers loses its
    oldest frames); owed: HR5's coverage, the cluster gates; NEXT: F8-15c, the gateway's passes, measured first; its
    picture chain after them (F8-15e).
    ★ PH83's BUILD, F8-15c (2026-12-22; the step 1 plan's §3.120; NOT A RULING; COMMITTED AND PUSHED on PH84's word; no
    new field, arm or minor): THE GATEWAY'S COST FOLLOWS ITS PLAYERS AND WHAT THEY SEE, never the players times the open
    windows (measured first: 1 000 players in their own ships cost 41 to 88 ms of a tick of 50 ms, and 0.3 s more on
    each beat) — the open windows stand in one book with an index of their places (`gateway/window_book.rs`; the passes
    over every window have four named callers and a fence), each look is held once and compared by its pointer
    (`look.rs`), what a client was told is kept with its sources and made again only where a source changed (`scene.rs`;
    each debug build compares it with the full making), the newest picture alone is kept and shared by the sessions of
    one realm, the still children stand once beside the moving ones (`window::Roster`), each row is encoded once
    (`channels::realm_datagram_tails`), and a login that waits asks at the recheck's cadence, at its own tick
    (`session_turn`); 1 000 players who see 20 planets: 9 to 10 ms a tick, 13 to 15 ms on the beat; ★ AN OLDER SEAM
    FOUND BY ITS GATE AND CURED: a beat inside a deferred swap restated the older picture under the new realm's name
    ((mmmmmmmmmm), class 5); the older and the newer gateway say the same bytes over one story of many computers (9 600
    ticks), but for the changes that §3.120 names; the 66 controls FAILED, eight of them only after a gate was added;
    vd-connection-plane 355 PASS, the matrix 70 PASS and M4 (f), the sweep's run 52 with run 51's three red seeds, every
    process program PASS; ★ AN INDEPENDENT READER found that a landing pilot could lose a part of the ground for good
    where another player reads the same planet (a fault of the slice's first text; RUN, red; CURED before any commit:
    the ground's body is the realm's, and a fine tile stays six holds after its last reader) and eight smaller points,
    each CURED or registered; (bbbbbbbb) CLOSED by a measurement, (bbbbbbb) AMENDED (RUN: a gateway cut from the
    orchestrator just after a commit brings the player back to the seam, 10 m for a cut of 5 s; class 5; F8-16);
    registered (nnnnnnnnnn) to (tttttttttt), the first of them THE GROUND OF A CROWD (1 000 players on one planet cost
    the gateway 1.1 s twice a second); owed: HR5's coverage, the cluster gates; NEXT: F8-15d, the ground's serve by the
    places where players stand.
    ★ PH84 (2026-12-23, "proceed", then the answer to the track's question about the six finished parts: "Commit and
    push all at once"): F8-9b, F8-13, F8-14a, F8-14b with F8-14c, F8-15a with F8-15b, and F8-15c COMMITTED in ONE commit
    and PUSHED to the track's own branch, forward from `641be61b` with no rebase (the track's reading of "all at once",
    NOT RULED); each "NOT COMMITTED" of these parts now reads "committed and pushed on PH84's word"; THE WHOLE CLUSTER
    AND EVERY CLIENT START AGAIN ONCE with this commit (F8-15a's greeting between two programs); NO STANDING WORD FOR
    THE LATER PARTS (the track's reading, NOT RULED: F8-15d and each part after it ask for their own commit and push);
    PH83's PROCEED stands: F8-15d goes on (the ground for a crowd, (nnnnnnnnnn); not in this commit), then F8-15e (the
    chain that makes a client's picture), F8-16 (the ends of a hand-over) and F8-17 (the shard's own costs); FOUND AT
    THE FETCH: the remote `perf` is at `555872a9` (B416, B419, B426); it changes the same files of the ground's delivery
    as F8-15c and F8-15d, and it cures a climate record that lands after a player is logged in, so the next move onto
    `perf` needs a merge by hand there, and the track takes that cure over.
    ★ PH85 (2026-12-23, two answers: "Merge now (Recommended)" / "Delete all of them (Recommended)"): THE SECOND MOVE
    ONTO THE NEW `perf` (the step 1 plan's §3.121): the remote `perf` at `555872a9` merged over `c816025b` in one merge
    commit, COMMITTED AND PUSHED to the track's own branch; nothing merges into `perf`; three files in conflict cured by
    the track's decisions under PH30 (the gateway takes `perf`'s statements of a ground and keeps the room of the
    client's line; the body's start keeps both sides; one test the track's side); no wire arm, field or minor; ONE CURE
    TAKEN OVER: a climate record that lands after a player is logged in reaches the client; the checks as predicted
    (vd-sim 1 037, vd-connection-plane 359, vd-node 363, vd-harness 132, vd-io-prod 210, vd-core 428 and vd-wire 114
    PASS; vd-tests whole 248 PASS with M4 (f) and the 2 frame reds as registered; clippy clean; the process programs
    PASS), but one prediction FAILED AS WRITTEN on the good side: vd-client's 596 all PASS, and (lllll) is CURED BY
    `perf`; ★ while a planet computes its climate again it solves no fine tile, so a body that waits for its final
    ground waits for that too (PH22; about eight minutes in one start); THE EIGHT OLD BUILD FOLDERS DELETED (about 200
    GB free); NO WORD for F8-15d's commit; owed: HR5's coverage, the cluster gates; NEXT: F8-15d's port onto this text
    (§3.122).
    ★ PH83's BUILD, F8-15d (2026-12-23; the step 1 plan's §3.122; NOT A RULING; COMMITTED AND PUSHED on PH86's word; no
    new arm, field or minor): A PLANET'S GROUND IS SERVED BY PLACES AND NOT BY PLAYERS ((nnnnnnnnnn) CURED; measured
    first: 1 000 players round one landing field stopped the gateway for 1.1 s twice a second, 100 players cost the
    planet's shard 0.36 s of each tick) — a PLACE is one disc of the ground that both ends name by the same number
    (`vd_terrain::fine::place`), all players over it read one list and each reader looks at a name once
    (`vd_core::ground_place`), the gateway serves each session at its own tick (`gateway/ground.rs`), the shard serves
    each stand at its own pace in turn (`stub/fine_ship.rs`), the provider makes a short window of what lacks and holds
    no tile for a view (`vd_bins::fine_source`), and the ground under the realm's own things has a book that no viewer
    moves (`body_ground.rs`; a crate wakes only where its ground is another one); ★ NO TILE IS LOST, WHATEVER THE
    DELAYS: THE GATEWAY STATES ITS OWN COPY (`CopyStatement`: its tick, for how long it keeps a ground, the copy's
    number) and the shard counts on nothing else (★ SL6 YES BY PH86: inside the message that states a view, as built; an
    arm of its own stays a later form and is asked first); ★ RULE W: A BODY WAITS FOR A FINER GROUND THAT IS ON ITS WAY
    out of the store and then takes the ticks that it missed (a crate was thrown 300 m up before); 1 000 players who
    stand cost the gateway 0.17 ms a tick and the shard's ground work 1.4 µs; ★ OLDER DEFECTS FOUND AND CURED
    ((aaaaaaaaaaa) to (ggggggggggg), (nnnnnnnnnnn) to (uuuuuuuuuuu): a small moon that gave nobody its ground, a
    planet's computer with long ticks that never got its ground out, the corners of the cube, a crate that stood on what
    a viewer read, a drained lake's older records, a dead computer asked for the ground, a far record that never came
    again, a panicking solve that ended its thread, two walks over every node on one tick); the laws of the ground
    unchanged (two real tiles have the same bytes before and after); each of the 258 controls FAILS a gate; vd-sim 1
    085, vd-connection-plane 393, vd-client 602 PASS, 300 random stories at each end and 200 random evenings of the
    joined world PASS, the matrix M4 (f) alone, the sweep F8-15c's three red seeds; ★ FIVE INDEPENDENT READERS IN THREE
    ROUNDS: two faults of the build's own text that every gate had passed (the ground at a player's feet would never
    have come; the home planet's far ground would have gone to nobody) and some forty smaller points, half of them
    older, each one CURED before any commit or registered; registered (uuuuuuuuuu) to (zzzzzzzzzz), (hhhhhhhhhhh) to
    (mmmmmmmmmmm), (vvvvvvvvvvv), (wwwwwwwwwww) and (gggggggggggg), among them (gggggggggggg) ONE PLANET'S COMPUTER
    FEEDS SOME 25 PILOTS IN TIME (at 1 km/s over ground of their own; past that the near ground comes late; F8-17's
    first part), (xxxxxxxxxx) A BODY READS THE SAME GROUND MANY TIMES IN ONE STEP (0.2 ms a walker a tick: 250 walkers
    fill a planet's tick; its cure keeps the bits) and (mmmmmmmmmmm) THE BODIES' GROUND IS READ ON THE TICK (1 000
    players on 1 000 plains after a restart: 24 s); owed: HR5's coverage, the cluster gates; NEXT: F8-15e, the chain
    that makes a client's picture.
    ★ PH83's BUILD, F8-15e (2026-12-23; the step 1 plan's §3.123; NOT A RULING; COMMITTED AND PUSHED on PH86's word; no
    new arm, field or minor): THE CHAIN THAT MAKES A CLIENT'S PICTURE — ONE BOOK OF WHO STANDS IN WHOM for the whole
    gateway (`gateway/parents.rs`; four ways to know a parent, the stronger one stands; a hull that moved with 1 000
    passengers is one entry; what was lost is asked again at the beat by a read that exists, and the orchestrator's note
    answers it); THE NEWEST FENCE SAYS WHERE THE PLAYER IS, whether a commit or the directory's head brings it
    (`gateway/transfer.rs`; amends F4's rule, §3.77 item 5: a player's stick could stay with a dead computer); WHAT A
    CLIENT IS TOLD IS THE GATEWAY'S OWN PICTURE (`scene.rs`, `in_range.rs`: a realm that a whole level left out is said
    to leave one hold later, a new parent is told at once, a list that names nobody is a list, a charter stands until
    its parent's next one, only a picture takes the place of a picture); ★ A NEW PICTURE TAKES THE PLACE OF THE OLD ONE
    WHEN IT IS WHOLE (a star system went out for one to four ticks for a player who flew out of it, RUN red; the shard
    says the last word of a window's opening last, `OutboundBox::push_behind`; a window counts once it said it, or one
    hold after its first level; each part of the old picture stays until the new one has it); ★ AN AGE COUNTS WHAT CAME,
    NEVER A SILENCE (`WindowIngest::levels_ago`, `PictureClock`: after an orchestrator outage or a computer's hang of
    over a second the planet, the star and the galaxy left the picture for up to half a second, RUN red; a picture that
    stood still goes on whole); ★ A PLAYER WHOSE LINE LOST A WORD IS LOGGED OUT AND READS WHY ("the connection could not
    keep up with the game"), and a whole picture waits for the words before it (one picture and 64 KiB wait for one slow
    client, up to 400 MB before) and goes in parts of 256 KiB (a picture of over 1 MiB, some 6 000 to 9 000 ships, never
    arrived before); CURED (bbbbbbbbb), (gggggggggg), (kkkkkkk), (mmmmmmm), (ffffffffff), (rrrrrrrrrr), (ssssssssss),
    four points of (tttttttttt) and the new (xxxxxxxxxxx) to (zzzzzzzzzzz) and (aaaaaaaaaaaa) to (cccccccccccc) and
    (hhhhhhhhhhhh); the matrix's new cells M22 (a player in the door of a hull that leaves sees the galaxy round it; red
    before), M23 and M24 (guards), M25, M25b, M26 and M27 (no realm leaves the picture for one tick on any way out or
    in, nor at a quick turn: 190 flights); each of the 141 controls FAILS a gate; vd-connection-plane 474, vd-sim 1 092,
    vd-node 371 PASS, the scenario programs with the 3 registered reds alone, the sweep F8-15c's three red seeds; ★
    THREE INDEPENDENT READERS IN TWO ROUNDS: some twenty points, half of them older, each true one CURED with a red run
    first or registered; registered (dddddddddddd) to (ffffffffffff) and (iiiiiiiiiiii), among them a crowd of over some
    4 300 people that leaves a player's reach in one tick (that player is logged out; F8-16); owed: HR5's coverage, the
    cluster gates; NEXT: F8-16, the ends of a hand-over.
    ★ PH83's BUILD, F8-16's PART A (2026-12-25; the step 1 plan's §3.124; NOT A RULING; COMMITTED AND PUSHED on PH86's
    word; no new arm, field or minor): WHAT A PLAYER SEES OF A HAND-OVER, AND ONE TIME FOR ALL COMPUTERS. The owner's
    own word of 2026-09-04, "still blinks and stops for a second on transitions", has its root here: at each crossing
    the whole sky stood still for 0.3 s and jumped (RUN on the real path). THE OLD PICTURE GOES ON UNTIL THE NEW ONE
    TAKES ITS PLACE, and both show the same place in that tick: the gateway's picture belongs to a realm
    (`gateway/{window_book,window_lane,parents,heads,transfer}.rs`, `words.rs`, `window.rs`), the source's copy goes on
    until `COPY_TICKS` behind the take-over (amends FG-2; a word of the new owner that comes before the order to demote
    ends it as the order does, `stub/stale.rs`), the client plays each picture to its end (`vd_client::pictures`), and
    the camera goes over with the player's BODY; ★★ THE VIEW AND THE BODY ARE ONE, with no new data: a facing says which
    ups it allows and the realm says which one is meant (`vd_core::kinematics::{up_beside, level_look}`: an arrival
    stands level on the deck; a turn alone gives an up only to a body on a floor, PH-Q13), each look counts once at a
    hand-over (the cut goes back to the record's number, `vd_sim::saga::goes_back_to_the_record`; what waited behind a
    cut goes where the stick goes), and the camera asks for each look that the line lost (`vd_client_harness::camera`);
    A SHIP'S BOUND IS A WALL for whoever is in it until its pilot stands at the controls (`stub/walls.rs`); A HAND-OVER
    TAKES AT MOST ONE WINDOW OF TIME (57 ticks) FROM A THING, past it the thing stands at the seam (`stub/handed.rs`;
    both computers keep the body on one straight line in the frame round the seam); A COMPUTER THAT IS LATE OR SILENT
    NEVER HOLDS THE PICTURE: its last word goes on for two holds, each thing by its own speed and turn, never by a
    guessed push, and nobody leaves the picture by the word of one computer while another one's is older; ★★ ONE TIME
    (`universe_clock.rs`, `follower.rs`): each clock goes on by the periods that passed and the orchestrator's words
    correct it, the reserve is one window (a restart jumps by that at most, 2.85 s, two to three minutes before;
    `VD_RESERVE_CHUNK` gone), each thing takes the universe's ticks, an input acts in the step of its own tick
    (`stub/late_inputs.rs`), a realm's book has a page for each tick of its window, a lease ages by the time that passed
    (`ClockSample::own_time`), and a question about a realm that moves is asked beside that realm
    (`vd_core::geometry::Asked`); ★★ A PAUSE IS A PAUSE BESIDE THE BODY THAT HOLDS THE THING (Laplace's sphere of
    influence, `vd_core::law::Bodies`, `stub/beside.rs`; amends F8-3's frame): a player over a planet is over it when
    the star system goes on (150 km off before); ★ ONE FILM: the client draws up to the last tick of which both feeds
    came, one buffer behind the least late word, never back (`render_clock.rs`); ★ THE ORCHESTRATOR READS ITS LINE AND
    THEN JUDGES, a deadline counts the ticks that it lived, a silent computer is noticed at its third notice however far
    apart they come (R-4c's window and its two settings gone); CURED (bbbbbbb), (oooooo), (qqqqqq), (wwwwwww), (aaa) (M4
    (f) is green), (eee), (qqqqqqqq), (yyyyyyyy), (aaaaaa) a second time, and the new (jjjjjjjjjjjj) to (rrrrrrrrrrrr)
    and (ccccccccccccc) to (hhhhhhhhhhhhh); every gate PASSES, each one RED before its rule or by its own control (586
    controls); the matrix 124 PASS (M4 (f) with them), plain and with the order of the shipped lanes; vd-sim 1 183,
    vd-core 443, vd-node 385, vd-connection-plane 545, vd-client 647, vd-client-harness 293, vd-harness 137, vd-io-prod
    209 PASS; the sweep's red seeds are N3 alone; ★ SEVEN INDEPENDENT READERS and some 70 000 random stories found real
    faults of this slice before any commit, each one CURED with a red run first; registered (ssssssssssss) to
    (bbbbbbbbbbbbb) and (iiiiiiiiiiiii) to (kkkkkkkkkkkkk) (part C cured (tttttttttttt) and (iiiiiiiiiiiii)), one of
    them an SL6 question, not asked yet (the sky's anchor in a level); owed: HR5's coverage, the cluster gates; NEXT:
    F8-16's part B, the words that must not be lost.
    ★ PH83's BUILD, F8-16's PART B (2026-12-25; the step 1 plan's §3.125; NOT A RULING; COMMITTED AND PUSHED on PH86's
    word; no new arm, field or minor): THE WORDS THAT MUST NOT BE LOST. A cut of minutes throws the oldest waiting words
    away, and nobody learns it. THE PRINCIPLE: no word is kept until somebody acknowledges it; each fact is said by
    whoever has it until it arrived, or its absence is read off a stream that comes all the time. (B-1, B-2) A FIGURE
    THAT THE PICTURES OF ITS REALM LEAVE OUT FOR FIVE SECONDS IS NOT THERE (`vd_client::view`, `LEFT_OUT_S`), and no
    shard says any more that a figure left one player's reach (amends D-9 slice 2's "never on silence", ★ RULED BY PH86;
    the bodies of a tick begin in turn, `interest::first_body`), so a crowd of 5 000 logs no pilot out; (B-3) THE SLOT
    IS ASKED FOR UNTIL ITS ANSWER (`Session::slot`); (B-4) A CHILD SAYS WHAT IT IS UNTIL ITS PARENT TOOK IT
    (`stub/lineage.rs`; a galaxy or a star system that starts again never heard how far its children are seen, always);
    (B-6) A DEMAND DOES NOT AGE WHILE THE COMPUTER OF ITS PARENT IS SILENT (`DirectoryCore::silent_since`, both
    kernels); (B-7) THE LAUNCHER TAKES AWAY AN ENDED SHARD's FILES but for the 200 logs with the newest last words
    (`VD_REALM_LOGS_KEPT`), a start takes away the outbox under its number, and A NEW STORE GETS ITS NAME WHEN IT IS
    WHOLE (`vd-io-prod`'s `store.rs`; a planet whose computer ended while it made its store was closed for good); (B-8)
    a body that gets its player in a pause goes on with them; (B-9) A LOOSE THING's HAND-OVER ENDS ONLY WHERE ITS SOURCE
    HOLDS NO COPY, OR CAN HOLD NONE (a crate existed twice behind a cut); (B-10) A HAND-OVER TAKES A THING ONLY FROM A
    SOURCE THAT ASKS FOR IT NOW (two computers flew a ship, or a player, for 21 ticks); ★★ (B-11) THE MARK OF A LOST
    THING LOCKS NOTHING, AND IT GOES WHERE THE THING IS NOT LOST (amends D-37 Slice 3a's "LOCKS the key"; the worst
    fault: a cable out for 7 to about 12 s locked each player of that computer FOR GOOD); (B-12) A LOGIN THAT WAITS
    LEARNS THAT ITS SESSION IS OVER; ★★ (B-13) A REALM KNOWS WHERE ITS FLYING SHIPS ARE (`stub/movers.rs`; a ship away
    from where it came in could be boarded by nobody) AND A THING GOES ONLY INTO A REALM THAT IT FITS IN
    (`Boundary::fits_in`; two ships of one size went into each other, and both crews were LOST: class 1); ★★ (B-14) A
    SHIP THAT FLEW IN NEVER CLOSES THE REALM THAT TOOK IT (`ChildReach::Unbound`; its row outside of the realm refused
    each later start), and a small ship in a carrier starts again; (B-15) A SHIP THAT FLEW INTO ANOTHER REALM HANDS
    THINGS DOWN INTO WHAT STANDS IN IT (`conversion_path`, at and under the own realm alone); (B-16) WHO LOGS OUT GIVES
    THEIR RECORD BACK (a login that ends before the directory's answer left a record for good). CURED (hhhhhhhhhh),
    (ffffffffffff), (aaaaaaaaaa), (ccccccccc), the first half of (nnnnnnn), (lllllllllllll) to (nnnnnnnnnnnnn),
    (ppppppppppppp) to (ttttttttttttt), (xxxxxxxxxxxxx) to (zzzzzzzzzzzzz) and (aaaaaaaaaaaaaa) to (eeeeeeeeeeeeee);
    CLOSED (ddddddddd), (bbbbbbbbbb); every gate PASSES, each rule RED by a control of its own (139); the matrix 203
    PASS with part C, plain, with the order of the shipped lanes and with the slot's word at each tick; vd-sim 1 257,
    vd-node 413, vd-connection-plane 627, vd-core 445, vd-harness 139, vd-io-prod 214, vd-client-harness 293 PASS; the
    sweep's red seeds are N3 alone; THE SWEEP RUNS WITH D-3's LEASE REAPER TOO NOW (H43) and asks where each living
    thing stands (L6, H44) and whom each record names (L7, H46); registered (ooooooooooooo), (vvvvvvvvvvvvv),
    (wwwwwwwwwwwww); owed: HR5's coverage, the cluster gates; NEXT: F8-16's part C, built on this text.
    ★ PH83's BUILD, F8-16's PART C (2026-12-26; the step 1 plan's §3.126; NOT A RULING; COMMITTED AND PUSHED on PH86's
    word; no new arm, field, row or minor): THE SMALL ENDS OF A HAND-OVER. (C-1) THE END OF A REQUEST WAKES A SHIP THAT
    RESTS (`MovingChildren::wakes_to_ask`; a shuttle in the hangar of a carrier whose computer was down stayed the
    planet's for good); (C-2) A REALM STANDS EACH SHIP OF ITS FILE INSIDE ITSELF at a start
    (`forest_query::stands_inside`; a ship that came in at 10 km/s stood 28.5 km outside, where nobody could step
    aboard; the row on the disk stays); (C-3) A REALM THAT DID NOT HEAR ITS CHARTER HAS A GROUND THAT IS ON ITS WAY
    (`stand::ground_here`; by rule W nobody takes a step there; before, a body in flight flew straight on with no pull);
    (C-4) A HAND-OVER GOES INTO A REALM, AND THE DIRECTORY SAYS WHICH COMPUTER HAS THAT REALM NOW
    (`rehome::{goes_on_with_its_realm, speaks_for_its_realm}`; before, a crate was lost and a player waited for good, or
    stood in no realm, where another computer took the realm; it acts for a player and a ship wherever a realm moves;
    two computers live beside each other for one realm only where two machines are used); (C-5) A LEASE IS AS OLD AS ITS
    RECORD SAYS (`directory::LeaseTerms`, `runtime::LeaseClock`; an old answer woke a realm that another computer had,
    RUN for 60 ticks; the age is read on a clock that cause and effect hold: the orchestrator says the clock's next word
    only where fewer than four wait, `OutboundBox::push_clock`; both programs take the resolved lease times now, before
    no shard and no gateway renewed in the cloud profile); (C-6) WHAT STANDS IN A SHIP GOES WITH THE SHIP (a shuttle in
    a hangar left each picture for a fifth of a second when its carrier crossed, RUN on the real path; all words about a
    realm are read first, then it has its row in one place, `Folding::settles`, and what stands in it is placed behind
    it; ★ THE PICTURE BEFORE SAYS WHO GOES ON: a last word keeps whom the picture has and brings nobody in,
    `Beyond::before`). CURED (uuuuuuuuuuuuu), (iiiiiiiiiii), the first half of (ss), (iiiiiiiiiiiii), (mmmmmm),
    (hhhhhhhhhhhhhh) to (llllllllllllll), (nnnnnnnnnnnnnn), (oooooooooooooo), (qqqqqqqqqqqqqq) to (wwwwwwwwwwwwww),
    (yyyyyyyyyyyyyy), (zzzzzzzzzzzzzz); CLOSED (nnnnnnn), (xxxxxxx); each gate FAILED before, but for the guards that
    §3.126 names, and PASSES; the 214 controls FAILED as they must; readers and models found the holes of the first form
    of C-4 and of three forms of C-5's clock, each replaced before any commit; registered (ffffffffffffff),
    (gggggggggggggg), (mmmmmmmmmmmmmm), (pppppppppppppp) (its cure needs the owner's word), (xxxxxxxxxxxxxx) (cured with
    F8-17's one store of insides); owed: HR5's coverage, the cluster gates; NEXT: F8-17, the shard's own costs, first
    how many pilots one planet's computer feeds ((gggggggggggg)).
    ★ PH86 (2026-12-28, "Please proceed on repares, I indeed need it to be extremely robust and scalable", then the
    answer to the track's question about the three finished parts: "Yes to all (Recommended)"): THE LIST OF THE REPAIRS
    GOES ON WHOLE (the track had recommended to close it after stage 4 of F8-17b; the reading NOT RULED); ★ THE OWNER'S
    CONDITION ON EVERY REPAIR: EXTREMELY ROBUST AND SCALABLE; ★ SL6 YES for the gateway's three numbers about its own
    copy of a planet's ground (F8-15d: inside the view's message, as built; an arm of its own is asked first); ★ A
    FIGURE DISAPPEARS WHEN THE PICTURES OF ITS REALM LEAVE IT OUT FOR FIVE SECONDS (F8-16's B-1 and B-2; amends D-9
    slice 2's "a client evicts a figure only on a sound signal, never on silence"; a realm that sends no picture loses
    nobody); F8-15d, F8-15e and F8-16 COMMITTED in three commits and PUSHED to the track's own branch, forward from
    `d94298d6` with no rebase, F8-16 after one last review; each "not committed" of these builds now reads "committed
    and pushed on PH86's word"; each later part asks for its own commit; NEXT: F8-17, the shard's own costs (F8-17a's
    close, then F8-17b's stages), then the close.
    ★ PH83's BUILD, F8-17a (2026-12-29; the step 1 plan's §3.127; NOT A RULING; COMMITTED AND PUSHED on PH87's word; no
    new arm, field, row or minor): HOW MANY PLAYERS ONE PLANET'S COMPUTER HOLDS — some 130 pilots at 1 km/s, each over
    ground of their own (25 before), and people on foot at a hundredth of their cost. (b) THE TICK READS NOTHING COLD:
    reader threads with a handle of the realm's store (`fine_source/{reader,shelf}.rs`, `StoreReader`); a look that the
    machine did not hold cost 0.2 ms, up to 1 216 of them a tick; (e) A PACE IS SO MUCH A SECOND (B86 item 8's 5 MiB a
    view also at 50 ticks a second; a realm sends 160 MiB, and that is its limit now); (f) THE CELLS UNDER A BODY ARE
    READ ONCE (`ground/cells.rs`; a floor 46 → 1 µs, by a river 418 → 1); (k) A BODY OVER ALL GROUND READS NO FLOOR
    (`FineBook::ceiling`; each ship in orbit cost 141 µs a tick); (h) a start's world facts are worked out once (1.43 →
    0.46 s); (i) A PARKED SHIP AT REST HOLDS NO GROUND; (j), (t) THE PARKED SHIPS STAND BY TURNS, 200 a second, in one
    line, each one asks for its ground once; (s), (z) two loaders read and decode what a body stands on, the finest
    level alone (a person holds 1.3 MB, 5.5 before; 1 000 people who log in at one moment may step after 2.3 s); (v) ALL
    VIEWS THAT WAIT STAND IN ONE LINE, EACH TURN HAS A BOUND, and the mark that asks ahead has ONE memory of what is
    due, read in the reader's order; the operator sees the longest wait (`fine_longest_wait`); (w) THE FAR BANK OF A
    RIVER BELONGS TO THE GROUND (`FineBook::rivers_under`; a ship parked at a creek's mouth rested up to 10 m off the
    bed for good; older); ★ THE LOCK FILE TAKES `rstar` 0.13.1: with 0.13.0 the computer of a planet with 49 to 55, 385
    to 447, 3 073 to 3 583 … parked ships stops at some or all of its starts (older, class 3); (gggggggggggg),
    (xxxxxxxxxx), (mmmmmmmmmmm), (hhhhhhhhhhh), (yyyyyyyyyy) in its larger part, (aaaaaaaaaaaaaaa) to (ddddddddddddddd),
    (fffffffffffffff) and (ggggggggggggggg) CURED; registered (eeeeeeeeeeeeeee) (a damaged block of a store; P7) and
    (hhhhhhhhhhhhhhh) (the window's piece of ground at a river's mouth; the terrain track's); ★ TWO OUTSIDE READERS:
    twenty-four findings, all true, each one cured, gated or stated before any commit; the worst ones the track's own
    (twice a text that passed every gate let some players' ground stop for good), so the gate G-JOINED-DISK joins the
    real provider, ship, gateway and client now; the 218 controls RED; RUN on the last text: the matrix 203, vd-sim
    1 294, vd-connection-plane 627, vd-node 413, vd-core 452 PASS; owed: HR5's coverage, the cluster gates; NEXT:
    F8-17b, a star system full of pilots.
    ★ PH83's BUILD, F8-17b's FIRST PART (2026-12-29; the step 1 plan's §3.128; NOT A RULING; COMMITTED AND PUSHED on
    PH87's word; no new arm, field, row or minor; the greeting's number 2, so the whole cluster and every client start
    again once): A STAR SYSTEM FULL OF PILOTS — its computer holds 1 000 pilots who all see each other (a tick 8.3 ms,
    1 072 before; RUN), and one gateway 1 000 in wings of twenty (20 ms, 460 before); where all pilots of ONE gateway
    see each other it holds some 250 to 300, and there rule (q) costs up to two thirds more (300 pilots: 35 ms, 22
    without it; registered with F8-17c). (l) EACH LOOKER HAS ONE LIST OF WHO IS IN RANGE, AND THE LOOKERS HAVE TURNS
    (`stub/ranges.rs`, `vd_core::range_index`; 9 ns a pair; at most 10 million pairs a second; the interest 742 → 5.9
    ms); (m) A WISH IS SAID ONCE A BEAT, AND A BEAT IS A BEAT OF THE COMPUTER'S OWN TIME
    (`ClockSample::{beats, turns, beats_since}`; a computer that takes one tick in ten paused its realm and its players
    four times in 20 s before); (n) A REALM SPEAKS ONCE TO EACH GATEWAY: the scope of a window says its part
    (`Occupants` = all shared words, `Child(x)` = the list and the place of x for the lookers in x), a picture reads
    pairs (`window/view.rs`), a tick is there where both halves are; EACH WORD OF A LIST IS SAID ONCE (`vd_wire::held`),
    the keep-alive says the number of what the gateway holds (`static_held`), a whole list stands between two words, no
    word is over 256 KiB; (o) WHO STANDS IS SAID ONCE, AND THE LEVEL OF A TICK NAMES WHO MOVES AND IS HEARD OF
    (`stub/open_windows.rs`); whoever moved stays in the levels until the gateway says a list that has the last word
    about its row; what a realm says to all is held for as long as a picture can stand on it; (q), its first part: A
    PICTURE HAS THE ROWS OF ITS OWN PLAYER'S RANGE and asks who is aboard only in the ships that it has (each sign as of
    the level that speaks for the picture); THE OVERLAP OF TWO COMPUTERS IS A TIME (`vd_wire::channels::COPY_MS`, 150
    ms: 3 ticks at 20 Hz, 8 at 50); ★ A PLAYER WHOM NO COMPUTER HAS READS SO AND LOGS IN AGAIN (`gateway/seek.rs`: no
    row of their own for five seconds, or the launcher's word, then the directory's answer decides); (qqqqqqqqqq),
    (uuuuuuuuuuuu), (bbbbbbbbbbbbb), two of the three words of (eeeeeeeeeeee) and the new (iiiiiiiiiiiiiii) to
    (ooooooooooooooo), (qqqqqqqqqqqqqqq) to (sssssssssssssss), (cccccccccccccccc) and (dddddddddddddddd) CURED;
    registered (ppppppppppppppp) and (ttttttttttttttt) to (wwwwwwwwwwwwwww); ★ its own faults, each one cured with its
    gate red first: a planet, a ship or a hangar that was out of the picture for some ticks where a line is cut or late,
    or a carrier crosses twice within a moment or takes off as a player comes in, found by random stories (now also with
    the numbers of the dev cluster and of the cloud, and with a busy world), by 3 024 scripted cuts and by three
    independent readers (some thirty points, each true one cured or stated); each of the 460 controls RED; RUN on the
    final text: the scenario programs 420 PASS and the 2 registered reds, the matrix 213, vd-sim 1 356,
    vd-connection-plane 704, vd-node 416 PASS, the process programs as before; owed: HR5's coverage, the cluster gates;
    NEXT: F8-17c, the line (§3.129, with it), then F8-17b's next parts (who is in the picture stays in it, the crowd at
    one gateway, the port, the looks).
    ★ PH83's BUILD, F8-17c (2026-12-29; the step 1 plan's §3.129; NOT A RULING; COMMITTED AND PUSHED on PH87's word; no
    new arm, field, row, minor or dependency): THE LINE BETWEEN TWO COMPUTERS HOLDS A TICK (found by a reader of F8-17b:
    with 1 000 pilots of one gateway 3 of 341 levels of a star system came whole) — A QUEUE IS BOUNDED BY THE BYTES THAT
    WAIT IN IT, NEVER BY THE NUMBER OF WORDS (`mesh/door.rs`; 256 places before), and each queue on the way holds one
    tick of a star system with a full gateway: the lane's door, QUIC's two queues and the socket's buffer 4 MiB each,
    the inbox 16 MiB a room (`mesh/inbox.rs`; one computer holds a quarter of the datagrams' room at most; THE CLIENTS
    HAVE ROOMS OF THEIR OWN, 64 KiB for one of them and the same share for each where they are full, so no number of
    broken clients takes a word of a star system or the newest input of a player away), the node's staging 4 MiB a
    computer (`OutboundStagingCap { bytes }`); IN AN OUTAGE A QUESTION, A RENEWAL AND A WISH GO BEFORE THE WORDS OF A
    HAND-OVER (`runtime.rs::lasts`); ★ A TICK'S PICTURES GO TOGETHER OR NOT AT ALL, and the line's own task decides
    (`mesh/pictures.rs`: they stay where those before need over 20 ms, or where a word or a tile waits too long and the
    pictures had their half of the line), so a crowd over 10 Mbit/s is 0.15 s old and not three seconds and more;
    `VD_OUTBOUND_CAP` gone; (ooooooooooooo) and the new (xxxxxxxxxxxxxxx) to (zzzzzzzzzzzzzzz) CURED; registered
    (aaaaaaaaaaaaaaaa) and (bbbbbbbbbbbbbbbb), a crowd at one gateway where everybody sees everybody (N pilots are N²
    rows of half a microsecond); 200 of 200 levels of 1 000 pilots whole at 20 and at 50 ticks a second (RUN), 3.8 ms
    behind their tick in the middle; ★ its own faults, each cured before any commit: the game's thread waited for QUIC's
    lock (23 to 80 ms at one tick in a hundred), a healthy busy line lost levels, the words strictly first stopped a
    player's picture for 0.65 s; ★ AN INDEPENDENT READER found nine points more (the worst: four broken clients that
    never log in took a star system's picture away), each one CURED before any commit, and their own seven tests PASS on
    the final text; each of the 68 controls RED; RUN on the final text: vd-io-prod 241 PASS and each of its programs,
    the rest with §3.128's; ⬜ OWED: `net.core.rmem_max` on the cluster's machines, HR5's coverage, the cluster gates;
    NEXT: F8-17b's next parts (who is in the picture stays in it, the crowd at one gateway, the port, the looks).
    ★ PH87 (2026-12-31, "Whole repair list first"; "Yes, commit and push (Recommended)"): THE WHOLE REPAIR LIST COMES
    BEFORE THE PHYSICS (the owner asked when the plan ends; the track told rough times: the repairs until about 10
    January, the whole plan until about the middle of February; its recommendation to go to the physics behind the four
    built parts is not taken); F8-17a COMMITTED, and F8-17b's FIRST PART with F8-17c COMMITTED, two commits, and PUSHED
    to the track's own branch, forward from `590df3df` with no rebase; each "NOT COMMITTED" of these builds now reads
    "committed and pushed on PH87's word"; ★ SL6 YES: a gateway's keep-alive says for the window of a ship's lookers too
    which list it holds (`static_held`, 9 bytes twice a second); THE WHOLE CLUSTER AND EVERY CLIENT START AGAIN ONCE
    with it; each later part asks for its own commit; NEXT: F8-17b's next parts (who is in the picture stays in it, the
    crowd at one gateway, the port, the looks), with a start that hangs and a universe that began anew beside them, then
    the orchestrator's leases and the small items, then the close, then the physics.
  - `owner_decisions_2026-09-22_believability.md` — ★ B1 STOP AND REACH BELIEVABILITY INSIDE 8d BEFORE 8e
    (owner: "Agreed"): the order — lakes from a water budget → the summer ice line + the crater age → the flat
    receivers by distance + the scratch measurement → the river lines, the carve and the floodplain down to
    the fine rungs (the cure for the dunes) → the lake side word; each step ends with the census's numbers and
    ONE picture on the three stands (the belt, the coast, a plain); 8e starts on the owner's word. ★ B3 THE
    GATES as numbers with a body each: G-LAKE-SHARE ≤ 4 % of land, G-LAKE-COUNT, G-BASIN (the inventory
    balances), G-ICE ~10 % of land, G-BUZZSAW 1 500 m, G-CRATER ~190, G-GRID (no lattice direction),
    G-HYPSO, G-RIVER, G-LOOK. ★ B5 the home planet's TILT (55°, a seed identity choice) STAYS — a hand-set tilt
    is a seam, refused; G-ICE tests the LAW on an Earth-like charter, the home planet's 4 % is a reading; the
    caps question waits for 8e's two-column seasonal balance; the lawful road to caps is the seed search.
    ★★ B6 (2026-09-24, owner: "In general I agree … make sure that visually we are moving towards this target
    picture") — the dunes, the teeth and the water positions have ONE root: the solve knows only 8 192 m nodes,
    under them the ground is noise to 32 km and the water is a node square. THE PLAN: measure first (gates that
    can see the dunes and the teeth) → the lake budget from the whole watershed → R2 (one eroded 1 024 m level
    in the artifact) + the noise only below it → one shoreline from one field on the R2 ground → G-GRID again
    → outlets, deltas, R3 → G-LOOK. EVERY step also shows a FOURTH stand framed like the reference picture
    (the Crimson Desert vista, kept outside the public repo) with its skyline numbers. THE DRESSING (snow,
    ground colour, forest, cliffs, far shadows, water look, clouds) is DEFERRED D-TERRAIN-8, not forgotten;
    B6.5 (amended): the far shadow is WANTED but not needed to judge the pictures (owner: "We can go without long
    shadows for now"); each picture is captioned "no far shadow".
    ★ B7: an inland pocket under the sea's level is a closed basin by its budget (the sea over the connected ocean
    only); the discharge row is the runoff over the final receivers; step 2 is built while R2 is designed.
    ★ B8 (2026-09-25, after step 2's pictures showed every small lake as an 8 km square): THE EDGES BEFORE R2 (one
    shoreline from one field, sea and lake, on today's ground); THE RIVERS FOLLOW THE WATER (receivers and the
    discharge row follow the budget's water — amends B7 item 2); R2's SLICE 0 FIRST (the bench + a hillshade for the
    owner's look, before any bake service; the coarser ground stands until a bake is done); step 2 committed.
    ★ B9 (2026-09-25): step 2b committed (generator 21: the rivers follow the budget's water; G-RIVER-DESCENT 0);
    the lake share 4.828 % kept RED and judged after the shoreline step; the flat directions' lattice lean cured BEFORE R2.
    ★ B10 (2026-09-26): the shoreline BENCH committed (N1 steady at rungs 0–9, O1 a W16 breach, every rule red at the far
    swaps); ONE MORE BENCH ROUND (N2) before any kernel; the WASHBOARD (D8's eight-direction bias) measured with two cures —
    seeded Rho8 and D∞ — BEFORE R2, and FIRST (then N2, then build both, then fly all stands against both references).
    ★ B11 (2026-09-26): the WASHBOARD is the DEPOSIT's (one-node lines along the flat's paths from pass 1; the washboard
    bench, its solve copy proven exact); a SLOPED basin fill with a published slope law, measured first; D∞ adopted for the
    erosion passes in the same change (the world moves once); the washboard bench committed.
    ★ B12 (2026-09-26): the sloped fill (Paola's fans) measured — clean floors, fans kept by a skip bit, the facing halved,
    but giant flat lakes and barely changed pictures (rain-cut vs runoff-fans; 11.9 km-deep pockets); THE BASINS PARKED until
    after R2 (R2 decides the cut's water and measures D∞); NEXT the shore round N2, then R2.
    ★ B13 (2026-09-26): N2 IS THE SHORE (N1's side + a fade PER OCTAVE over its own reach, faded by every nearby water + a
    30 m BAND on the node words + the SIDE HOLD); the deciding number passes (1.40 px); the fine octaves' lift measured
    (571.8 m at share one = N1's flat discs); the 30 m band KEPT (its price: a steep coast's line midway, deep small lakes by
    their node's footprint); the filled troughs ACCEPTED until R2 and R4; BUILD N2 (the integer shore law, both hosts), THEN
    FLY all stands against both references; narrow water at the far swaps stays RED for slice 0b (SL6).
    ★ B14 (2026-09-26): the build's first four questions on MEASURED numbers — SEND THE SHORE BAND (SL6 yes: 0.77 MB of
    band heights and lake levels with the head); the REACH IS A LAW (C_smooth 0.7723, C_ridged 0.9107) and the spectrum's
    conflict is registered (the noise realizes a fifth of the stated slope); SEND THE FAR FOLD'S COUNTS TOO (0.64 MB; no
    empty far globe; W15.1 item 5 amended); the POCKET EXEMPTION kept as a stated rule. CORRECTED after the ruling by S0
    item 5: the band 0.81 MB with the lake levels, the counts 1.10 MB per NODE SQUARE (re-confirmed by B15).
    ★ B15 (2026-09-26): S0 items 4–6 measured — CURE THE FAR LAKE FLICKER FIRST (the one naming rule holds rungs 8–13 but
    a big lake's ragged edge flickers in one-column fragments at 13–18; the bench measures a non-flickering fold BEFORE
    S1); the WET TIE and the LONE HOLD join N2; B14's corrected sizes stand; Q4–Q6, Q8–Q10, Q12 accepted as recommended.
    ★★ B16 (2026-09-26, owner: *"No flicker or changing of the shapes between rungs at all"*): none of the three measured
    far folds (the box, the tent, no lone column) is taken — each thresholds counts on nested footprints, so a small
    feature changes at a swap; FIND THE BEST SOLUTION (the fold alone may not be the place), bench it against W16 in full,
    and bring it before S1. THE ANSWER, design D (`docs/investigation/2026-09-26/far_water_seamless_design.md`): the
    rung-free SKIN (the far water's colour is the share of N2's samples under the pixel) + the LID from rung 14.
    ★ B17 (2026-09-27, on slice K0's numbers, the design §9): Q9 THE SHADER CHOOSES THE SKIN'S LEVEL ITSELF (the Vulkan
    rule, the level of P_max/η, and its own probes) with the design's half-cell windows — MEASURED 0 steps at every front
    and climb, 17–79 MB of windows, the same picture on every GPU; the GPU's own anisotropic filter is not used for the
    skin. Q8 THE RIM IS SIZED AT 86.4° NOW and judged in the flight (wider margins only if the flight shows it). K0
    committed. ★ B18 (2026-09-27, after plain answers): Q2 THE LID YES (a height at every rung — MEASURED: dry columns
    keep their ground, the relief within 1–3 % of today's); Q3 THE DRY WORD SHIPS (SL6 yes, 48.9 KB); Q4 R2 NOW, the
    near slides judged in the flight; Q5 the hand-over by the pixel's size (no rung decides it); Q6 SLICE 0b RETIRES;
    Q7 the arrival ramp 0.5 s; Q1 THE FAR LOOK YES (a soft far coast, sub-pixel water a tint). Design D ruled whole;
    NEXT slice R1 (the renderer's own pops).
    ★ B19 (2026-09-27, the walk on the solved ground): the gateway's artifact delivery fixed now; the gate solves the
    home planet itself and stands on solved land (the stand on the circle where the star stands 15° up); a berth
    states its FACING (optional stored field); a tick's picture only from COMPLETE frames — SL6 YES: the new
    `ShardToGateway::WindowFramePart` (index 17, minor 35, the floor stays 34) carries the part number and count,
    the gateway reads the older `WindowFrame` as a whole one-part frame.
    ★ B20 (2026-09-27, the owner's first look in the window: "quality and speed quite terrible"): MEASURED the observer
    104 m over the sea near a coast (it keeps its starting radius) — the coast drew a hole under the land, skirts as
    walls, the land's undersides. THE COAST FIRST: a gate 100 m over the sea looking at the coast that FAILS today,
    cured until it passes, then the owner looks again; the walk on the ground after. The terrain's core share is HALF
    (7 of 14; amends F6's quarter).
    ★★ B21 (2026-09-27, the owner: "you don't build a generic solution, but some parts that you try to fit together"):
    STOP ADDING TERRAIN RULES; N2 parked. DESIGN THE ONE-VOLUME MODEL FIRST — one volume of material cells per body,
    generated as a SOLID pass then a FILL pass (sea, lakes, air/vacuum, other substances), edits change the same cells,
    every distance a copy made by one rule, a shore is where water cells touch ground cells; do NOT connect it to
    today's special shore/water rules. Multi-agent design with reviews → `docs/investigation/2026-09-27/
    one_volume_design.md`; the far-coast question (exact vs a small smooth change) goes to the owner with prices.
    ★★ B22 (2026-09-28, THE NEW ORDER OF WORK): (1) switch OFF the old water and shore rules (no water drawn at all; the
    dry sea floor shows; the solve's water CALCULATION stays); (2) SPEED, no world change — 60 fps at FULL SCREEN, no
    stall; (3) THE GROUND with biomes, believable, no flicker at any distance; (4) THE WATER FILL (one-volume, option (b):
    exact from ~450 km, smooth nearer; measure the smaller hand-over for "no flickers at ANY distance"); (5) THE EDIT
    SYSTEM as its own step. Q3/Q4/Q6 accepted; Q5 (the hills' average) decided in the ground step.
    ★★ B23 (2026-09-28, owner: "Ideally we don't do any caps and see what's happening … fully generated, not custom
    built, as all those laws should be applied to other planets and moons"): NO CAPS — the gates' bands are READINGS,
    never stops; every clamp/ceiling inside an operator goes or is replaced by its law (a limit that IS a law stays,
    named with its calibration body); the caps of ice come only from the climate law; the owner's look judges. THE
    THIRD REFERENCE PICTURE (outside the repo; status §9). FULLY GENERATED: no hand placement, no per-planet tuning;
    each ground step judged on the home planet AND other real bodies (a planet, a moon), never a test-only variant.
    ★★ B24 (2026-09-29, owner: "Ok, let's build temporal pass now."): D1 YES — BUILD THE TEMPORAL PATH by
    `docs/investigation/2026-09-28/temporal_path_design.md`; D2–D4 as the design recommends (T0 measure → T1 motion → T2
    the first picture at the sizes that ship → T3 the one geometry pass only after the edge look D5; our own
    reconstruction on FSR 2.2's structure, MetalFX only on D12); MSAA stays the default until D5/D14; every look the owner's.
    ★★ B25 (2026-09-30, the owner low over the dry sea floor: the haze vanished; all four laws approved, built before the
    rest of T2): (1) THE AIR RESTS ON THE SEA — the charter's words hold at the sea level the realm states (the datum on
    a dry body); (2) THE AIR REACHES EVERY GROUND — no eye and no drawn ground under the air; the molecules grow by the
    pressure law with no cap, the haze holds its sea-level value under the sea; (3) the planet's shadow in the air is the
    sea's horizon; (4) THE HAZE SCATTERS 0.9 (Bevy 0.18.1's Earth medium swaps scattering and absorption). Built as the
    air's sphere at the sea + the per-pixel march from the TRUE eye to its ground (vendored sixth change).
    ★ B26 (2026-09-30, the owner from orbit: "Can we not increse dencity below the sea level?"): AMENDS B25 law 2 — under
    the sea level EVERY term holds its sea-level value (no growth). MEASURED: the dry basins stay pale (0–5 levels less),
    since a 7 km basin holds about the whole column's air even at sea-level density; the cure is the water fill (B22 (4)).
    ★ B27 (2026-10-01, owner: "Yes, as it stands"; "1,2 first please, then rest of T2 gates"): THE EYE'S RULE IS THE SEAM
    LAW of the flight gate (the display picture under the engine's dither; a pop = the jump between two still sides, four
    frames a pair; patches beyond the 8-bit rounding + windows ≥ 1°; Blackwell/Crumey thresholds, the 45° seat, 200 cd/m²,
    seen at level 1); every flight leg must hold no pop the eye sees, the landing is reported; the level rule retires as a
    law. ORDER: the walk's stepping eye, then the flickering crack (cause, then cure), then the rest of T2's gates.
    ★ B28 (2026-10-01, three answers "Cure it now", "Wait for the solve", "Find the amplifier"): THE TILE REACH CURED
    NOW (one rule, W17: the shard reads the eye's height over the solved ground its artifact holds, as the client does;
    the gateway, which relays tiles undecoded, serves the whole tile ring; the tile square counts the nodes' own chords);
    THE PICTURE GATE WAITS FOR THE SOLVE (every stand on the solved ground, as B19; the four references change only on
    the owner's acceptance); G-DETERMINISM: find why the history turns a world a few ticks apart into 4-level steps.
    ★ B29 (2026-10-01): THE SOLVED PICTURES ACCEPTED AND FROZEN (owner: "Accept and freeze"; all stands, the default
    path); THE AMPLIFIER FOUND — the history's clip toward the box's centre carried near colours apart (the hill 7
    levels); the owner asked for "the most robust and production ready solution": FSR 2.2's rectification (a clamp
    into the box cut to the samples' range, 16-bit history kept) BUILT for the owner's look; the terrain crate's 52
    older coverage misses close inside each believability change (the owner's word owed); the window asked again.
    THE LOOK GIVEN (scale 1.0 "Good"; flying at 0.67 "All good!").
    ★ B30 (2026-10-01): ONE COMMIT NOW of B28 + B29 on `game`, no push ("Commit now"); the timing readings (the
    window's cost, G-NO-STALL) with Docker stopped, the window on the owner's word; G-GHOST and the V switch's
    crossing reading MOVE TO T4 ("Yes, move them"); the boarding's and the departure's crossings stay in T2.
    ★ B31 (2026-10-02): THE BOARDING'S THREE CURES (the window rows carry the attitude; every drawn row reads the
    camera's moment; the vendored sky table's eye — ON FOOT THE GROUND HAD NO SKY LIGHT, now it does: the vendored
    eighth change); G-CROSSING's tolerance HALF A LEVEL over the pairs beside the swap, one in ten thousand past 3
    levels (owner: "if half-level provides that, then it's ok"); the sky's light judged IN THE WINDOW, the references
    frozen again on the owner's word; the commit after the look.
    ★ B32 (2026-10-02, the owner in the window: "It looks great!!! freeze and commit please!"): THE SKY'S LIGHT ON FOOT
    ACCEPTED; the solved references FROZEN AGAIN on it (every stand, the default path); one commit, no push.
    ★ B33 (2026-10-02, "Readings to T4"): T2's readings-only items MOVE TO T4 (the departure's crossing, the sky's lag
    on the descent/climb, the T0 meters at two sizes, the still records' grid, a tool's jump); T2 CLOSES after ONE
    window session (Docker stopped): D5 at half size, D6 the stars' light, the frame cost, G-NO-STALL; THEN the terrain
    step's discussion (first: the waves in flight).
    ★ B34 (2026-10-02): T2 CLOSES — D5 GIVEN ("Looks amazing"), D6 GIVEN FOR TODAY'S SPRITE ("Looks amazing!": the
    star sprite after the reconstruction, through the air table's transmittance); the readings RED (full screen
    23.1 ms ≈ 43 fps; a frame over 33 ms in 18–36 % of the seconds at the ground stand and in every second at dusk,
    146 ms at the dusk boarding with a pipeline compiled then, 94 ms at the full-screen switch; AirPlay, the poller
    and the local cluster UNMEASURED) and MOVED TO T4 with a CLEAN READING FIRST; the
    window crash on a quick shrink CURED (the frame decision now runs after the render scale; a schedule test);
    one commit after a check; THE WAVES WAIT for the proper terrain.
    ★★ B35 (2026-10-02, owner: "Ok, agree with the plan then. Please get into the context the ground rules and laws
    before designing the plan. Remember that realm calculate and draw itself"): THE PICTURE SETS THE QUALITY, NOT A
    LIST ("it's not only about the bioms or things we have in the picture") — seven qualities everywhere, at every
    height, on every body; THE CATALOGUE of every kind of country the body's facts call for (each family priced
    first, T5); stands chosen by a rule on the home planet and two more bodies; THE ORDER: phase 0 ONE DESIGN WITH
    REVIEWS → the shape's foundations → R2 → R3 → the processes → biomes and materials → the cover → THE LIGHT (the
    far shadows join; amends B6.5) → G-LOOK → the waves → the water fill → ONE WEATHER STEP (almanac, weather list,
    clouds and their shadows, rain/snow on screen, wind, lying snow; amends T1 items 10–11 and T4: clouds, rain on
    screen and the forest BEFORE the freeze) → the edit system; A REALM CALCULATES AND DRAWS ITSELF (SL3).
    ★ B36 (2026-10-02, the phase-0 design `docs/investigation/2026-10-02/ground_step_design.md` written; five answers):
    Q3 the seasonal circulation that follows the sun ALLOWED (amends T5's "no monsoon"); Q7 the first visit "only by
    law, no manual law changes" (no exception to B16; a slow bake is solved by another law with its numbers); Q10 the
    target machine IS the owner's current Mac (M4 Pro, 14 cores, 48 GB); Q14 the art discussed when its time comes;
    Q17 (a) the orbit stated ONCE, the planet evaluates its own sun (a fenced, named exception to SL1 clause 3);
    the other questions one by one when their answer changes the work: Q1 YES (rule M the average, rule S the
    outline, the zero-mean gate, no ridged centring), Q2 YES (Earth/Moon/Mars data outside the repo as the measure),
    Q16 YES (stands pinned once, four views, two suns, three bodies; G-ICE on Earth's real data, amends B5 item 1);
    item 9 THE THIRD BODY = the desert world `Planet(17782101822166660494)` (the rule plus the owner's condition: its
    node is the one the 8 192 m target sets); Q4, Q5, Q6, Q8 when phase 1 ends; Q9, Q11-Q13, Q15, Q18 at their phases.
    ★ B37 (2026-10-02, after the Earth reading and the cause bench: "Design now, build in phase 2"): at 8.2 km Earth holds
    no hills either (the scale); away from closed basins the home planet holds ONE FIFTH of Earth's mountains and half its
    relief; NO cap binds — THE BELTS BARELY RISE (769 m at most: a belt's room is the relief less the planet's TALLEST
    platform, a cap, caps-list row 53) and THE EROSION TURNS THEM INTO LOWLANDS (8.4 times their uplift over the system's
    whole age); the rebound leaves 131 km grid steps. THE BELTS' LAW (convergence over the belt's own active time, limited
    per node only by the crust's strength) and THE LANDSCAPE'S TIME (erosion since the ground was last raised) are
    DESIGNED NOW and BUILT in phase 2's macro change before the first 1 km bake; THE SMOOTH REBOUND goes in phase 1.
    ★ B38 (2026-10-02, after two adversarial reviews of the belts' design found the cure larger than two laws): ONE
    BENCH (a copy of the macro solve, every item switchable in the copy only, its control the pinned digest); the
    binding laws and rules unbroken; a NEW PHYSICAL LAW is welcome where it adds realism and must be the RIGHT one
    (published, applied as stated, its own calibration body); NO CAPS AND NO ARTIFICIAL CHANGES (no clamp, no tuning
    knob; Earth's numbers are readings, never a target a constant is turned toward).
    ★ B39 (2026-10-03, the bench found today's solve NOT converged in time: 40 / 80 / 160 even passes give mountains
    0.47 / 0.11 / 0.02 %, so the world's relief is partly a numerical error): THE WORLD CONVERGES IN TIME — a BINDING
    GATE (the readings at N and 2N passes agree within a stated tolerance; as many passes or as fine a step rule as it
    needs), built WITH the new laws in phase 2 (converged today's laws grade the planet flat); the slower first solve
    accepted.
    ★ B40 (2026-10-03): THE BELT WIDENS UNDER A FORCE BALANCE (a belt's mean height stops where the plates' force holds
    it — about 5 km for Earth's numbers, Tibet 5 023 m — and the extra rock widens it into a plateau, the width growing
    by the influx less the erosion's efflux; peaks keep the strength law; AMENDS B37 item 1); A PLATE'S MEAN SPEED IS
    EARTH'S 50 mm/yr (the constant corrected to its own meaning, checked against Earth's 53.4 mm/yr ridge opening; the
    craters and the belts read the one speed; a world change in phase 2).
    ★ B41 (2026-10-03, after runs 9–10: the two belt laws cut the collisions' rock to a fifth; the Andean margins now
    81 % of the belts' rock; THE GATE FAILS ON THE LAND'S HEIGHT, 214 → 414 passes move the land over 1 km by 8–10
    points): THE GATE'S CAUSE FIRST (where a finer step erodes more), the Andean law's research BESIDE it; the erosion
    law (F49) waits; PROPER LAWS, NEVER EARTH (owner: "Are you trying to build Earth?") — a law reads the body's own
    facts, an Earth place only fixes a constant it cannot compute yet (India's decoupling depth, Tibet's slowing time,
    until a heat law per body); the owner's word on that answer owed; one commit, no push.
    ★ B42 (2026-10-03, the gate's cause MEASURED: the NUMBER OF ROUTINGS sets the rivers' cut — 1 / 2 / 4 / 8 a pass
    leave 35.7 / 21.0 / 8.4 / 0.9 % of the land over 1 km, routed often today's laws grade the planet flat — and the
    history does not settle even at one routing every 3 Myr): FIND THE MECHANISM (split each pass's cut: drains changed,
    lakes drained, flats with a new outlet), then the cure with its numbers; THE THREE DEFECTS CURED IN THE COPY (the
    ice's per-call thickness cap, the ice's cut missing from the rebound, the rebound by pass count); THE ANDEAN MARGINS
    PARKED (today's share a registered interim); one commit, no push.
    ★ B43 (2026-10-03, THE MECHANISM FOUND: the game's sweep reads every node it has just cut as a lake — its ground
    under its stale flood level, `routing_base` — so the implicit sweep climbs one node per routing; cured in the copy,
    the routing converges and today's laws grade the planet flat): THE BASE CURE GOES INTO THE GAME'S SOLVE IN PHASE 2
    with the new laws, never alone; F49 RULED — THE JOINT LAW (Adams et al. 2020, `E = K_lp·Q·S^2.2`) keeps the plains
    (land 17.5–19 % of the globe, land over 1 km 20–21 %); NEXT the three defect cures on the cured base, then how Earth's
    old continents keep their height (B37's landscape time); one commit, no push.
    ★ B44 (2026-10-03, the defect cures measured: the stepped ice first chopped its glaciers by the same stale-flood rule,
    fixed — water only where the routing found a lake; uncapped it cuts 4.8 against 3.5 × 10¹⁵ m³ and keeps the gate;
    THE REBOUND'S SPACING HAS NOT CONVERGED, the land over 1 km ~20 / 25.6 / 28.8 % at 125 / 25 / 12.5 Myr): THE ICE CURE
    GOES INTO PHASE 2'S SOLVE; NEXT the old-plains research with the rebound's convergence measured beside it; one commit.
    ★ B45 (2026-10-03, the rebound's spacing MEASURED — without its four floors it settles from 12.5 Myr and the gate
    passes; the old plains RESEARCHED — Earth's 485 m against the home planet's ~110 m, low because nothing raises them
    again for 4.8 Gyr): THE EXACT REBOUND (no floors, fractions carried, ≤ 12.5 Myr) GOES INTO PHASE 2; BENCH THE
    LANDSCAPE'S TIME (B37: a plate's plains erode only since its ground was last raised; the raise time from a reworking law
    calibrated on Earth's continental ages, Artemieva 2006); one commit, no push.
    ★ B46 (2026-10-04, the landscape's time BENCHED: the old plains 586–680 m against Earth's 485 m (310 m without it),
    the mountains 19.9 → 11.6 %, the land turned to tablelands; the gate fails by the lakes — a lake's level is fixed
    between routings): THE LANDSCAPE'S TIME GOES INTO PHASE 2 WITH THE LAKES' CURE; NEXT CURE THE LAKES (a lake's level
    follows its outlet inside the sweep), then the gate again; one commit, no push.
    ★ B47 (2026-10-04, the lakes' cure MEASURED — a lake's level follows its outlet inside the sweep; the routing
    dependence gone; the whole law set passes 214 → 414 passes): THE LAKES' CURE GOES INTO PHASE 2; THE GATE'S TOLERANCE
    (B39) — every share within 2 points, every height within 10 %, at N and 2N passes and twice the routings; NEXT THE
    MOUNTAINS (11–13 % against Earth's 2.39 %: which cause carries them, then each one's law); one commit, no push.
    ★ B48 (2026-10-04, the mountains MEASURED: the belts and their plateaus carry 88 % — Earth's share of the land but
    49–68 % mountains inside against Earth's orogens' 8–12 %, 1–1.8 km higher; the old plains match Earth's 516 / 318 m
    against 485 / 349 m; the craters minor): RESEARCH THE BELTS' SHAPE (the critical taper, a plateau's low inner relief,
    the forelands, the Andean height law), then bench the laws found; one commit, no push.
    ★ B49 (2026-10-04, the belts' slopes MEASURED: 7.7–10.8 % at the median against Earth's young belts' 3.2 %, the joint
    law's steady state under a bump that lifts the whole belt at once): BENCH THE BELT AS A CRITICAL WEDGE WITH A PLATEAU
    (Roe et al. 2008; the taper of Davis, Suppe & Dahlen 1983 calibrated on Taiwan; the crest to the force ceiling, then a
    plateau) and read where the plateaus' rivers end; one commit, no push.
    ★ B50 (2026-10-04, the critical wedge BENCHED: mountains 11.7 → 5.4–6.2 % (Earth 2.39 %), the ramps near Earth's, the
    gate passes; the plateaus carry ~64 % of the rest — each copies its old platform's tilt and drains to the sea): THE
    WEDGE GOES INTO PHASE 2'S BELTS' LAW; NEXT A LEVEL PLATEAU (one level along its margin, the lower crust's flow, Clark &
    Royden 2000) and whether dry plateaus' lakes close under the solve's own water budget; one commit, no push.
    ★ B51 (2026-10-04, runs 26–30: the level plateau 6.20 → 5.45 % mountains, the gate passes; the joint law reads the RAIN,
    `Q = A·R`; the water's own paths change the mountains little, raise the old plains (median 356 m, Earth 349 m) and widen
    the closed basins under the sea (7–8 % of the land); 87 % of the plateau land is ANDEAN): THE LEVEL PLATEAU AND THE
    WATER'S OWN PATHS (the law's own rain on the area that truly drains to a node; the budget's lakes in the passes; a
    closed basin keeps its rock, filling from its floor) GO INTO PHASE 2; NEXT THE ANDEAN MARGINS' LAW (research, then
    bench); one commit, no push.
    ★★ B52 (2026-10-04, owner: "when the implementation part will start?" → "Build now, Andean beside"): THE BUILDING
    STARTS NOW — the "before" record on the pinned stands (headless) → PHASE 1 (the flat directions, the smooth rebound,
    G-MEAN) → PHASE 2'S MACRO CHANGE with every ruled law in the generator's integer form under the float fence, one change
    at a time; the Andean margins' law researched BESIDE by a read-only agent, joining phase 2 as one change (the interim
    until then); the other phase-0 items move into the phases that use them.
    ★ B53 (2026-10-04, owner on phase 1's pictures: "very hard to judge … I didn't see the mountain region … let's do
    [phase 2] and then look at the end result"): BUILD PHASE 2 NOW; ONE LOOK AT THE END RESULT with stands that hold a
    mountain region and the other kinds of country (never only today's five plain stands); the frozen references stay
    until then; no commit until the owner asks.
    ★ B54 (2026-10-05, after the gate's cause was measured: 17 % of the rock vanished past closed hollows' spills — CURED,
    the rock kept exactly; the heights converge from 414 to 814 passes; the plains' share carries its own noise of about
    2.6 points at one resolution, the young plateaus' drainage layout being sensitive): THE CURE FIRST (find whether the
    sensitivity is numerical — the suspect, the routing rationing how fast a valley captures flat plateau ground), THEN
    A NOISE RULE (each reading's own noise measured at one resolution; N and 2N agree within it where it exceeds the
    tolerance); 214 PASSES STAY until the cure.
    ★ B55 (2026-10-05, owner: "Agree, go"): THE BAND'S TWO ENDS IN THE ARTIFACT'S HEAD (SL6 YES) — the shard states the
    solved ground's lowest and highest point once and every host reads them, so the band is one value on every machine
    and never changes in flight (the skyline's walls, cracks and lids were the summits over the band's top); THEN the
    level handover's pops on steep ground and the far summits the culling drops MEASURED planet-wide, headless; per-tile
    or per-point ranges only where that shows a defect.
    ★ B56 (2026-10-05, owner: "414 steps (Recommended)"): B54 ANSWERED BY MEASUREMENT — a second rock defect (an endless
    loop past full hollows) CURED, the rest passes each hollow once, no rock lost; the sensitivity is NOT numerical (the
    chaos twins' plains spread 1.4 / 1.6 / 5.0 points at 214 / 414 / 814 passes, plate 10's young plateau); under the
    noise rule the gate FAILS 214 → 414 on the heights and PASSES 414 → 814 on every reading: THE SOLVE'S AXIS IS 414
    PASSES (every first solve ~1.6× as long); then the world moves once (generator and artifact key 25, the pins), the
    census and pictures on three bodies, the owner's one look.
    ★ B57 (2026-10-06, owner: "Yes, proceed", after the generator-25 pictures): THE LOOK AT PHASES 1 AND 2 GIVEN (not
    G-LOOK); R2 NEXT in the ground step design's order (§5.2) — ITS SLICE 0 FIRST: the bench (M2-1: R1's loop as the
    control, the new operators without caps, the bake's rate, G-MEAN) and a shaded relief at 100–150 km on the three
    bodies for the owner's look, before any bake service, world change or data crossing; Q5's parts, Q6, Q8 and the SL6
    asks A1/A2 come with measured numbers at the slice that needs them; no commit until asked.
    ★ B58 (2026-10-06, owner: "I would take the recommendation which will remove the strait or 45 percent angled rivers
    (or staicased), as it hurts believability"): R2's slice 0 measured — the 1 km law passes Hack (n 0.29 → 0.52); on a
    smooth cone D8 runs down the grid's rays, D∞ makes an eight-armed star, RHO8 cuts valleys at every angle; the macro
    ground carries the grid's mark (straight trunks, 45° side valleys, stepped coasts) — THE MACRO ROUTING'S GRID LEAN IS
    CURED FIRST: Rho8 in the macro routing and erosion sweep (amends B11's D∞), measured in the bench copy, then built as
    generator 26 with new pins and the gate; the target is the owner's look (no straight, 45° or staircased rivers or
    coasts); then R2's bake.
    ★ B59 (2026-10-06, all four recommendations): the remaining marks have ONE ROOT, the first land (87 % exact flats,
    no relief between 8 and 375 km; the plates' steps one node wide) — BENCH THE FORMS OF THE FIRST RELIEF (a crust-
    thickness scatter through Airy, the same through flexure, the older landscape's relief by Earth's spectrum), THE
    OWNER CHOOSES FROM THE PICTURES; THE MARGINS BY KIND by their published laws (each node its cell's mean; rifted by
    the necking instability, Andean by the interface–Moho crossing at 23°, transform at Earth's measured 50 km); a
    SOURCED per-plate crust spread measured beside [0.7, 1.4]; THE WORLD MOVES ONCE (generator 26 = Rho8 + the relief +
    the margins, new pins, the gate), then R2's bake.
    ★ B60 (2026-10-06, the owner chose (c) over the recommended (a)): THE FIRST RELIEF IS THE OLDER LANDSCAPE'S — Earth's
    continental spectrum (β 2.09) sized to 131 m at 110 km, a named scatter by the crust share; with Rho8, the margins by
    kind (cell mean; the Andean wedge from the law's coast; the trench's inner wall) and the sourced spread it makes
    generator 26; the gate (414/828 + twins) first; THE SECOND CLIFF (a coast inside a plate filled ~4 km and ending in a
    3.5 km cliff, also in today's world) measured and brought back before the world moves.
    ★ B61 (2026-10-06): the (c) flooding was a BENCH DEFECT (the relief added after the freeboard law; corrected, 24.6 %
    land); THE BELTS' LAW READS THE CRUST SHARE CONTINUOUSLY in generator 26 (the second cliff: the wedge stopped at the
    continent's half-share line); THE GATE'S CAUSE FIRST (plates 5 and 13, old low plains, −10 to −12 % at 828 passes).
    ★ B62 (2026-10-07): the gate's two causes are NUMERICAL — EIGHT SWEEPS A PASS (the implicit step's error) and THE
    CLOSED BASIN'S CAPTURE CURED INSIDE THE SWEEP (a basin opened only at the next routing, so the coarser axis kept rock
    in captured hollows); designed and benched, then the gate again.
    ★ B63 (2026-10-07, B62's gate: thirteen of fourteen readings pass, plate 5 cured, PLATE 13's MEAN −11.9 % against 10 %;
    generator 26 built, its first land the benched world's byte for byte): PLATE 13's CAUSE FIRST (the ledger by plate,
    then the cure; the pins wait for the gate); A SINKING FOREARC IS DEEP SEDIMENT (continental crust that sinks where
    plates push together; rift basalt only where they pull apart — 12 609 home-planet nodes were misnamed); THE WINDOW
    NOW AS A PREVIEW (the generator-25 cluster stops, generator 26 built and solved, then the owner's word to open it).
    ★ B64 (2026-10-07, owner: "Can we give more cores for passes to build the realm for the first time?"): BUILD THE
    PARALLEL FIRST SOLVE NOW, measure after plate 13's runs; THE SAME BYTES ON ANY NUMBER OF CORES (the digest does not
    move — a pure speed change, the pin gate proves it); RUST'S OWN SCOPED THREADS, no new dependency.
    ★ B65 (2026-10-07, plate 13 FOLLOWS THE ROUTING COUNT ALONE — at 1 656 routings 414 and 828 passes give it 214 and
    215 m — and converges): FOUR ROUTINGS A PASS in generator 26 (two of the eight sweeps each; +~64 min a first solve on
    one core, the parallel solve cuts it), then the gate with twins; THE GATE READS EACH TRACKED PLATE'S OLD PLAINS' MEAN,
    never its whole-land mean (its dry basins under the sea level swing it: plate 5 reads 61–365 m under one law).
    ★ B66 (2026-10-08, B65's gate: plate 13 CURED by four routings, PLATE 5's OLD PLAINS FAIL −14.3 % — 345 / 305–329 /
    294–303 / 252–263 m at 414 / 828 / 1 656 / 3 312 routings, not converging): PLATE 5's CAUSE FIRST (414 passes routed
    eight times, the ledger by plate on both axes); the pins wait.
    ★ B67 (2026-10-08, the owner: "Is there any way how we can parallelize work? … Clouds?"): THE WEATHER STEP DESIGNED NOW,
    AS DOCUMENTS ONLY (almanac, weather list, clouds and their shadows, rain/snow on screen, wind, lying snow; one design
    with reviews), BY AGENTS FROM THIS SESSION; its BUILD keeps its B35 place (after G-LOOK, the waves and the water fill).
    ★ B68 (2026-10-08, plate 5's cause found — TWO NUMERICAL PARTS: the river's step over the long history (16 sweeps and 8
    routings a pass reach the 828-pass axis within 3 m) and the sea re-solved only every 20 passes near the present (a
    53–60 m jump that lands at another time on each axis)): BENCH BOTH CURES (the river's step ×2; the sea and the climate
    every pass), then the gate with twins; the benches first, the coverage gate after them.
    ★ B69 (2026-10-09, the cheap cure passes B39's gate on every reading, both cures fail by the noise's size): THE CHEAP
    CURE in generator 26 (the climate and the running sea every pass, `CLIMATE_EVERY` 20 → 1; the river step unchanged);
    THE NOISE RULE AS RULED; GENERATOR 26 CLOSES BY A FIXED LIST (the cure, a clean timing, the pins and the pin gate, the
    coverage gate, the census and pictures on three bodies for the owner's look); anything else is REGISTERED and does not
    stop the move to R2's bake unless it breaks a hard rule or a ruling.
    ★ B70 (2026-10-09, the owner: "migrate to bevy 0.20 and make sure that we are using all benefits that bevy 0.20 is
    provide, while not breaking anything we have today"): AFTER GENERATOR 26 CLOSES AND THE OWNER'S WORD, THE MOVE TO BEVY 0.20
    (before R2; lifts the 2026-08-27 upgrade gate, met); every benefit listed with its price for the owner to choose; nothing
    broken (suite, coverage, process and pin gates, the frozen pictures, a clean frame reading before and after); its design
    starts now as documents only.
    ★ B71 (2026-10-09, the owner: "If pictures quality improves in comparison to frozen ones, let's use new ones"): THE FROZEN
    PICTURES FOLLOW QUALITY — a change that improves them re-freezes them (side by side, no new defect by the gates, better;
    the owner sees the pairs); a worse picture is a defect to cure, never a re-freeze.
    ★ B72 (2026-10-09, the owner: "most of the time we are waiting … suggestions to improve that, while don't compromize on
    quality?"): THE FASTER SOLVE (the flood, the lakes' hierarchy and the deposit on all cores, the same bytes; built beside
    generator 26's close, the release pin gate proving pins and bytes at once) and A PARALLEL FEATURE TRACK (AMENDS T1: a
    feature that does not depend on the terrain's final look moves in its own worktree and session with its own gates;
    the owner names it); not adopted: standing rules, bench checkpoints, nightly-only coverage, a rented machine (not now).
    ★ B73 (2026-10-09; the pins recorded on one core, the release pin gate GREEN on 14 cores with the faster solve, the same
    bytes): THE ROUTING'S UNREAD WORK SKIPPED FOR NOW (in a wet body the routing's flood, flat walk, order and discharge are
    replaced by the budget's tree before anything reads them; only the ocean label is kept); THE FASTER SOLVE STOPS HERE (the
    steps still on one core registered); DOCKER STOPPED for the coverage gate and the clean timing.
    ★★ B74 (2026-10-10, the owner: "we are waiting for tens of hours instead of building the game"): THE FASTER COVERAGE
    BUILD (light optimisation, proved first on the terrain crate: the same misses) and THE SHARED TEST SOLVES (one moon solve
    per kind and test binary, on all cores) ADOPTED; ★ TESTS ONLY AFTER A SUBSTANTIAL CHANGE AND ASK FIRST — no suite, gate or
    coverage run starts without the owner's word, each ask states why it is needed now; THE VISUAL TESTS (glitch, crack,
    flicker) run more often, beside other work where the machine allows; the parallel feature track NOT NOW.
    ★★ B75 (2026-10-10, the owner after the window look: "VERY far from believable terrain … fast proceeding with the game
    development"; the shapes, the surface, no water and no cover the worst): LOOK FIRST — GENERATOR 26 CLOSES ON THE WINDOW
    LOOK (the census registered, not done); BEVY 0.20 WAITS (amends B70); R2's SMALL FIRST SLICE NOW (one region eroded at
    1 km on the bench + a shaded picture); A FIRST SURFACE LOOK BY LAW BESIDE IT (rock on the steep ground, soil in hollows,
    snow by the climate law; amends B35's order); checks by look, heavy gates only on the owner's word; feature track not now.
    ★★ B76 (2026-10-10, the owner on R2's 256 m pictures: "still a lot of strait lines … Are you sure we are using good
    algorithms?" → "we rely on the visuals first, even when we are building the game"): THE PICTURES DECIDE FIRST, on the
    bench AND in the build; R2's order: the literature on straight channels → bench the three causes one at a time (the
    start from the game's own fine relief, routing that splits the water, the finer cell) → pictures side by side with a
    straight-line number → R2's build only on the owner's word that they look believable.
    ★★ B77 (2026-10-11, the owner on the balance's readings — the land almost still and dry — with four new reference
    pictures: "it's not good enough. The terrain should be very believable"): LANDFORMS BY LAW BELOW 8 KM (amends B57/B58's
    R2 bake): the macro world says WHERE, the one generator makes the forms at each point with no bake from published laws
    (eroded mountains by the stream law's analytic solution on a drainage network built first; cliffs, mesas, towers by the
    beds' hardness and the cliff law; valley floors by the discharge); a design with reviews first, then one family on the
    bench beside the references; the macro world's rain and rise MEASURED BESIDE (a read-only study), the shapes not waiting.
    ★ B78 (2026-10-11): the macro study found the dryness a DEFECT (the rain belt's share never renormalised) and a MISSING
    LAW (the 55° tilt's seasonal circulation, B36 Q3, never built), plus the wrong height law; the owner chose "Later" —
    THE LANDFORMS FIRST, the rain's cure (generator 27) discussed again after their first pictures; the defects registered.
    ★ B79 (2026-10-11): the landforms design REVISION 2 (`docs/investigation/2026-10-11/landforms_by_law_design.md`,
    three reviews answered) — Q1 EARTH AS A MEASURING STICK YES (bench only, data outside the repo, no constant from it);
    Q3 THE LAW'S OWN WATER SHIPS (SL6 yes: one byte a node of rain × area over the tree, 8.9 MB, tile +10 %, a re-solve when
    built); Q10 THE RIVER TREE IS LAWFUL (no water word); Q4 NOTHING RETIRES BEFORE THE OWNER'S LOOK; BENCH STEP 1 ON EARTH
    STARTS (Taiwan, Oregon, a Colorado Plateau tile), then the owner's look; Q2, Q5–Q9 at their steps.
    ★★ B80 (2026-10-11, the owner on the pairs: "I like it WAY BETTER! What's next?"): THE ROOT WAS THE REGULAR GRID under
    every erosion method below 8 km; THE DIRECTION IS THE JOINT LAW'S STEADY STATE ON IRREGULAR POINTS (fastlem's point graph,
    MPL-2.0, bench only; each node's uplift solved so the fine mean equals the node's own); the ladder and grid bakes stop.
    THE ORDER (owner's word owed): bench defects + an eye-height view → finer ground to 2–4 m → a short design for the way
    into the game (SL6, SL10, region seams) → the build on the belt stand → the rain (B78) from spacesim's seasonal structure.
    ★★ B81 (2026-10-11, the owner: "Let's accept recommendations if they are not breaking ground rules and laws and if we
    don't build seams — all our solutions should be generic and reusable"): the way-in design's eight recommendations
    ACCEPTED — Q1 THE TILE SOLVE below 8 km (AMENDS B77's "no bake"; no noise under the finest level), Q2 the planet's
    shard solves/stores/ships, Q3 SL6 YES (one bulk part variant, the client acknowledges), Q4 idle L1 near arrival places,
    Q5 the coarser rung stands until live, Q6 a standing body moves with the ground, Q7 the bounds MEASURED first, Q8 F2
    AMENDED (a new fine law may move unbuilt ground; built ground never moves); NO SEAMS (one generic stitch, G-SEAM
    BLOCKING); ONE GENERIC TILE MACHINERY for every level, body and landform family; NEXT B0 (bench only).
    ★ B82 (2026-10-11, the owner: "Agree, let's try"): THE THRESHOLD BY THE LEVEL'S SCALE — tan 35° at 128 m (Burbank
    1996), S_c 1.25 at 16 m (Roering 1999; amends A6, refuted: 52 % of the 128 m ground over 45° at 1.25); THE STRAIGHT
    VALLEYS ARE THE 8 km WORLD'S DEFECT (an 8 km river along a node column), cured there with the rain (generator 27), the
    seeded displacement OFF; THE 128 m HOLD IS B80's ROUNDS (coarse start + three rounds + the additive hold; the design's
    linear solve refuted, amends §3.3); NEXT the slow tiles, P-COST, step 4.
    ★ B83 (2026-10-11, the owner: "Agree with the fix if it's performant, seamless and will be equal on BE and client on
    all devices"): THE HASHED POISSON-DISK POINTS; THE 128 m TILE SERVES RUNGS 7–12 (its mean pyramid); THE BAND ±4.1 km
    (0.70 × the node's half-diagonal); THE ADAPTIVE RICE CODER; THE 16 m LEVEL MUST REFINE THE 128 m GROUND (solved under
    its drainage, held per 128 m cell) — fast, seamless, the same bytes on server and every client — before B3; NEXT
    step 5 (the plain and the belt at 128 m for the owner's look).
    ★ B84 (2026-10-11, the owner: "Proceed"): THE 128 m LEVEL IS THE LAW ALONE — NO ADDITIVE HOLD (amends B82 item 3: the
    hold dug hollows up to 1.2 km deep; without it no pit, each node's mean ≤ 1 233 m off its row = 0.15 px at the rows'
    switch); G-MEAN BECOMES "THE SWAP TO THE COARSER LEVEL UNDER A PIXEL AT ITS SWITCH" at every level; NEXT the 16 m fix.
    ★ B85 (2026-10-11, the owner: "Agree with your proposal if we don't sacrifice quality"): THE SHARD SHIPS THE FINISHED
    TILE (joined to its neighbours, with its coarser copies; amends the design §4.4: no cut paths, the client only reads);
    THE CORNER RULE (each edge's cut in two halves from each corner point to the edge's midpoint; a corner point from its
    four tiles, a midpoint from its two) — every finished tile depends on its eight neighbours only; judged against the
    bench's stitch at a four-tile corner before the build takes it — MET (the same slope breaks to the third decimal, no
    line at the corner; the finished tile 303 KB against the raw 463 KB).
    ★★ B86 (2026-10-12, the owner on B2's flats: "Yes please, add those … no teleport … put player at the starting
    position immediately … show the loading screen over the gameplay"): THE FINAL GROUND FROM THE FIRST FRAME (no
    temporary ground in the normal case; the client's own solve refused for the speed) — THE ADVANCE CALCULATION (the
    planet's shard solves every fine tile once per world version: its occupants', its arrival places', then the rest;
    how an unvisited planet completes it OPEN at the build), FAR COPIES FIRST (a tile's levels ship apart), SENT AHEAD
    WITH THE SPEED, THE PLAYER'S DISK CACHE (keyed by the input word; B81 Q3's acknowledgement names tiles from disk
    too), THE LOADING SCREEN OVER THE RUNNING GAME AT LOGIN ONLY (no teleport, no special login path: the player at the
    start at once, every machine as in play, the client judges "complete" from what it holds), THE SAFETY NET = cure B
    (the 8 km ground fills only empty places; amends the 2026-09-30 own-height stand-in for the fine level); bandwidth
    ESTIMATES (login ~10–15 MB; ~10 Mbit/s least, 25 comfortable). ORDER: the face-edge cut → the safety net → the
    owner's look → far copies → send-ahead → loading screen → advance calculation → disk cache.
    ★★ B87 (2026-10-12, the owner: "based on the distance from the rung, not in which realm I'm. And it's true for ANY
    realm"): THE FINE GROUND REACHES EVERY VIEWER BY DISTANCE — one rule (each level to its rung's ask edge, bounded by
    the ground seen), any realm, any viewer (on foot, aboard a hull, in orbit); ONE CALL (`fine_needs_of_head`): every
    viewer outside the realm through the gateway's realm cache (its VIEW on the one tile path, `ArtifactWant { view }`;
    the shard names, solves, answers one level a record), the realm's own occupants by its shard at their poses (the
    gateway cannot see a pose inside a realm); coarse first; no new data class, no wire arm.
    ★★ B88 (2026-10-12, the owner: "one way only - through gateway!"; "exactly the same machinery, despite of which
    realm I currently belong"; AMENDS B87 item 3): ONE PATH — every tile (artifact and fine) comes from the gateway's
    realm cache by the one call; ONE EYE from the picture's own inputs (the eye in the player's realm carried by each
    drawn realm's row; in the player's own realm the avatar's position, read by the gateway off that realm's snapshot,
    once a beat; elsewhere the realm's centre, the SL7 proxy); no shard ships a tile to a session; the interest width
    and the gateway's relayed-tile record gone; no new data class, no wire arm.
    ★ B89 (2026-10-12, the owner: "do all 5 from the speed work … check performance, but not run full gates … judge
    visually in the window … I don't want to spend week on this"): THE SPEED STEP — the measurement, a frame cap + the
    render scale, smaller vertices, one draw for many pieces, ask only what can be seen (the planet's and the hills'
    horizon around the eye), fewer vertices on flat ground (our own, no new library); headless readings + the owner's
    look; no gates.
    ★ B90 (2026-10-12, the owner: "let's take the most optimized version please"): THE NEW DETAIL RULE STAYS (the fine
    ground's rungs by their curve's step; the level edges at 20 km/s are the LOADING LIMIT, cured by B86 item 4's
    send-ahead); THE RECONSTRUCTION AT 0.67 IS THE WINDOW'S DEFAULT (amends B24; 16.8 ms against 32 ms; `VD_TEMPORAL=0`
    for a run; the capture keeps its reference defaults); THE FREEZES OPEN (~2 a second 50–150 ms, outside the terrain).
    ★ B91 (2026-10-12, the freezes' cause MEASURED — two far planets' first solves restart at every login and never land,
    taking the cores; A/B 247 → 2 late frames): THE SOLVE THREADS BELOW THE TICK AND THE WINDOW (macOS "utility", Linux
    nice 10; `libc` approved for the shard program; the generator's helpers take the host's start step); A STARTED FIRST
    SOLVE LANDS — SL7 AMENDED (a realm stays alive while its first solve has not landed; it does not report itself empty;
    a failed solve ends the reason); WHEN a solve starts stays the advance calculation's (B86 item 6, must not be hurt).
    ★ B92 (2026-10-13, the owner on the pictures: "I think they all look amazing, so take the most optimal one"): THE
    128 m LEVEL'S DRAINAGE IS BUILT ONCE (B77's "network built first"; the rebuilt drainage kept capturing and every
    fine round ended at its pass limit) — one exact pass + the half step a round, the SETTLE LAW (5 m) ends the rounds
    within 180, the slopes in logarithms; a tile 6.5 → 3.2 s, the node means nearer their rows; FINE_VERSION 2; a far
    copy solves only when no whole tile waits.
    ★ B93 (2026-10-13, the owner saw walls and a spire on B92's ground: "Let's try (1) … if nothing works, can we
    adopt something from the list"): MEASURED built-once drainage = 1–1.7 % of links over 63°, peaks to 24 km; THE
    DRAINAGE BUILT AGAIN AFTER EVERY SECOND ROUND (0.02–0.05 %, peaks ≤ 5.6 km, settles 78–132 rounds, 4–6 s a tile;
    FINE_VERSION 3); every ground change judged FROM THE SIDE (the census + the window), never top-down or a mean alone;
    if it fails the look, ADOPT A PROVEN METHOD from the reviewed list (fastlem's own solver first), never more rounds.
    ★ B94 (2026-10-13, the owner: "Ok, please proceed with your plan"): THE FLAT LAND HAS TWO SCALES — a tile's rivers
    leave at the node MEAN, so no valley cuts below it (exits 100 / 300 m lower: Kansas- / Tennessee-like numbers);
    STEP 1 the fine level's BASE LEVEL by a PUBLISHED LAW (Earth measures and checks it, gives no constant; FINE_VERSION
    4); STEP 2 the 8 km world's valleys (B78's dry-world cure on the macro copy, generator 27, on the owner's word).
    ★★ B95 (2026-10-13, the owner on the day-side hills: "Actually it looked very good! Hills as hills." — then "the
    quality should be amazing on all levels" → "Yes, let's proceed please"): THE 128 m FORM ACCEPTED (its roughness a
    reading); THE 16 m LEVEL BUILT NOW (design step B3, the generic tile machinery, seamless, the same bytes) ON ALL LAND A
    PLAYER WALKS ON (amends §3.6's "only where the land rises"); then the 2–4 m level; the first look on foot at hull 17.
    ★ B96 (2026-10-14, the owner: "Can you adjust the formula and law, so we don't break what we already have today?" →
    "Go"): THE 16 m GROUND = TODAY'S DRAWN 128 m GROUND + THE LAW'S DETAIL FINER THAN 128 m (the law solved alone, no hold;
    amends B95 item 2); THE PIPELINE BUILT END TO END through the one tile machinery, then the first look on foot.
    ★ B97 (2026-10-14, the owner on the cure's pictures: "Yes, I accept the cure"): the 16 m level made needles and walls on
    steep ground (the dry world's slow rate + Oregon's creep sank the law's ground under today's; the pinned channels stood);
    THE 16 m LAW IS THE 128 m LAW (B80's, B93 item 3: the joint law's steady state, single-flow water, no pinned channels;
    amends B96 item 1) UNDER tan 35° (amends B82 item 1's 1.25 at 16 m: the creep's own limit); B96's form stays; the solve
    stops by convergence; only the 16 m tiles move. Benched against Earth's 1 m lidar at 16 m (San Gabriel, Oregon).
    THE LOOK GIVEN in the window at hull 19's valley: "It looks amazing!" (9 680 pieces, loading ~80 s).
    ★ B98 (2026-10-15, the owner on B5's bench: "Agree with your recommendation. But after colors are done, I'd like to
    test 4m with colors again"): THE 4 m LEVEL WAITS (it matched Earth on the mountain, overshot on the hills with a comb;
    its code stays bench-only: `fine::refine` — the 16 m level runs through it byte for byte —, `fine::l3`,
    `planet_stand l3`); THE GROUND'S COLOURS BY LAW NEXT (B35's biomes and materials on B75's first surface look; research,
    a design with reviews, the art's questions, B36 Q14); THEN THE 4 m LEVEL TESTED AGAIN WITH COLOURS.
    ★★ B99 (2026-10-15, the owner: "what needs to be done in terrain work now? … we need to have the terrain base that we
    (ideally) will not change much" → "Agree with the order, let's implement please"; the 4 m level "Should be included into
    the base"): THE TERRAIN BASE FIRST = THE SHAPE + THE CONTRACT (height, solid or empty, substance, water — the same on
    server and client); built ground never moves (B81 Q8, the frozen patch). THE ORDER (amends B35's and B98 item 2):
    (1) GENERATOR 27 — the rain and the seasonal winds (B78's defects, B36 item 1) → (2) THE 4 m LEVEL IN THE BASE (its comb
    cured by law, no wait for colours; amends B98 items 1 and 3) → (3) the one-volume design revised for today's ground
    (beside 1–2) → (4) the volume: the solid pass with substances by law, then the water fill → (5) the edit system and the
    frozen patch → (6) standing, collision and delivery beside 4–5 → (7) THE BASE FREEZES. THE LOOK AFTER (colours, textures,
    vegetation, rocks, weather, waves); the colours design PARKED, its substance half moves into step 4.
    ★ B100 (2026-10-16, the owner on the three rain worlds: "I really want to proceed with the game development, so let's
    postpone the desert laws for now, it looks good enough"): GENERATOR 27's CLIMATE IS TODAY'S CHAIN (the seasons' balance,
    the cells' winds + Gill's departures, the evaporation cure, the mountains' rain; the home planet's land 423 mm/yr, 2.2 %
    desert); THE DESERT LAWS POSTPONED (Charney's sink, the surface energy split → the saturation law, the trades' mixing,
    the storm belts; registered); THE GAME FIRST — B99's order continues.
    ★ B101 (2026-10-16, the owner on the comparison pictures: "Looks ok. What's next?"): GENERATOR 27's CLIMATE IS THE MOIST
    FORM (the heated winds by the gross moist stability, Neelin & Held 1987, `h_T` by quasi-equilibrium — the lagged latent
    heating kept the climate in more than one state; amends B100 item 1), EVERY 8th PASS with the sea every pass (B47's
    tolerance met on every global reading and the tracked plates; 63 min against 2 h 6 min a home-planet solve); the
    numerics (Anderson's acceleration, exact drag balance, the spin-up) no law change; NEXT the chain into the game's solve.
    ★ B102 (2026-10-16, "Let's not do (The coverage tests (HR5)) … it will take ages"): THE SEASONS MODULES' COVERAGE TESTS
    WAIT (HR5 owed, registered; before the base freezes or on the owner's word); one commit; generator 27 into the game.
    ★ B103 (2026-10-17, the owner in the window on generator 27: "Looks ok"): THE LOOK GIVEN on the pinned world (equal to
    B101's bench world in its ground); the stand moved 4.4 km inland (the stand rule reads the 8 km rows only; its stand
    stood 240 m under the sea on the 16 m floor, registered); OWED: the star-locked body's interim, the tests, the commit.
    ★ B104 (2026-10-17, the owner: "Ok, agreed"): THE 4 m LEVEL PARKED (amends B99 item 2; a tile 20–48 s, 3–15 min and
    17–45 MB a new place, never planet-wide; its lawful gain here 0.07–0.21 m RMS); THE 16 m GROUND STAYS THE FINEST SHAPE
    (the fine look near the eye from the surface look); the 4 m level returns only with a lawful rock form worth its price;
    THE WATER NEXT (B99 step 4) on the one-volume revision's answers.
    ★ B105 (2026-10-17, every recommendation): THE ONE-VOLUME REVISION RULED — Q1 (b) every standing water's points under
    its level are outlets (amends B79 item 3); Q2 the water map crosses with the tile (SL6 YES); Q3–Q10 as recommended;
    one local commit; THE GAME'S PARALLEL TRACK OPENS (amends B74/B75's "not now"): its own worktree — SPIKE-6a and
    SPIKE-10a, physics on the solid cells, the block record and dig/place; B99 STEPS 5–6 MOVE THERE; this worktree keeps
    step 4 (the volume and the water fill), then the clouds and the weather.
    ★ B106 (2026-10-17, "Please proceed"): THE WATER'S LOOK FROM PROVEN OPEN SOURCE PORTED INTO OUR OWN DRAWING (bevy-aqua
    MIT/Apache, GodotOceanWaves MIT: the spectrum, the cascades, foam, the Atlas lighting) — NO PLUGIN; the server's water
    map says where water stands; the ground's lattice, one shape at every distance, no flicker (W16, W18, B16, B22); the
    waves fade by one rung-free rule; THE WAVES ARE LOOK ONLY until a law both hosts compute; ORDER: the study → THE SEA
    FIRST in the window → lakes and rivers with W1–W2.
    ★ B107 (2026-10-17): THE SEA'S LOOK — the climate's wind ships (SL6 YES); THE WAVES' DOMAIN IS NO CHART ("best quality,
    no seams, only physics"): plane waves in the planet's 3D space, a 1D profile of x·d each (Jeschke et al. 2018), weighted
    by the local wind's spectrum and depth, unresolved bands as roughness; near 3D waves later; THIRD_PARTY_NOTICES.md.
    ★ B108 (2026-10-18, the owner in the window on slice S1: "It looks good."): THE SEA'S FIRST LOOK GIVEN (the sea on the
    ground's own lattice, one plain colour); S2 next; the login's loading screen found waiting over the sea and high up.
    ★ B109 (2026-10-18, S2's two answers): THE FLOOR THROUGH THE WATER BY THE DEPTH LAW, OPAQUE (Beer–Lambert and single
    scatter over each water point's depth; the deep floor cut by the eye's rule; no screen-space transmission); THE WIND
    COMPUTED BY THE PLANET'S SHARD AT LOAD (the seasons chain once on the stored ground, kept in its store, one bulk part).
    ★ B110 (2026-10-18, the owner in the window on S2: "Looks amazing … let's commit and move to waves please"): THE SEA'S
    LIGHT ACCEPTED (the sky's part waits for the clouds); one local commit; S3 THE WAVES NEXT (B107's plane waves).
    ★ B111 (2026-10-18, the owner on S3: "waves … more like on windless lake" → "make sure you have ground rules and laws
    in your context … look at the open sourced ocean and waves solutions, ideally we just re-use. Ok, let's fix the wind
    first if we can"): THE WIND FIRST, BY LAW (amends B100 item 2 for the trades' momentum mixing and the storm belts'
    closure; the cause first against ExoPlaSim and NCEP as readings; the world moves only on the owner's word); THE WAVES'
    METHOD RE-USED FROM OPEN SOURCE inside B106/B107/W16/T3; the seasonal wind's SL6 ask open.
    ★ B112 (2026-10-18, "Build Step 2" / "Wait for the wind"): THE WIND'S STEP 2 — the balance lets the mean cell carry
    the tropics' energy (weak temperature gradient inside the cells, the storms' diffusion outside), benched against
    ExoPlaSim and NCEP/GPCP as readings; the world moves once with Steps 1+2 after the owner's look; THE WAVES WAIT FOR
    THE WIND (S3's two shader cures stand).
    ★ B113 (2026-10-18): THE WIND'S RESEARCH BESIDE (no closure passes home/Earth/aquaplanet together; the two-layer
    exchange researched read-only in the replica, nothing in the game until all three pass); STEP 1 STAYS AS LAW (the
    owner: "We don't need any sims … if it's wrong or is a sim, remove") and joins the next generator change (no new first
    solve on this tree until then); LAKES AND RIVERS (W1–W2) NEXT.
    ★ B114 (2026-10-18, "Rivers and water map first"): W1–W2 CONTINUE; the 8 km world's basin defects (the deposit's
    one-node lines in filled flats, the deep closed pockets; parked by B12) stay registered interims; their cure is its own
    step and joins the next generator change.
    ★ B115 (2026-10-18, "(a), then (a′) if needed" / "Register it" / "Count first"): A LAKE STANDS AT ITS 128 m SPILL (W11's
    law on the finer ground: the lower of its 8 km level and its lowest 128 m pass; one fine level per lake in the shard's
    store, the water maps written with it, no SL6 ask; the lake's tiles solved again only if a bathtub ring shows); the far
    step at rung 13 REGISTERED; THE FULL COUNT FIRST (every lake, closed and spilling, its whole rim) on the bench.
    ★ B116 (2026-10-19, "The rung change should be seamless also for the water" → "Please build both parts right away"):
    PART 1 — a fine tile's coarse copies hold the MEAN VISIBLE SURFACE and their WET SHARE decides the water (rungs 7–12, no
    new data); PART 2 — the planet's shard solves every lake's 128 m tiles once per world version and sends ONE LIST (each
    8 km node under or beside a lake: index, wet share, mean surface; ~300 KB home planet; SL6 YES); the client folds the far
    levels; the sea's far coast stays registered; amends B115 item 2.
    ★ B117 (2026-10-19, the owner: "Default, low priority"): THE SOLVES TAKE THE IDLE FAST CORES (amends B91 item 1) —
    MEASURED: B91's macOS "utility" class kept every solve thread on the 4 efficiency cores beside 10 idle fast cores (a 128 m
    tile 17–32 s against 5.5 s on the bench); now the default class at its lowest relative priority (−15); B91's late
    frames measured again at the next window look.
    ★ B118 (2026-10-19, the owner on the lake floor sheets: "Drowned basin, build it"): THE DROWNED BASIN IS THE GAME'S LAKE
    FLOOR (FINE_VERSION 11) — every lake's basin is land draining along the lake's own tree to its deepest node, the water
    floods that eroded ground at the lake's level (the pale films and the round blobs gone; amends B105 Q1 (b) for lakes);
    the rows of coves judged in the window.
    ★ B119 (2026-10-19, the owner on B118 in the window: "are we sure that we correctly applied the shores formation?" →
    "Shores by law first"): A LAKE'S SHORE BY ITS LAWS FIRST — the rivers graded to the lake's level, the floor filled by
    sediment with deltas, the waves' shoreface by the wind and the fetch; research, a short design with prices, the bench,
    the owner's look; B118 stays until then; the underwater drawing and the shallow colours after it (client only).
    ★ B120 (2026-10-19, every recommendation of the shore design): PARTS 1–2 NOW — the rivers end at the lake (the land over
    a lake's level solved again with the shoreline its outlet at that level) and the floor by focusing with the wave-built
    shoreface (Bruun/Dean to Hallermeier's closure depth; the wind and the fetch); the grain by the river's Shields
    competence; both 128 m and 16 m; Part 3 (deltas, smoothing) with a lake-age byte at the next generator change; bench and
    the owner's look first.
    ★ B121 (2026-10-19, after the bench of Parts 1–2: "Lake age now"): THE NEXT GENERATOR CHANGE NOW — the 8 km solve records
    each lake's age (when its water last rose; server-side), with B113's wind Step 1; every first solve again; then Part 3 on
    the bench (deltas by the supply over the age, headlands by the waves' power over the age, the shoreface), the owner's
    look, FINE_VERSION 12.
    ★ B122 (2026-10-20, "Build deltas, then window" / "At the commit"): generator 28's lake record CURED (a node is its
    lake's at or under its body's level; 23 353 records, the rows unchanged); THE DELTAS ARE THE GAME'S LAKE FLOOR (FINE_VERSION
    12, amends B118: the 128 m tiles on the bedrock view, each river's rock a delta — its top at the lake's level, its front
    at its grain's angle by the Shields competence); the window's look from the side next; the pins recorded at the commit.
    ★ B123 (2026-10-20, "Yes, now it's better" / "Two defects, then commit"): THE SHORES' LOOK GIVEN (the tops at their
    river's bankfull stage over the level, FINE_VERSION 15; the 16 m hold at the coarser ground, 16 m version 7); NEXT the
    pale squares on the far water and the loading screen that never closes, THEN the commit with the pin tests.
    ★ B124 (2026-10-22, the owner: "All right, let's do shading with normal maps. Give me comparison when done. Also measure
    performance on high speed flight"): THE GROUND'S SHADE MOVES INTO A DETAIL MAP (each drawn piece's footprint: the
    finer rung's normals and river share two to a cell, and its own; blended across the fade-out band as the shape is;
    the rock by the slope's law per pixel; built by the client from what it holds, no new data, SL10 untouched); THE
    GEOMETRY ONE RUNG COARSER (amends T7 rule 3 for the drawn geometry: a cell spans two reference pixels; the tiles sent
    keep the reference pixel); downloaded (CC0) textures are the look's own step, not now; the comparison and the fast
    flights' numbers delivered (2026-10-23), committed with part four on the owner's word ("Commit all please").
    ★ B125 (2026-10-23, the owner on the far rungs' prices: "Ideally the far view has same details as closed ones" → "Yes,
    go with full resolution please"): FROM RUNG 11 UP (PAST 890 KM) A CELL HANDS OVER AT ONE REFERENCE PIXEL AGAIN
    (`vd_client::detail::FULL_PIXEL_RUNG`; amends B124 item 2 for the far rungs: the orbit's coasts and lakes back, nothing
    nearer moves; a nearer cut measured costly at the ground for no picture there); OPEN: from orbit the far rung-12 ring
    reads the 128 m tiles over the whole disc, so over unsolved ground the view stands on the rows and never completes (as
    before B124) — the advance calculation (B86 item 6) or a completeness rule, the owner's word owed.
    ★ B126 (2026-10-23, the owner on the sky's step counts side by side: "I don't see the difference, so keep most
    performant"): THE AIR IS MARCHED IN EIGHT STEPS A PIXEL (`vd_client_render::sky::SKY_MARCH_STEPS`; 5.95 → 2.96 ms at a
    full Retina screen on this M4; the upper sky 5–7 levels darker); the frozen references re-frozen at the next picture
    gate on the owner's word.
    ★ B127 (2026-10-23, the owner: "Build it, let's test it"; "no visual degradation, including on the speed fly"): THE
    FLAT GROUND THINNED AT THE BUILDERS' IDLE TIME (`vd_client::thin`: the quadric fold within a sixteenth of a cell, in
    place and in morph; seams, sea and quarter lines locked; a first build the plain one, byte for byte; a resident piece
    built again thinned only while the builders' queue holds nothing else) — the walker's stand 16.8 → 10.3 M vertices, the
    window's frame 20.4 → 16.5 ms on this M4, the flights within the control's spread.
    ★ B128 (2026-10-24, the owner on the waves' verdict — the law is the open oceans', the wind calm, our drawing without
    height, crests or foam: "Ok, proceed"): THE SEA'S DRAWING NOW (amends B112 item 2) — the height and sharp crests near
    the eye (S5, linear theory's orbital motion, no chop setting), the whitecaps by the measured coverage law placed by the
    Jacobian (S4; built on Callaghan et al. 2008, none under 3.70 m/s), the light through thin crests; judged at the planet's windy seas (6–8 m/s, `water_bench windy`); B107
    stands; the wind's research beside.
    ★ B129 (2026-10-24, "Wait for the water volume" / "Commit now"): THE WAVES' HEIGHT WAITS FOR THE WATER'S OWN VOLUME
    (B99 step 4; no near grid, W18 stands; the light through the crests with it); THE WHITECAPS (S4) COMMITTED, the owner's
    look owed.
    ★ B130 (2026-10-25, "Do 1-4 please" / "Commit" / "I agree with your recommendation about the order, please proceed"):
    THE ONE GEOMETRY PASS (T3) IS THE WINDOW'S DEFAULT under the reconstruction (`VD_DEFERRED=0` off; the sea forward; the
    owner's look owed); the moving-eye gate on it and the deferred stage's outputs cut; THE ORDER KEPT — THE WATER'S OWN
    VOLUME (B99 step 4, with the waves' height, B129) NEXT, then THE WEATHER STEP beginning with its open questions
    (WQ1–WQ24, WA1–WA3), not code; the wind's research beside.
    ★ B131 (2026-10-26, "I really want to proceed with the game visuals and mechanics" / "Ok, proceed please", four answers):
    CLOUDS FIRST (amends the weather design's order: the clouds and their shadows as look from generator 28's climate,
    drifting with the shipped wind; the climate's cloud fields cross once per solve by digest — WA2 SL6 YES), then the
    turning planet (WQ5), then the live storm list; THE CLOUDS PORTED FROM OPEN SOURCE into our own drawing, no plugin (WQ22,
    as B106); the design's recommendations ACCEPTED for WQ3, 6, 7, 8, 9, 11, 12, 18, 20, 24; THE CLOUDS' COST BENCHED FIRST
    (WQ17), the numbers before the build.
    ★ B132 (2026-10-26, the owner on C0's carpet and C0b's domes: "absolutely not believable … Should we just take bevy
    [volumetric clouds]? … Maybe something else then can be ported?"): OUR OWN CLOUD ASSEMBLY STOPS; A COMPLETE PROVEN
    RENDERER IS PORTED WHOLE (amends B131 item 2); after takram's published render over Fuji, the owner: "Let's go with
    takram clouds" — TAKRAM'S THREE-CLOUDS (`three-geospatial/packages/clouds`, MIT) ported whole into our passes, its
    atmosphere calls on the vendored air's tables, changed only where the rules force (the view from space, our
    reconstruction, the planet's frame and climate in C1); C0 stays a bench until replaced.
    ★ B133 (2026-10-26, the owner with a reference render from orbit: "Agree with the proposal, proceed. Now uniformly covered
    by clouds doesn't look believable. Also shadows should be present on all levels. We need this quality like on the
    attached image or better"): C1 MEASURED FIRST (the column's saturation per climate cell and the cover the Sundqvist law
    gives, a map, no world change; then the cover from the climate, never uniform); CLOUD SHADOWS AT EVERY HEIGHT (the map's
    reach and texel follow the eye's height); THE ORBIT PICTURE (outside the repo) OR BETTER IS THE BAR.
    ★ B134 (2026-10-27, after C1 on the column's saturation left the world nearly clear): THE CLOUD LAYER'S HUMIDITY BY THE
    BULK AERODYNAMIC LAW (the climate's own evaporation, wind and temperature; one named transfer coefficient), MEASURED FIRST
    (a map and its numbers), then built; TAKRAM'S UNIFORM COVER under `VD_CLOUDS=1` until the cure, the climate's cover
    behind its own switch.
    ★ B135 (2026-10-27, after the bulk law read backward gave the tropical seas no humidity and the climate's two humidities
    were found to disagree): THE TURNING PLANET FIRST (the owner: "Turning planet first (B131 order)"), then the storm list;
    takram's cover stays the interim; the cloud layer's humidity open, registered.
    ★★ B136 (2026-10-27, the owner on WQ5: "Read the ground laws before any implementation. Planet realm/shard doesn't know
    anything about its position. Only star system realm sets the spin and position … we should implement whole star system
    physics now, generic, as we don't build sims"; SL1 clause 3: "Forbidden"): THE PLANET NEVER COUNTS ITS OWN SPIN OR ANGLE
    (WQ5's (a) and (b) refused); THE STAR SYSTEM AUTHORS EVERY CHILD'S POSITION AND SPIN; THE WHOLE STAR SYSTEM'S PHYSICS,
    GENERIC FOR EVERY KIND OF CHILD, designed after reading the ground laws, before any implementation.
    ★ B137 (2026-10-27, the design `docs/investigation/2026-10-27/star_system_physics_design.md`'s four answers): Q1 the planet's
    physics READS its spin rate FROM ITS PARENT (the told angular velocity) for the turning frame's terms, never generates it
    and never applies a spin to itself; Q2 THE STAR SYSTEM AUTHORS THE MOONS (the moon the planet's sibling, a PRIMARY relation
    apart from the realm parent keeps every charter); Q3 THE WEATHER READS ITS TOLD PLACEMENT through a NEW DOWN ARM (SL6 YES,
    per tick to running children, D-SL1-2's fences); Q5 THE SPHERE STANDS AS THE LEVEL (the centrifugal's sideways part folded; ★ AMENDED by PH-Q2, built at S1.2 on
    2026-12-12: the sphere stands as the level by the field's level part, the centrifugal term whole, the fold gone).
    ★ B138 (2026-10-27, owner: "By law, now"): A MOON ORBITS OUTSIDE ITS PLANET — the satellite disc's inner edge is the larger
    of the Roche radius and the planet's surface (12 815 of 935 224 moons had orbited inside their planet); CORRECTED: the ladder
    moves on every planet whose Roche radius lies under its surface (141 130 planets; moons 935 224 → 910 358), "as ruled".
    ★ B139 (2026-10-27): THE PARENT STATES THE SPIN ("Parent states it") — the charter loses its spin word, the star system states
    the rate to the planet, the static solve and every client wait for that statement; THE GATES AFTER STEP 4. Item 3: ALL MOTION AND
    ORBIT are the parent's statement (spin, tilt, lock, year, eccentricity, insolation).
    ★ B140 (2026-10-27, the review of the design's §11): THE STAR SYSTEM COMPUTES AND STATES ITS CHILD'S WHOLE CHARTER ("Parent
    computes it all"; the planet holds a told charter, no longer states its physical facts — SL3 amended for them — and draws
    itself from it; the client takes it from the parent's statement); the temperatures stay charter words (world byte-identical);
    only the look that reads motion words waits on the client.
    ★ B141 (2026-10-27, "Re-solve them once"): A STORED WORLD KNOWS THE WORDS IT WAS SOLVED FROM — a digest row of the full solve
    words beside each artifact; different words re-solve that body alone; a world stored without the row solves once more.
    ★ B142 (2026-10-27, "After step 5", twice): the world turns (step 4b built); THE GATES (suites, pins, HR5 of 4a–5) AND THE
    OWNER'S WINDOW LOOK COME ONCE AFTER STEP 5 (amends B139 item 2); step 4 stands on targeted tests and the headless cluster.
    ★★ B143 (2026-10-27, "Contact on the ground now"; "Shouldn't it be all the generic law for all the occupants of the realms?
    We should not build sims"): ONE LAW FOR EVERY OCCUPANT — walkers, hulls, suits and loose rocks move by the realm's gravity
    field, the turning frame's terms from the told rate, ONE ground contact on the solved ground and their own push; no
    kinematic walker, no per-kind motion; D-TERRAIN-4 lands in step 5.
    ★★ B144 (2026-10-27): THE OCCUPANT DOES NOT CHANGE, THE PHYSICS DOES ("occupant doesn't change - physics does … only parent
    set the position of the occupant") — what an occupant IS (body, legs, suit: records of facts) crosses unchanged; only the
    realm's physics differs; no walk or fly mode (legs push where the ground holds it, a suit anywhere); the contact's friction
    by Byerlee's rock law; the tools' eye wears a suit held by an autopilot (G-HOVER).
    ★ B145 (2026-10-27, three "(Recommended)"): THE WALKER UNDER THE ONE LAW — a BODY record (legs: human figures, walk ~1.4,
    run ~6 m/s, ~3 m/s²; used only on the ground) and a SUIT record (login: ONE EVA suit with today's figures, cruise ~15, boost
    500 m/s, ~50 m/s²) cross with the occupant unchanged; the walker's speed law, the client's throttle ladder and `walk_to`
    retire; the stick is a fraction of the rating.
    ★★ B146 (2026-10-27, "We will build everything separately, including characters, animations … at the moment we are building
    the foundation of the weather"): THE CHARACTERS ARE THEIR OWN TRACK — the walker under the law (§15, B145) PARKED unbuilt;
    the built told row, turning terms, field and hull contact stay; NOW THE WEATHER'S FOUNDATION (its season and hour from the
    told row, step 6, then the weather design's order).
    ★ B147 (2026-10-27, "Weather, clouds, storms, etc"; WA1 "Yes"): THE WEATHER'S FOUNDATION — (1) the planet's ALMANAC from its
    told row (season, hour, sub-solar point), (2) the LIVE STORM LIST and its lane (WP2; WA1 SL6 YES: header + system rows +
    changed snow/wet cells, ~110–290 B / 10 s, want and held arms; WA3 answered by B137/B139/B140), (3) the clouds read the
    storms (WP3; takram's uniform cover retires), then WP4–WP6.
    ★ B148 (2026-10-27, "Check the climate first"): the storm laws hold (Earth-words aquaplanet ~5 storms a hemisphere, as
    published) but the home planet gives almost no storms; THE CHAIN'S SEASONS MEASURED against published high-obliquity runs
    first — DONE (design §17.4; the question's "±2–4 K seasons" was a misreading, the poles swing ±9–14 K): the annual
    evenness, the sea's swing, the warm summer pole and the weak storms AGREE (Ferreira 2014 at 54°) → CALM BY LAW, no cure;
    the land's swing ~half the large-continent runs' (registered); the list and its lane continue.
    ★ B149 (2026-10-27, "Far look first"): WP3 begun — each low draws Field & Wood 2007's published cyclone composite; from
    altitude EVERY cloud reads as dark speckle (A/B), so C5 THE CLOUDS' FAR LOOK NEXT (bright fields with the right mean cover,
    B133's orbit picture the bar); THE CONVECTIVE LAW ON THE CLIMATE'S RAIN (Slingo/PlaSim, 28 %) BECOMES THE BASE COVER (the
    record's next version); the stratocumulus (EIS, 48 % total) waits for the cells' hard edges to be cured in the climate.
    ★ B150 (2026-10-28, "Fit to the law"): C5's far look built (the march's first step held to the layer, the gap crossed to
    its edge, the two-state mean, THE PARENT FIELD — Wood & Field 2011's cloud-size law on the sphere, the climate's mean cover
    kept exactly); the clouds measured too dark from above (takram's octaves 0.29 against the two-stream law's 0.62–0.90) —
    TAKRAM'S THREE MULTIPLE-SCATTERING CONSTANTS FITTED TO THE TWO-STREAM LAW (M-CLOUD-CAL; near and far together, energy kept);
    before/after pairs from the ground, 60 km and orbit; a nearly clear place draws clear air, not haze.
    ★ B151 (2026-10-28, "Two-stream source"): B150's fit BENCHED IMPOSSIBLE (takram's octaves saturate past τ ≈ 3 whatever
    their constants; misfit 8.4) — TAKRAM'S OCTAVES PAST THE FIRST REPLACED BY THE TWO-STREAM LAW'S DIFFUSE SOURCE per sample
    (the δ-Eddington slab's fluxes at the sample's depth toward the sun in the shadow map's column; R 0.97 / T 0.10 at τ 100
    against the law's 0.90 / 0.10); their single-scattered sunlight stays; pairs before it is kept (amends B150 item 1).
    ★ B152 (2026-10-28, the owner remote: "Please commit and recommend what's next"): the shadows seen from seven heights
    (C5's far shadow texels read their cover a sun's elevation of arc away — CURED); ONE LOCAL COMMIT of B136–B152, no push;
    B151 KEPT ON THE PICTURES; the window's look stays owed until the owner is at the machine.
    ★ B153 (2026-10-28, "Do 1 and 2"): THE NEAREST SHADOW TEXEL IS THE PENUMBRA (the star's disc × the layers' bottom ÷ sin e,
    9 m at 51°; six cascades in one ratio to the horizon, the finest square holding the point, a band between, no pad); THE
    LIGHT A CLOUD PASSES on the ground and the sea (the two-stream slab less the Beer beam, one source with the clouds' own);
    THE COVER MAP (the parent, the climate and the storms baked over the eye's cap — the march 23.7 → ~8–13 ms at 50 m);
    THE DRIFT BY LAW (every scale carried by the climate's lower-branch wind, renewed over its eddy's turnover
    `(L/U)(l/L)^(2/3)`, two draws turned into each other keeping mean and spread; the shadows re-marched by their own texel).
    ★ B154 (2026-10-28, "Agree, please proceed"): THE CLOUDS' WATER MEASURED FIRST — the cloud bodies stand at τ 20–50 with
    cores past 50 and their shadows follow the law class by class (0.39 of sunlit at 20–50), so the adiabatic water law is NOT
    built now (its premise false; OWED as the law in place of takram's density scale, the tables per body); the motion recorded
    (a 60× time-lapse, a real-time clip; `VD_CLOUDS_TIME_RATE`); one local commit of B153–B154, no push.
    ★ B155 (2026-10-28, "Do 1"): THE CLOUDS BY SEASON — the cover between the record's two seasons round the season's angle,
    drawn again each 1/256 of a season; the season READ OFF THE DRAWN SKY by the almanac's law (the sun's angle along the
    orbit from the equinox's node, in the star system's axes; −83.2757° on the client, −83.2756° on the shard); the wind
    stays the year's mean (each season's wind per cell an SL6 ask, the owner's word owed); `VD_CLOUDS_SEASON` a bench's hold.
    ★ B156 (2026-10-28, "Commit, agree to send it to the client"): B155 committed; SL6 YES — THE CLIMATE RECORD'S VERSION 4
    carries each season's wind per cell (cm/s; 1.04 MB more, the record 1.39 MB — the ask's 0.5 MB corrected), on the existing
    `ArtifactWind` arm; the clouds drift with the season's wind (its mean and fastest for the turnover and the tolerances); a
    recomputed wind is committed to the realm's store at its landing (it was lost at every stop); one local commit.
    ★ B157 (2026-10-28, "Let's finish clouds leftovers. Then let's enable the water surface and height of waves …"): THE CLOUDS'
    LEFTOVERS BY LAW — the droplets' phase (Jendersie & d'Eon 2023) on the δ-scaled beam, the law's `g` the phase's own; THE
    CLOUDS' WATER BY THE ADIABATIC LAW from the charter's air, the droplets by land and sea (a named Earth calibration); the
    powder NAMED (the diffuse light's thinning at a free surface, on the diffuse light only); THE CLOUDS IN THE SKY'S LIGHT;
    the far field's octaves folded; the poles' ghost rows; the high layer by Slingo's anvils; the streaks measured gone; the
    parent's break by the deformation radius (an SL6 ask) and the low sheets / the layer's humidity (a re-solve) owed the
    owner's word; THEN THE WATER'S SURFACE AND THE WAVES' HEIGHT BY DEFAULT on the season's wind after their flights and cost.
    ★ B158 (2026-10-29, "Please proceed with all recommendations"): THE TOP'S FAR COAST FIRST (from 8 000 km its far rungs
    drew a coast's shallow sea as land, both paths draw sea from 400 and 60 km: W16) — the cause, the cure, the orbit again,
    THEN the top and the waves' height ON BY DEFAULT; then ONE MOTION SUM A VERTEX for both vertex stages (the height's
    +7–10 ms at a low windy sea), priced first; the deformation radius (SL6) and the re-solve stay owed the owner's word.
    ★ B159 (2026-10-29, "Commit. Agree with both, please proceed. Also optimisations of the climate and clouds would be
    great"): B157–B158 COMMITTED (`17c7c3d`, no push); THE PARENT'S BREAK BY THE BODY'S SYNOPTIC SCALE (SL6 YES: the climate
    record's version 5 carries the deformation radius at 45° of the mean air under the told spin; the break Earth's 1 500 km
    in its share of Earth's, Wood & Field 2011 §3d); THE LOW SHEETS AND THE LAYER'S HUMIDITY BY THE CLIMATE SOLVED AGAIN (the
    laws researched and benched first, then a generator change and every first solve again; gates asked when due); THE
    CLIMATE'S AND THE CLOUDS' SPEED with no quality lost (the climate the same bytes); the waves' compute pass still owed.
    ★ B160 (2026-10-31, "Enable clouds by default please" / "Agree, please proceed"): THE CLOUDS ON BY DEFAULT with the
    climate's cover (`VD_CLOUDS=0`, `VD_CLOUDS_CLIMATE_COVER=0` bench controls only); the black ground's three defects CURED —
    a surface WAITS for its parent's charter (it was refused for the session: the home planet undrawn in 3 logins of 4), the
    loading screen waits for the eye's own body, and every reader of the air's tables takes the frame they were drawn in,
    orthonormal at every view (a camera looking straight down made the sky light not-a-number and the lit ground black).
    ★ B161 (2026-10-31, "movement is still very discrete" / "are you sure that the height of the clouds is enough" →
    "Proceed"): the window 10–14 fps inside the low layer; the clouds' cost CUT ONLY WHERE THE PICTURE HOLDS (the cloud under a
    sample from its own column, one reading of a place); THE FLICKER CURED — the wind carrying the field is the climate's,
    one function of the place in full precision, never a bake's (the cover map's resampled wind × hours of age moved the
    turrets at every bake); THE BASE BY THE LIFTING CONDENSATION LEVEL over the ground (Romps 2017 on the surface humidity:
    sea 429 m, land 1 600 m at the median) — SL6 YES ("Yes, build it"): the climate record's version 6 carries each cell's
    base each season, the client stands the low and middle layers on it over its own ground (the clouds' floor).
    ★ B162 (2026-11-01, "Agree to send"): THE SHADOWS OFF THE MAP'S GRID (each texel the mean light of four lines, the noises at
    the level each line resolves; a cascade re-marched by its residual drift); EACH CLOUD ON ITS OWN BASE AND TOP BY THE BOUNDARY
    LAYER'S LAWS (`vd_terrain::seasons::cloud_heights`: Lilly's capped layer, Neggers' entraining parcel, Sorbjan's spread at the
    mixed layer's top) — SL6 YES: the climate record's version 7 carries each season's bases' spread, depth and tops' spread per
    cell; the client's parcel deviate (the thermals' width) sets each place's base and top.
    ★ B163 (2026-11-01, "Yes please, fix it" → "Bench now, move later"): THE CLIENT'S INTERIM (takram's 1 450 m depth, the
    law's bases' spread); the day's heating and the ice ADDED to the clouds' law; NO CRATE runs a whole atmosphere fit for every
    body (searched; the published forms ported with each body's constants); the humidity split inside the clouds' law REFUTED
    (31 % saturated) — THE CLIMATE'S EVAPORATION (Priestley–Taylor's, energy alone) IS THE CAUSE: THE EVAPORATION BY THE WIND AND
    THE BOUNDARY LAYER (bulk law and the layer's budget in series; the layer's humidity in place of the named 0.8) BENCHED NOW
    on three bodies; THE WORLD MOVES ONCE on the owner's word with the queued generator items.
    ★ B164 (2026-11-01, "Design first, then build"): the trade-wind layer runs away over land (40 km at noon) — ONE DESIGN of the
    climate's boundary layer (radiative cooling per cell, the inversion by the cumulus' tops, deep convection's ventilation, the
    wind) with reviews before more code; the interim clouds stay; the bench code parked (`seasons::layer` bench-only); the chain
    on today's law (the world does not move).
    ★ B165 (2026-11-01, "I accept all that do not contradict main ground laws and rules, but accept the data transfer to the
    client when necessary"): THE CLIMATE'S BOUNDARY LAYER DESIGN (revision 2) ACCEPTED where it keeps the ground laws — the bench
    on three bodies (the maps first, the cold/warm settle gate binding); the world moves ONCE WITH THE WIND'S CURE; SL6 YES when
    the client needs the layer's data (each crossing stated with its size).
    ★ B166 (2026-11-01, "Energy closure next"): bench round 1 — the coupled layer gives the aquaplanet Earth-like air but 55 % of
    Earth's evaporation, the home planet (wind 1.9 m/s) half today's; the atmosphere's radiative loss met only half — THE
    ATMOSPHERE'S ENERGY CLOSURE researched and benched next, then deep convection, the land, the settle gate; the wind its own track.
    ★ B167 (2026-11-01, "Let's fix it please … don't break [the rules] … very performant … check visuals to be believable"): THE
    TWO-LAYER CLIMATE BUILT (design revision 2, §11: stage A′ — the air's temperature the surface air's, the slab pays its fluxes,
    the rain's heat outside the energy budgets, the slab eliminated per cell, one radiation partition) on the bench behind its
    switch, stage by stage; PERFORMANCE A GATE; EVERY CHANGE CHECKED BY ITS VISUALS; the world moves once with the wind's cure.
    ★ B168 (2026-11-01, "Step the water"): the two-layer bench's settle gate fails on the evaporation–water loop (a season's
    vapour a call: one enormous time step) — THE VAPOUR SOLVE MOVES INTO THE YEAR'S STEPS (the water time-stepped beside the slab
    and the air, the evaporation implicit in the step's water), on the bench; the settle gate binding; the cost measured.
    ★ B169 (2026-11-02, "Heat at the rain"): with the water stepped only the HELD winds settle (the gate passes); the winds
    stepped make the year aperiodic (the air takes `L·E` the step it evaporates) — THE AIR TAKES THE LATENT HEAT WHEN THE VAPOUR
    LEAVES THE COLUMN (`L·E − L·ΔW/Δt`, the moist transport kept), on the bench, the season's winds first; the settle gate binding.
    ★ B170 (2026-11-02, "Both branches"): the ring's root MEASURED — a double ITCZ (75–100 % of the steps) under a cells' law
    that keeps one rising branch chosen all-or-nothing (the winds jump ~11 m/s) — EVERY UPWARD CROSSING OF THE TRANSPORT A RISING
    BRANCH (Bischoff & Schneider 2016), the cells' share about each weighted by its ascent (Neelin & Held 1987); on the bench.
    ★ B171 (2026-11-02, "Build stage B"): B170 benched — the flip gone, the calls still ring; the winds stepped never periodic, the
    equator's air swinging 293–304 K over a 299–302 K sea — STAGE B: THE AIR ON THE LAYER'S MOIST ADIABAT where the column convects
    (`h*_+ = h_b`), the air's budget's residual the convective rain (O'Gorman et al. 2012), the vapour's sink there; on the bench.
    ★ B172 (2026-11-02, "Flat tropical air"): stage B per cell MEASURED INFEASIBLE (the diffusion ties neighbouring air at ~850
    W/m²/K: ~67 kg/m² of rain per 0.1 K held; columns dry, not-a-number) — THE WEAK TEMPERATURE GRADIENT: the tropical air flat
    within the equatorial deformation radius, its level the convecting regions' adiabat, the sea layers' hold beneath; bench.
    ★ B173 (2026-11-02, "Park two-layer climate for now"): the flat air held the band within 0.4 K but the settle gate still failed
    (the winds a step or a call behind the evaporation; ~1 h a solve against 17 s) — THE TWO-LAYER CLIMATE PARKED: the game keeps
    today's chain, the clouds' interim stays, the bench code stays behind its switches; the low sheets and the layer's humidity open.
    ★ B174 (2026-11-02, "Commit, straight to 0.20.1" / "Design beside the move"; "Yes Crimson Desert, hyper-realistic"): B36 Q14
    ANSWERED — THE ART IS PHOTOREAL; the surface's drawing designed as the final textured one from the start (the laws of what
    the ground is built once; no colour-only stage); ONE LOCAL COMMIT; THE MOVE TO BEVY 0.20.1 NOW IN ONE STEP (amends B75 and
    the migration design's road (b)), its S0 first; THE SURFACE DESIGN BESIDE IT (documents only, reviewed; no code until the move
    closes and its rulings).
    ★ B175 (2026-11-02, "Continue the move" / "Lean record now"): S0 GREEN (the GPU recipe, the clock, the error scope on wgpu
    30); the move larger than counted (naga_oil gone: 18 shaders and the sky patch to WESL; ~23–35 working days) and CONTINUED;
    THE BEFORE RECORD LEAN (pictures, digests, a headless frame; suite and coverage at the end, `ebe1e95` the "before").
    ★ B176 (2026-11-02, the surface design rev 2's three answers): Q2 EARTH'S PLANT LAWS THE STATED MODEL on every living body,
    the leaf's hue by the star (amends B41/B23 item 3 for plants); Q11 THE SUBSTANCE LAWS AND THE TEXTURED DRAWING BEFORE THE
    BASE FREEZES (amends B99 item 3; grass, rocks, trees after the water fill); Q13 CHART-FREE materials (the body's 3-D frame,
    no edge or corner); Q1, Q3–Q10, Q12, Q14 wait for the owner's reading.
    ★ B177 (2026-11-03, the window on Bevy 0.20: "all good, but no clouds or water" → "see both now"): THE WINDOW LOOK ON 0.20
    GIVEN (the missing clouds and water were the store's climate record, recomputed at each start of the "before" servers —
    not the move); the readings still owed in D-BEVY-020; THE SUITE AND COVERAGE AT THE BASE FREEZE ("Both at the base
    freeze"); THE SURFACE QUESTIONS RULED ONE BY ONE (no law code before its question); no Fab library — CC0 first, the gaps
    (natural basalt, granite, limestone, shale, salt, ice) bought when the full set is due; the owner's Unity fir pack for C3.
    ★★ B178 (2026-11-03, the surface design's questions one by one): Q1 LIFE A CHARTER WORD by law + seed (SL6 yes, star system
    → planet); Q3 THE SEASON RECORD (SL6 yes, climate record v10, coded); Q4 THE SURFACE PLANE (SL6 yes on the bench's size);
    Q5 THE FAR SHARES (SL6 yes now); Q6 grass as art clumps; Q7 CC0 WHERE VERY HIGH QUALITY, BOUGHT OTHERWISE (the buy list:
    natural basalt, granite, limestone, shale, salt, ice, layered sandstone); Q8 4K, THE SIZE A CLIENT SETTING; Q9 out until a
    law; Q10 the rock law benched first; Q12 DISPLACEMENT ≤ 0.5 m; ★ Q14 ONE MACHINERY, ONE GRANULARITY FOR EVERY BODY (the
    owner: "the granularity of the solve should be the same … while physics and laws will give different results") — the fine
    level on every planet and moon, the gate on a sea a DEFECT, designed for bodies without water before the surface laws are
    judged on the dry bodies.
    ★ B179 (2026-11-03, the fine level on every body, rev 2's seven questions one by one): Q1 WHERE LITTLE OR NO WATER REACHES THE
    JOINT LAW'S TRANSIENT BY THE LANDSCAPE'S TIME (no switch at zero; the body's age a named interim); Q2 ONE CRATER LAW AT BOTH
    LEVELS, NO CAP (production, flux degradation, erasure, Pike in each body's units; benched first, the 8 km solve at the next
    generator change); Q3 craters last only on relict ground, none under standing water (interim); Q4 (the owner: "16m is not
    the finest for the walker … The laws should be the same despite of the planet/station") THE 16 m SOLVED SHAPE = START + THE
    LAW'S CHANGE FINER THAN 128 m (amends B96 item 1), one formula for every realm with terrain; Q5 impact wear on every rock
    surface, air or none (the screening floor an interim); Q6 the geometric gate counted now, cured before the base freezes;
    Q7 the noise octaves retire everywhere once a body's fine levels apply, after the owner's look.
    ★ B180 (2026-11-03, after the first textured look: "far from believable … only 1 type of texture?" and "maps, so textures
    looks volumetric"): THE SUBSTANCE LAWS NEXT, ALL SIXTEEN PICKS IMPORTED; the L1a bench's eight recommendations accepted
    (marine provinces on a waterless body a defect for the next generator change); THE LAW COLOURS from measured spectra ADOPTED
    NOW with pairs (limestone the 25-sample mean); THE NEAR-EYE RELIEF by the design's recommendations (relief on each piece,
    metres fitted from each scan's normal map — over 0.5 m refused, never scaled —, reach by one render pixel, contact shadows
    priced); the scans' relief is centimetres, the larger volume is the rocks' step (C2).
    ★ B181 (2026-11-04, the substances drawn from the node laws on both hosts): COMMITTED; ON BARE ROCK THE STRONGEST ROCK
    TEXTURED OVER THE WHOLE ROCK PART AT FULL CONTRAST (the mean the law colours') until the outcrop rule; the client's law water
    rebuilt from the discharge byte until the exact byte rides the next artifact change.
    ★ B182 (2026-11-04): THE SECOND SCALE KEPT (each class's large aerial scan as a luminance ratio, the mean exact), then MADE
    CHEAPER (the pixel's dominant class's scan alone, measured).
    ★ B183 (2026-11-04): THE HAZE'S CUT KEPT (a texture read only while its contrast × the air's transmittance from the eye
    reaches a display level; no saving at 600 m in clear air, it cuts in long hazy views); the second scale for rock only
    (AMENDED by B184).
    ★ B184 (2026-11-04, the owner on the pairs: "keep 3 scans - better visually"): THE SECOND SCALE KEEPS ITS THREE SCANS
    (rock-only measured −2.4 ms at 600 m but the soil's look changed: B183's premise wrong); REOPENED WHEN THE OTHER
    MATERIALS ARE ADDED.
    ★ B185 (2026-11-04, "Please commit … shadows should be casted"): THE NEAR-EYE RELIEF'S FIRST SLICE (R0–R2a, the design
    §12–§14) COMMITTED, CASTING (one shader block and one render pixel for the picture and the shadow pass); the sidecar's
    curves read at last; the walker's picture differs between logins (cause open) — pairs inside one login.
    ★ B186 (2026-11-04, "On by default"): CONTACT SHADOWS ON with the relief (+0.37 ms; the engine's march at its defaults
    an interim); `VD_CONTACT_SHADOWS=0` a run's control.
    ★ B187 (2026-11-04, "Height-map self-shadows"): THREE DEFECTS CURED (the shaders read each slot's lattice words too early
    since B183 — the walker's materials changed between logins, every textured picture since drawn with wrong words; the
    relief's base maps never rebuilt; the shadow pass without rung 0's sink — the dips' speckle); the relief casts but its
    centimetres show nothing (walker 74°, a plain at 12°); THE GROUND'S SMALL SHADOWS BY THE TEXTURES' OWN HEIGHT (the parallax
    self-shadow, Tatarchuk 2006, on R0's confirmed height; no new data); B186's 3.7 % was the ruler ball's band.
    ★ B188 (2026-11-04, "New library: tilt off + slopes"): the textures' own shadow shows only where the star grazes under ~8°
    and costs 2.4–2.9 ms even where it shows nothing; THE HONEYCOMB at a low sun is each scan's normal map keeping its camera's
    mean tilt (up to 12.6°), turned another way in every hex — ONE NEW LIBRARY: each scan's mean slope off its normals, each
    mip's steepest slope of the confirmed height recorded (the march only where the field can rise over the star); price and
    pairs again.
    ★ B189 (2026-11-04, "On by default" / "Commit now"): `built21/` built — THE HONEYCOMB GONE (the scans' tilt off; 0.45 levels
    at the walker); THE TEXTURES' OWN SHADOW ON BY DEFAULT (+2.55 ms at a 12° star, +3.46 ms at the walker); one local commit.
    ★ B190 (2026-11-05, "Point laws + outcrop rule"): NEXT THE SURFACE DESIGN'S L2 WITH C14 — the point laws S1–S7 on the
    finest level solved (soil depth, bare rock, alluvium, wetness, the cover), the surface plane and the far shares crossing
    (B178 Q4/Q5), each place's rock kind by the outcrop rule; the bench and maps on three bodies first, then pictures.
    ★ B191 (2026-11-06, "Cliff law first"): no published law gives bare rock by the erosion rate; the one form is DiBiase et al.
    2023 (a ramp in the hillslope's mean angle, 35° to the rock's own 49–57° by fracture density, Neely 2019) — nought on
    today's ground held at tan 35°; L1a's "2·P₀" node rule contradicted by the data. THE CLIFF LAW FIRST: the 16 m solve lets
    rock stand to its own critical angle, soil at the threshold, the bare share by the ramp; bench and side views first.
    ★ B192 (2026-11-06, "Bench with what exists"): the rock mass's c and φ only as Earth's landscapes back-calculated per class
    (none for basalt, limestone, marble, gneiss, quartzite, salt); the cliff law BENCHED with the calibrations that exist, the
    others at the sedimentary class's values and marked; both sides of the law in side views; the missing rocks researched beside.
    ★ B193 (2026-11-06, "Layered-rock cliffs + talus"): Culmann's law benched gives steeper mountainsides, no believable
    cliffs; THE CLIFF LAW OF LAYERED ROCK next — the soft bed undercut, the hard bed in blocks standing as a wall its own
    thickness tall, the talus apron below at repose (Howard & Selby 1994; Glade, Anderson & Tucker 2017; Kirkby & Statham 1975),
    on the beds the game holds; sources first, then a bench at a layered place with side views.
    ★ B194 (2026-11-06, "Show both extremes"): a hard bed is a cliff where `(K_soft/K_hard)^(1/(n−1))·S_soft` passes the slope
    it holds (Perne 2017; K ∝ T⁻² per bed); today's solve reads K per province, so none forms — THE BENCH reads each point's
    erodibility from the bed at its height and shows the cliffs twice: the debris cleared (bare walls) and kept (Fisher–Lehmann
    aprons at repose); the block breakdown rate has no law.
    ★ B195 (2026-11-06, "Contour bands"): faces drawn point by point along drainage paths broke into pinnacles; THE LAYERED
    CLIFFS DRAWN AS CONTOUR BANDS — each hard bed Perne's test finds undercut a vertical step along its own middle contour, a
    bench below and above, the volume kept; bench and side views at the plateau edge.
    ★ B196 (2026-11-06, "Not believable, rethink"): the contour bands are one smooth step — a cliff's look is its 1–10 m form,
    which the 16 m height field cannot hold. ★ B197 ("1 m volume carves by law"): THE CLIFFS WAIT FOR THE VOLUME (B99 step 4) —
    the solves decide where, how tall, which rock; the 1 m volume carves the face by law (block release on joint sets, joint
    spacing from bed thickness as named Earth ratios, fallen blocks, talus); today's ground until then.
    ★ B198 (2026-11-06, "Let's try it out"): after the side comparison (1 m carve prototype the nearest to a layered cliff) THE
    1 m CARVE BUILT PROPERLY (the cell pass on both hosts, the 16 m solve's per-bed erodibility, the window's look); if it
    fails the look, another law or rock assets placed by law and EDITABLE (the ways discussed first).
    ★ B199 (2026-11-06, "Window preview first"): the reviewed carve is ~5–8 weeks (the face shipped per tile — SL6 —, every tile
    re-solved, the ladder's bounds reworked, the cell collider); A CLIENT-ONLY PREVIEW behind a switch at one stand first (the
    bench's carved ground near the eye, artifacts accepted, never shipped), ~1 week.
    ★ B200 (2026-11-06, "Do the side comparisons with proper build"; amends B199): NO PREVIEW — the carve BUILT properly (the
    design's revision 2 answering both reviews, the owner's rulings, the slices), the side comparisons on it in the window.
    ★ B201 (2026-11-06): the carve's Q1 SL6 YES (each 16 m cell's face word with its tile), Q2 the talus by Glade's calibration
    from the start, Q3 the face at the bed's middle contour; Q4–Q6 (the world change) "Discuss first".
    ★ B202 (2026-11-06): THE CAP-ROCK BENCH RETIRES EVERYWHERE (GENERATOR_VERSION 28 → 29); BOTH FINE LEVELS RE-SOLVED NOW with
    each point's own bed's erodibility (FINE_VERSION, L2_VERSION); the macro solve's per-province K "Discuss further".
    ★ B203 (2026-11-06, "Harmonic mean now"): THE MACRO SOLVE'S ERODIBILITY THE LAYERED STACK'S HARMONIC MEAN (∝ 1/mean(T²),
    6–9 % slower), every 8 km world solved again once with the carve's world change; the order: the bench code's tests → R-0
    macro K → R-1 the fine solves' per-bed K, the face decision, δ → R-2 the tile's word → R-3 the kernel → R-4 the bounds →
    R-5 the crossing and the side comparisons; the world moves once.
    ★ B204 (2026-11-06, "Continue the build"): told the lawful carve draws smooth walls along the contour (layers ~0.8 m and
    joints ~1 m under the 1 m cell; the prototype's ledges were placeholder sizes), the owner continues the build.
    ★ B205 (2026-11-07, "Cure on the bench first"): the bench drew the design's 1 m column — stepped tablelands, every wall 138 m
    (one bed thickness), ledges, 16 m sawtooth ends, towers, faces in basement rock; the defects cured BY LAW ON THE BENCH first
    (each hard bed at Perne's steady slope under Culmann's limit; faces only in flat-lying beds; the beds' thickness; the ledge),
    pairs again before R-1's port.
    ★ B206 (2026-11-07, "16 m, Perne under Culmann"): THE HARD BEDS STAND AT THEIR OWN SLOPE IN THE 16 m SOLVE — a bed stronger
    than the one under it, in a flat-lying stack, holds at Perne's slope at most the rock mass's critical slope at its thickness
    (Chuckanut's envelope on the body's gravity, MARKED); the drainage carves the escarpments (45–60°); the 1 m wall design
    (face word, kernel, bounds, its SL6 crossing) RETIRED; L2_VERSION 9; the interims in D-TERRAIN-14.
    ★ B207 (2026-11-07, "Do 1 and 2 if it will not remove believability and will bring cliffs in"): no cliffs anywhere on the
    B206 ground — (1) THE ROCK MASS'S STRENGTH BY ROCK KIND (intact strength + fracture state → rock mass, published, Earth's slopes
    the calibration) and (2) GLACIAL EROSION AT THE FINE LEVELS (cirques, troughs by the climate's ice): research, bench, pairs on
    the eight mountain stands; built only if they bring cliffs and keep believability.
    ★ B208 (2026-11-07, "Cure the teeth, then adopt" / "Research those laws, bench"): THE ROCK FAMILIES (Culmann by rock family,
    every slope bounded from its foot) make the mountains rockier, no big walls — adopted into the 16 m solve after a bench cure of
    the crest teeth (20–50 m) and pairs; THE GLACIERS made no trough on the macro's laws — the temperate-ice bed law and the glacial
    epoch's history researched, troughs benched at 128 m first.
    ★ B209 (2026-11-07, "Port HyLands' method"): Culmann as a point-wise cap never converges (the teeth its frozen oscillation) —
    THE ROCK'S STRENGTH AS HYLANDS' LANDSLIDE PROCESS (Campforts et al. 2020), adapted deterministically to the 16 m solve, benched
    on the eight stands with a convergence check before any build.
    ★ B210 (2026-11-07, "Rock families" / "Yes, named Earth history"): the rock law reads the rock families' envelopes (not
    HyLands' 15 kPa/38°); the glacial epoch is a NAMED EARTH HISTORY (five states, 0–4.7 K colder, Lisiecki & Raymo's shares), on
    the bench now and in the 8 km solve at the next world change.
    ★ B211 (2026-11-07, "Adopt in 16m, and then show screens for the judge … then we discuss if we pivot towards lawful placement
    of the assets or continue" / "8 km epoch on the bench"): THE ROCK LAW (HyLands' envelope, the rock families) INTO THE 16 m
    SOLVE, screens for the owner's judgement; the glacial epoch's five states in a BENCH COPY of the 8 km solve first.
    ★ B212 (2026-11-07, "lets finalize the law, then you render all with the textures and I judge the final look"): THE ROCK
    LAW FINALIZED — the envelope read ONCE on the settled ground, the families weakest first (read every eight passes it never
    settled); a 16 m tile 18 s against today's 9 s; THE WORLD MOVES; the eight stands in the window's textured drawing for the
    owner's look, which decides the pivot or the glacial road.
    ★ B213 (2026-11-08, "can we do just one try and let's compare what we have at the moment with the lawful placement of the
    mountain assets" → "Stamps into the ground" + "Mountain meshes"): ONE TRY with the owner's NatureManufacture packs (outside
    git) — the twenty terrain stamps blended into the drawn ground and the six sculpted mountain meshes placed on the 8 km world's
    mountains, by law (the 8 km world says where, how big, how high; a seed hash picks and turns), client-only behind
    `VD_STAMPS` / `VD_MOUNTAIN_MESHES`, on the stored world, today's frames beside each.
    ★ B214 (2026-11-08, "it should not float … not repeat too much … no gaps … editable like our own terrains … follow all laws" →
    "Yes, please proceed"): THE ASSET BECOMES PART OF THE ONE GROUND — its height form (zero at its edges) placed by law and fed
    into the 128 m and 16 m solves as their starting or uplift form, so our laws erode it and every later system reads it as
    ground; a BENCH TRY at one or two mountain stands first (side views beside today's), then the window look.
    ★ B215 (2026-11-08, the owner in the window: "Mountains looks amazing!" → "Agree with the order, do 1-4 … we need visual
    comparisons for each of the steps"): (1) THE EROSION'S TIME BY THE LANDSCAPE'S OWN TIME, (2) THE FAR VIEW NEVER SHOWS
    UNSOLVED GROUND (B125), (3) MORE FORMS PER FAMILY (repetition measured), (4) THE TRANSIENT'S SPEED — each with visuals; THEN
    MORE TEXTURES AND AAA BLENDING (with visuals), THEN DETAILED ASSETS (trees, grass, vegetation); THEN the world move with the
    assets, the bench's ground made the game's, the water's own volume, the surface point laws, the clouds' cover and weather,
    the waves' height, the 4 m level and the far view's polish. The game's parallel track not opened now.
    ★ B216 (2026-11-08, "Last uplift pulse"): THE MOUNTAINS' EROSION TIME IS THE TIME SINCE THEIR LAST UPLIFT PULSE — a new
    law: a belt's pulses a Poisson process over its window, the mean recurrence a NAMED calibration (15 Myr, Garzione et al.
    2017), falling with the margin's influx; one draw per region 200–400 km across; off every belt the landscape's own time;
    benched with visuals before the game.
    ★ B217 (2026-11-08, "We would deal with the solving performance later. Proceed with the agreed order"): steps 1–4 shown; THE
    ADVANCE CALCULATION built (every land and shallow 128 m tile kept as far copies; ~26–53 h a world version on this Mac — THE
    SOLVE'S SPEED IS ITS OWN LATER STEP); NEXT MORE TEXTURES AND AAA BLENDING with visuals, then the detailed assets.
    ★ B218 (2026-11-08, "The one in the middle looks more believable"): THE COVERAGE-KEPT HEIGHT BLEND (each class where its
    texture's height stands, every share kept) and TWO KINDS A CLASS CHOSEN BY THE TEXTURES' OWN HEIGHTS are the default
    (built22's heights' distributions); the zones by the second scale behind the bench's switch 262144.
    ★ B219 (2026-11-08, "Looks good, what next textures?"): TWELVE SECOND CC0 SCANS, each kind's second shown in zones by its
    class's second-scale scan — `voxeldust-assets/built23` (31 layers) the default library.
    ★ B220 (2026-11-08, "Go"): THE COVER LAW (S7) AND THE WETNESS (S4) FORWARD INTO THE TEXTURES (amends B215's order) — (1) the
    cover with meadow, dry-grass, forest-floor and moss scans, (2) the wetness with wet sand, mud, wet rock, (3) the rock beds by
    height, (4) the snow's holding law; bench and maps on three bodies first.
    ★ B221 (2026-11-09, "Go"): THE WET GROUND BY THE STEADY-STATE LAW — the design's rank rule refuted (no drainage law: the
    walker's semi-arid stand read wholly saturated); each node's season by Manabe's bucket, each 16 m cell saturated where its
    upslope recharge passes what its soil carries down (O'Loughlin 1986; Montgomery & Dietrich 1994; loam's K_s a named Earth
    calibration); BUILD: the record's seasons' rain/PET shares (0.52 MB, B178 Q3), the client's per-cell wetness, the wet look
    and mud; pictures in a wet season; then the shores' and banks' bands.
    ★ B222 (2026-11-10, "Let's do the recalculation if needed when the proper laws will be done, ideally tested on the bench with
    visuals, but make sure that we have enough disk space"): THE ROCK'S STRUCTURE BY LAW FIRST (K3 laws 5 and 7: beds tilted by
    the uplift since laid, belts folded at the competent stack's buckling wavelength, the basement unlayered under the cover's
    base, the outcrop rule); BENCHED WITH PICTURES on three bodies; THE WORLD MOVES only when the laws are done, with the queued
    generator items; THE DISK MEASURED AND ROOM MADE first (home store 32 GB, 13 GB free).
    ★ B223 (2026-11-10, "Proceed"): the first bench left the basement bare on 87.5 % of the home planet's land (64.8 % under 1 km
    of starting cover; Earth ~20 %) — the solve only removes rock; THE FOUR ACCOMMODATION LAWS (the thermal sag, the rifts' and
    margins' subsidence, the foredeep by flexure, the to-sea rock on the shelves) BENCHED ONE AT A TIME in the solve copy with
    maps and close-ups, the sag first; THE STARTING COVER decided after, on their numbers; THE FOLDS' STRESS the Zagros' 40 MPa
    a named calibration; one planet solve at a time.
    ★ B224 (2026-11-10, "I agree with your recommendations, please proceed"): laws 1–3 alone leave the sunken land bare (72.8–98.2 %:
    the solve's rivers only cut); LAW 4 (the sea floor's spreading, no waves first, Kenyon & Turcotte's coefficient marked
    second-hand until read) AND THE RIVERS' DEPOSIT (Davy & Lague 2009 in Hergarten 2020's rescaled form, V named from Guerit et
    al. 2019) BENCHED TOGETHER; the rebound under water by a named sediment density 2 400 kg/m³; the sea's rise measured first;
    the freeboard law balances the continents AFTER their sag; laid rock as hard as its region's; the twins' gate from the first
    bench; the starting cover after the laws.
    ★ B225 (2026-11-11, "Please commit all work. Please research the sea floor … final renders … from different height, all
    textures we currently support, clouds"): the first fill measured (bare 87.6 → 50.6 %, the sea +732 m: no sink for the sea
    floor's rock); ONE LOCAL COMMIT; Q10 (a) THE SEA FLOOR'S SINK RESEARCHED (read-only, then the bench); RENDERS in the game's
    drawing from several heights with every texture and the clouds, on the world the game holds.
    ★★ B226 (2026-11-11, the owner on the renders: "All rungs should show very realistic and believable view … Rock horizontal
    contours are also not believable. Please fix all defects you've found before we continue"): EVERY DEFECT THE RENDERS SHOWED
    CURED FIRST, by law, judged by renders at the same stands before and after — the far view (one colour a region, the province's
    straight edge), the beds' horizontal stripes (none on basement), the grass–rock blotches, the forest from above, the cloud
    layer's bands, the capture's eyes under the ground.
    ★★ B227 (2026-11-11, the owner on the ground-split design: "all far and close rungs should show exactly the same view, but
    with less details, so the experience is seamless"; "Don't mimic, but we need to start using the real textures in places where
    they belong using laws"): EVERY RUNG THE SAME VIEW, ONLY COARSER (a coarser level's ground the fold of the finer's); the
    soil's constants from the Oregon Coast Range; NO CANOPY IMITATION — the ground under every cover drawn with its real textures,
    each kind placed by law at the fine level; the clouds' horizon strip cured (the ground ends the ray; no base under its ground).
    ★ B228 (2026-11-11, "Fix the domain, re-measure, then coarse decides"): the soil law built (`terrain::soil`); the channels and
    their banks are the river's ground, never the hillslope law's; the 128 m→16 m closure measured again on the remaining rock; if
    a far pixel's error is within one display level the 128 m level decides each cell's amount and the 16 m level only places it.
    ★ B229 (2026-11-11, "Cure both 16 m defects, then re-measure"): the closure failed (57 % of nodes past one level); THE OUTCROP
    RULE (each point's rock from its own place, never the 8 km node's province — the straight-edged step in the 16 m heights) with
    the world move, and THE 16 m SOLVE'S NON-CONVERGENCE (tiles at the 180-pass bound) cured by law; then the closure again.
    ★ B230 (2026-11-11, three "Accept"/"Research a law now"): THE FOREST FLOOR BY ITS LAWS (the crowns' share no longer a drawn
    kind; the litter by its mass balance after a bench; moss and lichen researched beside); THE CC0 LITTER SCANS IMPORTED, the
    grass scans off the broad-leaved floor; THE FLOWERS' PLACING LAW RESEARCHED NOW.
    ★ B231 (2026-11-11, "Contact rule + design the border cure" / the world move "Discuss first"): the 16 m solve's limit cycle
    at soft-over-hard bed contacts cured by THE CONTACT RULE, the bound high enough for the settle law; a cure for neighbouring
    tiles' disagreeing drainage DESIGNED before the build; the world move's nine questions discussed one by one.
    ★★ B232 (2026-11-11, the world move's nine questions and the litter): SL6 YES ON ITS MEASURED SIZE for each node's
    STRATIGRAPHIC COLUMN in `ArtifactTile` (S0 measures it); no inherited cover; beds by the published thickness laws; the fold's
    strike derived (measured in S0); the macro erodibility from the exposed rock benched in S1; carbonate production researched
    beside S0; granite basement for now; only benched laws join generator 30; the convergence gate before the move; LITTER ITS
    OWN KIND with a measured law colour; the third litter scan imported too.
    ★★ B233 (2026-11-11, "we need very believable visuals, that means no seams, no strait lines between different kinds of the
    terrain. On all rungs"): BINDING ON EVERY CHANGE — every boundary between kinds of terrain follows the ground's own fields,
    never a lattice/tile/node/chunk edge; no seam at any rung; each change judged by renders at several heights for straight edges.
    ★ B234 (2026-11-11, "Accept"): FLOWERS OUT until a law closes on held fields; the bloom season benched as maps (the grass's
    green and dormant seasons too); a first-hand reading study; flowers later as plant models with the vegetation step.
    ★ B235 (2026-11-11, "Accept"): CARBONATE — a factory map from the stored climate first; the reef keep-up law (Bosscher &
    Schlager 1992) benched only if warm seas exist; the cool-water factory waits for law 4's waves; joins generator 30 only if benched.
    ★★ B236 (2026-11-11, "Please proceed with getting all you need to make a believable and close to realistic view"): EVERY
    GAP RESEARCHED NOW beside S0 so the laws benched in time join the one world move — the sea level over the ages, the storm
    waves (law 4, cool-water carbonate), moss and lichen, the basement's variety; under B233.
    ★ B237 (2026-11-11, "Accept all eight" / "Resume the wind research"): THE STORM WAVES FOR LAW 4 built on the bench (the
    wave climate from the whole wind distribution, the fetch over the planet's own seas, `coast_band` retired); THE WIND'S
    PARKED RESEARCH (B111–B113) RESUMED — the home planet's winds calm (2.3 m/s against ~6).
    ★ B238 (2026-11-11, "Accept"): THE PLATES' BOUNDARIES BY LAW — drifts as Euler rotations, the nearest real Voronoi edge (the
    triple junctions' notch cured), the kind read continuously, ridge–transform staircases at Sandwell's spacing, arcs a marked
    interim; no noise warp; joins generator 30 only if benched by S1.
    ★ B239 (2026-11-11, four "Accept"): the 16 m borders by THE BASIN DECOMPOSITION after the world move's per-point rock (cut at
    the block's edge); TIER 1 MOSS benched; THE BASEMENT'S GRADE BY ITS FORMER DEPTH (drawing first); the sea level: readings,
    the ice out of the sea, no ridge history, law 1's stretching without widening investigated.
    ★ B240 (2026-11-11, "Accept"): THE WIND'S W-A — the eddies' transport by Lapeyre & Held, the cells taking the rest (Siler's
    Gaussian retires), the readings rebuilt first; W-B after a performance bound; the world move does not wait for the wind.
    ★ B241 (2026-11-11, "Accept"): THE ECOTONES — the climate and BIOME1/TREELIM at each 16 m cell's own height, each cell's
    soil water from its own bucket, two edge widths benched side by side (the law's sharp edge against the years' spread).
    ★ B242 (2026-11-11, "Bench the robust form"): W-A failed (ξ ≈ 1 in the chain's middle latitudes); LAPEYRE & HELD's eq. 11 with
    the eddies' energy production BY LAW benched next, the same gate on three bodies, the game's climate byte-identical.
    ★ B243 (2026-11-11, "Two more laws on bench"): the robust form FAILS (the heat flux's belts cancel the winter trades; home's ψ
    ~10× weak) — eq. 11's diffusivity kept, THE BELTS BY THE EDDIES' MOMENTUM-FLUX CONVERGENCE and THE CELLS' INPUTS BY LAW benched.
    ★ B244 (2026-11-11, "W-B speed design"): B243's laws FAIL (the momentum belts push easterly; the QE branch leaves ψ undefined;
    the mixed layer moves nothing) — the vertical structure decides both; W-B's PERFORMANCE DESIGN NOW (documents only, a call ≤ 4×
    today's, else W-B stays parked); today's chain stands; the world move does not wait.
    ★ B245 (2026-11-11, "Step 1 now, all recs"): W-B's design (the hour was the loop; the loop solved inside the step on the rows,
    then numerics; 34–75 s against 70 s) — STEP 1's GO/NO-GO NOW on the slow code (aquaplanet + Earth's charter), the seven
    recommendations accepted; a physical mode → its damping law researched, no gate change without the owner; no-go → parked.
    ★★ B246 (2026-11-12, "I need proper final views to judge" / "stripes not good. Top view has strait divisions" → "Continue"):
    EVERY VISUAL QUESTION AS RENDERS in the game's drawing (maps only as support); W-B's step 1 NO-GO (a physical evaporation–wind
    mode; parked); THE BEDS' STRIPES AND THE FAR VIEW'S STRAIGHT DIVISIONS CURED FIRST by law, renders before/after.
    ★ B247 (2026-11-12, "Into the game now" / "Fair renders first" / "Build it now"): THE DRAWING HALF OF B246's STRUCTURE INTERIM
    IS THE DEFAULT (the basement drawn as one rock, no bed at a fixed radius; no new data); THE GROUND HALF on the bench until same-pose
    renders and the faint lines' cause; THE FAR SHARES BUILT (B178 Q5: the shard's pyramid on an existing bulk arm, no default paint).
    ★ B248 (2026-11-12, three "(Recommended)"): the ground half rendered at fixed poses is PLAINER than today's — TODAY'S GROUND STAYS
    (the ledges' cure is the world move's column); its faint lines are THE CAP-ROCK BENCH (B202's retirement never built) — RETIRED
    WITH GENERATOR 30; the frozen references re-frozen at the next picture gate; the cell pass's veneer beds until the volume step.
    ★ B249 (2026-11-13, "Accept all five"): S0's faults CURED on the bench (law 4's stale ledger and its missing sea-level bound; the
    cover ≤ 9.8 km, land 29.3 %) — THE PACKAGE IS A FORMATION (setting as fields), the SL6 size stands, the systems interfinger
    (S2/S4), render stands that hold cover, law 4's cures into S1 after the graded front; the copy's control digest fails at HEAD too.
    ★ B250 (2026-11-13, two "(Recommended)"): the graded front's topset REFUSED — rock reaches the sea without water (a full closed
    body passes its rock over a saddle its evaporating water never crosses); A CLOSED BODY'S ROCK GOES ONLY WHERE ITS WATER GOES
    (bench), then the graded front again, then LAW 4 WITH THE STORM WAVES; the copy's control cured (the lakes' record).
    ★ B251 (2026-11-13, "Basin integration (Recommended)"): B250's keeping walk REFUSED (kept rock stacked into columns hundreds of km
    tall) — A CLOSED BODY FILLED TO ITS SPILL PASSES ITS WATER WITH ITS ROCK (basin integration), benched in the copy, then the front.
    ★★ B252 (2026-11-14, "Please continue with initial plan. I afraid the more deviations from it will hurt more"): told the laws are
    months from done at this pace (the world move's S1–S6 ~5–8 weeks by its design, then B215's queue) and the game's systems
    (P5–P11) not begun, with a recommendation to park generator 30 — THE PLAN STANDS: the graded front's verdict → law 4 with the
    storm waves → S1–S6 → the world move and its window look → B215's order; no re-ordering proposed without a measured cause.
    ★ B253 (2026-11-15, "Commit please. Fix the issues we found, then proceed with the agreed plan. For any calculations use
    all cores / gpu resources please"): ONE COMMIT (`0ebbb6b`); THE ISSUES THE PLAYER'S VIEWS FOUND FIXED FIRST (D-TERRAIN-20's
    drawing defects and the low land drawn as hills), renders before/after at the same poses; the plan's own steps (plants,
    rocks, the rock column) keep B252's order; THEN B252's ORDER; EVERY CALCULATION ON ALL CORES (the graded front's run used
    ~2 of 10; `VD_BENCH_TIMES` now sums each stage's wall time to find the single-threaded steps; the solves are CPU code).
    ★ B254 (2026-11-15): THE FUTURE SPACEPORT'S SITE — the valley between two mountains on the home planet, lat −18.860°,
    lon −93.150° (`docs/design/owner_places.md`); read again on the moved world before anything is placed.
    ★ B255 (2026-11-16, "we need all to be cured, but clouds - it's a separate topic … Maybe right after we move all to the
    world"): EVERY TERRAIN FIX CURED BEFORE THE PLAN GOES ON (the fill's two faults and the owner's look at the plains, the
    lake's walls, the blotches' layout, the horizon's blocks; renders before/after); THE CLOUDS' COST A SEPARATE TOPIC, taken
    up right after the world move.
    ★ B256 (2026-11-16, "I think we can apply it to the world if all cured. What after that?"): THE CURES APPLIED ONCE ALL ARE
    CURED (the drawing's cures the defaults — the river's share, option (a)'s slope rock by the soil law through the far rungs,
    the lake's cure —, their switches kept as controls; the alluvial fill joins the world move); THEN B252's ORDER (S1–S6,
    the window look), the clouds' cost right after the move (B255), then B215's order.
    ★ B257 (2026-11-16, "Please commit. Then do the proper blending to remove all defects and artifacts"): ONE COMMIT
    (`7b160ae`); THE PROPER BLENDING — a rung's boundary closed exactly (the finer surface onto the coarser at their shared edge,
    any steepness), no skirt seen, no rung change seen; measured exactly first, then cured, renders before/after.
    ★ B258 (2026-11-16, "Commit and push everything! Then start the world move"): B257's cures (the skyline's reach — the lake's
    walls were a hole; the reconstruction's depth test at the same taps — the horizon's comb; option (a) the default) COMMITTED
    AND PUSHED; THE WORLD MOVE STARTS (S1–S6 by the outcrop design, then the window look; the clouds' cost after it).
    ★ B259 (2026-11-18, "Looks good, proceed"): THE WORLD MOVE'S FIRST WORLD's LOOK GIVEN (every generator-30 law in the game's
    solve; the alluvial fill on the land's unfolded formations — the first rule drew a range as a sea arm with needles); S2 NEXT
    (ARTIFACT_VERSION 11: the column in the store, the digest and the tile's coded block; `structure::rock_at`; the client's
    parse); the young platform's "uncut" REGISTERED.
    ★ B260 (2026-11-18, "bench B238's plate boundaries now please and proceed with the plan"): B238 (G1–G5, no noise warp)
    BENCHED NOW in the solve copy beside S3, readings and renders before and after; it joins GENERATOR 30 at S6 if it passes
    (amends B238's "only if benched by S1"); S3 next, then S4–S6; one planet solve at a time.
    ★ B261 (2026-11-18, "Agree with your recommendations, let's proceed"): B238's four decisions — the belts stay on their own
    edge's ground (the plateau width registered); Sandwell's spacing on the full rate (MARKED); the trench arcs from Jarrard
    1986's 37 radii (MARKED interim); every convergent edge arcs; NEXT the kites' exits cured, then G1–G5 solved and rendered.
    ★ B262 (2026-11-18, "Perfect, report when you're done"): THE CONTACT RULE LEAVES THE GAME'S SOLVE (amends B231; a bench option;
    the formations under the 16 m solve's resolution benched first); the order: renders, the desert world, the plates' table's
    speed, S4, S5, S6 (gate on the owner's word), the clouds' cost, B215's order; report at the end.
    ★ B263 (2026-11-19, "Record in parts (Recommended)"): THE ROCK RECORD CROSSES IN PARTS — a deep basin's tile record passes
    the transport's 1 MiB message (1.84 MB home, 3.19 MB on G1–G5); `BulkMsg::ArtifactRecordPart` (disc 11, ≤ 512 KiB) carries
    EVERY tile's record after its rows, the head states `records`, PROTO_MINOR and the floor 45; the store keeps a big record in
    parts too; B260/B261's "S3" renders VOID (a stale cluster binary, the record world never stored).
    ★ B264 (2026-11-20, "Looks good, please commit. What's next?"): B238's G1–G5 JOIN GENERATOR 30 (the junctions' belt triangles
    registered with B261's plateau width); THE S3 + S4a LOOK GIVEN (each fine point's own rock, the rock drawn from the record);
    one local commit of B263–B264, no push.
    ★ B265 (2026-11-21, "Agree with your recommendations"): S4b PARKED (measured: no pixel reads past its texel's contacts) and
    S4c's units prototype OFF and parked (0.9 % of pixels at m1034, the soil hides the rock); NEXT S5, then S6.
    ★ B266 (2026-11-21, "Yes please, move the world now - I'd like to have the window look after the world is moved"): S6 NOW —
    generator 30 with G1–G5 shipped, the fill from the record, the cap-rock retired, S5's far rock; the home planet's first solve;
    THE WINDOW LOOK on the moved world, THEN the convergence gate; the advance calculation and the pins wait for the gate.
    ★ B267 (2026-11-21, "Look soon, advance during"): both fine levels pre-solved round the owner's stand; the advance runs during.
    ★ B268 (2026-11-22, "Sounds good. Can we please commit and proceed with the plan"): THE LOOK GIVEN ("I looked great"); the plan
    page's five steps; ONE LOCAL COMMIT; STEP 1 NOW — the convergence gate, then the advance on all cores, then the fixes.
    ★ B269 (2026-11-24, "let's not solve other planets for now, let's build all we have for the home planet" → "Keep far copies, go
    on"): the gate passed (35/35), the advance done (9.5 h, far copies); THE FAR PLANETS' SOLVES PARKED (`VD_WORLD_SOLVES=held`);
    the far copies stand (no whole-tile pre-solve); the home planet's remaining work next (the high views' pairs, S5c, Step 2).
    ★ B270 (2026-11-24, "I don't see the difference, so maybe let's cut the cost right away, but please make is configurable"): THE
    CLOUDS' SHORT MARCH TOWARD THE SUN OFF BY DEFAULT (the shadow map alone; ~13 ms under a deck), `VD_CLOUDS_SUN_MARCH=1` restores
    it; the first exact cut (no coverage, no cloud) halves a clear sky.
    ★ B271 (2026-11-24, "Commit. Then finish the 2 step please and report to me. Then we will switch to 3d"): one local commit; STEP 2
    FINISHED with the 2 × 2 checkerboard behind a switch (still pairs, fast flights, the report); then STEP 3.
    ★ B272 (2026-11-24, "Perfect"): THE CLOUDS' CHECKERBOARD ON BY DEFAULT (`VD_CLOUDS_CHECKER=0` off; a deck's clouds ~39 → ~12 ms at
    the 2 km pose); STEP 2 CLOSES; STEP 3 NEXT.
    ★ B273 (2026-11-24, "take all required textures from the NatureManufacture packs … super fast progression … don't run full set
    of tests … quality and ground rules should not be broken"): STEP 3 AT SPEED, the textures from the owner's NatureManufacture
    packs (gaps named to buy), targeted tests only, the laws and the look unbroken.
    ★ B274 (2026-11-24, "Yes: floor everywhere now"): THE FOREST FLOOR BY ITS LAWS THE DEFAULT, near and far (the litters, the moss
    under conifers in place of the leaf-green kinds); SL6 YES for its three far-shares planes; `VD_FOREST_FLOOR=0` the control.
    ★ B275 (2026-11-25, "Bench the creep law now"): the conifer stand's grey cones benched — Roering's creep in a bench copy of
    the 128 m solve (`fine::l1::Creep`), side views and renders before and after; the fine ground moves only on the owner's look.
    ★ B276 (2026-11-25, "Adopt at 16 m"): THE GREY CRESTS WERE THE 16 m LEVEL'S KNIFE-EDGES (43.6 % of its links over 35°); THE
    GAME'S 16 m SOLVE TAKES B253's CREEP BELOW THE CHANNEL HEAD AND THE READ-BACK (`refine::HILLSLOPE_GAME`, L2_VERSION 12; rounded
    hills, the mountains kept, their 63° needles gone); only the 16 m tiles move; `VD_BENCH_HILLSLOPE=off` the control.
    ★ B277 (2026-11-25, "Cure both now" / "Bare steep faces" / "Commit now"): THE 128 m WALLS CURED FIRST (0.9–1.5 km single-cell
    steps: the mountains' unsettled solve, the lakes' rounds at the second conifer stand), bench and side views, before Step 3b;
    THE SNOW HOLDS BY SNOWSLIDE'S EXPONENTIAL READING (`120·e^(−0.12θ)` m) with Helbig 2015's cover share; one local commit.
    ★ B278 (2026-11-25, "Bench more first" / "Make sure that we don't have the strait line of snow"): THE WALLS' LEAST-HEIGHT CURE
    BENCHED ON MORE TILES with side views before it enters the game; THE SNOW LAW AND THE LINE'S CURE (the sea share off the heights)
    STAY, THE LINE'S EDGE BY LAW (no straight band), researched then built, judged by renders.
    ★ B279 (2026-11-25, "Build it now" / "Direct beam, snow 0.7" / "Melt-season mean" / "Leave out for now"): THE 128 m ROUNDS ARE
    THE LEAST-HEIGHT STEADY STATE (no wall: every point at most its slope over every neighbour; FINE_VERSION 18; the advance again);
    THE SNOW LINE MOVES BY EACH SLOPE'S MELT-SEASON SUNLIGHT (Giesen & Oerlemans 2012, the direct beam, α 0.7) with Helbig's band.
    ★ B280 (2026-11-25, "Bench the gully snow" / "Commit now"): THE WALLS GONE IN THE GAME; SNOWSLIDE'S DOWN-SLOPE DEPOSIT (the
    snow a slope cannot hold laid down the drainage: the line dips down the gullies) BENCHED with renders, judged after the advance.
    ★ B281 (2026-11-25, "Build it, judge after advance"): SNOWSLIDE'S DOWN-SLOPE DEPOSIT COMPUTED PER TILE ON THE CLIENT (no new
    data; a deposit word in the detail map), judged on the far ranges once the advance gives them their 128 m ground.
    ★ B282 (2026-11-25, "Cure the grid lean first" / "Commit now"): THE GULLY SNOW ROUTED ON THE 16 m GROUND WHERE HELD (its
    outline the ground's own, not the 128 m grid's), then the look again; B281 committed.
    ★ B283 (2026-11-25, "Accept as it stands" / "Commit now"): THE GULLY SNOW ON THE 16 m GROUND ACCEPTED (Quinn's split, the
    held snow's surface, the extra over each place's residual); the 1 km sheet registered; judged again after the advance.
    ★ B284 (2026-11-25, "Let's buy first there" / "Research it beside 3b" / "Conifer trees"): STEP 3a's LAST SCANS BOUGHT ON
    CGAxis (Snow 6633, Rough Rock 83 32 with lichen, Dark Grey Rock With Moss 6109; no salt flat or lichen mat there); THE
    LICHEN's wet-day law researched beside; STEP 3b BEGINS WITH THE CONIFERS (one tree first, placed by the cover law).
    ★ B285 (2026-11-25, "Design the forest by law" / "Rain over evaporation" / "Commit now"): the fir's try in the game (a
    plantation, a 400 m edge, ~2× the frame); THE FOREST DESIGNED BY LAW WITH REVIEWS before more code (stand density and sizes,
    species by climate, the far form the trees' own fold, batched drawing with wind); LICHEN's wet share min(1, P/PET), LiBry's
    tables read first.
    ★ B286 (2026-11-26, the forest design's rulings): DENSITY "the most realistic" = a natural old-growth stand (the canopy
    tiles the cover share, smaller trees beneath by the size law, Reineke a ceiling reading); OUR OWN BATCHED PASS; R-15's far
    fold FROM THE SERVER FROM THE START; old growth now, snags now, the nearest size scaled exactly; T0 next.
    ★ B287 (2026-11-26, "Good, build the drawing" / "Commit now"): THE FOREST LAW'S LOOK GIVEN (T0's stand, T1a's placement,
    the pack's five firs at the law's heights); T1's DRAWING NEXT (our own batched pass, light through the canopy, the far fold,
    wind); one local commit.
    ★ B288 (2026-11-26, "make sure we have different types of trees"): T1 BRINGS THE KINDS BY LAW — pines for the pine stands,
    dwarf pines at the treeline, beeches for the broad-leaved forests, and a mix within a stand by LPJ-GUESS's establishment and
    shade tolerance (researched first).
    ★ B289 (2026-11-26, "Jungle - Tropical vegetation" bought / "Dry oak there" / "Commit now"): THE MIX IN THE GAME (spruce,
    fir, pine, beech by LPJ-GUESS's establishment and shade); the TROPICAL forests from the jungle pack, the WARM-TEMPERATE from
    the Coast pack's dry oak by an oak's own laws; one local commit.
    ★ B290 (2026-11-26, "Keep the dry oak for now" / "Commit now"): HOLM OAK BY LAW (LPJ-GUESS's Que_ile, 38.4 % of the stands)
    DRAWN WITH THE COAST PACK'S DRY OAK for now (thin poles from 30 m; a better evergreen oak a later look); one local commit.
    ★ B291 (2026-11-26, "is the distribution believable? … It should be very natural" → "I like both … some can be patchy, some
    don't. But the one that don't can't start immediately from the line. So patchy goes into a very concentrated forest"): THE
    FOREST'S EDGE BY EACH CELL'S OWN LAW (B241's field, the ground and the trees one field; later plants and rocks on it); both
    densities in their places; a closed forest never begins at a line — patches at the margin thicken into it.
    ★ B292 (2026-11-26, "Research a canopy-cover law"): the per-cell law thins the forests to a third (17.8 → 6.7 % of the land), gives
    open woodland near margins and the 16 m grid on flat land — A CANOPY-COVER LAW (tree cover from rain and soil water, open land
    → savanna → closed canopy, and its edges) RESEARCHED AT SOURCE FIRST, then benched against the same views; nothing default.
    ★ B293 (2026-11-26, "Trees where water allows"): the canopy study's combination benched — each place's canopy share (Cai's green
    share at its own air, its rain and the water it gathers), trees in grassland at that share (no fire: stated), the points re-tiled
    at each place's share; the trees' root zone (Wang-Erlandsson 2016) 6.7 → 9.7 % forest; renders at edge, core, grassland.
    ★ B294 (2026-11-26, "Split water trees/grass"): B293's canopy law read Cai's whole green share as crowns — closed forest on 51 %
    of the land, open land 0.4 % — WALTER'S TWO LAYERS researched and benched: the grasses the topsoil's water, the trees the
    deeper root zone (Jackson's profiles), each layer's cover from its own water.
    ★ B295 (2026-11-26, "Add seed-dispersal clumping"): Walter's two layers give closed forest 14.5 % / woodland 47 % / open 38 % of the
    land with no line, but an even density on flat land — THE TREES CLUMP BY THEIR SEED SHADOWS (a Thomas cluster process, Clark et
    al. 1999), the mean density kept; researched for its constants, benched as a switch, renders before/after.
    ★ B296 (2026-11-26, "Young trees round parents"): the seed shadows clump mildly (wind-seeded conifers), strongly (beech, oak), the
    closed forests even — THE UNDERSTOREY AND SAPLINGS GATHERED ROUND THE CANOPY TREES by the juveniles' measured clustering
    (Wiegand 2007, Barot 1999), the density kept; benched with renders.
    ★ B297 (2026-11-27, "Adopt and commit"): WALTER'S TWO LAYERS THE DEFAULT for the plants, the floor and the trees' share
    (`vd_client::ecotone::canopy_on`, the rock's placing of B256 kept; `VD_CANOPY=0` the control), the seed shadows and the young
    trees round their parents the default (`VD_TREE_CLUMP=0`); one local commit; then T1's drawing.
    ★ B298 (2026-11-27, "Roger that, please proceed" / "Commit, then T2"): THE TERRAIN'S RUNGS STAY; THE OBJECTS TAKE THREE BANDS
    (the packs' meshes near by their own switch points, a density handover, the canopy term in the ground's rungs far); T1
    (the tiles, the cascades' slices, the switch points, the bark's phase) committed; T2 NEXT (the handover and the canopy term).
    ★ B299 (2026-11-27, "Crown pattern next"): T2a–T2d committed (the canopy word, the crowns' bake, the ground's canopy term,
    the density handover); NEXT the law's own placed crowns splatted into the ground past the trees, then the near/far tone.
    ★ B300 (2026-11-27, "Commit; trees in window"): T2f committed (the law's own crowns past the meshes); NEXT the trees in the
    window's default view for the owner's flight; the cost and the near/far tone tuned from it.
    ★ B301 (2026-11-27, the descent: "canopies green from the orbit … no circles" / "just Color for far view is not good enough"):
    THE FAR FOREST FOLDS THE LAW'S STRUCTURE; CROWN OPACITY BY THE LEAF-AREA LAW (`1 − (1 − c)^{1/c}`; the meshes' foliage
    thickened by an inner copy); THE VERY TREES ONLY ("No, the very trees only": the placement ~10× faster, the real crowns
    farther, the mean past them — never statistical crowns); CROWN IMPOSTORS baked from the packs onto every crown; THE HOLM OAK
    DRAWN BY BEECH (no owned pack holds an evergreen oak).
    ★ B302 (2026-11-28, "Cure by law first" / "believable but yet performant … no seams … not earth specific" / "Adopt measured
    leaves"): THE FOREST FROM ORBIT BY ITS LAWS (olive measured: the sunlit litter in the gaps and the crowns' red); THE FAR RING
    SEAMLESS BY THE PIXEL (its levels, the clumps faded by the pixel's short side, 7–8 km by distance); THE MEASURED LEAVES (broad
    leaves by PROSPECT-5 at ANGERS' mean, conifers by measured Norway spruce needles, transmittance by band; amends B220 for them).
    ★ B303 (2026-11-28, "Keep it, cure seams next"): THE LIGHT PASS APPLIES THE SURFACE'S OWN SUNLIT SHARE WITHOUT THE SHADOW MAPS
    (the far forest lit by its own law from high up; the term's colour by its parts' light); NEXT the far ring's fill edge and the
    pink node blocks (the canopy word nought), then the remaining olive.
    ★ B304 (2026-11-28, "Commit, then forest wind"): one local commit (`b8d5627e`); NEXT T3 THE WIND (each tree's first bending
    mode under the climate's wind, Moore & Maguire 2004 at source; the leaves by the packs' weights), then T4.
    ★ B305 (2026-11-28, "The motion of the whole tree is ok, but leaves are too fast and bad" → "Good, commit"): T3 THE WIND IN
    THE TREES BUILT (Moore & Maguire's first mode, the crown's drag with streamlining, Davenport's gusts, the season's wind at the
    crowns by Raupach's profile; no pack's wind weights read — one rule for every tree); THE CARDS MOVE WITH THEIR BRANCH (one
    smooth phase a branch at the stem's frequency × 1.3, Spatz 2007; a leaf's flutter waits for a pivot per leaf); one local
    commit; NEXT T4.
    ★ B306 (2026-11-28, "Commit, then far crowns' tone"): THE TROPICAL FOREST DRAWN — LPJ-GUESS `global.ins`' TrBE/TrIBE as the
    law's `TropicalEvergreen`/`TropicalPioneer` (≥ 15.5 °C), the owner's Jungle pack's thirteen trees (`nm/trees/glb5` the
    default), the trees on the dry share of the finest water held; one local commit; NEXT the far crowns' tone, then T4's rest.
    ★ B307 (2026-11-28, "Accept, tropical stems next"): THE HOME PLANET'S TROPICS ARE SAVANNA BY ITS CLIMATE (527 mm rain against 901
    demand; the wettest tropical stands −336 mm: the trees' deep water nil, 6–9 % canopy); NEXT the tropical stand structure (the
    trees beneath by published tropical mortality and growth in place of Fraver's boreal), then the far crowns' tone, then T4's rest.
    ★ B308 (2026-11-28, "Adopt, commit, far crowns next"): THE TROPICAL STEMS BY THE SAVANNA WOODLANDS' DEMOGRAPHY (`Zone::demography`:
    2.0 %/yr ÷ 0.17 cm/yr, k 0.118 — miombo's stems and basal area met); one local commit; NEXT the far crowns' tone, then T4's rest.
    ★ B309 (2026-11-29, "Far crowns still bad … no trunk … no leaves" → "Real trees farther only" → "Adopt, 3 px cull, commit"): THE
    TREES WHOSE CROWNS STAND ALONE (`(1 − c)⁴`, the Boolean crown field) DRAWN AS THEMSELVES TO THE PATTERN'S REACH (2.5 km), the pattern
    for merged crowns only; the far shadows walked through the crown layer cell by cell; savanna GPU ~40 → 59 ms; NEXT T4's rest.
    ★ B310 (2026-11-29, "Move on to grass and vegetation"): T4's REST REGISTERED (snow on the crowns waits for WP5's lying snow; the
    dwarf pines' shrub layer; the saplings' law; a dead beech asset); STEP 3's last part NEXT — grass and ground vegetation by law.
    ★ B311 (2026-11-29, the grass design rev 2 and bevy_grass's study: "Only if it will be useful … fully believable … also for the
    far view … different types of grass and vegetation are blended, and there is no strict line"; "Cards too"; "To 3 px"): THE
    MACHINERY BY USEFULNESS (bevy_grass's pieces in our pass, amends B178 Q6), THE KINDS BLENDED, NO STRICT LINE; the cards drawn;
    the clumps to 3 px; the wind ALFALFA (Py 2006, Dupont 2010), herbs under trees AFTER A LIGHT LAW IS RESEARCHED; the savanna
    grass's purchase "too expensive" — THE TECHNICAL BASE FIRST WITH THE OWNED PACKS, named species (Maxtree's C3/C4) bought later.
    ★ B312 (2026-11-29, "12 px now, bake next"): THE GRASS'S FOLD WORKS (the clumps' keep and level on the GPU per frame, the ground's
    sixth material word, the fold `q/g·(1 − (1 − g)^((1 − k)/μ))`: no line); CLUMPS TO 12 PX (+14 ms at the savanna; 3 px +53, 6 px
    +31; amends B311); NEXT THE GRASS TERM'S BAKE (the far grass's tone by view and sun from the clumps' own look).
    ★ B313 (2026-11-29, "Both"): the Cycles bake left the far grass ~10 % brighter than the clumps — THE BLADES TRANSLUCENT BY LAW
    (B302's measured leaf transmittance) THEN THE BAKE IN OUR OWN ENGINE (the far grass the clumps' fold as drawn, B227).
    ★ B314 (2026-11-29, "Measure in the game"): the engine-rule bake left the far grass ~25 % darker and browner — THE FAR GRASS THE
    CLUMPS' FOLD AS THE GAME DRAWS THEM (the drawn ratio, clumps over term alone, by view zenith and the sun's side and height);
    measured at the savanna (sun behind 1.4–2.0, facing 0.3–0.5), the sward matte, the far rungs folded — "Commit, then season
    colours": one local commit; NEXT the green/straw season by law, then the wind's travelling gusts, then the flicker gate.
    ★ B315 (2026-11-29, "Commit, then the wind"): THE GRASS'S SEASONS BY LAW (LPJ-GUESS's warmth and soil-water phenology at each
    place; out of season the measured dry grass, USGS GDS480 + NPV over GDS91, on the clumps and the far ground alike); one local
    commit; NEXT the grass's travelling gusts (alfalfa), then the flicker gate and more sun heights for the fold.
    ★ B316 (2026-11-29, "Adopt, commit, flicker next"): THE HONAMI — one gust field carried downwind by its f64 drift at 1.4 U_h
    (Dupont 2010), passing at alfalfa's 1.05 Hz (Py 2006), two octave bands round λ/3.24 (the noise measured), the bend turning
    the blades' light; the grass's own wind by FAO-56 (d ⅔h, z_om 0.123h); +3.6 ms GPU; one local commit; NEXT the flicker gate.
    ★ B317 (2026-11-29, "Keep today's, move on"): THE GRASS'S STILL FLICKER MEASURED — today's 0.5 cut 99.30 % within a level a
    frame; hashed alpha worse (98.98 %), turned each frame far worse (95.3 %), shadows no part, one mip coarser 99.57 % but softer;
    TODAY'S CUT KEPT, the specks registered as the reconstruction's own; `examples/still_eye.rs`; NEXT the fold's sun heights.
    ★ B318 (2026-11-30, "Commit, then the shrubs"): THE FAR GRASS'S FOLD HOLDS AT A LOW SUN (a 10–13° savanna stand reads 0.91–1.06
    of the clumps with the 24° table applied; no sun-height axis; the high sun unmeasured, registered); one local commit; NEXT the
    tundra and alpine shrubs and the dwarf pines by law (CAVM, G3), then the herbs under trees.
    ★ B319 (2026-11-30, four answers): THE SHRUBS ABOVE THE TREELINE — WHERE by BIOME4's tundra rule at each cell's air, WHICH by its
    GDD0 classes; THE CANOPY LAW'S WOODY COVER CONTINUES as shrubs (no line); CAVM's heights + the snow bound (interim); willows on wet
    ground, dwarf pines on the drained; the shrubs under 40 cm as meshes — searched and priced, bought on the owner's word.
    ★ B320 (2026-11-30, "Research where the bound applies"): the law drew almost no shrub on the home planet (tropical alpine with no
    snowpack; thin snow under mild winters capping them at 0.10–0.17 m) — researched first.
    ★ B321 (2026-11-30, "Frozen-season test" / "Yes, the páramo zonation" / "Fix the far band, keep the law's cover"): THE SNOW BOUND
    ONLY WHERE A SEASON FREEZES (Scott 1993's 27 % snow water); WHERE NONE FREEZES THE PÁRAMO'S ZONATION by the mean annual air (a
    named Andean calibration); the shrubs in the ground's canopy share.
    ★ B322 (2026-11-30, "Adopt, commit, then the fold"): THE SHRUBS' OWN BAND (meshes thinned to their 3 px, the ground's term the
    rest in their own crown kind; out of the rasters and far tiles); glb6 the default library; one local commit; NEXT their fold.
    ★ B323 (2026-11-30, "Commit, then herbs under trees"): THE SHRUBS' FOLD MEASURED IN THE GAME (meshes over the term 1.9–2.4 from
    above, 0.5–1.0 at a graze; `glb6/shrub_fold.txt` on the shrub term); one local commit; NEXT the herbs under the trees.
    ★ B324 (2026-11-30, "Bench both at a forest edge" / "Grass clumps + Forest pack ferns"): the herbs under the crowns by the light
    they pass (`herb_floor`: the floor's herbs to their `T_c`, the litter where they leave it), Cai's and LPJ-GUESS's constants rendered.
    ★ B325 (2026-11-30, "The last one … is way more believable, let's go for it"): LPJ-GUESS's FLOOR LIGHT THE DEFAULT (4.6 mol of
    photons a day, weighted by each season's light; `VD_HERB_LIGHT=off|cai`); THE FERNS THE SHADE GUILD (the grass to Ellenberg L6's
    20 %, the ferns the rest; `nm/grass/glb4`).
    ★ B326 (2026-11-30, "Commit, then rocks by law" / "Default on"): THE GRASS AND THE FERNS DRAWN BY DEFAULT (glb4 beside the ground
    library; `VD_GRASS=off`); one local commit; NEXT STEP 3's ROCKS by law (boulders, scree, talus; sources first, then a bench).
    ★ B327 (2026-11-30, "Bench both side by side" / "Verdian's, nearest kind"): THE ROCKS WHERE ROCK IS benched now (the bare share's
    joint blocks, the talus by Jaboyedoff's runout, the channels' lag by Lamb's competence; none on soil); THE BREAKDOWN LAW researched
    beside, benched beside it; the sizes Verdian's Weibull at each kind's measured spacing (nearest kind, marked).
    ★ B328 (2026-11-30, "Keep this, colours + channels"): THE ROCKS WHERE ROCK IS THE DEFAULT (`nm/rocks/glb1`; `VD_ROCKS=off`); the
    shrubs' rows (the owner's "growing in rows?") CURED as a Poisson field (`forest::shrubs_in`); NEXT the rocks' law colours and the
    channels' boulders; the supply–breakdown form registered.
    ★ B329 (2026-12-01, "Commit, then channels"): THE ROWS' REAL CAUSE — the objects stood on the ground read's per-cell staircase
    (`drawn_field_m`, one height a rung-0 cell); NOW every tree, shrub, grass clump and rock on `drawn_between_m` (the cells blended as
    the mesh draws them); the rocks at their kinds' law colours; NEXT the channels' boulders.
    ★ B330 (2026-12-01, "Commit, then Step 4"): THE CHANNELS' BOULDERS BUILT (Lamb's competence on each cell's channel share; steep
    channels colluvial, keep all); STEP 3 CLOSES; NEXT STEP 4 — the water's own volume (B99 step 4, with the waves' height).
    ★ B331 (2026-12-01, "V1 → V2 → V3 → V4"): THE WATER'S OWN VOLUME by slices — V1 its own surface near the eye (W18 amended there),
    V2 the waves' height, V3 being in the water, V4 the rivers at every level; V5 on the game track (`water_volume_slices.md`).
    CORRECTED: V1 (the top) and V2 (S5) were already built (on since B158) — V3 next, then the crest light, then V4's narrow rivers.
    ★ B332 (2026-12-01, "Sea particles by law"): V3 BUILT (the floor under the water near the eye, the medium in the sky pass, Snell's
    window); pure water too dark under it — THE SEA'S PARTICLES BY CASE 1 OCEAN OPTICS (Morel & Maritorena 2001, chlorophyll a named
    Earth calibration), one water for both sides (amends B109), researched and benched, pairs from above and below first.
    ★ B333 (2026-12-01, "Keep Case 1" / "Both, by law"): CASE 1 KEPT; THE EYE'S ADAPTATION (the camera's exposure by a published law)
    AND THE SEA FLOOR'S SEDIMENT BY LAW, researched first, renders before and after.
    ★ B334 (2026-12-01, every recommendation): THE EYE ADAPTS TO THE WHOLE VIEW (Ward/Ferwerda threshold mapping on the game's eye law,
    Crumey/Blackwell; the camera meter's d₀ keeps daylight; our own pass, pre-exposure); NIGHT BY THAT ONE LAW; THE SEA FLOOR BY
    GEORGE & HILL's MUD LINE (read at source, else the 12-hour wind), the submerged sand's colour researched first; adaptation first.
    ★ B335 (2026-12-01, "Keep on, commit" / "Proceed"): THE EYE'S ADAPTATION ON BY DEFAULT (`VD_EYE_ADAPT=0` off); committed with V3
    and the Case 1 water; THE SEA FLOOR'S SEDIMENT NOW (sand over George & Hill's mean-wave mud line, mud under, carbonate, rock).
    ★ B336 (2026-12-01, "Keep, commit, then V4"): THE SEA FLOOR KEPT (`vd_client::sea_floor`; the window's library `built32`);
    NEXT V4 — the narrower rivers' depth, floor and glint.
    ★ B337 (2026-12-01, "Are rivers just Color now? We will need to implement proper rivers - with the currents and streams, proper
    shaders, depth, shores" → "Commit V4, then design rivers"): V4 (depth, wet bed, the water's coat) KEPT AS A RIVER'S FAR FORM and
    committed with the IO threads' stack cure; PROPER RIVERS DESIGNED NEXT with reviews (the network to the client, SL6 measured;
    the river's surface with the current by law; R.A.M 3's textures as the look, its techniques ported with laws for its knobs).
    ★ B338 (2026-12-01, the rivers' design revision 2's four answers): BENCH ALL, THEN THE WORLD MOVES ONCE (R0 on the stored world:
    the runoff discharge, the resistance by the bed's state, the dimensionless width, gradually varied flow, the stage, perennial water,
    the rivers' own water, fresh water's foam; renders for the owner's look; then both fine levels move once); SL6 YES for THE RIVER
    LIST with R0's honest size; THE CHANNEL KERNEL on both hosts — and streams under 2 m drawn with their depth near the eye ("should
    look like believable small water stream"); OUR RIPPLES, R.A.M FOAM ONLY (overrides B107 item 4 for foam).
    ★ B339 (2026-12-01, "Bankfull from the seasons"): the game's width/depth coefficients found UNSOURCED (Leopold & Maddock state none);
    the formative discharge the climate record's wettest season's runoff (a stated rule); the channel by Li et al. 2015 (sand to gravel,
    gravity explicit); the stage and current by the bed state's resistance law; a grain law in the generator — R0's bench first.
    ★ B340 (2026-12-02, "Parker 2007, sand form by bed"): Li 2015 REFUTED on the bench (93–100 % of the links under its data bound;
    4–13 m deep channels for 0.06 m³/s); THE CHANNEL BY PARKER et al. 2007 on gravel, Parker's sand relations where the grain law says
    sand (amends B339); channels under the data's bound marked extrapolated.
    ★ B341 (2026-12-02, "Build toward pictures"): R0's chain benched (runoff, seasons, Parker + Lamb & Venditti, resistance, gradually
    varied flow, perennial water); NOW the fast solver and the solve's channel head, then both fine levels move once with the river list,
    then R1 (the list crosses), R2 (the channel kernel, every river on the water's surface, small streams in the relief; renders), R3.
    ★ B342 (2026-12-02, four "(Recommended)"): the flat "rivers" were lake floors (no channel under standing water now; the slope
    measured, never floored); THE BACKWATER REACHES (delta tops, a trunk before its lake) RESEARCHED AT SOURCE, THEN BENCHED; THE FINE
    BEDS BY DUNNE & JEROLMACK 2020's THRESHOLD CHANNEL where the bank is stronger than the bed, the bank 8 Pa a NAMED Earth calibration;
    THE RIVER LIST'S HONEST SIZE ACCEPTED (30–45 KB a 16 m tile, +7–21 %; SL6 as measured); one local commit.
    ★ B343 (2026-12-02, two "(Recommended)"): the threshold law BENCHED AND DROPPED (91 % of the savanna's links slots: its depth the
    slope's alone, most streams under its data) — PARKER'S BED-LIMITED CHANNEL + THE BACKWATER HOLD (a reach beside standing water keeps
    its upstream reach's channel; a rim river's own reach the coarser level's link); the last absurd trunk sits on the 8 km world's
    DEAD-FLAT FILLED PLAINS (B114's registered deposit defect) — THE DEPOSIT AT ITS RIVERS' TRANSPORT SLOPE (Paola 1992; Parker)
    RESEARCHED AND BENCHED in a copy of the 8 km solve with pictures, joining the rivers' world move as a generator change if it passes.
    ★ B344 (2026-12-02, "Register, go on" / "Fix all three first"): B343's two 8 km candidates benched and NOT adopted (the lake pass −3 %,
    the overfill +8 % flat links; the level runs are the WALK's lake fill) — TODAY'S 8 km WORLD STAYS, the flats a registered interim, the
    walk's own fill a later generator item; R2's renders (the creeks' water never drawn: CURED) found three defects — THE PLANTS OUT OF A
    RIVER'S WATER, THE NARROW WATER'S LOOK, THE SURFACE LEVEL ACROSS ITS SECTION — cured before the world move, the stands again.
    ★ B345 (2026-12-02, "R3's current surface first"): B344's cures rendered (the walker's creek shows, the gully's creek level); the narrow
    water calm and grey (the sheet's own shallow water, the wind's spectrum) — THE RIVER'S SURFACE BY ITS CURRENT (R3: the free surface of
    shallow turbulent flow by the flow's speed, depth and bed, from the river list's facts) researched at source and built, the stands
    again, THEN the world move.
    ★ B346 (2026-12-02, "Waves now, reflections priced"): R3's research (`rivers_sources.md` pass 6) — slow shallow water flat by law (under
    c_min 0.23 m/s), faster water's STANDING WAVES by Dolcetti 2022 eq. 8 (g, γ explicit), their height a named gravel-flume steepness
    (k0σ 0.0175; no law exists) — BUILT for the river water, the stands rendered; the calm water's reflection of banks and trees PRICED.
    ★ B347 (2026-12-02, "Keep waves, price reflections" / "Commit now"): R3's stationary waves KEPT as built (Dolcetti 2022 eq. 8, fixed to
    the bed; at the gravel steepness 0.0175 they do not show — no paper measures their height in space, registered); NEXT the calm water's
    reflection of the banks and trees PRICED (cost and pairs); one local commit, no push.
    ★ B348 (2026-12-03, "Build it, rivers first"): the calm water's reflection mirrors the banks (a ray by the level surface, the roughness a
    blur; `VD_WATER_SSR=1`, a vendored transmissive-pass viewport patch); SHELTERED WATER'S ROUGHNESS BY ITS LAWS on the narrower rivers —
    the wind-wave onset (Donelan & Pierson 1987, the body's g, γ, ρ, ν), the canopy's wind (Harman & Finnigan 2007), the bank's calm lee
    (Markfort 2012), no 0.003 floor there; the sea and lakes keep today's rule; then pairs and the frame cost.
    ★ B349 (2026-12-03, "Commit, refine reflection"): the sheltered water's law IN (`vd_client::shelter`; R3's river word on the top's sheet);
    one local commit; NEXT the reflection refined (hits through vegetation, accumulation) and its frame cost read in the window.
    ★ B350 (2026-12-03, "On by default, commit"): THE CALM WATER'S REFLECTION ON BY DEFAULT for all water (jittered march and blur, ~+1.5 ms
    at the creek in the capture's frames; `VD_WATER_SSR=0` off); one local commit; NEXT THE WORLD MOVE with the river list.
    ★ B351 (2026-12-03, "Cure it first" / "Yes, drop them"): the moved world's stands rendered (the savanna's trunk took another course on its
    flat; lawful); THE FAR RIVER BAND (a narrow river's water near the eye, an ochre strip farther: W16) CURED FIRST by law with pairs; THEN the
    old tiles dropped (`store_prune`) and the precompute on all cores, alone.
    ★ B352 (2026-12-03, "Accept, commit, precompute"): THE FAR RIVER BAND WAS THE REFLECTION (every surface its rising ray passed behind within
    2 m + 2 % of the distance a hit); A HIT ONLY WHERE THE RAY CROSSES A DRAWN SURFACE between two steps; committed; the old tiles dropped and the
    precompute on all cores, alone, overnight; the owner's window look after.
    ★ B353 (2026-12-03, "Profile and speed up first"): the precompute under the rivers' laws ~8× slower (~48 s a 128 m tile against ~6 s; ~3 days)
    — STOPPED (its tiles kept); the law's 128 m solve profiled and made faster WITH THE SAME BYTES; then the precompute again.
    ★ B354 (2026-12-03, "Cure convergence + faster numerics"): the 128 m rounds run to their 180-round bound unsettled (October: 78–132);
    their convergence cured by law and the law's bisections (bed, stage) solved faster with the same physics; one fine version; pairs; precompute.
    ★ B355 (2026-12-04, "Accept, commit, precompute" / "After the precompute"): FINE_VERSION 21 ACCEPTED (the contact rule's settled rounds —
    the savanna's layered hills lower, the plain ~5 m higher, the rivers on new courses, the gully's form kept — and each channel's own carve
    reach, the cure of a 2½-hour hang on a 2 km silt trunk); one local commit, then the precompute alone; the red reflection after it.
    ★ B356 (2026-12-04, "we continue to develop and check results on the bench, then move the world once in a while … we should think
    about optimising the world solve, as the game will not be really playable when we need 2 days to solve one planet"): THE PRECOMPUTE
    STOPPED (version 21's tiles kept); development on the bench and the stands' stored tiles; THE WORLD MOVES ONLY ONCE IN A WHILE on the
    owner's word; THE WORLD SOLVE'S SPEED — the cuts that keep the bytes benched first, then every level's cost measured, a playable
    target and the options priced for the owner; then the red reflection, the clouds' cost, B215's order.
    ★ B357 (2026-12-04, "All four, one move" / "Reflection first"): THE WORLD SOLVE'S SPEED (`docs/investigation/2026-12-04/
    world_solve_speed.md`: a land tile's rounds 44 %, the rivers' laws 39 %, the domain 13 %, every point solved 2.25×) — (A) the hold
    solved properly, (B) the rivers' roots by Newton from warm starts, (C) 3×3-tile solve blocks, (D) the coarse start by the settle
    law, ~3× a planet, ONE fine version with pairs; THE RED REFLECTION FIRST, then the speed, then the clouds' cost, then B215's order.
    ★ B358 (2026-12-04, "Agree with your recommendation, but please note that we will come back to that question, we will need to have
    very fast solve of the world"): B + D ARE THE MOVE'S SPEED (a land tile 1.5×; A a quality change, C a loss on mountains — study §6);
    FINE_VERSION 22 with pairs on the stands, the precompute on the owner's word; then the clouds' cost, B215's order; ★ A VERY FAST
    WORLD SOLVE IS OWED and will be taken up again (D-SOLVE-SPEED).
    ★ B361 (2026-12-06, "Research first" / "Textured far canopy"): the far trees drawn on the GPU (impostors to 8 km, a compute cull
    with last frame's depth pyramid); the soil law marks the glacier range's slopes bare rock while the canopy law stands a forest on
    them (the trees never read the bare share) — THE ROCK FOREST'S LAW RESEARCHED AND BENCHED WITH RENDERS FIRST (the trees stay on
    the rock meanwhile); THEN THE FAR CANOPY TEXTURED as the trees' own fold, its tone measured against the impostors.
    ★ B362 (2026-12-07, "16 m soil law decides"): the rock-forest bench changed nothing at the glacier (its trees in Walter's wet
    regime, their 16 m soil whole); the bare drawing was the 8 km node's step (E/P₀ = 2 at Tennessee's 77 m/Myr) against the 16 m
    law's Oregon 268 m/Myr — WHEREVER THE 16 m LEVEL IS HELD ITS STEADY-SOIL LAW DRAWS THE BARE ROCK, the node's step only where no
    fine level exists; ground and trees read one soil; renders.
    ★ B363 (2026-12-07, "Keep, cure both"): ONE SOIL STAYS THE DEFAULT; the outcrops drawn as the law's own coherent rock (each bare
    spot a crisp shape by the 16 m law's soil potential, `ecotone::FINE_LINE_FLAG`), the bare soil's look and plant cover read (the
    brown ridge MEASURED not bare: shrubs over the dormant season's straw floor); renders before and after at the same poses.
    ★ B364 (2026-12-07, "Ring to ~18 km"): THE FAR RING OF THE LAW'S OWN TREES REACHES 18 km (their 8 m clumps and gaps where the
    pixel still resolves them), past the pictures' 8 km a far tile's raster alone; renders before and after.
    ★ B365 (2026-12-07, "Measured shade"): the far pictures twinkle at a still eye (sub-pixel under the 18 jitter phases) —
    THE NEAR PICTURES' DARKENING UNDER THEIR REAL SHADOWS MEASURED IN THE GAME (view zenith, sun side) and applied to the far
    pictures past the shadow maps' reach, THEN NO PICTURE UNDER ~6 PIXELS; then the flights judged.
    ★ B366 (2026-12-07, "Find the cause first"): B365's shadows measured ≤ 3–4 %; at equal exposure (the eye's adaptation off) the
    far pictures read the term's 1.2–1.4× against ~1.0 near — THE GAP'S CAUSE BENCHED FIRST (pixel size, the reconstruction, the
    floor between small pictures, meshes as the truth), the wrong side cured by law, then no picture under ~6 px.
    ★ B367 (2026-12-07, "Crowns' own shade"): the pictures and the far meshes lit by their up-facing foliage normals alone take 2–4.5×
    the crowns' table's Cycles light — EACH TREE'S STAR LIGHT SCALED BY ITS BAKE'S OWN SHADE (kind's Cycles E over the variant's
    unshadowed light, view × star), far pictures whole, meshes and near pictures past the fine cascades (~200–900 m); then 6 px.
    ★ B368 (2026-12-08, "Drop folds, fix near" / "Research the recovery"): the approach's colour change was the grass's and shrubs' folds
    (0.3–2.4 by the view, over the whole pixel — the snow cream) — THE FOLDS DROPPED, the far grass and shrubs by their bakes' own light,
    the near shrub meshes and grass clumps take their own shade (the willows' normals rebuilt), the handovers measured; the end-of-flight
    light-up is the eye's adaptation — ITS RECOVERY WHEN THE LIGHT FALLS researched and benched before any change.
    ★ B369 (2026-12-08, "Research τ₂, then adopt" / "Bench the cause first"): the eye's two loops (Snippe, Poot & van Hateren 2000)
    halve the ridge's light-up but their slow loop's τ₂ has no published value — READ AT SOURCE (Reeves 1998, Hayhoe 1992) BEFORE
    ADOPTION, a bench switch until then; THE SHRUBS' TERM against their meshes on foot (from above 1.6–1.8×, facing the star 1.2–1.3×)
    BENCHED FOR ITS CAUSE (floor, seen gaps, light through the leaves), cured by law, renders.
    ★ B370 (2026-12-08, "Opacity by the law's shape" / "Adopt 28 s, marked"): the shrubs' term over-shaded its floor and over-covered
    at a graze because it read the pack's native crown shape while the law draws flat crowns (0.7 × 2.26 m) — THE TERM'S CROWN OPACITY BY
    VIEW AND STAR ANGLE FROM THE LAW'S OWN CROWN (every kind; the bake's top-view opacity and light kept); THE EYE'S TWO LOOPS THE DEFAULT,
    τ₂ RINNER & GEGENFURTNER 2000's 28 s (MARKED a chromatic calibration); pairs (the plateau; the ridge and a dive).
    ★ B371 (2026-12-08, the films: "Proceed with fixes", "Keep the blend", "Build it, then pairs", "Design and price it"): THE
    VANISHING FOREST CURED (the tree batches prepared before the queue: a regrouped tile drew no frame without its trees); THE CROWNS'
    TWO KINDS BY THE NODES' WEIGHTS the default; THE 128 m LEVEL'S CANOPY WITH ITS OWN RUN-ON built, then pairs (the descent's 3–5 km
    pop, RMS 0.117 → 0.051 benched); THE FAR SNOW'S HEIGHT PLANE designed and priced before any build.
    ★ B372 (2026-12-09, the descent's colours by distance: "Fold by law" / "Canopy stands in"): ONE BARE-ROCK LAW AT EVERY LEVEL —
    the 16 m soil law's fold wherever its tile is not held (the client's texels and the server's far shares; benched against held
    tiles, renders by distance); the node's step retires as the drawing's bare share; WHEREVER A PLACE'S TREES ARE NOT BUILT YET the
    ground draws its canopy term whole until they come (a loading film before and after).
    ★ B373 (2026-12-09, "Erosion-rate law" / "Only when complete"): the 16 m soil law finds ~no rock (0–1.6 % on six stands: the crest
    curvature that carries the loss is under a 16 m cell) — ONE ROCK LAW AT EVERY LEVEL: bare where the rock's lowering passes Oregon's
    P₀ (the soil law's `D ≥ (ρr/ρs)·P₀`) or the slope S_c, the rate at the finest level held, trees only on its soil (amends B362); A FINER PIECE ONLY WHEN ITS
    WORDS ARE COMPLETE (no today's paint over a complete parent); bench maps and renders, a loading film before and after.
    ★ B374 (2026-12-09, "Production by climate"): with one Oregon P₀ the rate law turns the forested glacier valley (0.5–2.9 mm/yr) to
    rock — THE SOIL'S PRODUCTION BY THE PUBLISHED LAW OF EACH PLACE'S CLIMATE (warmth, rain; Larsen et al. 2014's line of work),
    researched at source, then the six stands benched with maps and renders (amends B373's line).
    ★ B375 (2026-12-09, "Landslide form"): no published bare share by `E/P₀` (Neely 2019's slope ramp gives none under tan 35°) — THE
    BARE SHARE `1 − exp(−k·max(0, E/P₀ − 1))`, a DERIVED law MARKED (`k = (ρs/ρr)·h_c/d` ≈ 0.07, the San Gabriels' fit 0.068), `P₀` by
    B374's climate, one law at every level.
    ★ B376 (2026-12-09, "Yes, finish it"): the landslides' rock (B375) with the climate's production (B374) THE DEFAULT AT EVERY LEVEL
    on both hosts (the generator's node law, the far shares refolded), placed by the ground's own fields, trees on its soil; the memory
    cost cured; patches smoothed; the stand and the descent rendered again.
    ★ B377 (2026-12-09, "Server folds the run-on"): the landing cured (the eye's column first); the descent's stair-steps are the coarse
    rungs' canopy read from the 128 m far copies' heights alone (half the forest) — THE PLANET'S SHARD FOLDS THE RUN-ON INTO THE FAR COPIES
    (SL6 YES, a new plane: eight run-on class counts a far-copy cell, +65.5 KB a tile's far copies, +3.5 GB over the planet), every
    land 128 m tile solved again by the advance — a NEW RECORD FORM (7/8, wire 47), no new fine version (the heights do not move: the
    16 m tiles and the disk caches stay); the descent rendered before and after.
    ★ B378 (2026-12-10, "Region first"): B377's planet re-solve MEASURED ~two days (mountain tiles 26–38 s a thread) — THE TILES ROUND
    THE DESCENT'S STAND FIRST (`VD_ADVANCE_AT`/`VD_ADVANCE_RADIUS_KM`, a run's control), the descent filmed for the look; the rest of the
    planet later, ideally after D-SOLVE-SPEED.
    ★ B379 (2026-12-10, "Tabulate + ahead"): the descent's patchy loading MEASURED — the five builders 85–100 % building canopy planes (the
    forest law at 262 144 cells a 16 m tile) inside piece builds — THE LAW TABULATED PER NODE (interpolated per cell, its error measured
    against the exact law first) and THE PLANES BUILT AHEAD on their own threads as tiles arrive; the descent filmed again.
    ★ B380 (2026-12-10, "Speed aware loading please"): B379 cut a piece to ~0.09 s, pending at the touchdown 4 789 → 3 054 — THE GROUND
    ASKED FOR WHERE THE EYE WILL BE (B86 item 4 on F9's bounded ask): pieces the eye will have left before they land not built, its path
    first; judged on the same descent.
    ★ B381 (2026-12-10, "Yes, let's improve it" / "And then improve solve speed"): B368–B380 committed and pushed (`9f4ee315`); THE
    WORLD SOLVE'S SPEED NOW (D-SOLVE-SPEED) — the byte-keeping cuts first (`examples/l1_speed.rs`), then the rounds' convergence (a world
    change: side views for the owner's look); the study's playable target (`docs/investigation/2026-12-04/world_solve_speed.md` §5). THE CUTS COMMITTED AND PUSHED
    ("Commit and push"; §8: every digest kept at both fine levels, a land tile −16 %, one tile 2.3–2.5× on its own threads); the owner:
    no lever that compromises the quality.
    ★ B382 (2026-12-12, "Let's try"): the materials' blending in time (`VD_WORDS_RAMP=1`) measured — no seen pop was a material switch;
    THE TWO CURES BUILT BEHIND SWITCHES: A REBUILT PIECE RISES FROM ITS OLD BUILD'S SURFACE with its light and paint fading from the old
    (`VD_REBUILD_RAMP=1`; the offset in the quarter word's spare bytes, `vd_client::arrival::REBUILT_FLAG`) and THE OBJECTS FADE IN over
    the ramp with the canopy term giving way (`VD_OBJECT_FADE=1`); judged by three runs a side at the 2 km stop before the default.
    ★ B383 (2026-12-12, "Agreed, but make all generic, so the cure works on every planet, not only on home"): the films from an EMPTY
    tile cache (a first visit) showed the descent bare and stepped — pieces without their own tile drawn in plain colours beside
    textured ones; NO PLAIN PAINT (a piece paints from the coarser words it holds: the same look, only coarser), THE TILES FETCHED AHEAD
    along the path (never extra pieces), judged by a first-visit and a return film; ONE GENERIC RULE FOR EVERY BODY.
    ★ B384 (2026-12-12, "Agree with the order. Again, should be generic and work for any worlds and planets"): the steps were FINISHED
    pieces drawing the vegetation's stand-in (B372) in a flat tone unlike the finished trees and floor, square by plant tile; THE ORDER —
    (1) the stand-in matches the finished look at every distance (measured from the game's own drawing, as B314), (2) the far forest's
    edge from the ground's fields (B233), (3) plant tiles built ahead and the gateway's tile lead by the measured delivery time, (4) a
    first-visit and a return film; generic for every body.
    ★ B385 (2026-12-12, "fully seamless … we don't see any tiles loading at all" → "Write the design … the placement law will be used by
    physics later, so this law should be readable and reusable"): THE PLANTS' PLACEMENT AS ONE STATELESS FUNCTION of place and the
    ground's data (every plant answerable anywhere at once; the far pattern on the GPU and the near meshes on the CPU from the same
    function — B301's very trees kept; the cache an invisible speed-up), ONE READABLE LIBRARY both hosts compute (SL10) for physics
    later; a design with reviews before any code, the laws' outputs shown against today's forest.
    ★ B386 (2026-12-12, the design rev 2's answers: "All should be computed by shard - we also will use those for interaction and
    collisions" / "Optimise for server use if it will be transferred to client" / "Yes, take it on" / "Discuss first"): THE PLANET'S
    SHARD COMPUTES the law's fields (the run-on over its whole neighbourhood, the planes) AND THE PLANTS (trees, shrubs, rocks), stored
    with the ground, for drawing, interaction and collisions; the law optimised for the server, its results sent to the client, which
    draws (no client placement, no GPU copy); each crossing's size measured first (SL6 approved in principle); B86 item 6 (the shard
    solving the predicted path ahead) JOINS the design; the float fence (Q4) discussed first.
    ★ B387 (2026-12-12, "Field + client hash" / "We agreed on integers only, right?"): GRASS AND LITTER CROSS AS THE SHARD'S FIELD,
    the client drawing the clumps by its per-cell hash (decoration); the fence's question answered by the rules — rev 3's "keep the
    native floats" was out of line with F7 and the generator's fence: the plants' laws under the fence (`Gf`), every decision in
    integers (design §8), the owner's word on it owed.
    ★ B388 (2026-12-12, "Agree"): THE PLANTS' LAWS UNDER THE GENERATOR'S FENCE (`Gf`), EVERY DECISION IN INTEGERS (draws, thresholds,
    kernel sums, positions) — the same plants on every machine and core count; the forest's last bits move once, shown in pairs.
    ★ B389 (2026-12-12, "Field + shared code"): THE ROCKS CROSS AS THE SHARD'S FIELD, the client and the shard computing the same rocks
    from it by the same fenced code (SL10's byte gate; physics collides with the rocks drawn); the plants' design (rev 4) ruled whole,
    P0 the bench next.
    ★ B390 (2026-12-12, "What if we will cut the trees later?" → "Computed on both" / "Yes, now"): THE TREES' FACTS COMPUTED ON BOTH
    HOSTS by the same fenced code from each standing candidate's draws and the shipped field — only which candidates stand crosses
    (~2.9 MB a forested 16 m tile against 17 MB); every cut, stump, log, regrowth or planted tree the shard's live diff by identity;
    THE SHRUBS' WASTED PASS (69 % of today's placement in forests) CURED NOW in today's client, exactly, the bench proving the same plants.
    ★ B391 (2026-12-12, "And again steps are visible. But trees were ok loading. Let's do a proper implementation please"): THE PLANTS'
    DESIGN BUILT WHOLE (the shard's fields and plants per finished 16 m tile, the exact sums, stored, sent by distance ahead, the client
    drawing), NOT INTERIM CURES; THE STEPS BY ONE SOURCE AT EVERY RUNG (the fields and the very trees' pattern folded from the finest).
    ★ B392 (2026-12-12, "Go"): STEP 4 — the client's trees from the shard's standing lists, each plant's facts by the generator's one
    code; today's placement only where no record has come. ★ B393 ("Proceed. You can remove old films"): the memory's cause, then
    step 5's lead (the landing view), then step 6's one source; old films may go.
    ★ B394 (2026-12-13, "Commit all and push. Looks good!"): THE DESCENT'S TREES FROM THE SHARD ACCEPTED (desc26: the standing trees
    within 8 km of a view, `trees_within_of_head` on both hosts; the records by distance, 2.2× faster, the same digest, four threads).
    ★ B395 (2026-12-13, "2. im not sure it's needed for now. It looks good now. Start with 1 please"): THE MOUNTAIN FORMS STAY A
    SWITCH (B214's try, not in the game's ground for now); THE PLANTS DESIGN FINISHED NOW (step 5's lead, step 6's one source, the
    disk cache, the record's speed).
    ★ B396 (2026-12-13, "Find the GPU cost (Recommended)"): THE NEAR GROUND'S GPU COST AT A LANDING FOUND FIRST (5 of 5 films froze
    3–7 s at the touchdown on the GPU; the good runs 1–2 s frames under 300 m) — which passes, then cut by law, the look kept.
    ★ B397 (2026-12-13, "Fix all, Go"; "all fixes should be fully generic and be applicable and used by all planets"): THE CLIENT'S
    MEMORY (the packs' textures GPU-only and in BC7 — `nm/trees/glb7`, `grass/glb5`, `rocks/glb2` —, the standing lists packed by
    their own widths; `VD_MEM_LOG=1`); THE EYE ADAPTS WHERE A VIEWER LOOKS AND ONLY TO WHAT IS VISIBLE (Moon & Spencer, Clarke &
    Tatler, Crumey's threshold; amends B334's meter; `VD_EYE_FIXATION=0`); the films with the clouds on; every fix generic.
    ★ B398 (2026-12-14, "Yes, build it (Recommended)"): THE FAR RUNGS AS THE FOLD OF THE SOLVED GROUND — SL6 YES: the shard folds its
    solved ground per world version into one record per 8 km node (surface, wet share, the relief's shade, the materials) and one bit
    per 128 m tile, ~4–6 MB coded, disk-cached; read from rung 13 up; rung 12 over an unsolved tile reads the rows; every body.
    ★ B399 (2026-12-15, "B" / "Yes, replace run-on (Recommended)"): THE FAR RUNGS' WORDS PER GEOMETRY CELL — SL6 YES: the planet's
    shard computes each 128 m tile's far words at its far copy levels (the canopy law's parts, the bare rock by the soil law, the rock by
    the outcrop rule; 41.9 KB a tile, store +2.3 GB, no tile solved again) and they cross in its far data IN PLACE OF THE RUN-ON CLASSES
    (a tile −23 %); the client draws one word per geometry cell from rung 9, its own 128 m planes ahead at rungs 7–8; every body.
    ★ B400 (2026-12-15, "(B) Kinds per column (Recommended)"): the 2 500 km island's pale squares MEASURED as the cover's kind chosen
    per 15.5 km material texel (the pair of two heaviest kinds switching along the texel lattice) while the crowns stand per column —
    EACH COLUMN'S OPEN PLANTS', LITTER'S AND SOIL'S SHARES SCALE THE FOUR TEXELS' KIND WEIGHTS BEFORE THE PAIR IS CHOSEN, against the
    texels' own bilinear field; pairs at three heights; option (A), the far texels at the columns' resolution, measured if it fails.
    MEASURED before the build: the squares are the CROWNS' KIND (broad-leaved beside conifers) a far column read at its nearest
    texel — built as each far column's kind by its own nodes (`ecotone::Field::column_code`, `VD_FAR_COLUMN_KIND=0` the before).
    ★ B401 (2026-12-17, the descent film: "the rung change still as wave. Can we blend it?" → "Shard folds 128 m (Recommended)"): the
    blend over each rung's whole territory MEASURED no change (a bench switch, `VD_DETAIL_TERRITORY=1`); A FINISHED TILE'S FAR WORDS
    FROM ITS OWN 128 m CELLS, folded to the far levels (the near rungs' law; a far-copy tile keeps its 512 m law; no new form) —
    built, the home planet's 6 007 finished tiles rewritten.
    ★ B402 (2026-12-17, "Commit all, document for the future fix" → "Also push. Let latest fixes be there, don't revert"): committed
    and pushed, every fix kept (the mean levels' wider ask too, its bytes owed a measurement); THE RUNG 8/9 WAVE OPEN — its carrier
    not the detail map's finer half, the plants' words or the far words' law (the far design §17: measurements, tools, next step).
    ★ B403 (2026-12-17, WQ13 "Barometric law (Recommended)"): THE FELT AIR UNDER THE SEA'S LEVEL READS THE BAROMETRIC LAW (the drag; B26's
    hold stays a rule of the look); W4.4 builds the planet's medium (density by height from the told charter) and the wind on hulls.
    ★ B404 (2026-12-17, the owner on the weather's first on-foot films: "Don't you want to use ready shaders which already proven
    a good quality for those effects?" → "Best proven per effect (Recommended)"): THE WEATHER'S LOOK PORTED, THE BEST PROVEN FOR EACH
    EFFECT, into our own passes (no plugin) — Lagarde's Remember Me rain (wet surfaces, puddles, ripples, splashes; rewritten from
    his articles), NVIDIA's streak technique (Tariq 2007; the streaks' look baked by us from Garg & Nayar's model), Wicked Engine's
    rain blocker (MIT), the snow's flakes on the same path; THE LAWS STAY THE INPUTS (where, how hard, rain or snow, wind, drying);
    the climate textures read in full precision (the rain's and wet ground's straight edges, B233).
    ★ B405 (2026-12-17, the owner: "I'm sure there are a lot of good open source solutions" → "Port Overcast whole
    (Recommended)"; amends B404): THE WEATHER'S LOOK IS OVERCAST'S (alanfischer/overcast, Godot 4, MIT), PORTED WHOLE into our
    passes in WGSL — its rain, snow, wet ground, puddles, ripples and shelter; our sky, clouds and air stay; the laws the inputs.
    ★ B406 (2026-12-18, "Measured law (Recommended)"): THE RAIN'S HAZE IS THE MEASURED LAW (W4.3's far medium), not Overcast's
    0.04 m⁻¹ × storm² (~25× thicker); `VD_RAIN_HAZE=overcast` a bench switch only.
    ★ B407 (2026-12-18, "Snow drifts, then lightning (Recommended)" / "Commit and push"): the visible gaps (level puddles, the
    liquid share wetting, ice, fresh snow settling) COMMITTED AND PUSHED; NEXT OVERCAST'S SNOW FIELD AND WIND DRIFTS on the law's
    snowfall, melt and wind, THEN LIGHTNING by Price & Rind 1992 on the convective tops; WP6's films after both; dust last.
    ★ B408 (2026-12-18, "Commit all and push all"): THE DRIFTS, LIGHTNING AND THE WEATHER'S CGAxis SCANS COMMITTED AND PUSHED —
    the import tool reads CGAxis's older layout; `built33` (wet muds, Ice 4, Snow 6633, the patchy-snow stages); the ground's thin
    snow by Niu & Yang 2007's point share through the photographed stages (`VD_SNOW_STAGES=0` the before); the pairs owed.
    ★ B409 (2026-12-18, "Finish lightning"): THE SKY'S AND THE DROPS' FLASH by the stroke's own light (the storm cloud a
    diffusing sphere of its half depth, the rain's single scattering, the drops lit by its illuminance); the coarse joints
    MEASURED 31° (Hill 16°) and kept; a night stand by the sun's fitted direction; day and night films for the look.
    ★ B410 (2026-12-18, "WP6 weather films (Recommended)"): WP6 NEXT — one on-foot film set at the weather stands, each beside
    its before, for the owner's look at the whole weather step (home planet only, B269; a night where a stand allows).
    ★ B411 (2026-12-19, "March it in the clouds" / "Delete local snapshots"): THE NIGHT FLASH LIT IN THE CLOUDS' OWN MARCH (a point
    source's ballistic and diffused fluence at each lit sample, the factor stored per unit light, the composite's light by frame);
    the rain's glow by the drops' forward phase (g 0.87); the local Time Machine snapshots deleted (32 GB free).
    ★ B412 (2026-12-19, "Accept, then dust" / "On by default" / "Keep no-clipping" / "Commit and push all"): THE WEATHER STEP'S
    LOOK GIVEN after WP6's three cures (the eye's rain only from the drawn cloud along its fall, `1 − e^(−τ)`; the puddles' and the
    ice's reflectance by Fresnel's law at n 1.333 and 1.31; the glaze clear, its frost the law's snow colour); the snow's stages on by
    default; the importer's no-clipping rule kept; committed and pushed; NEXT DUST (B407's last weather item).
    ★ B413 (2026-12-19, "Wait for a grain law" / "Law's flux, gale = full" / "After D1's look"): DUST WAITS FOR THE SOIL STEP'S
    GRAIN LAW (WQ16 (b); the design §20, `examples/dust_census.rs`: dust would lift by law on 85 % of the dry land in its windy
    seasons); when built, the motes' amount the law's flux at Overcast's gale = full, the far haze after the near dust's look.
    ★ B414 (2026-12-19, "Research sub-cell law first"): the descent checked at every level (the far design §18): the far canopy's
    128 m law disagrees with the 16 m fold (a plain 0.753 crowns against 0.445; the rung 8/9 wave); a lawful sub-cell soil and flow
    law researched and benched first, adopted with the drainage expectation in one change and one far-words pass.
    ★ B415 (2026-12-19, "Yes, bench then adopt" / "Solve the ring"): FLAT ROUTING in the one run-on (Barnes et al. 2014; the plain's
    16 m flats gathered no water), benched then adopted with the 16 m plants again; THE ADVANCE SOLVES THE COAST'S RING (5 849 km of
    coast lay on solved tiles' edges facing the rows' sea).
    ★ B416 (2026-12-19, "1:51-1:54 still a wave change instead of blending through" / "Cloud switch" / "Commit and push"): the cure
    (the flats by the coarser surface, the 16 m halo 256, the side rows, far words v2) NOT YET APPROVED — the rung 8/9 front over the
    dissected uplands still seen (§17: the channel lines drawn open over whole 128 m cells; a channel opens only its width's share,
    folded alike at every rung, owed); THE CLOUDS' FAR/NEAR SWITCH NEXT (measured, cured by law, films); committed and pushed.
    ★ B417 (2026-12-20, "Near draws sheets" / "Keep it"): the switch MEASURED — over overcast regions the far field's closed decks
    1.6–2 × brighter than the near field's cumulus cells (sparse resolved clouds agree within a level); THE NEAR CLOUDS' FORM BY A
    LAW OF THE COVER (decks where it closes, cumulus below; research, bench, pairs from orbit/60 km/ground); Cahalan's `χ` KEPT
    in the far field (`cover_chi`); views 15/16 and `VD_CLOUDS_VISIBLE_LOG` bench switches.
    ★ B418 (2026-12-20, "Complete the law" / "Now, before more"): the thickness law (`VD_CLOUDS_FORM=1`) matches near and far over
    the decks but draws featureless sheets near — COMPLETED ON THE BENCH (entrainment-diluted water from the climate's parcel, the
    cells' scale, the tops'/bases' undulation, a weather histogram table), pairs again; FIRST the default cumulus' straight cracks
    at 60 km (B233) measured and cured.
    ★ B419 (2026-12-20, "Approve, wave separate"): THE FAR CANOPY'S CURE APPROVED (amends B416 item 1: it fixed the far canopy's
    mean, 0.83 → 0.78 against the near 0.73); THE RUNG 8/9 WAVE at 1:51–1:54 (a detail front: the canopy law's valley lines
    resolved by rung 8, averaged by rung 9) its own open defect — the lines at their true width's share at every level.
    ★ B420 (2026-12-20, "Yes, send it"): SL6 YES — the clouds' ADIABATIC FRACTION per climate cell and season (the climate's
    entraining parcel against its undiluted twin; capped layers adiabatic) on the climate record (~0.26 MB, the wind's arm,
    the record's version +1); the near clouds' water by it.
    ★ B421 (2026-12-21, "Layer clouds by law"): where the surface lifts NO THERMALS (a fifth of the climate's cell-seasons, the
    far seas mostly: the entraining parcel keeps under 1 % of its water) the clouds are the large-scale ascent's LAYER CLOUDS by
    their own law — researched at source, benched with pairs (water near the adiabatic, depth from the saturated column); the
    record's next version; not the capped law as an interim, not left clear.
    ★ B422 (2026-12-21, "Both, staged"): B421's census (15 % of the cloudy cell-seasons; 40 % of them a stable surface under
    sinking air, ~60 % rain-made frontal layers whose rain the mean ascent makes a seventeenth of) — FIRST LILLY'S CAPPED LAYER
    WITH ITS TOP'S LONGWAVE COOLING (read at source, the cell's inputs; the capped decks' depth checked: the 60 km deck τ ≥ 50),
    THEN a synoptic ascent law for the rain-made layers (the climate's wind, the deformation radius), Korolev's rain-out water;
    bench and pairs after each; one record version.
    ★ B423 (2026-12-21, "Free troposphere by law"): Lilly's top-cooled capped layer read (Bretherton & Wyant 1997) but its Earth
    check fails on the inversion (the cell's air over its layer only its surface air at the lapse: ~3 K at 1 km against 10–20 K;
    Earth's decks 2–3 km deep) — THE FREE TROPOSPHERE'S OWN TEMPERATURE BY LAW (the convecting tropics' moist adiabat carried
    flat by the weak temperature gradient), computed by the planet's shard, Earth-checked, then the home planet's pairs.
    ★ B424 (2026-12-21, "Zonal mean, marked"): the free troposphere's law checks on Earth (14–15 K at 1 km over a 290 K sea,
    measured 10–20 K); BEYOND THE HADLEY EDGE no law — the latitude circle's mean surface air at the lapse, a MARKED interim,
    joined over one deformation radius; then built on the bench, the Earth check, the home planet's pairs.
    ★ B425 (2026-12-21, "Build, marked fits"): THE STEADY TOP-COOLED CAPPED LAYER BUILT — the deck's sunlight by Slingo's droplet
    bands on the body's star spectrum, the vapour above by Lacis–Hansen (per-band filtering an interim), κ 130 and a₂ 60 MARKED;
    a decoupled deck no capped deck (the parcel law; its raised base owed); census, record version, pairs at three heights.
    ★ B426 (2026-12-22, the owner on three looks from seven stands: "today, cured"): THE CLOUDS' LOOK IS TODAY'S WITH THE FOUR
    CURES (no switch set) — B416's far/near switch was our own drawing, not the clouds' form (a near cloud could cover no more than
    37 % of the sea and 42 % of the land; each sample lit as the mean column; the detail's mean lost at one level; a deep cloud's
    shadow two to three times its water); THE THICKNESS LAW A BENCH SWITCH ONLY (`VD_CLOUDS_FORM=1`), PARKED WITH IT B422's stage 2
    (the rain-made layers) and B425's raised base.
    ★ THE LIVING STATUS FILE `docs/investigation/2026-09-24/terrain_believability_status.md`: READ IT FIRST for
    the arc's state; UPDATE IT IN THE SAME CHANGE as any work on its items; DELETE it when G-LOOK is given.
  - `owner_decisions_2026-09-21_water.md` — ★ W1 the roughness factor reads the SOLVE (built, GENERATOR_VERSION
    8), then 8d. ★ W2 (answers L20): a player's dam never moves the seed's river (no re-solve, the river an
    endless source); a dug hollow BELOW a connected water's level FILLS to that level as LIVE STATE — a bounded
    local flood in the owning shard, rows of the block store (slice 9, water = a substance with liquidity).
    ★ W3 amends T2: waves AND the CURRENT are required (8o; priced first); pressure and draining maybe, later.
    ★ W4: EVERY 8d ask APPROVED (the Earth-calibrated width law, small streams, one lake mechanism, the
    PROVINCE WORD on the row (SL6 yes), the override's row by the owner's tool only, the crease decided on
    8d's cliff pictures). 8d's order: beds' hardness → rock map + fixed-radius substance → rivers → the carve
    → lakes → the override's read path. ★ W5 step 1 LANDED (each bed's own hardness; GENERATOR_VERSION 9), the
    cap share HALF is ASSUMED — the owner's number owed. Step 2 LANDED (the province word, ARTIFACT_VERSION 5,
    GENERATOR_VERSION 10). ★ W6 THE SEA DECIDES THE SHORE (built, GENERATOR_VERSION 11): the fine octaves may
    not carry a column across its water — after the bench the surface is held on its GROUND's side by a QUARTER
    of the ground's height (a stated choice, the owner's word owed); a dry row reads the body's sea; MEASURED:
    the shore's step at a ring swap 234 m/848 m → 0 m. A lake's shore is owed the same law at step 5.
    ★ W7 (2026-09-22) THE LAKES TRIED: the flood every pass + the deposit (the cut laid in the first hollow
    downstream) KEPT, pits 137 k → 7 k; FOUND UNDER IT: the old solve eroded a tenth of the age by a stale-
    flood defect, the true erosion grades every continent to the sea and the re-solved sea DROWNS it (1.4 %
    land at any age; hard rock 1 %; a cratonic uplift 0.1 %). THE ASK (T9): the basins' depth from the oceanic
    crust's isostasy, the inventory against that volume, then uplift-over-erodibility for the plains. UNTIL
    RULED the tree's solve drowns the home planet; the pins are NOT re-recorded; the window runs generator 11.
    ★ W8 (2026-09-22) THE THREE STEPS BUILT (GENERATOR_VERSION 12, pins re-recorded): the FREEBOARD LAW
    (Wise 1974: the continental thickness solved so the sea stands at the crust's shelf quantile, Earth's 29 of
    40) + the running sea + the erodibility by the rocks' tensile strength (Sklar & Dietrich 2001) + the
    envelope a per-node clamp (the global scale was the drowning's other half). MEASURED: land 8.6 % → 22 %,
    sea 78 %, pits 170 k → 14 k; the remaining lakes are GLACIAL (the ice line over more than all the land:
    8e's climate). OWED: the ice line, a delta at the sea, the cratons' transient, the owner's look.
    ★ W9 (2026-09-22) THE ON-FOOT GROUND: two defects measured and cured — `dev-cluster down` reaped the realm
    stores (now `realms/<slot>` beside the slot, `vd_bins::realm_store_dir`, ONE place), and the gateway dropped
    a shard's bulk for a session still activating (now HELD on the session and delivered at activation). A
    headless ground probe MUST pass `--pilot`. THE FAR-RUNG SHORE measured: the coast steps ~a level node at
    each pyramid-level swap (11.5 km median at rung 9→10); the cure is a coast MASK (one bit per node, 1.1 MB,
    shipped with the head) giving the water's SIDE at every rung — an SL6 ask, owed the owner's word.
    ★★ W16 (2026-09-23) ONE SHAPE AT EVERY DISTANCE — THE BINDING LAW OF THIS FILE'S NEWEST RULING: at EVERY
    distance the water and the land are ONE shape from ONE field; a finer rung REFINES a coarser one and never
    CONTRADICTS it; a RUNG BOUNDARY IS INVISIBLE (no shape change, no water appearing or vanishing, no colour
    or brightness step). Built (GENERATOR_VERSION 19, ARTIFACT_VERSION 7, PROTO_MINOR unchanged at 34):
    (A) step 4's DRAWN RIVERS ARE RETIRED — they were the near flicker (190 wet columns flipped at one ring
    swap, the water's edge jumping 5.4 km); the width law and the meander belt stay for the SOLVE.
    (B) the coast mask carries a THREE-WAY SIDE (land / sea / LAKE, two bits a node, the count pyramid folding
    both) — before it NOT ONE column of 300 000 stood under a lake at any rung, because the shore law drained
    every lake; after it 279 989 do, at every rung. (C) the water SHEET is built on the GROUND'S OWN GRID: a
    flat block is a CHORD, and its dip (170 km at rung 18) buried the whole globe's sea from rung 17 up — the
    model read 78.5–79.7 % wet at every rung all along, so "no water" was a DRAWING fault.
    ★★ W18 (2026-09-23, the owner: *"Not fixed"*, *"It changes still when I'm leaving farer"*) THE WATER IS
    DRAWN ON THE GROUND'S OWN LATTICE: the sheet was a quad per cell on the corner COLUMNS while the ground
    is a surface-nets mesh whose vertices sit INSIDE the cells — two lattices, two chords, and MEASURED
    (`sheet_poke`) 8.7 % of the sea-floor vertices at rung 14 and 7.4 % at rung 18 stood ABOVE the drawn
    water (by up to 3.8 km): the speckle and the 400 km teeth on the far coast, changing with the rung. Now
    `position::water_sheet` takes the ground mesh and builds ONE water triangle per ground triangle on the
    ground vertices' own directions, so the two can cross only at the shore; W16's block is retired; the
    hide bound stays; the sheet is client-only, no pin moves. MEASURED after: the teeth and the wide speckle
    gone on the same stands; a shelf then DISSOLVED into dots — MEASURED (`mask_at_pixel`): every column
    under its water, the mask says sea, yet 84 % of the DRAWN vertices at rung 13 stand a metre over it,
    because the extractor's gap byte (cell/128, 64 m at rung 13) is coarser than the shore law's depth on a
    shelf; a depth tie-break and a buffer-step nudge were REFUTED; now a vertex's side is its COLUMNS' word
    and the water is held one extractor's step off the drawn ground on that side. AND THE WATER MORPHS WITH
    ITS GROUND: in a crossfade band the ground morphs toward the coarser mesh (at its 2–8 km step) and the
    water carried a morph of zero — a dot screen over every continent at 118 000 km, the planet's shimmer
    at 408 000 km; each water vertex now morphs to the same placing rule read from its ground's target.
    OWED: the owner's look, the frame cost, a water skirt. ★ PERFORMANCE (2026-09-23): the frame numbers were
    the 60 Hz PACE (headless loop and vsync alike), never the work — `VD_CLIENT_UNPACED=1` measures the work;
    the sheet's hide bound cut nothing at the far rungs (661 168 sheet triangles = the land's), so the sheet
    is now cut EXACTLY from each vertex's radius and morph target, and the sea floor no ray reaches under
    deep water is not drawn (the visible depth = the extractor's step today; 8o replaces it with the water's
    clarity so shallow water shows its floor); the gateway's held bulk is bounded in BYTES with the NEWEST
    refused (a bound made right, no loss measured); the twelve chunks that never settle on a still stand are
    two FAR PLANETS whose artifact has not arrived (a pop-in seam, owed: draw a far body from its coarsest
    level alone the moment it lands).
  - `owner_decisions_2026-09-16_terrain.md` — ★ T9 (2026-09-18) NO PHYSICAL NUMBER IS DRAWN — every physical
    fact (pressure, temperature, water, spin, crust, relief cap) is COMPUTED by a published law with a stated
    calibration body; a draw only for the seed's identity choices, an unrecoverable history (a tilt), or a
    NAMED scatter around a computed value; a band standing in for a missing law is a defect. T8 the drowning:
    the sea's mechanism built, 8a's pictures judged DRY until 8c. ★ THE TERRAIN ARC BEFORE SLICE 9 (T1): the WHOLE of 8 lands
    before the block store — M1b → 8a the spectrum → 8b the charter → 8s the sky (moved INTO 8, the light's
    exception) → 8c the solve → 8d water and rock (+ the authored override) → 8e biome and soil → 8f the third
    dimension → 8o THE OCEAN (T2: the sea surface as a shape, the bathymetry kept, tides from the almanac;
    buoyancy in 11, waves as look, real ships that sail) → 18's state model → then 9, 10, 11, then 14 the
    freeze. T3 TIME: closed form from the tick (the sun, the seasons, the tides, the almanac) / live state
    stepped by the shard and shipped as a WEATHER LIST / NEVER the land's shape (no erosion in the game; the
    authored override is the only shape change after the freeze). The reference (crimson desert) is ONE zone
    of ONE planet; zones come from charter → climate → biome. L25: 8a measures its densest chunk first.
  - `owner_decisions_2026-09-12_frozen_patches.md` — ★ THE FROZEN PATCH (F1): a built area keeps the
    octave COUNT it was built on (a small integer stored with the realm, shipped as a block-store row);
    the client and the server derive that patch with its count and the rest with the newest; a BLEND
    BAND at the edge. F2 the added-octave tolerance = HALF A METRE at the 1 m rung (ten band cells × a
    slope of 1/20), unless the owner states another. F3 the patch's extent, thaw and band shape are for
    the slice 9 discussion. F4 the GPU question ANSWERED (integers agree on the GPU; the 64-bit floats do
    not exist there; no speed gain measured; V18 stands). F5 still owed: the wall's defaults, R-18. ★ F6 THE AVERAGE MACHINE: the terrain workers get a SHARE of
    the cores, never all. ★ F7 THE RECIPE GOES INTEGER-ONLY AND THE GPU DOES THE CLIENT'S CHUNK WORK TO
    THE MAXIMUM (one source, two targets; the server computes the same integers on the CPU; the pictures
    re-judged); supersedes V18's "the recipe stays 64-bit". Order: the bench, the discussion, the build;
    slice 9 and the frozen patch follow the new recipe. ★ F9 (2026-09-13) THE BOUNDED ASK (the client asks
    for the finest ring only as far as its builders can deliver it before the ground reaches the screen;
    the next rung stands whole meanwhile; a hole and a pop stay defects) AND THE CARD AS A BUDGETED SECOND
    BUILDER (a slice of each frame, a knob; the self-check decides; the CPU share is the fallback); G2 (the
    mesh on the card) SKIPPED on measurement. ★ F8 THE FIVE DESIGN DECISIONS RULED (owner:
    "agreed, please implement"): 40 fraction bits in 64-bit words (bench part 3: within 0.02 mm of the
    float bend), the CPU path of the same source as the fallback, the runtime GPU self-check gate, the
    order (CPU recipe → pictures → G1–G4 → slice 9), rust-gpu one crate two compilations. The design:
    `docs/investigation/2026-09-08/landforms/slice_08_integer_recipe_design.md`.
  - `owner_decisions_2026-09-07_voxels.md` — ★ THE VOXEL FOUNDATION. SL10 THE SEED-SHAPED WORLD: the
    client MAY derive the world's STATIC SHAPE from the seed (a function of seed and address, never of
    time or state) with ONE generator crate compiled into both hosts (a port is forbidden), no-drift as a
    byte-for-byte MEASURED gate on every target, collision on the same shape, everything the seed does not
    decide as a one-hop DIFF from the owning realm. Supersedes the 2026-08-27 S6 "no client-side
    derivation" for the static shape ONLY; the star field stays shipped once. Plus the owner's nine
    requirements for the voxel foundation (smooth terrain on voxels, trees as one object, ~20 square
    shapes, sub-metre blocks inside the 1 m cell, no-volume attachments, params + client style, themes,
    engine-agnostic render seam, seamless). ★ V4 = THE OWNER'S REVIEW of the proposal
    (`docs/investigation/2026-09-07/00_proposed_voxel_foundation.md`, NOT binding): trees, grass and
    decoration are ART ASSETS blended dynamically, never drawn primitives (modular record + server
    skeleton kept); the removal kind is `Empty`, `Air` is the atmosphere; cross-realm edits POSTPONED;
    a hull or station MAY hold terrain; a future O'Neill-cylinder realm means gravity is a per-realm
    FUNCTION; common ore NOT public by default; the record, the pyramid bits and EVERY SL6 row are still
    OPEN, and no slice starts before its own detailed discussion. Bevy continues; the client stays
    replaceable (fully server-authoritative), and no other engine is named in any plan.
  - `owner_decisions_2026-09-05_suit.md` — ★ THE SUIT: a character WEARS its way to move in space; there
    are different suits; WITHOUT A SUIT a character cannot move in space; a suit is SIMILAR TO THE HULL —
    it states its rating (acceleration, cruise) as facts about what it IS, per entity, never a constant
    tied to the server. Deletes the wake horizon as the walk's time constant and the approach ceiling on
    the player's stick. The gates fly the shipped path (board a hull / wear a suit), never a walking dot.
  - `owner_decisions_2026-09-02_reach.md` — ★ REACH: one radius per realm, TESTED BY ITS PARENT. Makes the
    2026-09-01 ruling concrete. The galaxy is ALWAYS visible and NEVER re-anchored (the star field is the
    galaxy's own look, shipped once; the client places ONE cloud at the galaxy's composed placement; parallax
    is the camera). A parent POSITIONS its children and NEVER draws them (the per-child marker is deleted,
    LAST). A realm's reach is BIGGER than its bound and usually bigger than its parent's bound; it covers
    its whole subtree by definition (`reach = max(own look radius, max over children(distance + reach))`),
    and it comes from the realm's LOOK (size AND brightness). The decision is tree-independent; the
    consequence (every ancestor runs, to author placements) walks the tree. ★ NEW DATA APPROVED (SL6): a
    child states its REACH to its parent, on change. Windows ship children IN RANGE only. Binding order of
    work in R9; five measurements owed in R8.
  - `owner_decisions_2026-09-01_visibility_radius.md` — ★ VISIBILITY IS A RADIUS, NOT A TREE WALK. Every
    realm states one radius; inside it the realm boots and draws itself; a dormant realm is never drawn by
    anybody; a realm in somebody's area of interest is not killed; ONE machinery for every realm (a
    player-built ship is not a special case); the occupancy bit keeps liveness only and no longer decides
    what anybody can see. MEASURED cause: 96 000 drawings parked behind an empty vouch list.
  - `owner_decisions_2026-08-27_galaxy_shape.md` — ★ THE GALAXY'S SHAPE, ITS DENSITY, AND HOW GALAXIES
    DIFFER. Written before S12 starts. **EVERY number the placement reads is SEED-DERIVED** — a density
    knob is not a tuning parameter, it is a lever that moves every star a player has ever seen (owner:
    *"otherwise any tiny change might change positions"*). The shape is BELIEVABLE and consumes the
    taxonomy's own galaxy-kind draw; a shell, a ring, a plain filled ball and a lattice-AS-POSITION are
    each refused by name (a lattice stays lawful as a LOOKUP). Placement is stable forever: grow the
    world and nothing already placed moves. ★ GALAXIES DIFFER in what you SEE and how you TRAVEL —
    shape, density, size, stellar population — and NEVER in how much they PAY, because a seed-derived
    rich galaxy is a treasure map and the seed ruling forbids it. **An expensive gate buys ROOM, not
    treasure:** a new galaxy is worth reaching because nobody has taken it yet, which is live state.
    S12 builds ONE galaxy properly; the between-galaxy differences are designed now and built when a
    second galaxy is reachable.
  - `owner_decisions_2026-08-27_movement_answers.md` — ★ THE ANSWERS TO THE MOVEMENT QUESTIONS. Three
    items closed. (1) THE UNGOVERNED ROCK: the containing realm owns the speed of a thing that governs
    nothing itself, **but a transfer NEVER changes that speed** — a destination realm's ceiling limits
    what it may ADD, never what a thing arrives with (a re-clamp is a jump, and a jump is a seam).
    (2) WAKING UP IN TIME: **grow the interest radius with the closing speed; never cap the speed** —
    a cap makes the game unfair, because the player would pay for a server's start-up cost.
    ★ (4) THE CEILING LEAVES THE FLIGHT PATH COMPLETELY — no clamp, no refusal, no stop; a player never
    STATES a speed (a throttle makes a force), so nothing there can be refused. A fence may stand ONLY
    where CODE states a speed (a spawn, a fixture, a tool), where a bad number is a defect and a test
    goes red. CONTAINMENT BECOMES SWEPT: the test reads the LINE from last tick to this tick, so nothing
    must be slowed to be caught. The band never protected the player — it protected a SNAPSHOT, which is
    why deleting the governor broke the bands. Slowing down is GAMEPLAY: a ship's own safety block slows
    it (and a player may switch that off), and air slows a rock. MEASURED: the galaxy's ceiling is
    ~170 million times the speed of light, so it never binds in open space and binds only near SMALL
    bodies — exactly where it felt wrong. ⇒ THE BAND RE-SOLVE DOES NOT RUN YET: fix the test first, and
    the bands shrink on their own.
    (3) THE INTERIM ENGINE RATING: yes, a ship may state its rated cruise speed and acceleration as
    facts about what it IS. ★ Plus THE TEMPORARY CONTROL SEAM: attach the controls to the ship realm,
    make forces directly in the ship's shard (no signals, no functional blocks, no hull), and send them
    up the lane the movement contract already defines — so the whole path is testable NOW. Still open:
    the band re-solve, the HR4 second shard kind, the wake-up constant.
  - `owner_decisions_2026-08-27_seed_and_secrecy.md` — ★ WHAT A SEED MAY DECIDE. Anything a fixed seed
    alone determines must be SAFE TO PUBLISH; anything VALUABLE must depend on world state that CHANGES.
    Binds the block system BEFORE it starts: a block's substance may not be a pure function of
    (position, seed). Secrecy is not the cure — one world + many players makes any static map public by
    wiki, and a shipped generator inverts to its seed. ⚠ Does NOT authorise client-side derivation;
    that collides with the client-only-renders law and is OPEN.
  - `owner_decisions_2026-08-26_movement.md` — ★ THE MOVEMENT CONTRACT. Two lanes upward: **acceleration
    and torque ONLY, per tick, in the child's own frame** (what I am DOING), and **mass + cross-section +
    drag coefficient ON CHANGE ONLY** (what I AM). **Velocity NEVER crosses upward** — it is half a
    placement, and only the parent writes those. Downward: the authored placement, stamped, read-only,
    one hop. The width-over-three-minutes speed rule is RETIRED for band-width ÷ tick. Gravity never
    needed a child's mass (it cancels); drag and collisions do. Still open: the ungoverned rock, the
    wake-up radius. **WARP IS A DECLARED STATE** with a FIVE-TEST GATE and a CLOSED, reviewed set —
    a declared state says what a ship IS, never what it wants; it must survive an empty ship; and it must
    not move you by itself. An autopilot is software pressing the stick and gets NO special path.
  - `owner_decisions_2026-08-26_s9.md` — the S9 walk (hold/derive/send, identity naming, the star cap).
  - `owner_decisions_2026-08-24.md` — the SL1 rewrite, the SL2 clarification, SL9, the movement law
    (a parent never sets a speed), and the nine Universe/Galaxy/sky answers.
- `docs/design/DEFERRED.md` — the binding registry of every interim/stub: WHAT proper solution is missing,
  WHERE it lives, WHEN (which slice/phase) it lands. A phase isn't done until its entries flip to 🟩.
- `docs/audit/` — evidence for why the old architecture was unfixable (root causes R1–R10).

## Hard rules (user-mandated; violations are defects)

1. **HR1 sealed shards** — a shard's World/rapier/redb is private; inter-shard bytes exist
   only as `InterShardFlow` arms (one reviewed file in `vd-wire`); sim cross-feeds are
   `EffectFree` `CouplingPort`s; gameplay cross-shard data rides the Signal system.
2. **HR2 generic transfer** — ANY entity kind crosses shards via the `TransferableKind`
   registry; Durable vs Transient is policy fan-out on ONE machinery (batched `TransientGo`).
3. **HR3 one tooling** — ONE transfer FSM/envelope/Fence/registry; ONE `shard` binary;
   shard types are `ShardProfile` capability configs. Never `match` on a shard kind in features.
4. **HR4 features once, run anywhere** — capability DAG + the stateless `GridMapping` geometry
   seam (renamed from `FrameSpace` by the owner on 2026-09-07, ruling V6 A2; any physics anchor sits
   BELOW the seam); every feature ABOVE the seam passes the identical fixture on ≥2 shard kinds
   (G-IDENTICAL) or it doesn't land; the seam ITSELF passes G-MAPPING-TABLE (exhaustive at N = 62,
   the cube net) and G-MAPPING-ROUNDTRIP (at the largest legal N), because no fixture can give equal
   results on a bent grid and a flat one (ruling V6 A1).
5. **HR5 100% coverage** — Tier-A crates at 100% region+branch (`just coverage-fast`);
   exemptions only via `#[cfg_attr(coverage_nightly, coverage(off))]` or `coverage-exemptions.toml`.
   Generic-code gotcha (learned in SPIKE-0a/P0.3): llvm counts regions PER
   MONOMORPHIZATION — a branch inside a generic fn must be exercised for every
   instantiated type AND in every test binary that instantiates it. Discipline:
   (a) **generic fns are branchless shims** — serialize/lookup as straight-line
   expressions, ALL branching (`?`, `if`, `match`, error closures) in monomorphic
   helpers (see `core/src/tlv.rs` for the canonical shape; `field_decode_err` for
   hoisting closures out of generic bodies); (b) cover a crate's generics completely
   in its own unit tests; (c) integration tests exercise the full surface or none;
   (d) in tests prefer `assert_eq!`/`expect_err` equality over `assert!(matches!(…))`
   (the false arm is an uncoverable region) and split `assert!(a && b)` (short-circuit
   branches).
6. **HR6 agent-operable E2E** — client ships the `dev-control` harness (`vdctl`): input
   injection at the input-resource seam, wgpu readback screenshots/video, `runs/` manifests.

## Standing laws (owner-stated; SAME WEIGHT as HR1–HR6; breaking one is a defect)

Each of these was stated by the owner after a live defect. They are not preferences.

7. **SL1 — A REALM IS TOLD WHERE IT IS; IT NEVER DECIDES WHERE IT IS.** (Rewritten by the owner
   2026-08-24, deliberately reversing the 2026-08-05 ruling that a realm may never be told its own
   placement — see the REVERSAL note below. The earlier text read "ONLY THE PARENT KNOWS POSITIONS"
   and forbade the datum outright, on the reasoning that a field's PRESENCE is the leak.)
   1. A parent authors its direct children's placements in its own frame. **The parent is the ONLY
      writer, always.** Conversions happen in the parent: going down it subtracts before shipping;
      going up the child ships its own-frame pose and the parent adds.
   2. A parent MAY state to a child the placement it authored for that child. The child holds it as
      a **stamped, read-only reading** — an instrument, never a fact it owns.
   3. A child NEVER derives, adjusts, computes or states its own placement — not to its parent, not
      to its children, not on any lane. A placement a child asserts about itself is refused.
   4. **ONE HOP ONLY.** What you are told about yourself, you NEVER pass on; and you are never told
      your parent's placement. **Never fold a realm's absolute from the root** — the chain does not
      exist anywhere a realm can reach it, which is what makes the iron rule structural rather than
      remembered.
   5. The PLACEMENT, CONTAINMENT and CROSSING machinery may not NAME a realm's own position.
      Enforced by a crate/module dependency rule with an observed-failing control — the same shape
      that fences motion off the crossing path (SL4), never by care.
   6. A STALE reading is REFUSED, never used. Every statement carries its instant; past its derived
      bound a consumer degrades and says so. Absent data stops an autopilot; stale data flies it
      into something.

   **WHY THE REVERSAL (owner, 2026-08-24).** The old law forced TWO mechanisms for one job: a screen
   was sent "the contents plus your own eye", a realm was sent "a view composed for you". Same job,
   two paths, two cost models — a fork decided by what KIND of thing receives, which is what these
   rules exist to prevent. Worse, the composed-per-observer form costs contacts × observers, and the
   sky proved that product fatal (150,000 rows per player per tick). Telling a thing where it is
   turns the product into a SUM for everyone. The clause given up — "a field's presence is the leak"
   — was never about correctness; it was about people. Clauses 4 and 5 replace that taboo with a
   fence the compiler and a test enforce, which is strictly stronger.
8. **SL2 — NO OCCUPANT POSE CROSSES A REALM BOUNDARY.** Not up, not down, not for culling, warming,
   or rendering. The realm you are INSIDE warms what comes next, from occupants it already holds;
   travel is always out into the shared parent and in again, never sibling-to-sibling. Liveness
   needs one bit per level: a live child keeps its parent alive.

   **CLARIFIED 2026-08-24 (owner) — this law governs REALM-TO-REALM, and the connection plane is not
   a realm.** A shard handing its OWN occupants to the gateway was never a crossing: it is how any
   player has ever seen anything. So SEEING another realm's people is lawful and needs no ruling —
   each shard streams its own occupants to its own subscribed clients, and the GATEWAY composes one
   ready-to-draw picture per observer (it alone holds both sides, and it is not a realm). What stays
   forbidden is unchanged: no occupant pose may enter another REALM's simulation. Hence the line:
   **CONTACTS ARE REALMS, PEOPLE ARE SEEN** — a ship's systems track ships, stations and bodies
   (placements the parent authors and may state), never individual people. You SEE someone in a
   spacesuit because the composer draws them; your targeting computer does not hold their position.
   Acting on them is a projectile CROSSING a boundary, which is the transfer machinery, not a leak.
9. **SL3 — A REALM DRAWS ITSELF.** The parent authors WHERE a realm is; the realm itself authors
   HOW IT LOOKS (extent, surface, detail, eventually meshes at a detail level it chooses). A
   parent's per-child message carries a PLACEMENT and nothing else, and must shrink toward that,
   never grow. A realm that is not running cannot be drawn — which is WHY visibility is the
   spin-up trigger.
10. **SL4 — PHYSICS AND RE-HOME ARE SEPARATE MACHINERY, one-way.** Physics (orbits, gravity,
    thrust, drag — a per-realm capability) produces A PLACEMENT: where each child is, in my frame,
    at this tick. Re-home/containment/hand-off CONSUMES placements and may never ask HOW a thing
    moves. No orbit/gravity/thrust symbol on the crossing path — a ship, a station, a moon and a
    rock cross by identical code because that code cannot tell them apart. A "does this child have
    orbital elements?" test inside a placement lookup is STILL a specific and is forbidden. A
    static flag may decide WHETHER TO RECOMPUTE, never WHAT ANYONE READS, and is derived from
    whether a child actually has motion — never declared per shard kind. Enforce structurally (a
    module/crate dependency rule), not by care.
11. **SL5 — ONE WORLD.** One universe, generated from the seed, used by the game AND every test
    including e2e. No scale knob, no preset, no reduced or test-only variant, no second generator.
    Numbers change on THE world; a variant is never created. (True astronomical scale + generated
    stations/areas + the galaxy cell lattice are owed changes to this one world.)
12. **SL7 — AN OCCUPIED REALM IS ITS OWN OCCUPANTS' PROXY, AT ITS PARENT'S SCALE.** How area-of-
    interest works at any nesting depth without a pose ever crossing, and without anything central:
    - LIVENESS, decided by the realm itself, looking only at itself and ONE level down: *do I hold
      occupants? do I have a live direct child? do I hold a first solve that has not landed (B91,
      2026-10-12)?* Any ⇒ stay active. None ⇒ shut down after the cooldown. A realm never reaches
      upward and has zero control over its parent.
    - AREA OF INTEREST, decided by the PARENT, never by the realm about itself: for each of MY
      direct children, is it within the interest of an occupant I hold, or of an OCCUPIED CHILD
      treated at the placement I authored for it? Yes ⇒ demand it stays alive.
    - So an occupied child stands in for whoever is inside it. The error is bounded by the child's
      own size, which is exactly the resolution at which the parent's decision is meaningful —
      a child is small relative to its parent, which is what nesting means.
    - The parent also authors its children's VELOCITY, so warming-ahead needs nothing told to it.
    - What crosses: ONE BIT of occupancy, upward, which already crosses today (a sealed parent
      cannot see inside a child, so the child reports its own emptiness). Nothing else. No occupant
      pose, no entity set, no central assembly of a global picture, no depth or hop count anywhere.
13. **SL6 — ASK BEFORE NEW DATA CROSSES A REALM BOUNDARY, and before adding a wire arm.** Default
    NO. Find the local formulation first; there usually is one. State what data, from which realm
    to which, why the receiver cannot compute it from what it legitimately holds, and what doing
    without costs.
14. **SL9 — A PARENT'S CHILD COUNT IS UNBOUNDED.** Owner-stated 2026-08-24. A realm may hold ANY
    number of direct children: six moons, six hundred ships and stations, or a galaxy's hundred and
    fifty thousand star systems. There is no cap, no reserved width and no "bounded child set"
    anywhere. EVERY mechanism that touches children must therefore be written for an unbounded
    count: never a fixed-width bitset over children, never a per-tick walk of all of them, never a
    per-child row on a per-tick lane. Membership is a SHORT LIST of the realms an occupant is
    inside (its own chain, plus the edge of a crossing) — never one bit per watched realm. Finding
    which child holds a point is a LOOKUP, never a scan; sibling realms may not overlap, so at most
    one child can hold a point and the answer is O(1)-ish, not O(children). A cost that grows with
    the number of children is a defect, and it must be measured on a realm with many, not argued.
    (This law does NOT relax SL7: the parent still decides area of interest for its direct children
    — it must simply do so without touching all of them.)

15. **SL10 — THE SEED-SHAPED WORLD: ONE GENERATOR, TWO HOSTS, NO DRIFT.** Owner-stated 2026-09-07
    (`owner_decisions_2026-09-07_voxels.md` V1). The client MAY derive the world's STATIC SHAPE from
    the seed: what `(seed, address)` alone decides, never a function of time or live state. ONE Rust
    generator crate is compiled into the server and into every client; a port is FORBIDDEN. No drift is
    a MEASUREMENT: a gate compares server-built and client-built chunks byte for byte on every shipped
    target. The server computes collision on that same shape. Everything the seed does not decide
    (edits, placed blocks, attachments, growth, damage, live-state deposits) crosses as a one-hop DIFF
    from the owning realm. This does NOT relax "the client only renders": no pose, no velocity, no
    entity state is ever derived on the client. ★ WIDENED 2026-09-09 (ruling V13 L12): the static shape
    is a function of the seed, the address AND THE BODY'S CHARTER — about twenty quantised integers
    (gravity, spin, tilt, water, air, age, the orbit-derived insolation) authored ONCE, stored, and
    stated by the realm in its own surface statement. Both hosts read the same integers; no float fact
    ever enters the recipe.

    *Note: this file has no SL8. The seamless law (SL8) was written in the `new-system` worktree and
    is not committed there yet; that number is reserved for it so the two trees do not disagree.*

## Workspace

```
crates/core              vd-core   pure domain (ids, Fence, kind registry, TLV, celestial math, bands)
crates/wire              vd-wire   frozen wire contract + InterShardFlow + seam contracts
crates/sim               vd-sim    pure ECS/FSMs + sim::io ShardIo traits + io::mem test impls
crates/node              vd-node   build_app(NodeKind, cfg, io); step_tick(); universe clock
crates/connection-plane  vd-connection-plane  gateway internals (lib; gateway bin is a shell)
crates/harness           vd-harness  Topology, FaultFabric, ControlOracle, WireMonitor, ChaosRunner
tests                    vd-tests  accumulated scenario suites — never delete a scenario
```
Dependency rule: bins → node → sim → wire → core → seed; harness → node + sim::io::mem; nothing
depends on a bin. Every node is lib + 4-line bin. `io-prod` / `tests-process` appear later.
The voxel foundation (slice 5, ruling V9; ruling F7 2026-09-12): `crates/recipe` (vd-recipe) is THE
INTEGER RECIPE — the fenced integer word `Gi`, the two-word product, the root and the reciprocal, the
bend at 40 fraction bits, the noise at 28, the octave sum — ONE SOURCE for the server's CPU, the
client's CPU and (through rust-gpu, owed) the client's GPU, depending on nothing; `crates/seed`
(vd-seed) is the LEAF two hosts must compute identically — the hash (stepped through the recipe),
the digest, the face bend (the integer direction beside the float inverse), the ladder — and
`crates/terrain` (vd-terrain) is THE ONE GENERATOR (SL10), which depends on the recipe, the leaf and
nothing else; its recipe path names no float (the body's once-per-body draw and six seam doors are
`Gf`'s last callers). Today `bins`,
`connection-plane` and `vd-tests` depend on terrain; `sim` and `physics` carry no terrain edge yet (the
block store, slice 9, and the collider slice add theirs); the client's edge is slice 7's. Both new
crates are Tier-A and carry the float fence (`clippy.toml`, `Gf`, the link scan).
`crates/surface-import` (vd-surface-import, Tier-B, offline) is the ground materials' import tool (the surface design §6.1,
B178): the picked scans from the asset library outside git (`/Users/maxim/Projects/my/voxeldust-assets/`) in, the client's
KTX2 arrays out (colour normalised to its substance's colour, box mips in linear light, LEAN roughness, BC7/BC5 with every mip's
decoded mean verified); the picks in `docs/investigation/2026-11-03/ground_material_picks.md`.

## Non-negotiable conventions

- **No I/O outside the seam**: sim/node code gets time/rng/persistence/transport ONLY through
  `sim::io` traits (clippy `disallowed-methods`/`disallowed-types` enforce; `HashMap` with the
  default hasher is banned in sim/node — use `BTreeMap` or `DetHashMap`).
- **No magic numbers**: world/sim params seed-derived; entity props per-entity; operational
  params in ONE config struct (`TransportTuning`/`TransferTuning`), never inline literals.
- **NO client-side prediction** (interpolation on a 100–150 ms buffer). Players physically collide.
- **Fence discipline**: every authoritative action carries its `Fence`; receivers reject stale;
  the directory CAS is the only commit point. Source authority retained until dest Committed.
- **postcard v1 everywhere** (codec flag bit reserved); entity blobs are TLV-framed;
  decode-to-Default is BANNED for Durable kinds.
- **Determinism**: closed-form `f(seed, universe_tick)` for celestial math (Category A);
  rapier state is checkpoint-carried, never re-simulated cross-host (Category C); every
  physics→control boundary quantized to integer grids.
- **No `git commit` / `git push` without an explicit user request for that exact action.**

## Build & gates

```bash
cargo test --workspace      # full deterministic suite (fast: virtual clock, no sockets)
just gate                   # fmt + clippy(-D warnings) + tests + coverage — the pre-merge gate
just coverage-fast          # Tier-A 100% region+branch (HR5 inner loop)
just coverage-html          # see the uncovered region
```
Coverage runs on a pinned nightly (`VD_COVERAGE_TOOLCHAIN`); product builds on stable 1.97.1 (ruling B174: Bevy 0.20 states 1.97.1).

A NEW WORKTREE STARTS WITH THIS CHECKOUT'S SOLVED WORLD (2026-10-14): `scripts/worktree-new.sh <name>` makes it under
`.claude/worktrees/` and clones (copy-on-write, no disk at first) this checkout's realm stores into its slot and the build
folder into it — no first solve of the home planet or the far planets; `scripts/worktree-remove.sh <name>` removes it and
its slot's stores. A store keeps every old fine version's tiles: `examples/store_prune.rs` drops them (cluster down).

## Roadmap position

P0 (foundation: harness + frozen wire + FSMs + clock) → P1 stub shards → P1.5 client+HR6
harness → P2 THE transfer (one class, ghosts, CUT_MARKER, fence CAS) → P3 all classes +
kill-9 crash/chaos matrix → only THEN voxels (P4 terrain, P5 physics, P6 blocks, P7
checkpoints, P8 ships, P9 signals, P10 warp, P11 combat). Transfers are proven robust
before features pile on — the structural inversion of the old project's failure.

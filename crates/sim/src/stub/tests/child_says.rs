//! ★ G-CHILD-SAYS (F8-16c, rule B-4; ruling PH83; the step 1 plan's §3.125): A CHILD SAYS WHAT IT IS UNTIL ITS PARENT TOOK
//! IT. A realm says two things about itself to its parent, each one once, and again where it changes: what it is (its
//! mass, its cross-section, its drag) and how far it is seen (its reach). A parent that did not know the child's computer
//! refused such a word, and a cut line threw such a word away, and then nobody said it again.
//! - (i) A parent owes its lineage to a child whose COMPUTER it learns newly, and a child that hears its lineage says both
//!   words again.
//! - (ii) Only a reach that the parent takes pays that debt, and not while facts that it refused are outstanding.
//! - (iii) A child whose words to its parent were thrown away says both again, one beat behind the last loss.
//!
//! Each gate of the parent's side runs on a star system's and a planet's shard kind (HR4), the child's side on a ship's too.
//! Each one reads only messages and counters that the code before the rule has, so its red run is real. Each prediction
//! was written before its run.
//!
//! **Example.** The computer of a freighter starts under a planet, and the freighter says its mass and its drag 200 ms
//! later. The planet asks the directory for the freighter's computer each half second, so it does not know it yet, and it
//! refuses the word. Before the rule that was all: the freighter's engine did not answer for good.

use super::containment::lineage_statements;
use super::kinds::{re_homed_hull, restarted, ship_head};
use super::*;
use crate::runtime::{LostWord, LostWords};
use crate::stub::drive::OwnBody;

/// The computer of the realm's parent, where the child's side is read.
const UP: NodeId = NodeId(40);

/// The computer of the child, and the one after it.
const FIRST: NodeId = NodeId(77);
const SECOND: NodeId = NodeId(78);

/// The beat (and the retry interval), and the longest wait between two statements of one lineage (ticks).
const BEAT: u64 = 4;
const GRACE: u64 = 100;

/// The two kinds of shard that the parent's side runs on.
fn parents() -> [(NodeKind, &'static str); 2] {
    [
        (system_kind(), "a star system's shard"),
        (planet_kind(), "a planet's shard"),
    ]
}

/// A child that the seed put there, and a child that players built.
fn planet() -> RealmId {
    OTHER_REALM
}
fn ship() -> RealmId {
    re_homed_hull().0
}

/// What comes to the parent in one tick, in the order of its line.
#[derive(Clone, Copy)]
enum Comes {
    /// The directory names the child's computer, or nobody.
    Head(Option<NodeId>),
    /// The directory gives the parent the ship's own key: the parent takes the ship, and owes it its lineage.
    Berth,
    /// The directory gives the parent its own realm.
    Lease,
    /// The child says what it is, from this computer, at this tick of its own clock.
    Facts(NodeId, u64),
    /// The child says how far it is seen, from this computer, at this tick of its own clock.
    Reach(NodeId, u64),
}

/// The message of `comes` about `child`.
fn message(child: RealmId, comes: Comes) -> Inbound {
    let coord = config().own_coord.child(level_of(child));
    match comes {
        Comes::Head(Some(node)) => head(DirectoryKey::Realm(child), node, Fence(2)),
        Comes::Head(None) => wire_msg(
            ORCH,
            MsgClass::Saga,
            &InterShardFlow::DirectoryReply(DirectoryReply::Head {
                key: DirectoryKey::Realm(child),
                record: None,
            }),
        ),
        Comes::Berth => ship_head(re_homed_hull().1, Some(SHARD), 7, false),
        Comes::Lease => head(DirectoryKey::Realm(config().realm), SHARD, Fence(1)),
        Comes::Facts(node, at) => wire_msg(
            node,
            MsgClass::Saga,
            &InterShardFlow::ChildFacts(vd_wire::intershard::ChildFacts {
                child: coord,
                child_fence: Fence(1),
                at: UniverseTick(at),
                mass_g: 50_000_000,
                cross_section_mm2: 12_000_000,
                drag_micro: 820_000,
                declared: vd_wire::intershard::DeclaredStates::default(),
            }),
        ),
        Comes::Reach(node, at) => wire_msg(
            node,
            MsgClass::Saga,
            &InterShardFlow::ReachStated(vd_wire::intershard::ReachStated {
                child: coord,
                child_fence: Fence(1),
                at: UniverseTick(at),
                size_reach_m: 20,
                light_reach_m: 20,
            }),
        ),
    }
}

/// `ship` says from the computer `node` what it is.
pub(super) fn facts_of(ship: RealmId, node: NodeId) -> Inbound {
    message(ship, Comes::Facts(node, 100))
}

/// A story of the parent's side: what comes in each named tick.
type Story<'a> = &'a [(u64, &'a [Comes])];

/// The computers that a shard of `kind`, which runs System 7 with `child` in it, tells the child's lineage in each tick of
/// `story`, and its counts of the child's words: (facts refused, facts taken, reaches refused, reaches taken). It holds its
/// own realm from the start where `leased`, and it knows no computer of the child.
fn told(
    kind: NodeKind,
    child: RealmId,
    leased: bool,
    story: Story<'_>,
) -> (Vec<Vec<NodeId>>, [u64; 4]) {
    let mut rig = restarted(kind, child, None, leased, None);
    {
        let mut cfg = rig.world.resource_mut::<StubConfig>();
        cfg.realm_recheck_interval = BEAT;
        cfg.max_self_fence_grace_ticks = GRACE;
    }
    let coord = config().own_coord.child(level_of(child));
    let told = story
        .iter()
        .map(|(at, comes)| {
            rig.set_local_tick(*at);
            let inbound = comes.iter().map(|comes| message(child, *comes)).collect();
            let sent = lineage_statements(&rig.tick(inbound));
            sent.into_iter()
                .map(|(node, said)| {
                    assert_eq!(
                        (said.child, said.parent_fence),
                        (coord.clone(), Fence(1)),
                        "a statement names the child under this realm, at this realm's fence"
                    );
                    node
                })
                .collect()
        })
        .collect();
    let stats = rig.world.resource::<StubStats>();
    let counts = [
        stats.child_facts_unattested,
        stats.child_facts_received,
        stats.reach_unattested,
        stats.reach_received,
    ];
    (told, counts)
}

/// ★ G-CHILD-SAYS 1 (rule B-4 (ii)): a ship's computer starts under its parent, and its first words come before the parent
/// knows that computer. The parent refuses both words, and they pay nothing: at the head that names the computer the
/// parent tells the ship its lineage. The ship's facts alone pay nothing either: the parent tells it again behind its
/// wait. Then a reach that the parent takes pays, and no head tells the ship anything.
///
/// Predicted on the text before the rule: FAILS at the first head (nobody is told: the refused facts paid the debt).
///
/// **Example.** A freighter starts under a planet, and the planet learns the freighter's mass half a second later. Before,
/// it never learned it.
#[test]
fn g_child_says_1_a_word_that_came_too_early_is_said_again() {
    use Comes::{Berth, Facts, Head, Reach};
    for (kind, name) in parents() {
        let (told, counts) = told(
            kind,
            ship(),
            true,
            &[
                (1, &[Berth]),
                (2, &[Facts(FIRST, 5), Reach(FIRST, 5)]),
                (3, &[Head(Some(FIRST))]),
                (5, &[Facts(FIRST, 8)]),
                (8, &[Head(Some(FIRST))]),
                (9, &[Facts(FIRST, 12), Reach(FIRST, 12)]),
                (30, &[Head(Some(FIRST))]),
            ],
        );
        assert_eq!(
            told,
            [
                vec![],
                vec![],
                vec![FIRST],
                vec![],
                vec![FIRST],
                vec![],
                vec![]
            ],
            "{name}: who is told the ship's lineage in each tick"
        );
        assert_eq!(
            counts,
            [1, 2, 1, 1],
            "{name}: (facts refused, facts taken, reaches refused, reaches taken)"
        );
    }
}

/// ★ G-CHILD-SAYS 2 (rule B-4 (ii)): the head that names the ship's computer comes between the ship's two words of one tick.
/// The parent refused the facts and takes the reach. The facts are outstanding, so the reach pays nothing, and the parent
/// tells the ship again. The next pair of words pays.
///
/// Predicted on the text before the rule: FAILS at the first tick of the head (the refused facts paid the debt).
///
/// **Example.** The planet hears "a freighter of 50 tonnes", then "the freighter's computer is number 77", then "it is seen
/// from 20 m", all in one tick. It knows the reach and not the mass, and it asks again.
#[test]
fn g_child_says_2_a_reach_beside_a_refused_word_pays_nothing() {
    use Comes::{Berth, Facts, Head, Reach};
    for (kind, name) in parents() {
        let (told, counts) = told(
            kind,
            ship(),
            true,
            &[
                (1, &[Berth]),
                (2, &[Facts(FIRST, 5), Head(Some(FIRST)), Reach(FIRST, 5)]),
                (6, &[Head(Some(FIRST))]),
                (8, &[Facts(FIRST, 9), Reach(FIRST, 9)]),
                (30, &[Head(Some(FIRST))]),
            ],
        );
        assert_eq!(
            told,
            [vec![], vec![FIRST], vec![FIRST], vec![], vec![]],
            "{name}: who is told the ship's lineage in each tick"
        );
        assert_eq!(
            counts,
            [1, 1, 0, 2],
            "{name}: (facts refused, facts taken, reaches refused, reaches taken)"
        );
    }
}

/// ★ G-CHILD-SAYS 2b (rule B-4 (ii)): the ship's reach CHANGES behind the refused facts and before the ship hears its
/// lineage. That reach is newer than the refused facts, and the parent takes it. The facts are outstanding all the same, so
/// it pays nothing, and the parent tells the ship again. Facts that the parent takes end that, and the reach behind them
/// pays.
///
/// Predicted on the text before the rule: FAILS at the first head (the refused facts paid the debt).
///
/// **Example.** A lamp is built on a freighter that starts under a planet. The planet learns the freighter's computer, and
/// it hears of the brighter light before it knows the freighter's mass. It asks the freighter again.
#[test]
fn g_child_says_2b_a_newer_reach_pays_nothing_while_facts_are_outstanding() {
    use Comes::{Berth, Facts, Head, Reach};
    for (kind, name) in parents() {
        let (told, counts) = told(
            kind,
            ship(),
            true,
            &[
                (1, &[Berth]),
                (2, &[Facts(FIRST, 5)]),
                (3, &[Head(Some(FIRST))]),
                (4, &[Reach(FIRST, 7)]),
                (8, &[Head(Some(FIRST))]),
                (9, &[Facts(FIRST, 12), Reach(FIRST, 12)]),
                (30, &[Head(Some(FIRST))]),
            ],
        );
        assert_eq!(
            told,
            [
                vec![],
                vec![],
                vec![FIRST],
                vec![],
                vec![FIRST],
                vec![],
                vec![]
            ],
            "{name}: who is told the ship's lineage in each tick"
        );
        assert_eq!(
            counts,
            [1, 1, 0, 2],
            "{name}: (facts refused, facts taken, reaches refused, reaches taken)"
        );
    }
}

/// ★ G-CHILD-SAYS 3 (rule B-4 (i)): a parent that starts again knows nothing of its children, and a child that said its
/// words to the parent's old process does not say them again by itself. So the parent tells each child whose computer it
/// learns, one that the seed put there too: at the first head that names a computer, at a head that names another one, and
/// at a head that names one again behind a head that named nobody. The same computer is not told a second time once the
/// child's reach was taken.
///
/// Predicted on the text before the rule: FAILS at the first head that names a computer (nobody is ever told).
///
/// **Example.** The computer of System 7 starts again. Planet 42 runs on, and it has said long ago how far it is seen.
/// System 7 learns the planet's computer and tells it where it stands, and the planet says its reach again.
#[test]
fn g_child_says_3_a_child_on_a_computer_that_its_parent_did_not_know_is_told_once() {
    use Comes::{Head, Reach};
    for (kind, name) in parents() {
        let (told, counts) = told(
            kind,
            planet(),
            true,
            &[
                (1, &[Head(None)]),
                (2, &[Head(Some(FIRST))]),
                (3, &[Reach(FIRST, 5)]),
                (10, &[Head(Some(FIRST))]),
                (11, &[Head(Some(SECOND))]),
                (12, &[Reach(SECOND, 20)]),
                (20, &[Head(Some(SECOND))]),
                (21, &[Head(None)]),
                (22, &[Head(Some(SECOND))]),
            ],
        );
        assert_eq!(
            told,
            [
                vec![],
                vec![FIRST],
                vec![],
                vec![],
                vec![SECOND],
                vec![],
                vec![],
                vec![],
                vec![SECOND]
            ],
            "{name}: who is told the planet's lineage in each tick"
        );
        assert_eq!(counts, [0, 0, 0, 2], "{name}: the reaches are taken");
    }
}

/// ★ G-CHILD-SAYS 4 (rule B-4 (i), a fence): a child that runs on the parent's own computer is told nothing: the two
/// realms share one process, and no word went over a line. Predicted: PASSES before the rule and behind it.
#[test]
fn g_child_says_4_a_child_on_the_parents_own_computer_is_told_nothing() {
    use Comes::Head;
    for (kind, name) in parents() {
        let (told, _) = told(
            kind,
            planet(),
            true,
            &[(1, &[Head(Some(SHARD))]), (6, &[Head(Some(SHARD))])],
        );
        assert_eq!(told, [vec![], vec![]], "{name}: nobody is told");
    }
}

/// ★ G-CHILD-SAYS 5 (rule B-4 (i)): a parent that starts again can learn a child's computer before its own lease comes. A
/// realm with no lease says nothing, so the child is told at the parent's own lease. Predicted on the text before the rule:
/// FAILS (the child is never told).
#[test]
fn g_child_says_5_a_parent_with_no_lease_yet_tells_its_child_at_its_lease() {
    use Comes::{Head, Lease};
    for (kind, name) in parents() {
        let (told, _) = told(
            kind,
            planet(),
            false,
            &[(1, &[Head(Some(FIRST))]), (2, &[Lease])],
        );
        assert_eq!(
            told,
            [vec![], vec![FIRST]],
            "{name}: the child is told at the parent's own lease"
        );
    }
}

/// ★ G-CHILD-SAYS 10 (rule B-4 (ii)): ONLY A REACH THAT THE PARENT TOOK PAYS. The parent tells a planet its lineage, and that word is
/// lost. Then a reach comes that the parent refuses: (a) a late word of the computer that the planet ran on before; (b) a
/// word of the planet's own computer that is older than the one that the parent has. The debt stands, so the parent tells
/// the planet again behind its wait. The next reach is taken and pays.
///
/// PREDICTED: passes (the rule's own text); each control that lets a refused word pay fails here.
///
/// **Example.** The planet's computer starts again, and it sends each word that its disk still holds. One of them is older than what
/// System 7 knows. It does not prove that the planet heard System 7's last word.
#[test]
fn g_child_says_10_only_a_reach_that_the_parent_took_pays() {
    use Comes::{Head, Reach};
    let older_computer: Story<'_> = &[
        (1, &[Head(Some(FIRST))]),
        (2, &[Reach(FIRST, 5)]),
        (3, &[Head(Some(SECOND))]),
        (5, &[Reach(FIRST, 6)]),
        (8, &[Head(Some(SECOND))]),
        (9, &[Reach(SECOND, 12)]),
        (30, &[Head(Some(SECOND))]),
    ];
    let older_word: Story<'_> = &[
        (1, &[Head(Some(FIRST))]),
        (2, &[Reach(FIRST, 50), Head(None)]),
        (3, &[Head(Some(FIRST))]),
        (5, &[Reach(FIRST, 20)]),
        (8, &[Head(Some(FIRST))]),
        (9, &[Reach(FIRST, 60)]),
        (30, &[Head(Some(FIRST))]),
    ];
    for (kind, name) in parents() {
        for (label, story, node, refused) in [
            ("a word of the older computer", older_computer, SECOND, 1),
            ("an older word", older_word, FIRST, 0),
        ] {
            let (told, counts) = told(kind, planet(), true, story);
            assert_eq!(
                told,
                [
                    vec![FIRST],
                    vec![],
                    vec![node],
                    vec![],
                    vec![node],
                    vec![],
                    vec![]
                ],
                "{name}, {label}: who is told the planet's lineage in each tick"
            );
            assert_eq!(counts, [0, 0, refused, 2], "{name}, {label}");
        }
    }
}

/// ★ G-CHILD-SAYS 11 (rule B-4 (ii), the bound of its set): the parent notes the outstanding facts of its own children alone.
///
/// **Example.** Fifty ships flew from System 7 into the galaxy, and each one's last word to System 7 comes late. System 7 refuses them
/// and keeps no list of them. It notes the one planet of its own whose computer it does not know yet.
#[test]
fn g_child_says_11_the_facts_of_a_stranger_are_not_noted() {
    for (kind, name) in parents() {
        let mut rig = restarted(kind, planet(), None, true, None);
        let strangers = (900..950).map(RealmId::Planet);
        let says = |realm| message(realm, Comes::Facts(FIRST, 5));
        let _ = rig.tick(strangers.chain([planet()]).map(says).collect());
        let outstanding = &rig.world.resource::<crate::stub::lineage::LineageOwed>().2;
        assert_eq!(outstanding, &BTreeSet::from([planet()]), "{name}");
        let refused = rig.world.resource::<StubStats>().child_facts_unattested;
        assert_eq!(refused, 51, "{name}: each word is refused");
    }
}

/// The local tick at which the child's side is read first, and the last one.
const FROM: u64 = 10;
const TO: u64 = 70;

/// The ticks in which a realm of `kind`, whose parent runs on [`UP`], says what it is and how far it is seen, where its
/// node loses a reliable word toward a computer in each tick of `losses`.
fn said(kind: NodeKind, losses: &BTreeMap<u64, NodeId>) -> [Vec<u64>; 2] {
    let mut rig = Rig::with_config_and_kind(
        StubConfig {
            own_coord: child_coord_of(PARENT_REALM, OWN_REALM),
            realm_recheck_interval: BEAT,
            ..config()
        },
        kind,
    );
    rig.set_local_tick(FROM - 1);
    rig.grant_realm();
    rig.world.insert_resource(ParentRealmNode(Some(UP)));
    rig.world
        .insert_resource(OwnBody(Some(super::pilot::a_built_hull())));
    let mut said = [vec![], vec![]];
    for t in FROM..=TO {
        rig.set_local_tick(t);
        let lost = losses.get(&t).map(|peer| (*peer, LostWord::LineTooSlow));
        rig.world
            .insert_resource(LostWords(lost.into_iter().collect()));
        for flow in flows_to(&rig.tick(vec![]), UP) {
            match flow {
                InterShardFlow::ChildFacts(_) => said[0].push(t),
                InterShardFlow::ReachStated(_) => said[1].push(t),
                _ => {}
            }
        }
    }
    said
}

/// ★ G-CHILD-SAYS 6 (rule B-4 (iii)): a realm's line to its parent throws words away, and the realm's node names the
/// parent's computer as one that lost a word. The realm says again what it is and how far it is seen, once, one beat behind
/// the LAST loss, so it adds nothing to a line that is full. A loss toward another computer changes nothing. On a ship's
/// kind (both words) and on a star system's and a planet's (the reach alone: they fly on no engine).
///
/// Predicted on the text before the rule: FAILS (each word is said once, at the first tick).
///
/// **Example.** The cable between a freighter's computer and System 7's breaks for four minutes, and the freighter's mass
/// changed in the first one. Half a second behind the last lost word the freighter says its mass again, and it waits on the
/// line as the newest word.
#[test]
fn g_child_says_6_a_child_whose_words_were_thrown_away_says_them_again() {
    let ship = NodeKind::Shard(crate::capability::profiles::ship().expect("a ship's profile"));
    let twice = BTreeMap::from([(20, UP), (22, UP), (40, NodeId(79))]);
    let for_long: BTreeMap<u64, NodeId> = (20..=50).map(|t| (t, UP)).collect();
    let runs = [
        ("two words", twice, 22 + BEAT),
        ("a long cut", for_long, 50 + BEAT),
    ];
    for (label, losses, again) in &runs {
        let once_more = || vec![FROM, *again];
        assert_eq!(
            [
                said(ship, losses),
                said(system_kind(), losses),
                said(planet_kind(), losses)
            ],
            [
                [once_more(), once_more()],
                [vec![], once_more()],
                [vec![], once_more()]
            ],
            "{label}: the ticks of (what it is, how far it is seen) of a ship, a star system and a planet"
        );
    }
}

//! ★ THE RIVER LIST (rulings B338 Q3 — SL6 yes on its measured size — and B341 step 2; `docs/investigation/2026-12-01/
//! rivers_design.md` §3): every channel link a fine solve finds past the channel head, with the facts of its river that the
//! receiving host cannot compute from the heights it holds (the slope under quarter metres, the season's flows, the bed).
//!
//! **A link** runs from one of the level's points to its receiver; a point is its cell and its candidate's index
//! ([`ListPoint`]: `points::Level::candidate` is a pure hash, so a host rebuilds the exact direction from the body's seed). Its
//! facts ([`ListLink`]): the bankfull channel (width, mean depth), the thalweg's level and the mean flow's stage over it, the mean
//! flow's mean speed, the bed's median grain and the flow's state through the year ([`super::hydraulics::FlowState`]).
//!
//! **The bytes** ([`encode`], [`decode`]): the links ordered as CHAINS — each from a source (a point no listed link enters) down
//! its receivers until a point with no link of its own or whose link an earlier chain already took (a confluence) — the chains'
//! heads as one plane, each step as a code of its receiver's cell offset and index (an escape to an absolute cell where the step
//! leaves the face), and each fact as a plane in chain order; every plane through the tiles' adaptive Rice code
//! ([`super::coder`]: on a one-row plane its prediction is the sample before, so a fact that changes slowly down a river costs
//! a few bits). Integers only; the same bytes on every host.
//!
//! **Example.** A savanna's 16 m tile: some 16 000 channel links past the 10⁵ m² head, a chain each few dozen, coded in tens of
//! kilobytes beside the tile's ~444 KB of heights and water.

use super::coder;

/// The list's form; a change of the form is a new number.
pub const LIST_FORM: u8 = 1;
/// A step's offset reaches this far each way along each axis before it escapes to an absolute cell.
const STEP_REACH: i32 = 3;
/// A step's offset marking an escape (its cell absolute in the escapes' plane).
const STEP_ESCAPE: i32 = STEP_REACH + 1;
/// ★ A SIZE'S CLASSES AN OCTAVE: a size is coded as `1 + round(16·log₂(x / unit))` (0 under one unit) — within 2.2 % of the
/// size everywhere, finer than any pixel the drawing gives a river. MEASURED (B341 step 2, the savanna's and the gully's 16 m
/// tiles): 44 and 32 KB a tile's own square, against 54 and 47 KB with whole centimetres and micrometres and 50 and 36 KB at 32.
pub const CLASSES_PER_OCTAVE: i32 = 16;
/// The sizes' units: the channel's width and depth and the mean flow's stage a centimetre, its speed a millimetre a second, the
/// bed's grain a micrometre.
pub const LENGTH_UNIT_M: f64 = 0.01;
pub const SPEED_UNIT_M_S: f64 = 0.001;
pub const GRAIN_UNIT_M: f64 = 1.0e-6;

/// One of the level's points: its cell on its face and its candidate's index there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ListPoint {
    pub face: u8,
    pub i: i32,
    pub j: i32,
    pub k: u8,
}

/// ★ ONE CHANNEL LINK and its river's facts: the sizes as classes ([`class_of`], [`size_of`]), the thalweg in centimetres.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListLink {
    pub from: ListPoint,
    pub to: ListPoint,
    /// The bankfull channel's width and mean depth (classes of [`LENGTH_UNIT_M`]).
    pub width: i32,
    pub depth: i32,
    /// The thalweg's level at `from` over the sea (cm).
    pub thalweg_cm: i32,
    /// The mean flow's surface over the thalweg (a class of [`LENGTH_UNIT_M`]), its mean speed (of [`SPEED_UNIT_M_S`]), the bed's
    /// median grain (of [`GRAIN_UNIT_M`]).
    pub stage: i32,
    pub speed: i32,
    pub d50: i32,
    /// The flow through the year ([`super::hydraulics::FlowState`] as its number).
    pub state: u8,
}

impl ListLink {
    /// The bankfull width (m).
    #[must_use]
    pub fn width_m(&self) -> f64 {
        size_of(self.width, LENGTH_UNIT_M)
    }
    /// The bankfull mean depth (m).
    #[must_use]
    pub fn depth_m(&self) -> f64 {
        size_of(self.depth, LENGTH_UNIT_M)
    }
    /// The mean flow's depth over the thalweg (m).
    #[must_use]
    pub fn stage_m(&self) -> f64 {
        size_of(self.stage, LENGTH_UNIT_M)
    }
    /// The mean flow's mean speed (m/s).
    #[must_use]
    pub fn speed_m_s(&self) -> f64 {
        size_of(self.speed, SPEED_UNIT_M_S)
    }
    /// The bed's median grain (m).
    #[must_use]
    pub fn d50_m(&self) -> f64 {
        size_of(self.d50, GRAIN_UNIT_M)
    }
}

/// ★ A SIZE'S CLASS: nought under one `unit`, else `1 + round(CLASSES_PER_OCTAVE · log₂(x / unit))` (the fenced logarithm, the
/// same integer on every host).
#[must_use]
pub fn class_of(x: f64, unit: f64) -> i32 {
    use crate::gf::Gf;
    if x.is_nan() || x < unit {
        return 0;
    }
    let octaves = Gf::from_f64(x / unit).ln_fine() / Gf::TWO.ln_fine();
    1 + (octaves * Gf::from_i64(i64::from(CLASSES_PER_OCTAVE)) + Gf::HALF).to_i64_floor() as i32
}

/// ★ A CLASS'S SIZE ([`class_of`] back): nought for class nought, else `unit · 2^((class − 1) / CLASSES_PER_OCTAVE)`.
#[must_use]
pub fn size_of(class: i32, unit: f64) -> f64 {
    use crate::gf::Gf;
    if class <= 0 {
        return 0.0;
    }
    let exponent = Gf::from_i64(i64::from(class - 1)) / Gf::from_i64(i64::from(CLASSES_PER_OCTAVE))
        * Gf::TWO.ln_fine();
    unit * exponent.exp_fine().to_f64()
}

/// Metres as whole centimetres (half up).
fn cm(m: f64) -> i32 {
    crate::gf::Gf::from_f64(m * 100.0 + 0.5).to_i64_floor() as i32
}

/// ★ A SOLVE'S LIST: every channel point's link to its receiver ([`super::carve::Channels::law`]; `recv` the solve's tree, `cells`
/// and `ks` its points' cells and candidate indices), the facts in the list's integers.
#[must_use]
pub fn of_channels(
    law: &[Option<super::carve::LawLink>],
    recv: &[u32],
    cells: &[super::points::CellId],
    ks: &[u8],
) -> Vec<ListLink> {
    let point = |p: usize| ListPoint {
        face: cells[p].face,
        i: cells[p].i,
        j: cells[p].j,
        k: ks[p],
    };
    law.iter()
        .enumerate()
        .filter_map(|(p, l)| {
            let l = l.as_ref()?;
            let r = recv[p];
            (r != super::delaunay::NONE).then(|| ListLink {
                from: point(p),
                to: point(r as usize),
                width: class_of(l.width_m, LENGTH_UNIT_M),
                depth: class_of(l.depth_m, LENGTH_UNIT_M),
                thalweg_cm: cm(l.thalweg_m),
                stage: class_of(l.surface_m - l.thalweg_m, LENGTH_UNIT_M),
                speed: class_of(l.speed_m_s, SPEED_UNIT_M_S),
                d50: class_of(l.d50_m, GRAIN_UNIT_M),
                state: l.state as u8,
            })
        })
        .collect()
}

/// A step reaches this many cells at most, so the ring of cells past a tile's square a crossing can start in.
pub const FINISH_RING: i64 = STEP_REACH as i64;

/// ★ THE FINISHED TILE'S LIST (B341 step 2; the rivers' design §3): from the nine raw solves' lists (`raws`, beside the slots of the
/// finish's block) and each cell's raster ([`super::finish::square_picks`] with [`FINISH_RING`]), the links whose point stands in
/// the tile's square in a cell its own raster holds; and where a river reaches a point — inside the square, from it or from the
/// ring past it — that its own raster continues but the point's raster lists no channel from (two solves' trees differing at the
/// cut), the river's own raster's links on to where they meet a channel of the raster under them (or leave the square): THE
/// CONNECTOR, solve links only, so every river that crosses a cut goes on. `key` the tile, `n` the level's cells along a face's
/// edge. In the points' order.
#[must_use]
pub fn finish(
    raws: [Option<&[ListLink]>; 9],
    picks: &super::stitch::Field,
    key: super::l1::TileKey,
    side: i64,
    n: i32,
) -> Vec<ListLink> {
    use std::collections::BTreeMap;
    let (x0, y0) = (i64::from(key.tx) * side, i64::from(key.ty) * side);
    let place = |p: ListPoint| -> Option<(i64, i64)> {
        let cell = super::points::CellId {
            face: p.face,
            i: p.i,
            j: p.j,
        };
        super::points::chart_of(key.face, cell, n).map(|(x, y)| (i64::from(x), i64::from(y)))
    };
    let inside = |(x, y): (i64, i64)| (x >= x0) & (y >= y0) & (x < x0 + side) & (y < y0 + side);
    let pick = |p: ListPoint| -> Option<(usize, bool)> {
        let at = place(p)?;
        let k = picks.at(at.0, at.1);
        (k != super::stitch::MISSING).then_some((k as usize, inside(at)))
    };
    let by_from: Vec<BTreeMap<ListPoint, &ListLink>> = raws
        .iter()
        .map(|r| r.map_or_else(BTreeMap::new, |v| v.iter().map(|l| (l.from, l)).collect()))
        .collect();
    let mut out: BTreeMap<ListPoint, ListLink> = BTreeMap::new();
    let mut crossings: Vec<(usize, ListPoint)> = Vec::new();
    for (k, raw) in by_from.iter().enumerate() {
        for (&from, &l) in raw {
            let Some((owner, own)) = pick(from) else {
                continue;
            };
            if owner != k {
                continue;
            }
            if own {
                out.insert(from, *l);
            }
            // A river going on in its own raster into a point the point's raster lists no channel from.
            if let Some((m, true)) = pick(l.to)
                && m != k
                && raw.contains_key(&l.to)
                && !by_from[m].contains_key(&l.to)
            {
                crossings.push((k, l.to));
            }
        }
    }
    // THE CONNECTORS: each crossing's own raster's links on until a channel of the raster under them, or out of the square.
    for (k, start) in crossings {
        let mut at = start;
        for _ in 0..by_from[k].len() {
            let Some(&l) = by_from[k].get(&at) else {
                break;
            };
            let Some((m, true)) = pick(at) else {
                break;
            };
            if m != k && by_from[m].contains_key(&at) {
                break;
            }
            if out.contains_key(&at) {
                break;
            }
            out.insert(at, *l);
            at = l.to;
        }
    }
    out.into_values().collect()
}

/// The links in chain order: each chain its head and its links in order down its receivers.
fn chains(links: &[ListLink]) -> Vec<(ListPoint, Vec<usize>)> {
    use std::collections::{BTreeMap, BTreeSet};
    let by_from: BTreeMap<ListPoint, usize> =
        links.iter().enumerate().map(|(i, l)| (l.from, i)).collect();
    let entered: BTreeSet<ListPoint> = links.iter().map(|l| l.to).collect();
    let mut taken = vec![false; links.len()];
    let mut out = Vec::new();
    let walk = |head: ListPoint, taken: &mut Vec<bool>| {
        let mut steps = Vec::new();
        let mut at = head;
        while let Some(&i) = by_from.get(&at) {
            if taken[i] {
                break;
            }
            taken[i] = true;
            steps.push(i);
            at = links[i].to;
        }
        steps
    };
    // Sources first (in the points' order), then anything a source does not reach (none on a tree; kept for a list joined from
    // two solves).
    let heads: Vec<ListPoint> = by_from
        .keys()
        .copied()
        .filter(|p| !entered.contains(p))
        .chain(by_from.keys().copied())
        .collect();
    for head in heads {
        let steps = walk(head, &mut taken);
        if !steps.is_empty() {
            out.push((head, steps));
        }
    }
    out
}

/// One length-prefixed code of a plane `w` wide and `h` high.
fn push_plane(out: &mut Vec<u8>, plane: &[i32], w: usize, h: usize) -> Option<()> {
    let code = coder::encode(plane, w, h)?;
    out.extend_from_slice(&(code.len() as u32).to_le_bytes());
    out.extend_from_slice(&code);
    Some(())
}

/// One length-prefixed code off the front of `rest`.
fn pop_plane(rest: &mut &[u8], w: usize, h: usize) -> Option<Vec<i32>> {
    let (len, tail) = rest.split_first_chunk::<4>()?;
    let len = u32::from_le_bytes(*len) as usize;
    let code = tail.get(..len)?;
    *rest = &tail[len..];
    coder::decode(code, w, h)
}

/// The steps' planes, in their order in the bytes: the offsets along each axis, the candidate index, the sizes, the state and the
/// thalweg's drops.
const STEP_PLANES: usize = 10;

/// ★ THE LIST'S BYTES: the form, the counts of chains, steps and escapes (four bytes each, little end first), then the heads'
/// plane (face, i, j, k a row), the heads' thalwegs, the chains' lengths, the escapes' plane (face, i, j a row) and the steps'
/// planes in chain order — each step's offset along each axis ([`STEP_ESCAPE`] where it escapes) and index, its sizes, its
/// state and its thalweg's drop from the step before (nought at a chain's first). `None` where a plane does not code.
#[must_use]
pub fn encode(links: &[ListLink]) -> Option<Vec<u8>> {
    let chains = chains(links);
    let mut heads = Vec::with_capacity(chains.len() * 4);
    let mut head_thalweg = Vec::with_capacity(chains.len());
    let mut lens = Vec::with_capacity(chains.len());
    let mut jumps = Vec::new();
    let mut n_jumps = 0usize;
    let mut planes: Vec<Vec<i32>> = (0..STEP_PLANES)
        .map(|_| Vec::with_capacity(links.len()))
        .collect();
    for (head, steps) in &chains {
        heads.extend_from_slice(&[i32::from(head.face), head.i, head.j, i32::from(head.k)]);
        lens.push(steps.len() as i32);
        let mut at = *head;
        let mut thalweg = None;
        for &s in steps {
            let l = &links[s];
            let to = l.to;
            let (di, dj) = (to.i - at.i, to.j - at.j);
            let (di, dj) =
                if (to.face == at.face) & (di.abs() <= STEP_REACH) & (dj.abs() <= STEP_REACH) {
                    (di, dj)
                } else {
                    jumps.extend_from_slice(&[i32::from(to.face), to.i, to.j]);
                    n_jumps += 1;
                    (STEP_ESCAPE, 0)
                };
            let drop = match thalweg {
                None => {
                    head_thalweg.push(l.thalweg_cm);
                    0
                }
                Some(t) => t - l.thalweg_cm,
            };
            thalweg = Some(l.thalweg_cm);
            for (plane, v) in planes.iter_mut().zip([
                di,
                dj,
                i32::from(to.k),
                l.width,
                l.depth,
                l.stage,
                l.speed,
                l.d50,
                i32::from(l.state),
                drop,
            ]) {
                plane.push(v);
            }
            at = to;
        }
    }
    let mut out = vec![LIST_FORM];
    for count in [chains.len(), links.len(), n_jumps] {
        out.extend_from_slice(&(count as u32).to_le_bytes());
    }
    push_plane(&mut out, &heads, 4, chains.len())?;
    push_plane(&mut out, &head_thalweg, head_thalweg.len(), 1)?;
    push_plane(&mut out, &lens, lens.len(), 1)?;
    push_plane(&mut out, &jumps, 3, n_jumps)?;
    for plane in &planes {
        push_plane(&mut out, plane, plane.len(), 1)?;
    }
    Some(out)
}

/// The list back from its bytes, in chain order. `None` where the bytes are not a list of this form.
#[must_use]
pub fn decode(bytes: &[u8]) -> Option<Vec<ListLink>> {
    let (&form, rest) = bytes.split_first()?;
    if form != LIST_FORM {
        return None;
    }
    let (n_chains, rest) = rest.split_first_chunk::<4>()?;
    let (n_steps, rest) = rest.split_first_chunk::<4>()?;
    let (n_jumps, mut rest) = rest.split_first_chunk::<4>()?;
    let (n_chains, n_steps, n_jumps) = (
        u32::from_le_bytes(*n_chains) as usize,
        u32::from_le_bytes(*n_steps) as usize,
        u32::from_le_bytes(*n_jumps) as usize,
    );
    let heads = pop_plane(&mut rest, 4, n_chains)?;
    let head_thalweg = pop_plane(&mut rest, n_chains, 1)?;
    let lens = pop_plane(&mut rest, n_chains, 1)?;
    let jumps = pop_plane(&mut rest, 3, n_jumps)?;
    let mut planes = Vec::with_capacity(STEP_PLANES);
    for _ in 0..STEP_PLANES {
        planes.push(pop_plane(&mut rest, n_steps, 1)?);
    }
    let point = |face: i32, i: i32, j: i32, k: i32| -> Option<ListPoint> {
        Some(ListPoint {
            face: u8::try_from(face).ok()?,
            i,
            j,
            k: u8::try_from(k).ok()?,
        })
    };
    let mut out = Vec::with_capacity(n_steps);
    let (mut s, mut jump) = (0usize, 0usize);
    for c in 0..n_chains {
        let mut at = point(
            heads[4 * c],
            heads[4 * c + 1],
            heads[4 * c + 2],
            heads[4 * c + 3],
        )?;
        let mut thalweg = *head_thalweg.get(c)?;
        for step in 0..usize::try_from(lens[c]).ok()? {
            let v = |plane: usize| planes[plane].get(s).copied();
            let (di, dj, k) = (v(0)?, v(1)?, v(2)?);
            let to = if di == STEP_ESCAPE {
                let j3 = jumps.get(3 * jump..3 * jump + 3)?;
                jump += 1;
                point(j3[0], j3[1], j3[2], k)?
            } else {
                point(i32::from(at.face), at.i + di, at.j + dj, k)?
            };
            if step > 0 {
                thalweg -= v(9)?;
            }
            out.push(ListLink {
                from: at,
                to,
                width: v(3)?,
                depth: v(4)?,
                thalweg_cm: thalweg,
                stage: v(5)?,
                speed: v(6)?,
                d50: v(7)?,
                state: u8::try_from(v(8)?).ok()?,
            });
            at = to;
            s += 1;
        }
    }
    (s == n_steps).then_some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(face: u8, i: i32, j: i32, k: u8) -> ListPoint {
        ListPoint { face, i, j, k }
    }

    fn link(from: ListPoint, to: ListPoint, w: i32) -> ListLink {
        ListLink {
            from,
            to,
            width: w,
            depth: w - 100,
            thalweg_cm: 12_000 - w,
            stage: 30,
            speed: 250,
            d50: 400,
            state: 1,
        }
    }

    #[test]
    fn a_tree_with_a_confluence_and_a_face_jump_round_trips() {
        // Two sources meet at (0, 2, 2), the trunk runs on and steps across a face edge.
        let links = vec![
            link(p(0, 0, 0, 1), p(0, 1, 1, 0), 100),
            link(p(0, 1, 1, 0), p(0, 2, 2, 3), 120),
            link(p(0, 4, 0, 2), p(0, 3, 1, 1), 90),
            link(p(0, 3, 1, 1), p(0, 2, 2, 3), 95),
            link(p(0, 2, 2, 3), p(0, 2, 5, 0), 300),
            link(p(0, 2, 5, 0), p(4, 900, 2, 2), 310),
        ];
        let bytes = encode(&links).expect("the list codes");
        let mut back = decode(&bytes).expect("the list decodes");
        let mut want = links.clone();
        back.sort_by_key(|l| l.from);
        want.sort_by_key(|l| l.from);
        assert_eq!(back, want);
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
    }

    #[test]
    fn a_size_class_holds_its_size_within_a_thirty_second_of_an_octave() {
        for x in [0.011, 0.25, 1.0, 13.7, 905.2] {
            let back = size_of(class_of(x, LENGTH_UNIT_M), LENGTH_UNIT_M);
            assert!((back / x - 1.0).abs() < 0.022, "{x} → {back}");
        }
        assert_eq!(class_of(0.004, LENGTH_UNIT_M), 0);
        assert_eq!(size_of(0, LENGTH_UNIT_M), 0.0);
        assert_eq!(class_of(LENGTH_UNIT_M, LENGTH_UNIT_M), 1);
    }

    #[test]
    fn an_empty_list_round_trips_and_a_wrong_form_is_refused() {
        let bytes = encode(&[]).expect("an empty list codes");
        assert_eq!(decode(&bytes), Some(Vec::new()));
        let mut wrong = bytes.clone();
        wrong[0] = LIST_FORM + 1;
        assert_eq!(decode(&wrong), None);
    }
}

//! Nearest image on a strongly slanted lattice, with a certificate.
//!
//! The double-precision path of [`crate::selling`] loses digits in
//! proportion to the slant, the longest lattice vector `L` over the
//! smallest face width `w`: the reduction and the engine wrap subtract
//! multiples of vectors of length `L` to reach a result of length `w`. It
//! also loses them in proportion to the length of the difference. While
//! the product of the two stays within [`FAR`] that loss is about the tie
//! tolerance. Past it, and past a slant of [`SLANT`] in any case, this
//! module takes over.
//!
//! The reduction keeps the unimodular integers and evaluates each
//! reduced vector from the caller's vectors with error-free products
//! ([`crate::eft`]), so no step inherits the rounding of the step before
//! it. A query descends to the shortest vector it can find, evaluates
//! that vector the same way, and then checks it.
//!
//! # The check
//!
//! The entries of the cell and the two positions are doubles, so each
//! stands for a value within half a unit in its last place. An integer
//! combination of the lattice vectors carries the sum of those errors,
//! and with coefficients near `L / w` that sum is no longer small. The
//! check asks whether the image is nearest for every lattice and every
//! pair of positions that round to the given ones.
//!
//! Write `v_0 .. v_n` for the superbasis (`sum v_i = 0`) and `v_S` for
//! the sum over a set `S`. Every lattice vector is `r = v_{S_1} + ... +
//! v_{S_k}` with nested sets `S_1 >= S_2 >= ...` (the sets where its
//! coefficient is at least 1, 2, ...), and
//!
//! ```text
//! (|x - r|^2 - |x|^2) / 2 = sum_t g(S_t) + sum_{t<u} v_{S_t} . v_{S_u},
//! g(S) = |v_S|^2 / 2 - x . v_S.
//! ```
//!
//! For an obtuse superbasis the products of nested sums are not
//! negative, which is why `g(S) >= 0` over the sets makes `x` nearest
//! (Conway and Sloane, *Proc. R. Soc. Lond. A* **436**, 55, 1992). Here
//! each `g(S)` is lowered by its largest possible error, and each nested
//! product by the amount its error can take it below zero, before the
//! sums over the chains of nested sets are tested. Repeated sets add
//! `|v_S|^2`, which [`Slant::new`] checks is far above that amount, so
//! chains of distinct sets are enough.
//!
//! An image that can be beaten by at most `1e-12 |x|^2` is returned: that
//! is the tie tolerance of the ordinary path. Anything else is
//! undecided.

// Each limit is written so that a NaN fails it.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::cell::RefCell;
use std::rc::Rc;

use crate::eft::Double;
use crate::kernel::{add, dot, n2, round_away, scale};

/// Longest entry over smallest face width up to which the ordinary path
/// is used. The rounding of the cell then moves a squared length by less
/// than about `1e-12` of itself.
pub(crate) const SLANT: f64 = 1024.0;

/// Largest slant times half widths in a difference on the ordinary path.
/// The wrap then moves a squared length by about `1e-12` of itself.
pub(crate) const FAR: f64 = 2048.0;

/// Cube of the longest entry over the volume up to which the computed
/// widths are more than noise.
const ROOM: f64 = 2_147_483_648.0;

/// Whether the volume and half the smallest width of a cell whose largest
/// entry is `longest` put it outside the ordinary path. A volume below
/// `2^-31 L^3` belongs to a cell past [`SLANT`] whose computed widths may
/// be noise.
#[inline(always)]
pub(crate) fn is_slanted(longest: f64, half: f64, volume: f64) -> bool {
    let cube = longest * longest * longest;
    !((longest <= 2.0 * SLANT * half) & (cube <= ROOM * volume))
}

/// Whether [`is_slanted`] is sure to be false, from the face normals and so
/// without the square roots of the widths. It leaves the last thousandth
/// before [`SLANT`] open, which is more than the two computations differ by.
#[inline(always)]
pub(crate) fn is_upright(longest: f64, normal: [[f64; 3]; 3], volume: f64) -> bool {
    const BELOW: f64 = 0.998 * SLANT * SLANT;
    let cube = longest * longest * longest;
    // A normal is at most `3 L^2` long, so this alone keeps the slant below
    // 768. Most cells stop here.
    if cube <= 256.0 * volume {
        return true;
    }
    let reach2 = BELOW * (volume * volume);
    (cube <= ROOM * volume) & normal.iter().all(|n| longest * longest * n2(*n) <= reach2)
}

/// Half a unit in the last place of `x`, rounded up.
#[inline(always)]
fn half_ulp(x: f64) -> f64 {
    x.abs() * UNIT
}

/// Unit roundoff, `2^-53`.
const UNIT: f64 = 0.5 * f64::EPSILON;

/// Rounding of the check's own arithmetic, relative to the products it
/// forms.
const CHECK: f64 = 32.0 * UNIT;

/// Integers up to here are exact doubles.
const EXACT: f64 = 9_007_199_254_740_992.0;

/// A step that leaves more than this fraction of a squared length is
/// rounding.
pub(crate) const STEP: f64 = 1.0 - 1e-14;

/// An excess in `|x|^2` below this fraction of it is a tie.
const TIE: f64 = 1e-12;

/// The image `q - p - sum_i k[i] h[i]` and its integers `k`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Image {
    pub(crate) x: [f64; 3],
    pub(crate) k: [f64; 3],
    /// The search could not certify `x`. When `x` is finite it is the
    /// candidate the search kept.
    pub(crate) undecided: bool,
}

impl Image {
    /// No image: NaN in both.
    pub(crate) const NONE: Self = Self {
        x: [f64::NAN; 3],
        k: [f64::NAN; 3],
        undecided: true,
    };

    /// A certified image.
    pub(crate) const fn certified(x: [f64; 3], k: [f64; 3]) -> Self {
        Self {
            x,
            k,
            undecided: false,
        }
    }

    /// The candidate `x` when it is finite and the inputs are numbers,
    /// otherwise [`Image::NONE`].
    pub(crate) fn kept(x: [f64; 3], k: [f64; 3], p: [f64; 3], q: [f64; 3]) -> Self {
        if x.iter().all(|e| e.is_finite()) && p.iter().chain(&q).all(|e| e.is_finite()) {
            Self {
                x,
                k,
                undecided: true,
            }
        } else {
            Self::NONE
        }
    }
}

/// Whether `image`, the nearest image of `q - p`, is undecided although
/// both positions are numbers.
#[inline]
pub(crate) fn undecided(p: [f64; 3], q: [f64; 3], image: &Image) -> bool {
    image.undecided && p.iter().chain(&q).all(|e| e.is_finite())
}

/// Whether `x`, the nearest image of `q - p`, was refused: it is NaN
/// although both positions are numbers.
#[inline]
pub(crate) fn refused(p: [f64; 3], q: [f64; 3], x: f64) -> bool {
    x.is_nan() && p.iter().chain(&q).all(|e| e.is_finite())
}

/// Relevant vectors `v_S` over the nonempty `S` that leave out the last
/// superbasis vector; the others are their negatives.
const SETS: usize = 7;

#[derive(Clone, Copy, Debug, Default)]
struct Relevant {
    /// Integer coefficients in the caller's vectors.
    m: [f64; 3],
    r: [f64; 3],
    half_n2: f64,
    len: f64,
    /// Largest length of the error of `r`.
    error: f64,
}

/// Rank 1 to 3 lattice with a certified obtuse superbasis.
#[derive(Clone, Debug)]
pub(crate) struct Slant {
    rank: usize,
    h: [[f64; 3]; 3],
    /// Index `S - 1` over the bit sets `S` of `0..rank`.
    rel: [Relevant; SETS],
    /// Largest amount by which a nested product can be negative.
    deficit: f64,
}

/// `sum_i m[i] h[i]`, each component rounded once.
fn combine(h: &[[f64; 3]; 3], m: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|c| {
        Double::default()
            .plus_product(m[0], h[0][c])
            .plus_product(m[1], h[1][c])
            .plus_product(m[2], h[2][c])
            .round()
    })
}

/// Largest error of `sum_i m[i] h[i]` in each component, from the
/// rounding of `h`.
#[inline(always)]
fn spread(h: &[[f64; 3]; 3], m: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|c| {
        (m[0] * h[0][c]).abs() * UNIT
            + (m[1] * h[1][c]).abs() * UNIT
            + (m[2] * h[2][c]).abs() * UNIT
    })
}

fn norm(v: [f64; 3]) -> f64 {
    n2(v).sqrt()
}

/// A lattice vector by its coefficients, with its rounded value.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct Row {
    m: [f64; 3],
    pub(crate) v: [f64; 3],
}

impl Row {
    /// The caller's three vectors.
    pub(crate) fn basis(h: &[[f64; 3]; 3]) -> [Row; 3] {
        [0, 1, 2].map(|i| {
            let mut m = [0.0; 3];
            m[i] = 1.0;
            Row { m, v: h[i] }
        })
    }

    /// `self + f other`, or `None` once a coefficient is not an exact
    /// double.
    fn plus(self, f: f64, other: Row, h: &[[f64; 3]; 3]) -> Option<Row> {
        self.plus_two([f, 0.0], [other, other], h)
    }

    /// `self + f[0] other[0] + f[1] other[1]`, or `None` once a
    /// coefficient of the sum is not an exact double. The sum may be small
    /// where one of the two terms is not.
    pub(crate) fn plus_two(self, f: [f64; 2], other: [Row; 2], h: &[[f64; 3]; 3]) -> Option<Row> {
        let mut m = [0.0; 3];
        for (c, m) in m.iter_mut().enumerate() {
            let [f, g] = f;
            let [u, v] = other.map(|r| r.m[c]);
            // The factors are integers, and the sum has to fit `i128`.
            const ROOM: f64 = EXACT * EXACT;
            let fits = |f: f64, u: f64| f.abs() < ROOM && (f * u).abs() < ROOM;
            if !(fits(f, u) && fits(g, v)) {
                return None;
            }
            let sum = self.m[c] as i128 + f as i128 * u as i128 + g as i128 * v as i128;
            *m = sum as f64;
            if !(m.abs() < EXACT) {
                return None;
            }
        }
        Some(Row {
            m,
            v: combine(h, m),
        })
    }

    fn negated(self) -> Row {
        Row {
            m: scale(-1.0, self.m),
            v: scale(-1.0, self.v),
        }
    }
}

/// Size reduction: subtract rounded projections onto shorter vectors
/// while that shortens them.
pub(crate) fn shorten(h: &[[f64; 3]; 3], row: &mut [Row]) -> Option<()> {
    // Every pass but the last at least shortens one vector; the bound is
    // far past what the exponent range allows for a planar pair.
    for _ in 0..4096 {
        row.sort_unstable_by(|a, b| n2(a.v).total_cmp(&n2(b.v)));
        if n2(row[0].v) == 0.0 {
            return None;
        }
        let mut changed = false;
        for i in 1..row.len() {
            for j in (0..i).rev() {
                let q = round_away(dot(row[i].v, row[j].v) / n2(row[j].v));
                if q == 0.0 {
                    continue;
                }
                // A step that does not shorten the vector needs no exact
                // coefficients.
                let near = add(row[i].v, scale(-q, row[j].v));
                if n2(near) >= STEP * n2(row[i].v) {
                    continue;
                }
                let next = row[i].plus(-q, row[j], h)?;
                if n2(next.v) < n2(row[i].v) {
                    row[i] = next;
                    changed = true;
                }
            }
        }
        if !changed {
            return Some(());
        }
    }
    None
}

/// Bring the tilts of `b` along `a`, of `c` along the part of `b` normal
/// to `a`, and of `c` along `a` within half an edge. Whether any vector
/// moved, or `None` once a coefficient is not an exact double.
pub(crate) fn shift_tilts(h: &[[f64; 3]; 3], row: &mut [Row; 3]) -> Option<bool> {
    // A tilt of half an edge up to rounding stays where it is.
    const HALF: f64 = 0.5 + 0.5e-12;
    let count = |v: [f64; 3], edge: [f64; 3]| {
        let t = dot(v, edge) / n2(edge);
        if t.abs() <= HALF {
            0.0
        } else {
            round_away(t)
        }
    };
    let along_a = count(row[1].v, row[0].v);
    if along_a != 0.0 {
        row[1] = row[1].plus(-along_a, row[0], h)?;
    }
    let (a, b, c) = (row[0].v, row[1].v, row[2].v);
    let normal = add(b, scale(-dot(b, a) / n2(a), a));
    let q = count(c, normal);
    let r = count(add(c, scale(-q, b)), a);
    if q != 0.0 || r != 0.0 {
        row[2] = row[2].plus_two([-q, -r], [row[1], row[0]], h)?;
    }
    Some(along_a != 0.0 || q != 0.0 || r != 0.0)
}

/// Delone steps on a superbasis until every pairwise product is at most
/// rounding.
fn make_obtuse(h: &[[f64; 3]; 3], row: &mut [Row]) -> Option<()> {
    for _ in 0..4096 {
        let mut worst = 0.0;
        let mut at = None;
        for i in 0..row.len() {
            for j in (i + 1)..row.len() {
                let (a, b) = (row[i].v, row[j].v);
                let over = dot(a, b) - CHECK * norm(a) * norm(b);
                if over > worst {
                    worst = over;
                    at = Some((i, j));
                }
            }
        }
        let Some((i, j)) = at else {
            return Some(());
        };
        let step = row[i];
        for (k, slot) in row.iter_mut().enumerate() {
            if k != i && k != j {
                *slot = slot.plus(1.0, step, h)?;
            }
        }
        row[i] = step.negated();
    }
    None
}

/// Bit sets over the `rank + 1` superbasis vectors, `S` strictly inside
/// `T`, both proper and nonempty.
#[inline(always)]
fn nested(s: usize, t: usize) -> bool {
    s & t == s && s != t
}

impl Slant {
    /// The certified superbasis of the first `rank` vectors of `h`; the
    /// others are zero. `None` when those vectors are linearly dependent
    /// to within their rounding, or when the rounding leaves a shortest
    /// vector uncertain by more than an eighth of its length.
    pub(crate) fn new(h: [[f64; 3]; 3], rank: usize) -> Option<Self> {
        let mut row = [Row::default(); 4];
        for i in 0..rank {
            row[i].m[i] = 1.0;
            row[i].v = h[i];
        }
        shorten(&h, &mut row[..rank])?;
        let mut m = [0.0; 3];
        for r in &row[..rank] {
            m = add(m, r.m);
        }
        row[rank] = Row {
            m: scale(-1.0, m),
            v: scale(-1.0, combine(&h, m)),
        };
        make_obtuse(&h, &mut row[..=rank])?;

        let mut rel = [Relevant::default(); SETS];
        for (s, slot) in rel.iter_mut().enumerate().take((1 << rank) - 1) {
            let mut m = [0.0; 3];
            for (i, r) in row[..rank].iter().enumerate() {
                if (s + 1) >> i & 1 == 1 {
                    m = add(m, r.m);
                }
            }
            let r = combine(&h, m);
            let len = norm(r);
            let error = norm(spread(&h, m)) + CHECK * len;
            if !(error <= 0.125 * len) {
                return None;
            }
            *slot = Relevant {
                m,
                r,
                half_n2: 0.5 * n2(r),
                len,
                error,
            };
        }
        let mut out = Self {
            rank,
            h,
            rel,
            deficit: 0.0,
        };
        let full = (1 << (rank + 1)) - 1;
        for t in 1..full {
            for s in 1..full {
                if !nested(s, t) {
                    continue;
                }
                let d = out.shortfall(s, t);
                let shorter = out.set(s).0.len.min(out.set(t).0.len);
                if !(d <= 0.125 * shorter * shorter) {
                    return None;
                }
                out.deficit = out.deficit.max(d);
            }
        }
        Some(out)
    }

    /// `v_S` as a stored vector and its sign.
    #[inline(always)]
    fn set(&self, s: usize) -> (&Relevant, f64) {
        let last = 1 << self.rank;
        if s & last == 0 {
            (&self.rel[s - 1], 1.0)
        } else {
            (&self.rel[(2 * last - 1 - s) - 1], -1.0)
        }
    }

    /// How far below zero the product of two nested sums can be.
    fn shortfall(&self, s: usize, t: usize) -> f64 {
        let ((a, fa), (b, fb)) = (self.set(s), self.set(t));
        let error = a.len * b.error + b.len * a.error + a.error * b.error;
        (error - fa * fb * dot(a.r, b.r)).max(0.0)
    }

    /// The nearest image of `q - p`. An image the search cannot certify
    /// keeps its finite candidate and sets [`Image::undecided`].
    /// [`Image::NONE`] when no candidate is finite or an input is not.
    pub(crate) fn nearest(&self, p: [f64; 3], q: [f64; 3]) -> Image {
        let y = [
            Double::difference(q[0], p[0]),
            Double::difference(q[1], p[1]),
            Double::difference(q[2], p[2]),
        ];
        let at = |k: [f64; 3]| {
            [0, 1, 2].map(|c| {
                y[c].plus_product(-k[0], self.h[0][c])
                    .plus_product(-k[1], self.h[1][c])
                    .plus_product(-k[2], self.h[2][c])
                    .round()
            })
        };
        let mut k = [0.0; 3];
        let mut x = at(k);
        if !x.iter().all(|e| e.is_finite()) {
            return Image::NONE;
        }
        let rel = &self.rel[..(1 << self.rank) - 1];
        // Each round starts from `x` without the rounding of the steps
        // before it, and ends when none of its steps shortens `x`.
        for _ in 0..64 {
            let mut moved = false;
            for _ in 0..256 {
                let mut gain = 0.0;
                let mut best = None;
                for v in rel {
                    let t = dot(x, v.r);
                    if t.abs() <= v.half_n2 * (1.0 + 1e-13) {
                        continue;
                    }
                    let f = round_away(0.5 * t / v.half_n2);
                    let g = f * (t - f * v.half_n2);
                    if g > gain {
                        gain = g;
                        best = Some((v, f));
                    }
                }
                let Some((v, f)) = best else { break };
                x = add(x, scale(-f, v.r));
                k = add(k, scale(f, v.m));
                if !k
                    .iter()
                    .zip(v.m)
                    .all(|(a, m)| a.abs().max((f * m).abs()) < EXACT)
                {
                    return Image::kept(at(k), k, p, q);
                }
                moved = true;
            }
            if !moved {
                return if self.certified(x, k, p, q) {
                    Image::certified(x, k)
                } else {
                    Image::kept(x, k, p, q)
                };
            }
            x = at(k);
        }
        Image::kept(x, k, p, q)
    }

    /// Whether no image of any difference and lattice that round to the
    /// given ones is shorter than `x` by more than a tie.
    fn certified(&self, x: [f64; 3], k: [f64; 3], p: [f64; 3], q: [f64; 3]) -> bool {
        let x2 = n2(x);
        let len = x2.sqrt();
        let lattice = spread(&self.h, k);
        let dx = norm([0, 1, 2].map(|c| lattice[c] + half_ulp(p[c]) + half_ulp(q[c])));
        // `g(S)` less its largest error, for `v` and for `-v`.
        let margin = |v: &Relevant, sign: f64| {
            let t = sign * dot(x, v.r);
            let beside = (x2 - 2.0 * t + 2.0 * v.half_n2).max(0.0).sqrt();
            let error =
                v.len * dx + beside * v.error + dx * v.error + CHECK * v.len * (len + v.len);
            v.half_n2 - t - error
        };
        let floor = -0.5 * TIE * x2;
        let mut least = f64::INFINITY;
        for v in &self.rel[..(1 << self.rank) - 1] {
            least = least.min(margin(v, 1.0)).min(margin(v, -1.0));
        }
        if least >= 1.5 * self.deficit {
            return true;
        }
        if !(least >= floor) {
            return false;
        }
        // Near a face: every chain of two or three nested sets.
        let full = (1 << (self.rank + 1)) - 1;
        let of = |s: usize| {
            let (v, sign) = self.set(s);
            margin(v, sign)
        };
        for t in 1..full {
            for s in (1..full).filter(|&s| nested(s, t)) {
                let two = of(t) + of(s) - self.shortfall(s, t);
                if !(two >= floor) {
                    return false;
                }
                for r in (1..full).filter(|&r| nested(r, s)) {
                    let three = two + of(r) - self.shortfall(r, s) - self.shortfall(r, t);
                    if !(three >= floor) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

struct Entry {
    h: [[f64; 3]; 3],
    rank: usize,
    slant: Option<Rc<Slant>>,
}

struct Cache {
    slots: [Option<Entry>; 4],
    hand: usize,
}

thread_local! {
    static CACHE: RefCell<Cache> = const {
        RefCell::new(Cache {
            slots: [None, None, None, None],
            hand: 0,
        })
    };
}

/// The superbasis of the first `rank` vectors of `h`, built once per
/// thread and lattice.
pub(crate) fn of(h: [[f64; 3]; 3], rank: usize) -> Option<Rc<Slant>> {
    CACHE.with(|cache| {
        let mut cache = cache.borrow_mut();
        let hit = cache
            .slots
            .iter()
            .flatten()
            .find(|e| e.rank == rank && e.h == h);
        if let Some(entry) = hit {
            return entry.slant.clone();
        }
        let slant = Slant::new(h, rank).map(Rc::new);
        let i = cache.hand;
        cache.hand = (i + 1) % cache.slots.len();
        cache.slots[i] = Some(Entry {
            h,
            rank,
            slant: slant.clone(),
        });
        slant
    })
}

/// The nearest image of `q - p` over the first `rank` vectors of `h`.
/// An undecided image keeps its finite candidate.
#[inline(always)]
pub(crate) fn nearest(h: &[[f64; 3]; 3], rank: usize, p: [f64; 3], q: [f64; 3]) -> Image {
    // The positions go in registers: a caller that never gets here then
    // has no reason to keep a copy of them in memory.
    search(h, rank, p[0], p[1], p[2], q[0], q[1], q[2])
}

#[cold]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
fn search(
    h: &[[f64; 3]; 3],
    rank: usize,
    px: f64,
    py: f64,
    pz: f64,
    qx: f64,
    qy: f64,
    qz: f64,
) -> Image {
    of(*h, rank).map_or(Image::NONE, |slant| {
        slant.nearest([px, py, pz], [qx, qy, qz])
    })
}

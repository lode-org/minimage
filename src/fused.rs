//! Fused batch kernels over packed `[x, y, z]` rows.
//!
//! One pass per batch: four rows load as three vectors and transpose in
//! registers, then the difference, the wrap, and the square or the
//! store happen without a staging buffer. Each lane runs the per-pair
//! arithmetic in the per-pair order, so a batch squared distance equals
//! the per-pair call bit for bit.
//!
//! An orthorhombic group takes one of four forms. Rows less than one box
//! apart need no image number: they take the per-pair steps as they are.
//! A group with a row further away takes its image numbers from a
//! multiplication with `1 / L`. Next to a half-box tie that can name
//! another image than the division of the per-pair call, and the two
//! squares have other last bits. A group with a lane that ends there, at
//! [`ORTHO_CLEAR_OF_TIE`] or more, takes the division, the floor, and the
//! selects of [`crate::kernel::wrap_half`] instead. A group with a row
//! [`ORTHO_FAST_IMAGES`] boxes away runs the scalar code. The tail of a
//! batch runs the scalar code too.
//!
//! The forms for far rows give a near row the same bits. Rows several
//! boxes apart come in runs, so [`ORTHO_FAR_RUN`] groups from a far one on
//! go without the test for near rows.

/// `|d| / L` at or above this leaves the vector orthorhombic form.
///
/// Below it the image number and its product with `L` are the scalar ones
/// of [`crate::kernel::ortho_dist2`] and [`crate::kernel::ortho_wrap`],
/// because the quotient is well below `2^52`. A larger quotient is rare
/// and runs scalar.
const ORTHO_FAST_IMAGES: f64 = 1.0e6;

/// Groups that take the form for far rows once a group has needed it.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const ORTHO_FAR_RUN: u32 = 8;

/// A wrapped length below this part of `L` has the image of the per-pair
/// call when the image number comes from a multiplication with `1 / L`.
///
/// Below [`ORTHO_FAST_IMAGES`] the sum `d / L + 1/2` and the sum
/// `d * (1 / L) + 1/2` both lie within `2^-31` of the exact value. Their
/// floors differ only where an integer lies between them, and `d - L * n`
/// then ends within `2^-30 L` of half a box, the rounding of `L * n`
/// included. The selects of [`crate::kernel::wrap_half`] change nothing
/// below it either.
const ORTHO_CLEAR_OF_TIE: f64 = 0.5 - 1.0 / (1u64 << 30) as f64;

/// `1 / L` and the largest length clear of a tie, per axis.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[inline]
fn ortho_scales(l: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    (l.map(|x| 1.0 / x), l.map(|x| x * ORTHO_CLEAR_OF_TIE))
}

use crate::cell::{shorter, Reach};
use crate::kernel::{self, n2, Tri};
use crate::selling::{CachedBasis, Slicer};
use crate::slant;

/// The wrap a cell needs, with the data that wrap reads.
#[derive(Clone, Copy)]
pub(crate) enum Frame {
    Ortho([f64; 3]),
    Tri(Tri),
    General([[f64; 3]; 3], [[f64; 3]; 3]),
}

impl Frame {
    #[inline(always)]
    fn wrap(&self, d: [f64; 3]) -> [f64; 3] {
        match self {
            Frame::Ortho(l) => kernel::ortho_wrap(*l, d),
            Frame::Tri(t) => t.wrap(d),
            Frame::General(h, hinv) => kernel::general_wrap(*h, *hinv, d),
        }
    }

    #[inline(always)]
    fn dist2(&self, d: [f64; 3]) -> f64 {
        match self {
            Frame::Ortho(l) => kernel::ortho_dist2(*l, d),
            _ => n2(self.wrap(d)),
        }
    }
}

#[inline(always)]
fn sub(q: [f64; 3], p: [f64; 3]) -> [f64; 3] {
    [q[0] - p[0], q[1] - p[1], q[2] - p[2]]
}

/// The per-pair code for rows `from..to`, out of line. Inlined into a
/// kernel, it keeps the rows that kernel loaded alive across the
/// far-image test, and they spill to the stack every iteration.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn pairs_from(
    frame: Frame,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
    from: usize,
    to: usize,
) {
    for j in from..to {
        out[j] = frame.dist2(sub(qs[j], ps[j]));
    }
}

/// [`pairs_from`] for one source.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn many_from(frame: Frame, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64], from: usize, to: usize) {
    for j in from..to {
        out[j] = frame.dist2(sub(qs[j], p));
    }
}

/// [`pairs_from`] for the wrap.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn wrap_from(frame: Frame, diffs: &[[f64; 3]], out: &mut [[f64; 3]], from: usize, to: usize) {
    for j in from..to {
        out[j] = frame.wrap(diffs[j]);
    }
}

/// A group with a row a full box away: rare, so cold.
#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn pairs_far(
    frame: Frame,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
    from: usize,
    to: usize,
) {
    pairs_from(frame, ps, qs, out, from, to);
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn many_far(frame: Frame, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64], from: usize, to: usize) {
    many_from(frame, p, qs, out, from, to);
}

#[cfg(target_arch = "x86_64")]
#[cold]
#[inline(never)]
fn wrap_far(frame: Frame, diffs: &[[f64; 3]], out: &mut [[f64; 3]], from: usize, to: usize) {
    wrap_from(frame, diffs, out, from, to);
}

/// What a Euclidean batch reads: the lattice, its wrap, the limits of
/// the ordinary path, and the superbasis already looked up.
#[derive(Clone, Copy)]
pub(crate) struct Euclid<'a> {
    pub(crate) h: [[f64; 3]; 3],
    pub(crate) frame: Frame,
    pub(crate) reach: Reach,
    pub(crate) basis: &'a CachedBasis,
}

/// [`crate::Cell::displacement_euclidean`] of one pair, and whether
/// the nearest image is undecided.
#[inline(always)]
fn euclid_marked(e: &Euclid, p: [f64; 3], q: [f64; 3]) -> ([f64; 3], bool) {
    let dp = sub(q, p);
    let frac = e.frame.wrap(dp);
    let f2 = n2(frac);
    let far = e.reach.is_far(dp);
    if (f2 < e.reach.smith2) & !far {
        return (frac, false);
    }
    if far {
        let image = slant::nearest(&e.h, 3, p, q);
        return (image.x, slant::undecided(p, q, &image));
    }
    let (euc, open) = e.basis.closest_marked(dp, frac);
    let open = open && p.iter().chain(&q).all(|v| v.is_finite());
    if shorter(n2(euc), f2) {
        (euc, open)
    } else {
        (frac, open)
    }
}

/// One squared distance, and whether the pair was refused. Only a far
/// pair can be.
#[inline(always)]
fn euclid_row(e: &Euclid, p: [f64; 3], q: [f64; 3], undecided: &mut bool) -> f64 {
    let (x, open) = euclid_marked(e, p, q);
    let r2 = n2(x);
    *undecided |= open || (r2.is_nan() && slant::refused(p, q, r2));
    r2
}

/// What a warm-started batch reads besides: the inverse, for the shift of
/// an image the full search found.
pub(crate) struct Warm<'a> {
    pub(crate) euclid: Euclid<'a>,
    pub(crate) hinv: [[f64; 3]; 3],
}

/// Pairs of a batch that have no answer of the plain kind.
#[derive(Clone, Copy, Default)]
pub(crate) struct Refused {
    /// The nearest image is undecided; the distance is the candidate the
    /// search kept, or NaN when there is none.
    pub(crate) undecided: bool,
    /// The shift of an image does not fit `i32`; it was left as it was.
    pub(crate) shift: bool,
}

/// `k` as a stored shift, or `None` when it does not fit or is NaN.
pub(crate) fn stored_shift(k: [f64; 3]) -> Option<[i32; 3]> {
    let fits = |x: f64| (f64::from(i32::MIN)..=f64::from(i32::MAX)).contains(&x);
    (fits(k[0]) && fits(k[1]) && fits(k[2])).then(|| [k[0] as i32, k[1] as i32, k[2] as i32])
}

/// The nearest image of one pair on a slanted lattice or of a far pair:
/// its squared distance, with the shift stored in `img`.
pub(crate) fn exact_row(
    image: slant::Image,
    p: [f64; 3],
    q: [f64; 3],
    img: &mut [i32; 3],
    refused: &mut Refused,
) -> f64 {
    let r2 = n2(image.x);
    let undecided = slant::undecided(p, q, &image) || slant::refused(p, q, r2);
    refused.undecided |= undecided;
    match stored_shift(image.k) {
        Some(k) => *img = k,
        None => {
            refused.shift |= !undecided && !r2.is_nan();
        }
    }
    r2
}

/// The full search for one pair: its squared distance, bit for bit
/// [`crate::Cell::dist2_euclidean`], and the cell-basis shift of its image.
#[inline(never)]
fn warm_miss(w: &Warm, p: [f64; 3], q: [f64; 3], img: &mut [i32; 3], refused: &mut Refused) -> f64 {
    let dp = sub(q, p);
    if w.euclid.reach.is_far(dp) {
        let image = slant::nearest(&w.euclid.h, 3, p, q);
        return exact_row(image, p, q, img, refused);
    }
    let (e, open) = euclid_marked(&w.euclid, p, q);
    let r2 = n2(e);
    if open || r2.is_nan() {
        refused.undecided |= open || slant::refused(p, q, r2);
        if r2.is_nan() {
            return r2;
        }
    }
    let n = kernel::mul(w.hinv, sub(dp, e));
    *img = [
        kernel::round_away(n[0]) as i32,
        kernel::round_away(n[1]) as i32,
        kernel::round_away(n[2]) as i32,
    ];
    r2
}

/// Whether `x` is inside the Voronoi cell of the superbasis: no
/// relevant vector shortens it.
#[inline(always)]
fn voronoi_inside(sl: &Slicer, x: [f64; 3]) -> bool {
    let mut inside = true;
    for k in 0..7 {
        let t = x[0] * sl.rel[0][k] + x[1] * sl.rel[1][k] + x[2] * sl.rel[2][k];
        inside &= t.abs() <= sl.half_n2[k];
    }
    inside
}

/// One pair from its stored shift: subtract `H n` and check the Voronoi
/// cell; on a miss, run the full search and store the new shift.
#[inline(always)]
fn warm_row(
    w: &Warm,
    sl: Option<&Slicer>,
    p: [f64; 3],
    q: [f64; 3],
    img: &mut [i32; 3],
    refused: &mut Refused,
) -> f64 {
    if let Some(sl) = sl {
        let dp = sub(q, p);
        let n = [f64::from(img[0]), f64::from(img[1]), f64::from(img[2])];
        let x = sub(dp, kernel::mul(w.euclid.h, n));
        if voronoi_inside(sl, x) && !w.euclid.reach.is_far(dp) {
            return n2(x);
        }
    }
    warm_miss(w, p, q, img, refused)
}

/// Warm-started `dist2_euclidean` for paired rows; `images` updated.
pub(crate) fn dist2_euclidean_pairs_warm(
    w: &Warm,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    images: &mut [[i32; 3]],
    out: &mut [f64],
) -> Refused {
    let sl = w.euclid.basis.slicer();
    let path = crate::simd::select();
    let mut refused = Refused::default();
    #[cfg(all(target_arch = "x86_64", minimage_avx512))]
    if path == crate::simd::Path::Avx512 {
        if let Some(sl) = &sl {
            // SAFETY: AVX-512F and DQ were detected. The slices share
            // one length.
            unsafe { avx512::warm_pairs(w, sl, ps, qs, images, out, &mut refused) };
            return refused;
        }
    }
    let _ = path;
    for (((p, q), img), o) in ps.iter().zip(qs).zip(images.iter_mut()).zip(out.iter_mut()) {
        *o = warm_row(w, sl.as_ref(), *p, *q, img, &mut refused);
    }
    refused
}

/// `out[k] = dist2_euclidean(ps[k], qs[k])` for a cell that is neither
/// orthorhombic nor slanted. `true` when a pair was refused.
pub(crate) fn dist2_euclidean_pairs(
    e: &Euclid,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> bool {
    let path = crate::simd::select();
    #[cfg(all(target_arch = "x86_64", minimage_avx512))]
    if path == crate::simd::Path::Avx512 {
        if let Some(sl) = e.basis.slicer() {
            // SAFETY: AVX-512F and DQ were detected. The slices share
            // one length.
            return unsafe { avx512::euclid_pairs(e, &sl, ps, qs, out) };
        }
    }
    let _ = path;
    let mut undecided = false;
    for ((p, q), o) in ps.iter().zip(qs).zip(out.iter_mut()) {
        *o = euclid_row(e, *p, *q, &mut undecided);
    }
    undecided
}

/// `out[k] = dist2_euclidean(p, qs[k])` for a cell that is neither
/// orthorhombic nor slanted. `true` when a pair was refused.
pub(crate) fn dist2_euclidean_many(
    e: &Euclid,
    p: [f64; 3],
    qs: &[[f64; 3]],
    out: &mut [f64],
) -> bool {
    let path = crate::simd::select();
    #[cfg(all(target_arch = "x86_64", minimage_avx512))]
    if path == crate::simd::Path::Avx512 {
        if let Some(sl) = e.basis.slicer() {
            // SAFETY: AVX-512F and DQ were detected. `qs` and `out`
            // share one length.
            return unsafe { avx512::euclid_many(e, &sl, p, qs, out) };
        }
    }
    let _ = path;
    let mut undecided = false;
    for (q, o) in qs.iter().zip(out.iter_mut()) {
        *o = euclid_row(e, p, *q, &mut undecided);
    }
    undecided
}

#[cfg(all(target_arch = "x86_64", minimage_avx512, feature = "rgsafemath"))]
pub(crate) mod wide {
    //! The orthorhombic and general batches on the eight-lane kernels of
    //! rgsafemath-core. They store the bits of the kernels in the parent
    //! module, and only the AVX-512 path takes them, so a forced path stays
    //! on its own code.

    use super::Frame;
    use crate::simd::{select, Path};
    use rgsafemath_core::batchgeom;

    /// The matrices of a [`Frame`] where they lie. Reading a copy just after
    /// it is written costs a short batch more than its arithmetic.
    #[derive(Clone, Copy)]
    pub(crate) enum View<'a> {
        Ortho(&'a [f64; 3]),
        General(&'a [[f64; 3]; 3], &'a [[f64; 3]; 3]),
    }

    impl<'a> View<'a> {
        /// `None` where the batch belongs to the parent module.
        #[inline(always)]
        pub(super) fn of_frame(frame: &'a Frame) -> Option<Self> {
            match frame {
                _ if select() != Path::Avx512 => None,
                Frame::Ortho(l) => Some(View::Ortho(l)),
                Frame::Tri(_) => None,
                Frame::General(h, hinv) => Some(View::General(h, hinv)),
            }
        }

        #[inline(always)]
        pub(super) fn dist2_pairs(self, ps: &[[f64; 3]], qs: &[[f64; 3]], out: &mut [f64]) {
            match self {
                View::Ortho(l) => batchgeom::dist2_ortho_pairs(*l, ps, qs, out),
                View::General(h, hinv) => batchgeom::dist2_wrap_pairs(h, hinv, ps, qs, out),
            }
        }

        #[inline(always)]
        pub(super) fn dist2_many(self, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
            match self {
                View::Ortho(l) => batchgeom::dist2_ortho_many(*l, p, qs, out),
                View::General(h, hinv) => batchgeom::dist2_wrap_many(h, hinv, p, qs, out),
            }
        }

        #[inline(always)]
        pub(super) fn wrap_many(self, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
            match self {
                View::Ortho(l) => batchgeom::wrap_ortho_many(*l, diffs, out),
                View::General(h, hinv) => batchgeom::wrap_many(h, hinv, diffs, out),
            }
        }
    }
}

/// [`dist2_pairs`] in `cell`.
#[inline(always)]
pub(crate) fn dist2_pairs_in(
    cell: &crate::Cell,
    ps: &[[f64; 3]],
    qs: &[[f64; 3]],
    out: &mut [f64],
) {
    #[cfg(all(target_arch = "x86_64", minimage_avx512, feature = "rgsafemath"))]
    if let Some(view) = cell.wide_view() {
        return view.dist2_pairs(ps, qs, out);
    }
    dist2_pairs(cell.frame(), ps, qs, out);
}

/// [`dist2_many`] in `cell`.
#[inline(always)]
pub(crate) fn dist2_many_in(cell: &crate::Cell, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    #[cfg(all(target_arch = "x86_64", minimage_avx512, feature = "rgsafemath"))]
    if let Some(view) = cell.wide_view() {
        return view.dist2_many(p, qs, out);
    }
    dist2_many(cell.frame(), p, qs, out);
}

/// [`wrap_many`] in `cell`.
#[inline(always)]
pub(crate) fn wrap_many_in(cell: &crate::Cell, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
    #[cfg(all(target_arch = "x86_64", minimage_avx512, feature = "rgsafemath"))]
    if let Some(view) = cell.wide_view() {
        return view.wrap_many(diffs, out);
    }
    wrap_many(cell.frame(), diffs, out);
}

/// [`wrap_many`] in a frame that belongs to no [`crate::Cell`].
#[inline(always)]
pub(crate) fn wrap_many_by(frame: &Frame, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
    #[cfg(all(target_arch = "x86_64", minimage_avx512, feature = "rgsafemath"))]
    if let Some(view) = wide::View::of_frame(frame) {
        return view.wrap_many(diffs, out);
    }
    wrap_many(*frame, diffs, out);
}

/// `out[k] = |wrap(qs[k] - ps[k])|^2`.
fn dist2_pairs(frame: Frame, ps: &[[f64; 3]], qs: &[[f64; 3]], out: &mut [f64]) {
    let path = crate::simd::select();
    #[cfg(all(target_arch = "x86_64", minimage_avx512))]
    if path == crate::simd::Path::Avx512 {
        // SAFETY: AVX-512F and DQ were detected. The slices share one
        // length.
        unsafe {
            match frame {
                Frame::Ortho(l) => avx512::ortho_pairs(l, ps, qs, out),
                Frame::Tri(t) => avx512::tri_pairs(&t, ps, qs, out),
                Frame::General(h, hinv) => avx512::general_pairs(&h, &hinv, ps, qs, out),
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(path, crate::simd::Path::Avx | crate::simd::Path::Avx2) {
        // SAFETY: AVX was detected. The slices share one length.
        unsafe {
            match frame {
                Frame::Ortho(l) => avx::ortho_pairs(l, ps, qs, out),
                Frame::Tri(t) => avx::tri_pairs(&t, ps, qs, out),
                Frame::General(h, hinv) => avx::general_pairs(&h, &hinv, ps, qs, out),
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if path == crate::simd::Path::Neon {
        // SAFETY: NEON is baseline on this target. The slices share one length.
        unsafe { neon::pairs(frame, ps, qs, out) };
        return;
    }
    let _ = path;
    for ((p, q), o) in ps.iter().zip(qs).zip(out.iter_mut()) {
        *o = frame.dist2(sub(*q, *p));
    }
}

/// `out[k] = |wrap(qs[k] - p)|^2`.
fn dist2_many(frame: Frame, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
    let path = crate::simd::select();
    #[cfg(all(target_arch = "x86_64", minimage_avx512))]
    if path == crate::simd::Path::Avx512 {
        // SAFETY: AVX-512F and DQ were detected. `qs` and `out` share
        // one length.
        unsafe {
            match frame {
                Frame::Ortho(l) => avx512::ortho_many(l, p, qs, out),
                Frame::Tri(t) => avx512::tri_many(&t, p, qs, out),
                Frame::General(h, hinv) => avx512::general_many(&h, &hinv, p, qs, out),
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(path, crate::simd::Path::Avx | crate::simd::Path::Avx2) {
        // SAFETY: AVX was detected. `qs` and `out` share one length.
        unsafe {
            match frame {
                Frame::Ortho(l) => avx::ortho_many(l, p, qs, out),
                Frame::Tri(t) => avx::tri_many(&t, p, qs, out),
                Frame::General(h, hinv) => avx::general_many(&h, &hinv, p, qs, out),
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if path == crate::simd::Path::Neon {
        // SAFETY: NEON is baseline on this target. `qs` and `out` share one length.
        unsafe { neon::many(frame, p, qs, out) };
        return;
    }
    let _ = path;
    for (q, o) in qs.iter().zip(out.iter_mut()) {
        *o = frame.dist2(sub(*q, p));
    }
}

/// `out[k] = wrap(diffs[k])`.
fn wrap_many(frame: Frame, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
    // The orthorhombic wrap stores as much as it loads; three 64-byte
    // stores per eight rows split cache lines often enough that the
    // 32-byte AVX kernel is faster there. That choice is the `Avx`
    // kernel below, including when the selected path is AVX-512.
    let path = crate::simd::select();
    #[cfg(all(target_arch = "x86_64", minimage_avx512))]
    if path == crate::simd::Path::Avx512 {
        // SAFETY: AVX-512F and DQ were detected. `diffs` and `out`
        // share one length.
        match frame {
            Frame::Tri(t) => return unsafe { avx512::tri_wrap(&t, diffs, out) },
            Frame::General(h, hinv) => {
                return unsafe { avx512::general_wrap(&h, &hinv, diffs, out) }
            }
            Frame::Ortho(_) => {}
        }
    }
    #[cfg(target_arch = "x86_64")]
    if matches!(
        path,
        crate::simd::Path::Avx | crate::simd::Path::Avx2 | crate::simd::Path::Avx512
    ) {
        // SAFETY: AVX was detected. `diffs` and `out` share one length.
        unsafe {
            match frame {
                Frame::Ortho(l) => avx::ortho_wrap(l, diffs, out),
                Frame::Tri(t) => avx::tri_wrap(&t, diffs, out),
                Frame::General(h, hinv) => avx::general_wrap(&h, &hinv, diffs, out),
            }
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if path == crate::simd::Path::Neon {
        // SAFETY: NEON is baseline on this target. `diffs` and `out` share one length.
        unsafe { neon::wrap(frame, diffs, out) };
        return;
    }
    let _ = path;
    for (d, o) in diffs.iter().zip(out.iter_mut()) {
        *o = frame.wrap(*d);
    }
}

/// The AVX kernels on eight lanes. A short group, the tail of a batch,
/// loads and stores under a lane mask and runs the same arithmetic, so a
/// batch of any length equals the per-pair calls.
#[cfg(all(target_arch = "x86_64", minimage_avx512))]
#[allow(clippy::incompatible_msrv)]
mod avx512 {
    use std::arch::x86_64::*;

    use super::{euclid_row, many_far, pairs_far, warm_miss, Euclid, Frame, Refused, Warm};
    use crate::cell::{Reach, SHORTER};
    use crate::kernel::Tri;
    use crate::selling::Slicer;

    type V = __m512d;
    type M = __mmask8;

    /// Lane masks for `r <= 8` rows: `3 r` doubles over three vectors,
    /// and `r` results.
    #[inline(always)]
    fn masks(r: usize) -> ([M; 3], M) {
        let lanes = |k: usize| -> M {
            let m = (3 * r).saturating_sub(8 * k).min(8);
            ((1u16 << m) - 1) as M
        };
        ([lanes(0), lanes(1), lanes(2)], ((1u16 << r) - 1) as M)
    }

    #[inline(always)]
    unsafe fn idx(i: [i64; 8]) -> __m512i {
        _mm512_setr_epi64(i[0], i[1], i[2], i[3], i[4], i[5], i[6], i[7])
    }

    /// Eight packed rows, three vectors in row order, as x, y, z.
    #[inline(always)]
    unsafe fn transpose_in(a: V, b: V, c: V) -> [V; 3] {
        let x = _mm512_permutex2var_pd(a, idx([0, 3, 6, 9, 12, 15, 0, 0]), b);
        let y = _mm512_permutex2var_pd(a, idx([1, 4, 7, 10, 13, 0, 0, 0]), b);
        let z = _mm512_permutex2var_pd(a, idx([2, 5, 8, 11, 14, 0, 0, 0]), b);
        [
            _mm512_permutex2var_pd(x, idx([0, 1, 2, 3, 4, 5, 10, 13]), c),
            _mm512_permutex2var_pd(y, idx([0, 1, 2, 3, 4, 8, 11, 14]), c),
            _mm512_permutex2var_pd(z, idx([0, 1, 2, 3, 4, 9, 12, 15]), c),
        ]
    }

    /// Inverse of [`transpose_in`].
    #[inline(always)]
    unsafe fn transpose_out(x: V, y: V, z: V) -> [V; 3] {
        let a = _mm512_permutex2var_pd(x, idx([0, 8, 0, 1, 9, 0, 2, 10]), y);
        let b = _mm512_permutex2var_pd(x, idx([0, 3, 11, 0, 4, 12, 0, 5]), y);
        let c = _mm512_permutex2var_pd(x, idx([13, 0, 6, 14, 0, 7, 15, 0]), y);
        [
            _mm512_permutex2var_pd(a, idx([0, 1, 8, 3, 4, 9, 6, 7]), z),
            _mm512_permutex2var_pd(b, idx([10, 1, 2, 11, 4, 5, 12, 7]), z),
            _mm512_permutex2var_pd(c, idx([0, 13, 2, 3, 14, 5, 6, 15]), z),
        ]
    }

    /// Per-axis values in packed-row order for eight rows.
    #[inline(always)]
    unsafe fn splat(p: [f64; 3]) -> [V; 3] {
        let [x, y, z] = p;
        [
            _mm512_setr_pd(x, y, z, x, y, z, x, y),
            _mm512_setr_pd(z, x, y, z, x, y, z, x),
            _mm512_setr_pd(y, z, x, y, z, x, y, z),
        ]
    }

    /// Up to eight packed rows, zero past `r`.
    #[inline(always)]
    unsafe fn load(rows: *const f64, m: &[M; 3]) -> [V; 3] {
        [
            _mm512_maskz_loadu_pd(m[0], rows),
            _mm512_maskz_loadu_pd(m[1], rows.add(8)),
            _mm512_maskz_loadu_pd(m[2], rows.add(16)),
        ]
    }

    #[inline(always)]
    unsafe fn store(rows: *mut f64, m: &[M; 3], v: [V; 3]) {
        _mm512_mask_storeu_pd(rows, m[0], v[0]);
        _mm512_mask_storeu_pd(rows.add(8), m[1], v[1]);
        _mm512_mask_storeu_pd(rows.add(16), m[2], v[2]);
    }

    /// `qs[k] - ps[k]` on packed rows, zero past `r`, then transposed.
    #[inline(always)]
    unsafe fn diff(qs: *const f64, ps: *const f64, m: &[M; 3]) -> [V; 3] {
        let q = load(qs, m);
        let p = load(ps, m);
        transpose_in(
            _mm512_sub_pd(q[0], p[0]),
            _mm512_sub_pd(q[1], p[1]),
            _mm512_sub_pd(q[2], p[2]),
        )
    }

    /// `qs[k] - p`, zero past `r`.
    #[inline(always)]
    unsafe fn diff_from(qs: *const f64, p: &[V; 3], m: &[M; 3]) -> [V; 3] {
        let q = load(qs, m);
        transpose_in(
            _mm512_maskz_sub_pd(m[0], q[0], p[0]),
            _mm512_maskz_sub_pd(m[1], q[1], p[1]),
            _mm512_maskz_sub_pd(m[2], q[2], p[2]),
        )
    }

    /// `kernel::round_away` per lane.
    #[inline(always)]
    unsafe fn round_away(x: V) -> V {
        let signed = _mm512_or_pd(
            _mm512_and_pd(x, _mm512_set1_pd(-0.0)),
            _mm512_set1_pd(0.499_999_999_999_999_94),
        );
        _mm512_roundscale_pd::<0x0B>(_mm512_add_pd(x, signed))
    }

    #[inline(always)]
    unsafe fn norm(w: [V; 3]) -> V {
        _mm512_add_pd(
            _mm512_add_pd(_mm512_mul_pd(w[0], w[0]), _mm512_mul_pd(w[1], w[1])),
            _mm512_mul_pd(w[2], w[2]),
        )
    }

    /// A lane is past the vector form when `|d| / L` reaches
    /// [`super::ORTHO_FAST_IMAGES`], or when `d` is NaN.
    #[inline(always)]
    unsafe fn out_of_fast(l: &[V; 3], d: [V; 3]) -> bool {
        let sign = _mm512_set1_pd(-0.0);
        let scale = _mm512_set1_pd(super::ORTHO_FAST_IMAGES);
        let mut over = 0;
        for a in 0..3 {
            let ax = _mm512_andnot_pd(sign, d[a]);
            over |= _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(ax, _mm512_mul_pd(l[a], scale));
        }
        over != 0
    }

    /// Orthorhombic lanes: lengths, their reciprocals, and the lengths
    /// clear of a tie.
    #[derive(Clone, Copy)]
    struct Ortho {
        l: [V; 3],
        recip: [V; 3],
        clear: [V; 3],
    }

    impl Ortho {
        #[inline(always)]
        unsafe fn new(l: [f64; 3]) -> Self {
            let (recip, clear) = super::ortho_scales(l);
            Self {
                l: each(l),
                recip: each(recip),
                clear: each(clear),
            }
        }
    }

    /// One value per vector.
    #[inline(always)]
    unsafe fn each(p: [f64; 3]) -> [V; 3] {
        [
            _mm512_set1_pd(p[0]),
            _mm512_set1_pd(p[1]),
            _mm512_set1_pd(p[2]),
        ]
    }

    /// `kernel::wrap_half` per lane, for a lane one box length away or
    /// more.
    #[inline(always)]
    unsafe fn wrap_far(l: V, d: V) -> V {
        let half_scale = _mm512_set1_pd(0.5);
        let q = _mm512_add_pd(_mm512_div_pd(d, l), half_scale);
        // 0x09: round toward negative infinity, no exception flag.
        let n = _mm512_roundscale_pd::<0x09>(q);
        let w = _mm512_sub_pd(d, _mm512_mul_pd(l, n));
        let half = _mm512_mul_pd(half_scale, l);
        let neg_half = _mm512_sub_pd(_mm512_setzero_pd(), half);
        let up = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(w, neg_half);
        let w = _mm512_mask_add_pd(w, up, w, l);
        let down = _mm512_cmp_pd_mask::<_CMP_GE_OQ>(w, half);
        _mm512_mask_sub_pd(w, down, w, l)
    }

    /// `d - L * floor(d * (1 / L) + 1/2)` per lane, or nothing when a lane
    /// ends next to a tie.
    #[inline(always)]
    unsafe fn clear_image(k: &Ortho, d: [V; 3]) -> Option<[V; 3]> {
        let sign = _mm512_set1_pd(-0.0);
        let half = _mm512_set1_pd(0.5);
        let mut w = d;
        let mut tie = 0;
        for a in 0..3 {
            let q = _mm512_add_pd(_mm512_mul_pd(d[a], k.recip[a]), half);
            // 0x09: round toward negative infinity, no exception flag.
            let n = _mm512_roundscale_pd::<0x09>(q);
            w[a] = _mm512_sub_pd(d[a], _mm512_mul_pd(k.l[a], n));
            let length = _mm512_andnot_pd(sign, w[a]);
            tie |= _mm512_cmp_pd_mask::<_CMP_NLT_UQ>(length, k.clear[a]);
        }
        (tie == 0).then_some(w)
    }

    /// One axis of `kernel::ortho_dist2` for a lane less than one box
    /// length away, and the lanes that are further.
    #[inline(always)]
    unsafe fn near_axis(l: V, d: V) -> (V, M) {
        let ax = _mm512_andnot_pd(_mm512_set1_pd(-0.0), d);
        let bx = _mm512_sub_pd(l, ax);
        let far = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(bx, _mm512_setzero_pd());
        // The first operand where it is smaller, else the second.
        (_mm512_min_pd(bx, ax), far)
    }

    /// Squares of rows less than one box apart, or nothing when a row is
    /// further away.
    #[inline(always)]
    unsafe fn near_r2(k: &Ortho, d: [V; 3]) -> Option<V> {
        let mut w = d;
        let mut any = 0;
        for a in 0..3 {
            let (length, far) = near_axis(k.l[a], d[a]);
            w[a] = length;
            any |= far;
        }
        if any != 0 {
            return None;
        }
        Some(norm(w))
    }

    /// Squares of rows at any distance. Valid when [`out_of_fast`] is
    /// false.
    #[inline(always)]
    unsafe fn far_r2(k: &Ortho, d: [V; 3]) -> V {
        if let Some(image) = clear_image(k, d) {
            return norm(image);
        }
        let mut w = d;
        for a in 0..3 {
            let (length, far) = near_axis(k.l[a], d[a]);
            w[a] = length;
            if far != 0 {
                w[a] = _mm512_mask_mov_pd(length, far, wrap_far(k.l[a], d[a]));
            }
        }
        norm(w)
    }

    /// `kernel::ortho_dist2` per lane, or nothing when the group has to
    /// take that call. `run` counts the groups that go without the test
    /// for near rows, none at the start of a batch.
    #[inline(always)]
    unsafe fn ortho_r2(k: &Ortho, run: &mut u32, d: [V; 3]) -> Option<V> {
        if *run == 0 {
            if let Some(r2) = near_r2(k, d) {
                return Some(r2);
            }
            *run = super::ORTHO_FAR_RUN;
        }
        *run -= 1;
        if out_of_fast(&k.l, d) {
            return None;
        }
        Some(far_r2(k, d))
    }

    /// `Tri::wrap` per lane.
    #[inline(always)]
    unsafe fn tri_wrap8(t: &Tri, d: [V; 3]) -> [V; 3] {
        let s1 = _mm512_set1_pd;
        let (xy, xz, yz) = (s1(t.xy), s1(t.xz), s1(t.yz));
        let sz = _mm512_mul_pd(d[2], s1(t.inv_lz));
        let sy = _mm512_mul_pd(_mm512_sub_pd(d[1], _mm512_mul_pd(yz, sz)), s1(t.inv_ly));
        let sx = _mm512_mul_pd(
            _mm512_sub_pd(
                _mm512_sub_pd(d[0], _mm512_mul_pd(xy, sy)),
                _mm512_mul_pd(xz, sz),
            ),
            s1(t.inv_lx),
        );
        let sx = _mm512_sub_pd(sx, round_away(sx));
        let sy = _mm512_sub_pd(sy, round_away(sy));
        let sz = _mm512_sub_pd(sz, round_away(sz));
        [
            _mm512_add_pd(
                _mm512_add_pd(_mm512_mul_pd(s1(t.lx), sx), _mm512_mul_pd(xy, sy)),
                _mm512_mul_pd(xz, sz),
            ),
            _mm512_add_pd(_mm512_mul_pd(s1(t.ly), sy), _mm512_mul_pd(yz, sz)),
            _mm512_mul_pd(s1(t.lz), sz),
        ]
    }

    /// `kernel::mul(m, v)` per lane, column-major `m`.
    #[inline(always)]
    unsafe fn mul(m: &[[f64; 3]; 3], v: [V; 3]) -> [V; 3] {
        let mut out = [_mm512_setzero_pd(); 3];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(_mm512_set1_pd(m[0][i]), v[0]),
                    _mm512_mul_pd(_mm512_set1_pd(m[1][i]), v[1]),
                ),
                _mm512_mul_pd(_mm512_set1_pd(m[2][i]), v[2]),
            );
        }
        out
    }

    /// `kernel::general_wrap` per lane.
    #[inline(always)]
    unsafe fn general_wrap8(h: &[[f64; 3]; 3], hinv: &[[f64; 3]; 3], d: [V; 3]) -> [V; 3] {
        let s = mul(hinv, d);
        mul(
            h,
            [
                _mm512_sub_pd(s[0], round_away(s[0])),
                _mm512_sub_pd(s[1], round_away(s[1])),
                _mm512_sub_pd(s[2], round_away(s[2])),
            ],
        )
    }

    /// The engine wrap of eight differences on a lattice that is not
    /// orthorhombic.
    #[inline(always)]
    unsafe fn wrap8(frame: &Frame, d: [V; 3]) -> [V; 3] {
        match frame {
            Frame::Tri(t) => tri_wrap8(t, d),
            Frame::General(h, hinv) => general_wrap8(h, hinv, d),
            Frame::Ortho(_) => unreachable!("an orthorhombic wrap is already Euclidean"),
        }
    }

    /// `selling::babai` per lane.
    #[inline(always)]
    unsafe fn babai8(sl: &Slicer, y: [V; 3]) -> [V; 3] {
        let s1 = _mm512_set1_pd;
        let m = sl.inv;
        let mut z = [_mm512_setzero_pd(); 3];
        for (i, slot) in z.iter_mut().enumerate() {
            let c = _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(s1(m[0][i]), y[0]),
                    _mm512_mul_pd(s1(m[1][i]), y[1]),
                ),
                _mm512_mul_pd(s1(m[2][i]), y[2]),
            );
            *slot = round_away(c);
        }
        let b = sl.basis;
        let mut x = [_mm512_setzero_pd(); 3];
        for (k, slot) in x.iter_mut().enumerate() {
            let back = _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(z[0], s1(b[0][k])),
                    _mm512_mul_pd(z[1], s1(b[1][k])),
                ),
                _mm512_mul_pd(z[2], s1(b[2][k])),
            );
            *slot = _mm512_sub_pd(y[k], back);
        }
        x
    }

    /// One node of `selling::most_violated`'s tree, per lane: the second
    /// candidate wins only when its gain is larger.
    #[inline(always)]
    unsafe fn larger8(a: (__m512i, V, V), b: (__m512i, V, V)) -> (__m512i, V, V) {
        let take = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(b.1, a.1);
        (
            _mm512_mask_blend_epi64(take, a.0, b.0),
            _mm512_mask_blend_pd(take, a.1, b.1),
            _mm512_mask_blend_pd(take, a.2, b.2),
        )
    }

    /// [`Reach::is_far`] for eight lanes: the largest magnitude of three
    /// components, which passes over a NaN.
    #[inline(always)]
    unsafe fn far8(reach: &Reach, d: [V; 3]) -> M {
        const MAX_MAGNITUDE: i32 = 0b1011;
        let xy = _mm512_range_pd::<MAX_MAGNITUDE>(d[0], d[1]);
        let xyz = _mm512_range_pd::<MAX_MAGNITUDE>(xy, d[2]);
        _mm512_cmp_pd_mask::<_CMP_GE_OQ>(xyz, _mm512_set1_pd(reach.far))
    }

    /// [`super::euclid_row`] for eight lanes: the Smith test is a mask,
    /// and the slicer runs on all lanes at once. Each lane keeps the
    /// scalar operation order, its step choice, and its step count (a
    /// lane that has stopped steps by zero), so every lane equals the
    /// per-pair call bit for bit. The mask holds the lanes that have to
    /// take that call instead, because their difference is far.
    #[inline(always)]
    unsafe fn euclid8(sl: &Slicer, reach: &Reach, dp: [V; 3], frac: [V; 3], live: M) -> (V, M) {
        let s1 = _mm512_set1_pd;
        let f2 = norm(frac);
        let smith = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(f2, s1(reach.smith2));
        let far = live & far8(reach, dp);
        if smith & live == live {
            return (f2, far);
        }
        let mut x = if sl.engine_start {
            frac
        } else {
            babai8(sl, dp)
        };
        let mut t = [_mm512_setzero_pd(); 8];
        for (k, slot) in t.iter_mut().enumerate() {
            *slot = _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(x[0], s1(sl.rel[0][k])),
                    _mm512_mul_pd(x[1], s1(sl.rel[1][k])),
                ),
                _mm512_mul_pd(x[2], s1(sl.rel[2][k])),
            );
        }
        let rel = [
            _mm512_loadu_pd(sl.rel[0].as_ptr()),
            _mm512_loadu_pd(sl.rel[1].as_ptr()),
            _mm512_loadu_pd(sl.rel[2].as_ptr()),
        ];
        let idx = |k: i64| _mm512_set1_epi64(k);
        for _ in 0..64 {
            let node = |k: usize| {
                let g = _mm512_sub_pd(_mm512_abs_pd(t[k]), s1(sl.half_n2[k]));
                (idx(k as i64), g, t[k])
            };
            let n01 = larger8(node(0), node(1));
            let n23 = larger8(node(2), node(3));
            let n45 = larger8(node(4), node(5));
            let n03 = larger8(n01, n23);
            let n46 = larger8(n45, node(6));
            let (best, gain, tb) = larger8(n03, n46);
            let zero = _mm512_setzero_pd();
            let step = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(gain, zero);
            let up = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(tb, zero);
            let f = _mm512_mask_blend_pd(step, zero, _mm512_mask_blend_pd(up, s1(-1.0), s1(1.0)));
            for (xc, rc) in x.iter_mut().zip(rel) {
                *xc = _mm512_sub_pd(*xc, _mm512_mul_pd(f, _mm512_permutexvar_pd(best, rc)));
            }
            let mut any: M = 0;
            for (k, slot) in t.iter_mut().enumerate() {
                let g = _mm512_permutexvar_pd(best, _mm512_loadu_pd(sl.gram[k].as_ptr()));
                *slot = _mm512_sub_pd(*slot, _mm512_mul_pd(f, g));
                any |= _mm512_cmp_pd_mask::<_CMP_GT_OQ>(_mm512_abs_pd(*slot), s1(sl.half_n2[k]));
            }
            if any == 0 {
                break;
            }
        }
        let e2 = norm(x);
        let shorter = _mm512_cmp_pd_mask::<_CMP_LT_OQ>(e2, _mm512_mul_pd(s1(SHORTER), f2));
        (
            _mm512_mask_blend_pd(smith, _mm512_mask_blend_pd(shorter, f2, e2), f2),
            far,
        )
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn euclid_pairs(
        e: &Euclid,
        sl: &Slicer,
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) -> bool {
        let mut undecided = false;
        groups(ps.len(), |i, _, m, mo| {
            let d = diff(qs.as_ptr().add(i).cast(), ps.as_ptr().add(i).cast(), m);
            let (r2, far) = euclid8(sl, &e.reach, d, wrap8(&e.frame, d), mo);
            _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, r2);
            if far != 0 {
                far_rows(
                    e,
                    far,
                    |k| (ps[i + k], qs[i + k]),
                    &mut out[i..],
                    &mut undecided,
                );
            }
        });
        undecided
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn euclid_many(
        e: &Euclid,
        sl: &Slicer,
        p: [f64; 3],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) -> bool {
        let pv = splat(p);
        let mut undecided = false;
        groups(qs.len(), |i, _, m, mo| {
            let d = diff_from(qs.as_ptr().add(i).cast(), &pv, m);
            let (r2, far) = euclid8(sl, &e.reach, d, wrap8(&e.frame, d), mo);
            _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, r2);
            if far != 0 {
                far_rows(e, far, |k| (p, qs[i + k]), &mut out[i..], &mut undecided);
            }
        });
        undecided
    }

    /// The per-pair call for the lanes of `far`.
    #[cold]
    #[inline(never)]
    fn far_rows(
        e: &Euclid,
        mut far: M,
        pair: impl Fn(usize) -> ([f64; 3], [f64; 3]),
        out: &mut [f64],
        undecided: &mut bool,
    ) {
        while far != 0 {
            let k = far.trailing_zeros() as usize;
            let (p, q) = pair(k);
            out[k] = euclid_row(e, p, q, undecided);
            far &= far - 1;
        }
    }

    /// Warm start for eight rows: transpose the stored shifts, subtract
    /// `H n`, test the seven relevant vectors. Rows inside the Voronoi
    /// cell store `|x|^2` in the scalar order. The rest are flagged and
    /// take the full search after each chunk of 512 rows, so the rare call
    /// stays out of the vector loop and the chunk is still in cache. A NaN
    /// input fails the test and is flagged too, as in the scalar path.
    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn warm_pairs(
        w: &Warm,
        sl: &Slicer,
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        images: &mut [[i32; 3]],
        out: &mut [f64],
        refused: &mut Refused,
    ) {
        const CHUNK: usize = 512;
        let s1 = _mm512_set1_pd;
        let pick = |i: [i32; 16]| _mm512_loadu_si512(i.as_ptr().cast());
        let ix = pick([0, 3, 6, 9, 12, 15, 18, 21, 0, 0, 0, 0, 0, 0, 0, 0]);
        let iy = pick([1, 4, 7, 10, 13, 16, 19, 22, 0, 0, 0, 0, 0, 0, 0, 0]);
        let iz = pick([2, 5, 8, 11, 14, 17, 20, 23, 0, 0, 0, 0, 0, 0, 0, 0]);
        let h = w.euclid.h;
        let mut flags = [0u8; CHUNK / 8];
        let mut start = 0;
        while start < ps.len() {
            let end = (start + CHUNK).min(ps.len());
            let (pc, qc) = (&ps[start..end], &qs[start..end]);
            let (ic, oc) = (&mut images[start..end], &mut out[start..end]);
            groups(pc.len(), |i, r, m, live| {
                let d = diff(qc.as_ptr().add(i).cast(), pc.as_ptr().add(i).cast(), m);
                let nimg: *const i32 = ic.as_ptr().add(i).cast();
                let k = 3 * r;
                let lo = _mm512_maskz_loadu_epi32(((1u32 << k.min(16)) - 1) as __mmask16, nimg);
                let hi = _mm512_maskz_loadu_epi32(
                    ((1u32 << k.saturating_sub(16)) - 1) as __mmask16,
                    nimg.add(16),
                );
                let axis = |ix: __m512i| {
                    _mm512_cvtepi32_pd(_mm512_castsi512_si256(_mm512_permutex2var_epi32(
                        lo, ix, hi,
                    )))
                };
                let n = [axis(ix), axis(iy), axis(iz)];
                let mut x = [_mm512_setzero_pd(); 3];
                for (c, slot) in x.iter_mut().enumerate() {
                    let l = _mm512_add_pd(
                        _mm512_add_pd(
                            _mm512_mul_pd(s1(h[0][c]), n[0]),
                            _mm512_mul_pd(s1(h[1][c]), n[1]),
                        ),
                        _mm512_mul_pd(s1(h[2][c]), n[2]),
                    );
                    *slot = _mm512_sub_pd(d[c], l);
                }
                let mut outside = far8(&w.euclid.reach, d);
                for kk in 0..7 {
                    let t = _mm512_add_pd(
                        _mm512_add_pd(
                            _mm512_mul_pd(x[0], s1(sl.rel[0][kk])),
                            _mm512_mul_pd(x[1], s1(sl.rel[1][kk])),
                        ),
                        _mm512_mul_pd(x[2], s1(sl.rel[2][kk])),
                    );
                    outside |=
                        _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(_mm512_abs_pd(t), s1(sl.half_n2[kk]));
                }
                outside &= live;
                _mm512_mask_storeu_pd(oc.as_mut_ptr().add(i), live & !outside, norm(x));
                flags[i / 8] = outside;
            });
            for (g, f) in flags.iter_mut().take(pc.len().div_ceil(8)).enumerate() {
                while *f != 0 {
                    let j = 8 * g + f.trailing_zeros() as usize;
                    oc[j] = warm_miss(w, pc[j], qc[j], &mut ic[j], refused);
                    *f &= *f - 1;
                }
            }
            start = end;
        }
    }

    /// Groups of eight rows, then one masked group of `r < 8`.
    #[inline(always)]
    unsafe fn groups(n: usize, mut f: impl FnMut(usize, usize, &[M; 3], M)) {
        let full = masks(8);
        let mut i = 0;
        while i + 8 <= n {
            f(i, 8, &full.0, full.1);
            i += 8;
        }
        if i < n {
            let (m, mo) = masks(n - i);
            f(i, n - i, &m, mo);
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn ortho_pairs(
        l: [f64; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        let k = Ortho::new(l);
        let frame = Frame::Ortho(l);
        let n = ps.len();
        let full = masks(8);
        let (mut i, mut run) = (0, 0);
        // The body stands in the loop: as a closure for [`groups`] it is
        // long enough to become a call per group.
        while i < n {
            let r = (n - i).min(8);
            let (m, mo) = if r == 8 { full } else { masks(r) };
            let d = diff(qs.as_ptr().add(i).cast(), ps.as_ptr().add(i).cast(), &m);
            match ortho_r2(&k, &mut run, d) {
                Some(r2) => _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, r2),
                None => pairs_far(frame, ps, qs, out, i, i + r),
            }
            i += r;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn ortho_many(l: [f64; 3], p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
        let k = Ortho::new(l);
        let frame = Frame::Ortho(l);
        let pv = splat(p);
        let n = qs.len();
        let full = masks(8);
        let (mut i, mut run) = (0, 0);
        // The loop of [`ortho_pairs`].
        while i < n {
            let r = (n - i).min(8);
            let (m, mo) = if r == 8 { full } else { masks(r) };
            let d = diff_from(qs.as_ptr().add(i).cast(), &pv, &m);
            match ortho_r2(&k, &mut run, d) {
                Some(r2) => _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, r2),
                None => many_far(frame, p, qs, out, i, i + r),
            }
            i += r;
        }
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn tri_pairs(t: &Tri, ps: &[[f64; 3]], qs: &[[f64; 3]], out: &mut [f64]) {
        groups(ps.len(), |i, _, m, mo| {
            let d = diff(qs.as_ptr().add(i).cast(), ps.as_ptr().add(i).cast(), m);
            _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, norm(tri_wrap8(t, d)));
        });
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn tri_many(t: &Tri, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
        let pv = splat(p);
        groups(qs.len(), |i, _, m, mo| {
            let d = diff_from(qs.as_ptr().add(i).cast(), &pv, m);
            _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, norm(tri_wrap8(t, d)));
        });
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn tri_wrap(t: &Tri, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
        groups(diffs.len(), |i, _, m, _| {
            let v = load(diffs.as_ptr().add(i).cast(), m);
            let w = tri_wrap8(t, transpose_in(v[0], v[1], v[2]));
            store(
                out.as_mut_ptr().add(i).cast(),
                m,
                transpose_out(w[0], w[1], w[2]),
            );
        });
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn general_pairs(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        groups(ps.len(), |i, _, m, mo| {
            let d = diff(qs.as_ptr().add(i).cast(), ps.as_ptr().add(i).cast(), m);
            _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, norm(general_wrap8(h, hinv, d)));
        });
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn general_many(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        p: [f64; 3],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        let pv = splat(p);
        groups(qs.len(), |i, _, m, mo| {
            let d = diff_from(qs.as_ptr().add(i).cast(), &pv, m);
            _mm512_mask_storeu_pd(out.as_mut_ptr().add(i), mo, norm(general_wrap8(h, hinv, d)));
        });
    }

    #[target_feature(enable = "avx512f,avx512dq")]
    pub(super) unsafe fn general_wrap(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        diffs: &[[f64; 3]],
        out: &mut [[f64; 3]],
    ) {
        groups(diffs.len(), |i, _, m, _| {
            let v = load(diffs.as_ptr().add(i).cast(), m);
            let w = general_wrap8(h, hinv, transpose_in(v[0], v[1], v[2]));
            store(
                out.as_mut_ptr().add(i).cast(),
                m,
                transpose_out(w[0], w[1], w[2]),
            );
        });
    }
}

#[cfg(target_arch = "x86_64")]
mod avx {
    use std::arch::x86_64::*;

    use super::{many_far, many_from, pairs_far, pairs_from, sub, wrap_far, wrap_from, Frame};
    use crate::kernel::Tri;

    type V = __m256d;

    /// Rows `k..k+4` of a packed `[x, y, z]` slice as x, y, z vectors.
    ///
    /// # Safety
    ///
    /// AVX is available and `rows` holds twelve readable doubles.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn load4(rows: *const f64) -> (V, V, V) {
        // x0 y0 z0 x1, y1 z1 x2 y2, z2 x3 y3 z3.
        let [x, y, z] = transpose_in(
            _mm256_loadu_pd(rows),
            _mm256_loadu_pd(rows.add(4)),
            _mm256_loadu_pd(rows.add(8)),
        );
        (x, y, z)
    }

    /// Inverse of [`load4`].
    ///
    /// # Safety
    ///
    /// AVX is available and `rows` holds twelve writable doubles.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn store4(rows: *mut f64, x: V, y: V, z: V) {
        let u = _mm256_unpacklo_pd(x, y);
        let w = _mm256_unpackhi_pd(y, z);
        let v = _mm256_shuffle_pd(z, x, 0b1010);
        _mm256_storeu_pd(rows, _mm256_permute2f128_pd(u, v, 0x20));
        _mm256_storeu_pd(rows.add(4), _mm256_blend_pd(w, u, 0b1100));
        _mm256_storeu_pd(rows.add(8), _mm256_permute2f128_pd(v, w, 0x31));
    }

    /// `kernel::round_away` per lane: add the largest double below one
    /// half with the sign of `x`, then truncate.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn round_away(x: V) -> V {
        let signed = _mm256_or_pd(
            _mm256_and_pd(x, _mm256_set1_pd(-0.0)),
            _mm256_set1_pd(0.499_999_999_999_999_94),
        );
        _mm256_round_pd(_mm256_add_pd(x, signed), 0x0B)
    }

    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn norm(x: V, y: V, z: V) -> V {
        _mm256_add_pd(
            _mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y)),
            _mm256_mul_pd(z, z),
        )
    }

    /// Orthorhombic lanes: lengths, their reciprocals, the lengths clear
    /// of a tie, the sign mask, and the image limit.
    #[derive(Clone, Copy)]
    struct Ortho {
        l: [V; 3],
        recip: [V; 3],
        clear: [V; 3],
        sign: V,
        images: V,
    }

    impl Ortho {
        /// One axis per vector.
        #[target_feature(enable = "avx")]
        #[inline]
        unsafe fn axes(l: [f64; 3]) -> Self {
            let (recip, clear) = super::ortho_scales(l);
            Self::of(each(l), each(recip), each(clear))
        }

        /// The axes in packed-row order.
        #[target_feature(enable = "avx")]
        #[inline]
        unsafe fn packed(l: [f64; 3]) -> Self {
            let (recip, clear) = super::ortho_scales(l);
            Self::of(splat(l), splat(recip), splat(clear))
        }

        #[target_feature(enable = "avx")]
        #[inline]
        unsafe fn of(l: [V; 3], recip: [V; 3], clear: [V; 3]) -> Self {
            Self {
                l,
                recip,
                clear,
                sign: _mm256_set1_pd(-0.0),
                images: _mm256_set1_pd(super::ORTHO_FAST_IMAGES),
            }
        }
    }

    /// One value per vector.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn each(p: [f64; 3]) -> [V; 3] {
        [
            _mm256_set1_pd(p[0]),
            _mm256_set1_pd(p[1]),
            _mm256_set1_pd(p[2]),
        ]
    }

    /// `d - L * floor(d * (1 / L) + 1/2)` per lane, or nothing when a lane
    /// ends next to a tie.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn clear_image(k: &Ortho, d: [V; 3]) -> Option<[V; 3]> {
        let half = _mm256_set1_pd(0.5);
        let mut w = d;
        let mut tie = _mm256_setzero_pd();
        for a in 0..3 {
            let q = _mm256_add_pd(_mm256_mul_pd(d[a], k.recip[a]), half);
            // 0x09: round toward negative infinity, no exception flag.
            let n = _mm256_round_pd(q, 0x09);
            w[a] = _mm256_sub_pd(d[a], _mm256_mul_pd(k.l[a], n));
            let length = _mm256_andnot_pd(k.sign, w[a]);
            tie = _mm256_or_pd(tie, _mm256_cmp_pd(length, k.clear[a], _CMP_NLT_UQ));
        }
        (_mm256_movemask_pd(tie) == 0).then_some(w)
    }

    /// A lane is past the vector form when `|d| / L` reaches
    /// [`super::ORTHO_FAST_IMAGES`], or when `d` is NaN.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn out_of_fast(l: &[V; 3], images: V, sign: V, d: [V; 3]) -> bool {
        let mut over = _mm256_setzero_pd();
        for a in 0..3 {
            let ax = _mm256_andnot_pd(sign, d[a]);
            let lim = _mm256_mul_pd(l[a], images);
            over = _mm256_or_pd(over, _mm256_cmp_pd(ax, lim, _CMP_NLT_UQ));
        }
        _mm256_movemask_pd(over) != 0
    }

    /// `d - L * floor(d / L + 1/2)` per lane, the first line of the far
    /// form of `kernel::wrap_half`.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn floor_image(l: V, d: V) -> V {
        let q = _mm256_add_pd(_mm256_div_pd(d, l), _mm256_set1_pd(0.5));
        _mm256_sub_pd(d, _mm256_mul_pd(l, floor_fast(q)))
    }

    /// The two selects that end both forms of `kernel::wrap_half`. An
    /// unselected lane adds `+0.0`, so `-0.0` comes back as `+0.0`.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn into_half(l: V, x: V) -> V {
        let half = _mm256_mul_pd(_mm256_set1_pd(0.5), l);
        let neg_half = _mm256_sub_pd(_mm256_setzero_pd(), half);
        let up = _mm256_cmp_pd(x, neg_half, _CMP_LT_OQ);
        let x = _mm256_add_pd(x, _mm256_and_pd(up, l));
        let down = _mm256_cmp_pd(x, half, _CMP_GE_OQ);
        _mm256_sub_pd(x, _mm256_and_pd(down, l))
    }

    /// One axis of `kernel::ortho_dist2` for a lane less than one box
    /// length away, and `L - abs(d)`, whose sign marks a lane that is
    /// further.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn near_axis(k: &Ortho, a: usize, d: V) -> (V, V) {
        let ax = _mm256_andnot_pd(k.sign, d);
        let bx = _mm256_sub_pd(k.l[a], ax);
        // The first operand where it is smaller, else the second.
        (_mm256_min_pd(bx, ax), bx)
    }

    /// Squares of rows less than one box apart, or nothing when a row is
    /// further away.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn near_r2(k: &Ortho, d: [V; 3]) -> Option<V> {
        let (x, far_x) = near_axis(k, 0, d[0]);
        let (y, far_y) = near_axis(k, 1, d[1]);
        let (z, far_z) = near_axis(k, 2, d[2]);
        if _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(far_x, far_y), far_z)) != 0 {
            return None;
        }
        Some(norm(x, y, z))
    }

    /// Squares of rows at any distance. Valid when [`out_of_fast`] is
    /// false.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn far_r2(k: &Ortho, d: [V; 3]) -> V {
        if let Some(image) = clear_image(k, d) {
            return norm(image[0], image[1], image[2]);
        }
        let mut w = d;
        for a in 0..3 {
            let (length, far) = near_axis(k, a, d[a]);
            w[a] = length;
            if _mm256_movemask_pd(far) != 0 {
                let image = into_half(k.l[a], floor_image(k.l[a], d[a]));
                w[a] = _mm256_blendv_pd(length, image, far);
            }
        }
        norm(w[0], w[1], w[2])
    }

    /// `kernel::ortho_dist2` per lane, or nothing when the group has to
    /// take that call. `run` counts the groups that go without the test
    /// for near rows, none at the start of a batch.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn ortho_r2(k: &Ortho, run: &mut u32, d: [V; 3]) -> Option<V> {
        if *run == 0 {
            if let Some(r2) = near_r2(k, d) {
                return Some(r2);
            }
            *run = super::ORTHO_FAR_RUN;
        }
        *run -= 1;
        if out_of_fast(&k.l, k.images, k.sign, d) {
            return None;
        }
        Some(far_r2(k, d))
    }

    /// Restricted triclinic lanes, broadcast once per batch.
    #[derive(Clone, Copy)]
    struct Lamda {
        l: [V; 3],
        xy: V,
        xz: V,
        yz: V,
        inv: [V; 3],
    }

    impl Lamda {
        #[target_feature(enable = "avx")]
        #[inline]
        unsafe fn new(t: &Tri) -> Self {
            Self {
                l: [
                    _mm256_set1_pd(t.lx),
                    _mm256_set1_pd(t.ly),
                    _mm256_set1_pd(t.lz),
                ],
                xy: _mm256_set1_pd(t.xy),
                xz: _mm256_set1_pd(t.xz),
                yz: _mm256_set1_pd(t.yz),
                inv: [
                    _mm256_set1_pd(t.inv_lx),
                    _mm256_set1_pd(t.inv_ly),
                    _mm256_set1_pd(t.inv_lz),
                ],
            }
        }
    }

    /// `Tri::wrap` per lane, same operations in the same order.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn tri_wrap4(k: &Lamda, d: [V; 3]) -> [V; 3] {
        let sz = _mm256_mul_pd(d[2], k.inv[2]);
        let sy = _mm256_mul_pd(_mm256_sub_pd(d[1], _mm256_mul_pd(k.yz, sz)), k.inv[1]);
        let sx = _mm256_mul_pd(
            _mm256_sub_pd(
                _mm256_sub_pd(d[0], _mm256_mul_pd(k.xy, sy)),
                _mm256_mul_pd(k.xz, sz),
            ),
            k.inv[0],
        );
        let sx = _mm256_sub_pd(sx, round_away(sx));
        let sy = _mm256_sub_pd(sy, round_away(sy));
        let sz = _mm256_sub_pd(sz, round_away(sz));
        [
            _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(k.l[0], sx), _mm256_mul_pd(k.xy, sy)),
                _mm256_mul_pd(k.xz, sz),
            ),
            _mm256_add_pd(_mm256_mul_pd(k.l[1], sy), _mm256_mul_pd(k.yz, sz)),
            _mm256_mul_pd(k.l[2], sz),
        ]
    }

    /// `kernel::mul(m, v)` per lane, column-major `m`.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn mul(m: &[[f64; 3]; 3], v: [V; 3]) -> [V; 3] {
        let mut out = [_mm256_setzero_pd(); 3];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(_mm256_broadcast_sd(&m[0][i]), v[0]),
                    _mm256_mul_pd(_mm256_broadcast_sd(&m[1][i]), v[1]),
                ),
                _mm256_mul_pd(_mm256_broadcast_sd(&m[2][i]), v[2]),
            );
        }
        out
    }

    /// `kernel::general_wrap` per lane.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn general_wrap4(h: &[[f64; 3]; 3], hinv: &[[f64; 3]; 3], d: [V; 3]) -> [V; 3] {
        let s = mul(hinv, d);
        let s = [
            _mm256_sub_pd(s[0], round_away(s[0])),
            _mm256_sub_pd(s[1], round_away(s[1])),
            _mm256_sub_pd(s[2], round_away(s[2])),
        ];
        mul(h, s)
    }

    /// Transpose three packed vectors (four rows) into x, y, z.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn transpose_in(a: V, b: V, c: V) -> [V; 3] {
        let u = _mm256_blend_pd(a, b, 0b1100);
        let v = _mm256_permute2f128_pd(a, c, 0x21);
        let w = _mm256_blend_pd(b, c, 0b1100);
        [
            _mm256_shuffle_pd(u, v, 0b1010),
            _mm256_shuffle_pd(u, w, 0b0101),
            _mm256_shuffle_pd(v, w, 0b1010),
        ]
    }

    /// `qs[k] - ps[k]` for four rows. The subtraction is per element, so
    /// it runs on the packed rows and only the difference is transposed.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn diff4(qs: *const f64, ps: *const f64) -> [V; 3] {
        transpose_in(
            _mm256_sub_pd(_mm256_loadu_pd(qs), _mm256_loadu_pd(ps)),
            _mm256_sub_pd(_mm256_loadu_pd(qs.add(4)), _mm256_loadu_pd(ps.add(4))),
            _mm256_sub_pd(_mm256_loadu_pd(qs.add(8)), _mm256_loadu_pd(ps.add(8))),
        )
    }

    /// `qs[k] - p` for four rows, with `p` laid out as packed rows.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn diff4_from(qs: *const f64, p: &[V; 3]) -> [V; 3] {
        transpose_in(
            _mm256_sub_pd(_mm256_loadu_pd(qs), p[0]),
            _mm256_sub_pd(_mm256_loadu_pd(qs.add(4)), p[1]),
            _mm256_sub_pd(_mm256_loadu_pd(qs.add(8)), p[2]),
        )
    }

    /// Per-axis values repeated in packed-row order: `[x y z x]`,
    /// `[y z x y]`, `[z x y z]`, the layout of four rows in three loads.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn splat(p: [f64; 3]) -> [V; 3] {
        [
            _mm256_setr_pd(p[0], p[1], p[2], p[0]),
            _mm256_setr_pd(p[1], p[2], p[0], p[1]),
            _mm256_setr_pd(p[2], p[0], p[1], p[2]),
        ]
    }

    /// `floor_fast` per lane: truncate toward zero, then subtract one
    /// when that integer is above the input.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn floor_fast(x: V) -> V {
        let t = _mm256_round_pd(x, 0x0B);
        let down = _mm256_sub_pd(t, _mm256_set1_pd(1.0));
        let gt = _mm256_cmp_pd(t, x, _CMP_GT_OQ);
        _mm256_blendv_pd(t, down, gt)
    }

    /// [`into_half`] on every axis.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn into_half_box(k: &Ortho, w: [V; 3]) -> [V; 3] {
        [
            into_half(k.l[0], w[0]),
            into_half(k.l[1], w[1]),
            into_half(k.l[2], w[2]),
        ]
    }

    /// The lanes one box length away or more, per axis.
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn far_lanes(k: &Ortho, d: [V; 3]) -> [V; 3] {
        let mut far = d;
        for a in 0..3 {
            far[a] = _mm256_cmp_pd(_mm256_andnot_pd(k.sign, d[a]), k.l[a], _CMP_GE_OQ);
        }
        far
    }

    /// `kernel::ortho_wrap` on packed rows, or nothing when the group has
    /// to take that call. Each lane meets the length in the same lane of
    /// `k`. `run` is that of [`ortho_r2`].
    #[target_feature(enable = "avx")]
    #[inline]
    unsafe fn ortho_wrap_packed(k: &Ortho, run: &mut u32, d: [V; 3]) -> Option<[V; 3]> {
        if *run == 0 {
            let far = far_lanes(k, d);
            if _mm256_movemask_pd(_mm256_or_pd(_mm256_or_pd(far[0], far[1]), far[2])) == 0 {
                return Some(into_half_box(k, d));
            }
            *run = super::ORTHO_FAR_RUN;
        }
        *run -= 1;
        if out_of_fast(&k.l, k.images, k.sign, d) {
            return None;
        }
        if let Some(image) = clear_image(k, d) {
            // `-0.0` comes back as `+0.0`.
            let zero = _mm256_setzero_pd();
            return Some([
                _mm256_add_pd(image[0], zero),
                _mm256_add_pd(image[1], zero),
                _mm256_add_pd(image[2], zero),
            ]);
        }
        let far = far_lanes(k, d);
        let mut w = d;
        for a in 0..3 {
            w[a] = _mm256_blendv_pd(d[a], floor_image(k.l[a], d[a]), far[a]);
        }
        Some(into_half_box(k, w))
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn ortho_pairs(
        l: [f64; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        let k = Ortho::axes(l);
        let frame = Frame::Ortho(l);
        let n = ps.len();
        let (mut i, mut run) = (0, 0);
        while i + 4 <= n {
            let d = diff4(qs.as_ptr().add(i).cast(), ps.as_ptr().add(i).cast());
            match ortho_r2(&k, &mut run, d) {
                Some(r2) => _mm256_storeu_pd(out.as_mut_ptr().add(i), r2),
                None => pairs_far(frame, ps, qs, out, i, i + 4),
            }
            i += 4;
        }
        pairs_from(frame, ps, qs, out, i, n);
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn ortho_many(l: [f64; 3], p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
        let k = Ortho::axes(l);
        let frame = Frame::Ortho(l);
        let pv = splat(p);
        let n = qs.len();
        let (mut i, mut run) = (0, 0);
        while i + 4 <= n {
            let d = diff4_from(qs.as_ptr().add(i).cast(), &pv);
            match ortho_r2(&k, &mut run, d) {
                Some(r2) => _mm256_storeu_pd(out.as_mut_ptr().add(i), r2),
                None => many_far(frame, p, qs, out, i, i + 4),
            }
            i += 4;
        }
        many_from(frame, p, qs, out, i, n);
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn ortho_wrap(l: [f64; 3], diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
        let k = Ortho::packed(l);
        let frame = Frame::Ortho(l);
        let n = diffs.len();
        let (mut i, mut run) = (0, 0);
        while i + 4 <= n {
            let src: *const f64 = diffs.as_ptr().add(i).cast();
            let d = [
                _mm256_loadu_pd(src),
                _mm256_loadu_pd(src.add(4)),
                _mm256_loadu_pd(src.add(8)),
            ];
            match ortho_wrap_packed(&k, &mut run, d) {
                Some(w) => {
                    let dst: *mut f64 = out.as_mut_ptr().add(i).cast();
                    _mm256_storeu_pd(dst, w[0]);
                    _mm256_storeu_pd(dst.add(4), w[1]);
                    _mm256_storeu_pd(dst.add(8), w[2]);
                }
                None => wrap_far(frame, diffs, out, i, i + 4),
            }
            i += 4;
        }
        wrap_from(frame, diffs, out, i, n);
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn tri_pairs(t: &Tri, ps: &[[f64; 3]], qs: &[[f64; 3]], out: &mut [f64]) {
        let k = Lamda::new(t);
        let n = ps.len();
        let mut i = 0;
        while i + 4 <= n {
            let d = diff4(qs.as_ptr().add(i).cast(), ps.as_ptr().add(i).cast());
            let w = tri_wrap4(&k, d);
            _mm256_storeu_pd(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
            i += 4;
        }
        let frame = Frame::Tri(*t);
        for j in i..n {
            out[j] = frame.dist2(sub(qs[j], ps[j]));
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn tri_many(t: &Tri, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
        let k = Lamda::new(t);
        let pv = splat(p);
        let n = qs.len();
        let mut i = 0;
        while i + 4 <= n {
            let d = diff4_from(qs.as_ptr().add(i).cast(), &pv);
            let w = tri_wrap4(&k, d);
            _mm256_storeu_pd(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
            i += 4;
        }
        let frame = Frame::Tri(*t);
        for j in i..n {
            out[j] = frame.dist2(sub(qs[j], p));
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn tri_wrap(t: &Tri, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
        let k = Lamda::new(t);
        let n = diffs.len();
        let mut i = 0;
        while i + 4 <= n {
            let (x, y, z) = load4(diffs.as_ptr().add(i).cast());
            let w = tri_wrap4(&k, [x, y, z]);
            store4(out.as_mut_ptr().add(i).cast(), w[0], w[1], w[2]);
            i += 4;
        }
        let frame = Frame::Tri(*t);
        for j in i..n {
            out[j] = frame.wrap(diffs[j]);
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn general_pairs(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        ps: &[[f64; 3]],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        let n = ps.len();
        let mut i = 0;
        while i + 4 <= n {
            let d = diff4(qs.as_ptr().add(i).cast(), ps.as_ptr().add(i).cast());
            let w = general_wrap4(h, hinv, d);
            _mm256_storeu_pd(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
            i += 4;
        }
        let frame = Frame::General(*h, *hinv);
        for j in i..n {
            out[j] = frame.dist2(sub(qs[j], ps[j]));
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn general_many(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        p: [f64; 3],
        qs: &[[f64; 3]],
        out: &mut [f64],
    ) {
        let pv = splat(p);
        let n = qs.len();
        let mut i = 0;
        while i + 4 <= n {
            let d = diff4_from(qs.as_ptr().add(i).cast(), &pv);
            let w = general_wrap4(h, hinv, d);
            _mm256_storeu_pd(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
            i += 4;
        }
        let frame = Frame::General(*h, *hinv);
        for j in i..n {
            out[j] = frame.dist2(sub(qs[j], p));
        }
    }

    #[target_feature(enable = "avx")]
    pub(super) unsafe fn general_wrap(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        diffs: &[[f64; 3]],
        out: &mut [[f64; 3]],
    ) {
        let n = diffs.len();
        let mut i = 0;
        while i + 4 <= n {
            let (x, y, z) = load4(diffs.as_ptr().add(i).cast());
            let w = general_wrap4(h, hinv, [x, y, z]);
            store4(out.as_mut_ptr().add(i).cast(), w[0], w[1], w[2]);
            i += 4;
        }
        let frame = Frame::General(*h, *hinv);
        for j in i..n {
            out[j] = frame.wrap(diffs[j]);
        }
    }
}

/// Two lanes. Each lane runs the scalar operations in the scalar order.
/// A row past one orthorhombic image, and the odd tail, run the scalar code.
#[cfg(target_arch = "aarch64")]
mod neon {
    use core::arch::aarch64::*;

    use super::{sub, Frame};
    use crate::kernel::Tri;

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn norm(x: float64x2_t, y: float64x2_t, z: float64x2_t) -> float64x2_t {
        vaddq_f64(vaddq_f64(vmulq_f64(x, x), vmulq_f64(y, y)), vmulq_f64(z, z))
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn load2(rows: *const f64) -> [float64x2_t; 3] {
        let v = vld3q_f64(rows);
        [v.0, v.1, v.2]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn store2(rows: *mut f64, x: float64x2_t, y: float64x2_t, z: float64x2_t) {
        vst3q_f64(rows, float64x2x3_t(x, y, z));
    }

    /// A lane is past the vector form when `|d| / L` reaches
    /// [`super::ORTHO_FAST_IMAGES`], or when `d` is NaN.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn out_of_fast(l: [float64x2_t; 3], d: [float64x2_t; 3]) -> bool {
        let scale = vdupq_n_f64(super::ORTHO_FAST_IMAGES);
        let mut ok = vdupq_n_u64(u64::MAX);
        for a in 0..3 {
            let lim = vmulq_f64(l[a], scale);
            ok = vandq_u64(ok, vcltq_f64(vabsq_f64(d[a]), lim));
        }
        let mut bits = [0u64; 2];
        vst1q_u64(bits.as_mut_ptr(), ok);
        bits[0] != u64::MAX || bits[1] != u64::MAX
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn any(lanes: uint64x2_t) -> bool {
        vmaxvq_u32(vreinterpretq_u32_u64(lanes)) != 0
    }

    /// Orthorhombic lanes: lengths, their reciprocals, and the lengths
    /// clear of a tie.
    #[derive(Clone, Copy)]
    struct Ortho {
        l: [float64x2_t; 3],
        recip: [float64x2_t; 3],
        clear: [float64x2_t; 3],
    }

    impl Ortho {
        #[inline]
        #[target_feature(enable = "neon")]
        unsafe fn new(l: [f64; 3]) -> Self {
            let (recip, clear) = super::ortho_scales(l);
            Self {
                l: each(l),
                recip: each(recip),
                clear: each(clear),
            }
        }
    }

    /// One value per vector.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn each(p: [f64; 3]) -> [float64x2_t; 3] {
        [vdupq_n_f64(p[0]), vdupq_n_f64(p[1]), vdupq_n_f64(p[2])]
    }

    /// `d - L * floor(d * (1 / L) + 1/2)` per lane, or nothing when a lane
    /// ends next to a tie.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn clear_image(k: &Ortho, d: [float64x2_t; 3]) -> Option<[float64x2_t; 3]> {
        let half = vdupq_n_f64(0.5);
        let mut w = d;
        let mut clear = vdupq_n_u64(u64::MAX);
        for a in 0..3 {
            let n = vrndmq_f64(vaddq_f64(vmulq_f64(d[a], k.recip[a]), half));
            w[a] = vsubq_f64(d[a], vmulq_f64(k.l[a], n));
            clear = vandq_u64(clear, vcaltq_f64(w[a], k.clear[a]));
        }
        (vminvq_u32(vreinterpretq_u32_u64(clear)) != 0).then_some(w)
    }

    /// `kernel::wrap_half` per lane. An unselected lane adds `+0.0`, so
    /// `-0.0` comes back as `+0.0`.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn wrap_half(d: float64x2_t, length: float64x2_t) -> float64x2_t {
        let zero = vdupq_n_f64(0.0);
        let half = vmulq_f64(vdupq_n_f64(0.5), length);
        let far = vcageq_f64(d, length);
        let mut w = d;
        if any(far) {
            let q = vaddq_f64(vdivq_f64(d, length), vdupq_n_f64(0.5));
            let image = crate::kernel::neonf::floor_fast(q);
            w = vbslq_f64(far, vsubq_f64(d, vmulq_f64(length, image)), d);
        }
        w = vaddq_f64(w, vbslq_f64(vcltq_f64(w, vnegq_f64(half)), length, zero));
        vsubq_f64(w, vbslq_f64(vcgeq_f64(w, half), length, zero))
    }

    /// One axis of `kernel::ortho_dist2` for a lane less than one box
    /// length away, and the lanes that are further.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn near_axis(l: float64x2_t, d: float64x2_t) -> (float64x2_t, uint64x2_t) {
        let ax = vabsq_f64(d);
        let bx = vsubq_f64(l, ax);
        (vminq_f64(bx, ax), vcltzq_f64(bx))
    }

    /// Squares of rows less than one box apart, or nothing when a row is
    /// further away.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn near_r2(k: &Ortho, d: [float64x2_t; 3]) -> Option<float64x2_t> {
        let (x, far_x) = near_axis(k.l[0], d[0]);
        let (y, far_y) = near_axis(k.l[1], d[1]);
        let (z, far_z) = near_axis(k.l[2], d[2]);
        if any(vorrq_u64(vorrq_u64(far_x, far_y), far_z)) {
            return None;
        }
        Some(norm(x, y, z))
    }

    /// Squares of rows at any distance. Valid when [`out_of_fast`] is
    /// false.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn far_r2(k: &Ortho, d: [float64x2_t; 3]) -> float64x2_t {
        if let Some(image) = clear_image(k, d) {
            return norm(image[0], image[1], image[2]);
        }
        let mut w = d;
        for a in 0..3 {
            let (length, far) = near_axis(k.l[a], d[a]);
            w[a] = length;
            if any(far) {
                w[a] = vbslq_f64(far, wrap_half(d[a], k.l[a]), length);
            }
        }
        norm(w[0], w[1], w[2])
    }

    /// `kernel::ortho_dist2` per lane, or nothing when the group has to
    /// take that call. `run` counts the groups that go without the test
    /// for near rows, none at the start of a batch.
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ortho_r2(k: &Ortho, run: &mut u32, d: [float64x2_t; 3]) -> Option<float64x2_t> {
        if *run == 0 {
            if let Some(r2) = near_r2(k, d) {
                return Some(r2);
            }
            *run = super::ORTHO_FAR_RUN;
        }
        *run -= 1;
        if out_of_fast(k.l, d) {
            return None;
        }
        Some(far_r2(k, d))
    }

    /// `kernel::ortho_wrap` per lane, or nothing when the group has to
    /// take that call. `run` is that of [`ortho_r2`].
    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn ortho_wrap(
        k: &Ortho,
        run: &mut u32,
        d: [float64x2_t; 3],
    ) -> Option<[float64x2_t; 3]> {
        let mut near = false;
        if *run == 0 {
            let far = vorrq_u64(
                vorrq_u64(vcageq_f64(d[0], k.l[0]), vcageq_f64(d[1], k.l[1])),
                vcageq_f64(d[2], k.l[2]),
            );
            near = !any(far);
            if !near {
                *run = super::ORTHO_FAR_RUN;
            }
        }
        if !near {
            *run -= 1;
            if out_of_fast(k.l, d) {
                return None;
            }
            if let Some(image) = clear_image(k, d) {
                // `-0.0` comes back as `+0.0`.
                let zero = vdupq_n_f64(0.0);
                return Some([
                    vaddq_f64(image[0], zero),
                    vaddq_f64(image[1], zero),
                    vaddq_f64(image[2], zero),
                ]);
            }
        }
        Some([
            wrap_half(d[0], k.l[0]),
            wrap_half(d[1], k.l[1]),
            wrap_half(d[2], k.l[2]),
        ])
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn tri_wrap2(t: &Tri, d: [float64x2_t; 3]) -> [float64x2_t; 3] {
        let sz = vmulq_f64(d[2], vdupq_n_f64(t.inv_lz));
        let sy = vmulq_f64(
            vsubq_f64(d[1], vmulq_f64(vdupq_n_f64(t.yz), sz)),
            vdupq_n_f64(t.inv_ly),
        );
        let sx = vmulq_f64(
            vsubq_f64(
                vsubq_f64(d[0], vmulq_f64(vdupq_n_f64(t.xy), sy)),
                vmulq_f64(vdupq_n_f64(t.xz), sz),
            ),
            vdupq_n_f64(t.inv_lx),
        );
        let sx = vsubq_f64(sx, crate::kernel::neonf::round_away(sx));
        let sy = vsubq_f64(sy, crate::kernel::neonf::round_away(sy));
        let sz = vsubq_f64(sz, crate::kernel::neonf::round_away(sz));
        [
            vaddq_f64(
                vaddq_f64(
                    vmulq_f64(vdupq_n_f64(t.lx), sx),
                    vmulq_f64(vdupq_n_f64(t.xy), sy),
                ),
                vmulq_f64(vdupq_n_f64(t.xz), sz),
            ),
            vaddq_f64(
                vmulq_f64(vdupq_n_f64(t.ly), sy),
                vmulq_f64(vdupq_n_f64(t.yz), sz),
            ),
            vmulq_f64(vdupq_n_f64(t.lz), sz),
        ]
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn mul(m: &[[f64; 3]; 3], v: [float64x2_t; 3]) -> [float64x2_t; 3] {
        let mut out = [vdupq_n_f64(0.0); 3];
        for (i, slot) in out.iter_mut().enumerate() {
            *slot = vaddq_f64(
                vaddq_f64(
                    vmulq_f64(vdupq_n_f64(m[0][i]), v[0]),
                    vmulq_f64(vdupq_n_f64(m[1][i]), v[1]),
                ),
                vmulq_f64(vdupq_n_f64(m[2][i]), v[2]),
            );
        }
        out
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn general_wrap2(
        h: &[[f64; 3]; 3],
        hinv: &[[f64; 3]; 3],
        d: [float64x2_t; 3],
    ) -> [float64x2_t; 3] {
        let s = mul(hinv, d);
        let s = [
            vsubq_f64(s[0], crate::kernel::neonf::round_away(s[0])),
            vsubq_f64(s[1], crate::kernel::neonf::round_away(s[1])),
            vsubq_f64(s[2], crate::kernel::neonf::round_away(s[2])),
        ];
        mul(h, s)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn pairs(frame: Frame, ps: &[[f64; 3]], qs: &[[f64; 3]], out: &mut [f64]) {
        let n = ps.len();
        let mut i = 0usize;
        match frame {
            Frame::Ortho(l) => {
                let k = Ortho::new(l);
                let mut run = 0;
                while i + 2 <= n {
                    let q = load2(qs.as_ptr().add(i).cast());
                    let p = load2(ps.as_ptr().add(i).cast());
                    let d = [
                        vsubq_f64(q[0], p[0]),
                        vsubq_f64(q[1], p[1]),
                        vsubq_f64(q[2], p[2]),
                    ];
                    if let Some(r2) = ortho_r2(&k, &mut run, d) {
                        vst1q_f64(out.as_mut_ptr().add(i), r2);
                    } else {
                        out[i] = frame.dist2(sub(qs[i], ps[i]));
                        out[i + 1] = frame.dist2(sub(qs[i + 1], ps[i + 1]));
                    }
                    i += 2;
                }
            }
            Frame::Tri(t) => {
                while i + 2 <= n {
                    let q = load2(qs.as_ptr().add(i).cast());
                    let p = load2(ps.as_ptr().add(i).cast());
                    let d = [
                        vsubq_f64(q[0], p[0]),
                        vsubq_f64(q[1], p[1]),
                        vsubq_f64(q[2], p[2]),
                    ];
                    let w = tri_wrap2(&t, d);
                    vst1q_f64(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
                    i += 2;
                }
            }
            Frame::General(h, hinv) => {
                while i + 2 <= n {
                    let q = load2(qs.as_ptr().add(i).cast());
                    let p = load2(ps.as_ptr().add(i).cast());
                    let d = [
                        vsubq_f64(q[0], p[0]),
                        vsubq_f64(q[1], p[1]),
                        vsubq_f64(q[2], p[2]),
                    ];
                    let w = general_wrap2(&h, &hinv, d);
                    vst1q_f64(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
                    i += 2;
                }
            }
        }
        for j in i..n {
            out[j] = frame.dist2(sub(qs[j], ps[j]));
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn many(frame: Frame, p: [f64; 3], qs: &[[f64; 3]], out: &mut [f64]) {
        let n = qs.len();
        let pv = [vdupq_n_f64(p[0]), vdupq_n_f64(p[1]), vdupq_n_f64(p[2])];
        let mut i = 0usize;
        match frame {
            Frame::Ortho(l) => {
                let k = Ortho::new(l);
                let mut run = 0;
                while i + 2 <= n {
                    let q = load2(qs.as_ptr().add(i).cast());
                    let d = [
                        vsubq_f64(q[0], pv[0]),
                        vsubq_f64(q[1], pv[1]),
                        vsubq_f64(q[2], pv[2]),
                    ];
                    if let Some(r2) = ortho_r2(&k, &mut run, d) {
                        vst1q_f64(out.as_mut_ptr().add(i), r2);
                    } else {
                        out[i] = frame.dist2(sub(qs[i], p));
                        out[i + 1] = frame.dist2(sub(qs[i + 1], p));
                    }
                    i += 2;
                }
            }
            Frame::Tri(t) => {
                while i + 2 <= n {
                    let q = load2(qs.as_ptr().add(i).cast());
                    let d = [
                        vsubq_f64(q[0], pv[0]),
                        vsubq_f64(q[1], pv[1]),
                        vsubq_f64(q[2], pv[2]),
                    ];
                    let w = tri_wrap2(&t, d);
                    vst1q_f64(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
                    i += 2;
                }
            }
            Frame::General(h, hinv) => {
                while i + 2 <= n {
                    let q = load2(qs.as_ptr().add(i).cast());
                    let d = [
                        vsubq_f64(q[0], pv[0]),
                        vsubq_f64(q[1], pv[1]),
                        vsubq_f64(q[2], pv[2]),
                    ];
                    let w = general_wrap2(&h, &hinv, d);
                    vst1q_f64(out.as_mut_ptr().add(i), norm(w[0], w[1], w[2]));
                    i += 2;
                }
            }
        }
        for j in i..n {
            out[j] = frame.dist2(sub(qs[j], p));
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn wrap(frame: Frame, diffs: &[[f64; 3]], out: &mut [[f64; 3]]) {
        let n = diffs.len();
        let mut i = 0usize;
        match frame {
            Frame::Ortho(l) => {
                let k = Ortho::new(l);
                let mut run = 0;
                while i + 2 <= n {
                    let d = load2(diffs.as_ptr().add(i).cast());
                    if let Some(w) = ortho_wrap(&k, &mut run, d) {
                        store2(out.as_mut_ptr().add(i).cast(), w[0], w[1], w[2]);
                    } else {
                        out[i] = frame.wrap(diffs[i]);
                        out[i + 1] = frame.wrap(diffs[i + 1]);
                    }
                    i += 2;
                }
            }
            Frame::Tri(t) => {
                while i + 2 <= n {
                    let d = load2(diffs.as_ptr().add(i).cast());
                    let w = tri_wrap2(&t, d);
                    store2(out.as_mut_ptr().add(i).cast(), w[0], w[1], w[2]);
                    i += 2;
                }
            }
            Frame::General(h, hinv) => {
                while i + 2 <= n {
                    let d = load2(diffs.as_ptr().add(i).cast());
                    let w = general_wrap2(&h, &hinv, d);
                    store2(out.as_mut_ptr().add(i).cast(), w[0], w[1], w[2]);
                    i += 2;
                }
            }
        }
        for j in i..n {
            out[j] = frame.wrap(diffs[j]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ORTHO_CLEAR_OF_TIE, ORTHO_FAST_IMAGES};
    use crate::Cell;

    /// Where the ordinary reduction gives up and the certified search
    /// refuses, the engine wrap is not an answer.
    #[test]
    fn a_refusal_after_an_unfinished_reduction_is_reported() {
        use super::{euclid_row, warm_row, Euclid, Refused, Warm};
        let cell = cells().pop().unwrap();
        let basis = crate::selling::CachedBasis::unfinished();
        let euclid = Euclid {
            h: cell.h(),
            frame: cell.frame(),
            reach: cell.reach(),
            basis: &basis,
        };
        let (p, q) = ([0.0; 3], [5.0, 4.0, 4.0]);
        let mut undecided = false;
        assert!(euclid_row(&euclid, p, q, &mut undecided).is_nan());
        assert!(undecided);
        let warm = Warm {
            euclid,
            hinv: cell.hinv(),
        };
        let (mut image, mut refused) = ([7; 3], Refused::default());
        assert!(warm_row(&warm, None, p, q, &mut image, &mut refused).is_nan());
        assert!(refused.undecided && !refused.shift);
        assert_eq!(image, [7; 3]);
    }

    #[test]
    fn a_stored_shift_takes_every_i32() {
        let (low, high) = (f64::from(i32::MIN), f64::from(i32::MAX));
        let ends = super::stored_shift([low, high, 0.0]);
        assert_eq!(ends, Some([i32::MIN, i32::MAX, 0]));
        assert_eq!(super::stored_shift([low - 1.0, 0.0, 0.0]), None);
        assert_eq!(super::stored_shift([0.0, high + 1.0, 0.0]), None);
        assert_eq!(super::stored_shift([f64::NAN; 3]), None);
    }

    fn cells() -> Vec<Cell> {
        vec![
            Cell::ortho(10.0, 11.0, 12.0).unwrap(),
            Cell::from_vectors(
                [10.0, 0.0, 0.0],
                [5.0, 8.660254037844386, 0.0],
                [0.0, 0.0, 10.0],
                [0.0; 3],
            )
            .unwrap(),
            Cell::from_vectors(
                [-7.0, 0.0, 0.0],
                [2.5, 9.0, 0.0],
                [-1.0, 3.0, -11.0],
                [0.0; 3],
            )
            .unwrap(),
            Cell::from_vectors(
                [9.0, 3.0, 2.0],
                [1.0, 9.0, -2.0],
                [-1.5, 2.0, 9.5],
                [0.0; 3],
            )
            .unwrap(),
        ]
    }

    /// The warm start against the full search: from zero shifts, then
    /// after a small step with the shifts it stored. Every stored shift
    /// reproduces the reported distance, and the vector kernel equals the
    /// scalar warm path bit for bit.
    #[test]
    fn warm_start_matches_the_full_search() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let euclid_cells = [
            Cell::from_vectors(
                [10.0, 0.0, 0.0],
                [5.0, 8.660254037844386, 0.0],
                [0.0, 0.0, 10.0],
                [0.0; 3],
            )
            .unwrap(),
            Cell::from_vectors(
                [1.0, 0.0, 0.0],
                [0.99, 0.01, 0.0],
                [0.0, 0.0, 1.0],
                [0.0; 3],
            )
            .unwrap(),
            Cell::from_vectors(
                [9.0, 3.0, 2.0],
                [1.0, 9.0, -2.0],
                [-1.5, 2.0, 9.5],
                [0.0; 3],
            )
            .unwrap(),
            Cell::from_vectors(
                [6.0, 0.0, 0.0],
                [5.0, 4.0, 0.0],
                [-4.0, 3.5, 5.0],
                [1.0, 2.0, 3.0],
            )
            .unwrap(),
        ];
        for cell in euclid_cells {
            for span in [0.3, 4.0, 25.0] {
                let n = 203;
                let ps: Vec<[f64; 3]> = (0..n)
                    .map(|_| [unit() * 10.0, unit() * 10.0, unit() * 10.0])
                    .collect();
                let mut qs: Vec<[f64; 3]> = ps
                    .iter()
                    .map(|p| {
                        [
                            p[0] + (unit() - 0.5) * span,
                            p[1] + (unit() - 0.5) * span,
                            p[2] + (unit() - 0.5) * span,
                        ]
                    })
                    .collect();
                let mut images = vec![[0i32; 3]; n];
                let mut out = vec![0.0; n];
                for frame in 0..3 {
                    let mut scalar_images = images.clone();
                    crate::dist2_euclidean_pairs_warm(&cell, &ps, &qs, &mut images, &mut out)
                        .unwrap();
                    let h = cell.h();
                    for k in 0..n {
                        let want = cell.dist2_euclidean(ps[k], qs[k]);
                        let d = [
                            qs[k][0] - ps[k][0],
                            qs[k][1] - ps[k][1],
                            qs[k][2] - ps[k][2],
                        ];
                        let tol = 1e-12 * (1.0 + crate::kernel::n2(d));
                        assert!((out[k] - want).abs() <= tol, "{cell:?} {span} {frame} {k}");
                        let m = images[k].map(f64::from);
                        let x = [0, 1, 2]
                            .map(|c| d[c] - (h[0][c] * m[0] + h[1][c] * m[1] + h[2][c] * m[2]));
                        assert!((crate::kernel::n2(x) - want).abs() <= tol);
                    }
                    crate::selling::with_basis(h, |basis| {
                        let w = super::Warm {
                            euclid: super::Euclid {
                                h,
                                frame: cell.coset_frame(),
                                reach: cell.reach(),
                                basis,
                            },
                            hinv: cell.hinv(),
                        };
                        let mut refused = super::Refused::default();
                        let sl = basis.slicer();
                        for k in 0..n {
                            let r2 = super::warm_row(
                                &w,
                                sl.as_ref(),
                                ps[k],
                                qs[k],
                                &mut scalar_images[k],
                                &mut refused,
                            );
                            assert_eq!(r2.to_bits(), out[k].to_bits());
                            assert_eq!(scalar_images[k], images[k]);
                        }
                    });
                    for q in &mut qs {
                        for e in q.iter_mut() {
                            *e += (unit() - 0.5) * 0.02;
                        }
                    }
                }
            }
        }
    }

    /// Batched Euclidean distances equal the per-pair calls bit for bit,
    /// from inside the Smith radius to many cells apart, on cells that
    /// start from the engine wrap and cells that start from Babai.
    #[test]
    fn euclidean_batches_equal_the_per_pair_calls() {
        let mut state = 0x3c6e_f372_fe94_f82bu64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        let mut euclid_cells = cells();
        euclid_cells.extend([
            Cell::from_vectors(
                [1.0, 0.0, 0.0],
                [0.99, 0.01, 0.0],
                [0.0, 0.0, 1.0],
                [0.0; 3],
            )
            .unwrap(),
            Cell::from_vectors(
                [10.0, 0.0, 0.0],
                [1.0, 10.0, 0.0],
                [0.5, 0.2, 10.0],
                [0.0; 3],
            )
            .unwrap(),
            Cell::from_vectors(
                [6.0, 0.0, 0.0],
                [5.0, 4.0, 0.0],
                [-4.0, 3.5, 5.0],
                [1.0, 2.0, 3.0],
            )
            .unwrap(),
        ]);
        for cell in euclid_cells {
            for n in [0usize, 1, 2, 3, 7, 8, 9, 15, 16, 17, 101] {
                for span in [0.2, 3.0, 25.0] {
                    let ps: Vec<[f64; 3]> = (0..n)
                        .map(|_| [unit() * 10.0, unit() * 10.0, unit() * 10.0])
                        .collect();
                    let qs: Vec<[f64; 3]> = ps
                        .iter()
                        .map(|p| {
                            [
                                p[0] + (unit() - 0.5) * span,
                                p[1] + (unit() - 0.5) * span,
                                p[2] + (unit() - 0.5) * span,
                            ]
                        })
                        .collect();
                    let mut out = vec![0.0; n];
                    crate::dist2_euclidean_pairs(&cell, &ps, &qs, &mut out).unwrap();
                    for k in 0..n {
                        let want = cell.dist2_euclidean(ps[k], qs[k]);
                        assert_eq!(out[k].to_bits(), want.to_bits(), "{cell:?} {span} {k}");
                    }
                    if n > 0 {
                        crate::dist2_euclidean_many(&cell, ps[0], &qs, &mut out).unwrap();
                        for k in 0..n {
                            let want = cell.dist2_euclidean(ps[0], qs[k]);
                            assert_eq!(out[k].to_bits(), want.to_bits(), "{cell:?} {span} {k}");
                        }
                    }
                }
            }
        }
    }

    /// Batch entries equal the per-pair calls bit for bit, including
    /// half-box ties and separations several boxes long.
    #[test]
    fn batches_equal_the_per_pair_calls() {
        let mut state = 0x6a09_e667_f3bc_c909u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        for cell in cells() {
            for n in [0usize, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 37, 203] {
                let span = if n == 37 { 60.0 } else { 12.0 };
                let mut ps = Vec::new();
                let mut qs = Vec::new();
                for k in 0..n {
                    let p = [unit() * 10.0, unit() * 10.0, unit() * 10.0];
                    let mut q = [
                        (unit() - 0.5) * span,
                        (unit() - 0.5) * span,
                        (unit() - 0.5) * span,
                    ];
                    if k % 7 == 3 {
                        let half = cell.cartesian([0.5, -0.5, 0.5]);
                        q = [p[0] + half[0], p[1] + half[1], p[2] + half[2]];
                    }
                    ps.push(p);
                    qs.push(q);
                }
                let mut out = vec![0.0; n];
                crate::dist2_pairs(&cell, &ps, &qs, &mut out).unwrap();
                for k in 0..n {
                    assert_eq!(out[k].to_bits(), cell.dist2(ps[k], qs[k]).to_bits());
                }
                if n > 0 {
                    crate::dist2_many(&cell, ps[0], &qs, &mut out).unwrap();
                    for k in 0..n {
                        assert_eq!(out[k].to_bits(), cell.dist2(ps[0], qs[k]).to_bits());
                    }
                }
                let diffs: Vec<[f64; 3]> = ps
                    .iter()
                    .zip(&qs)
                    .map(|(p, q)| [q[0] - p[0], q[1] - p[1], q[2] - p[2]])
                    .collect();
                let mut wout = vec![[0.0; 3]; n];
                crate::wrap_many(&cell, &diffs, &mut wout).unwrap();
                for k in 0..n {
                    let one = cell.displacement(ps[k], qs[k]);
                    for a in 0..3 {
                        assert!(wout[k][a] == one[a], "{:?} {:?}", wout[k], one);
                    }
                }
            }
        }
    }

    /// Next to a half-box tie and to the length clear of it, from one box
    /// away to the image limit, every path names the image of the per-pair
    /// call: the results have its bits.
    #[test]
    fn batches_equal_the_per_pair_calls_next_to_ties() {
        let mut state = 0x510e_527f_ade6_82d1u64;
        let mut unit = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 11) as f64 / (1u64 << 53) as f64
        };
        // Below a power of two the doubles are closer than above it, so the
        // two images of such a length round differently.
        let mut lengths = vec![[16.0, 1.0, 0.25]];
        for _ in 0..7 {
            lengths.push([0; 3].map(|_| 10.0 + 60.0 * unit()));
        }
        for l in lengths {
            let cell = Cell::ortho(l[0], l[1], l[2]).unwrap();
            for images in [1.0, 10.0, 1.0e3, 1.0e5, 0.999 * ORTHO_FAST_IMAGES] {
                let diffs: Vec<[f64; 3]> = (0..403)
                    .map(|k| {
                        // Every second eight rows lie within one box.
                        let images = if k % 16 < 8 { images } else { 1.0 };
                        l.map(|length| {
                            let odd = 2.0 * (images * unit()).floor() + 1.0;
                            let from_tie = [0.0, 0.5, 1.0, 2.0][(4.0 * unit()) as usize];
                            let from_tie = from_tie * (0.5 - ORTHO_CLEAR_OF_TIE);
                            let side = if unit() < 0.5 { -1.0 } else { 1.0 };
                            let mut d = length * (0.5 * odd + side * from_tie);
                            let steps = (13.0 * unit()) as i32 - 6;
                            for _ in 0..steps.abs() {
                                d = if steps > 0 {
                                    d.next_up()
                                } else {
                                    d.next_down()
                                };
                            }
                            if unit() < 0.5 {
                                -d
                            } else {
                                d
                            }
                        })
                    })
                    .collect();
                let n = diffs.len();
                let zeros = vec![[0.0; 3]; n];
                for path in crate::simd::paths_to_compare() {
                    let _guard = crate::simd::force(path);
                    let (mut pairs, mut many) = (vec![0.0; n], vec![0.0; n]);
                    let mut wraps = zeros.clone();
                    crate::dist2_pairs(&cell, &zeros, &diffs, &mut pairs).unwrap();
                    crate::dist2_many(&cell, [0.0; 3], &diffs, &mut many).unwrap();
                    crate::wrap_many(&cell, &diffs, &mut wraps).unwrap();
                    for (k, d) in diffs.iter().enumerate() {
                        let want = cell.dist2([0.0; 3], *d).to_bits();
                        assert_eq!(pairs[k].to_bits(), want, "{path:?} {l:?} {d:?}");
                        assert_eq!(many[k].to_bits(), want, "{path:?} {l:?} {d:?}");
                        let want = cell.displacement([0.0; 3], *d).map(f64::to_bits);
                        assert_eq!(wraps[k].map(f64::to_bits), want, "{path:?} {l:?} {d:?}");
                    }
                }
            }
        }
    }
}

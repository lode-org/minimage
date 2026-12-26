//! The Euclidean nearest image against exact integer arithmetic.
//!
//! Every coordinate is a multiple of `2^-24` below `2^30`, so it is one
//! double and one `i128`, and every product here is exact. The reference
//! reduces the lattice to an obtuse superbasis with integers and descends
//! over its relevant vectors, which ends at a nearest image
//! (Conway and Sloane, *Proc. R. Soc. Lond. A* **436**, 55, 1992).
//!
//! An answer of the library has to be an image of the difference and may
//! be longer than the nearest one by the tie tolerance only. On a slanted
//! cell it has to stay so when each input moves within half a unit in its
//! last place. The library may refuse, but only where such a move makes
//! another image the nearest, or comes within a small factor of doing so.

use minimage::{
    dist2_euclidean_many, dist2_euclidean_pairs, dist2_euclidean_pairs_warm, Cell, Error,
    PartialCell,
};

const GRID: f64 = 16_777_216.0;
type Int = [i128; 3];

fn to_int(v: [f64; 3]) -> Int {
    v.map(|x| {
        let scaled = x * GRID;
        assert!(scaled == scaled.trunc() && scaled.abs() < 2f64.powi(56));
        scaled as i128
    })
}

fn to_f64(v: Int) -> [f64; 3] {
    v.map(|x| x as f64 / GRID)
}

fn dot(a: Int, b: Int) -> i128 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn plus(a: Int, f: i128, b: Int) -> Int {
    [a[0] + f * b[0], a[1] + f * b[1], a[2] + f * b[2]]
}

/// `a / b` to the nearest integer, for `b > 0`.
fn div_round(a: i128, b: i128) -> i128 {
    (2 * a + b).div_euclid(2 * b)
}

/// Relevant vectors of the lattice of `rows`: the sums over the proper
/// subsets of an exactly obtuse superbasis.
fn relevant(rows: &[Int]) -> Vec<Int> {
    let mut v = rows.to_vec();
    loop {
        v.sort_by_key(|r| dot(*r, *r));
        let mut changed = false;
        for i in 1..v.len() {
            for j in (0..i).rev() {
                let next = plus(v[i], -div_round(dot(v[i], v[j]), dot(v[j], v[j])), v[j]);
                if dot(next, next) < dot(v[i], v[i]) {
                    v[i] = next;
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let last = v.iter().fold([0; 3], |s, r| plus(s, -1, *r));
    v.push(last);
    'delone: loop {
        for i in 0..v.len() {
            for j in (i + 1)..v.len() {
                if dot(v[i], v[j]) > 0 {
                    let step = v[i];
                    for (k, r) in v.iter_mut().enumerate() {
                        if k != i && k != j {
                            *r = plus(*r, 1, step);
                        }
                    }
                    v[i] = step.map(|x| -x);
                    continue 'delone;
                }
            }
        }
        break;
    }
    (1..(1usize << v.len()) - 1)
        .map(|set| {
            (0..v.len())
                .filter(|k| set >> k & 1 == 1)
                .fold([0; 3], |s, k| plus(s, 1, v[k]))
        })
        .collect()
}

/// A nearest image of `d`.
fn nearest(rel: &[Int], mut d: Int) -> Int {
    loop {
        let n = dot(d, d);
        let mut best = (n, d);
        for r in rel {
            let rr = dot(*r, *r);
            let x = plus(d, -div_round(dot(d, *r), rr), *r);
            let xx = dot(x, x);
            if xx < best.0 {
                best = (xx, x);
            }
        }
        if best.0 == n {
            return d;
        }
        d = best.1;
    }
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }

    fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next()
    }

    /// A vector on the grid with components in `+-size`.
    fn vector(&mut self, size: f64) -> [f64; 3] {
        [0; 3].map(|_| (self.range(-size, size) * GRID).round() / GRID)
    }

    /// An integer in `+-size`.
    fn integer(&mut self, size: f64) -> i128 {
        self.range(-size, size).round() as i128
    }

    /// Half a unit in the last place of `x` at most, on the grid.
    fn nudge(&mut self, x: i128) -> i128 {
        let ulp = 2f64.powi((x as f64).abs().max(1.0).log2().floor() as i32 - 53);
        let half = ulp.trunc() as i128;
        match (self.next() * 3.0) as u32 {
            0 => x - half,
            1 => x,
            _ => x + half,
        }
    }
}

/// A compact cell, then shears of up to `slant` between its vectors.
fn cell(rng: &mut Rng, slant: f64, scale: f64) -> [[f64; 3]; 3] {
    loop {
        let mut h = [0; 3].map(|_| to_int(rng.vector(8.0 * scale)));
        let f = h.map(to_f64);
        let det = f[0][0] * (f[1][1] * f[2][2] - f[1][2] * f[2][1])
            - f[0][1] * (f[1][0] * f[2][2] - f[1][2] * f[2][0])
            + f[0][2] * (f[1][0] * f[2][1] - f[1][1] * f[2][0]);
        if det.abs() < 60.0 * scale * scale * scale {
            continue;
        }
        // In some cells one shear is the square root of the other, so
        // the two long vectors do not share a direction.
        let split = rng.next();
        let (s, t) = (slant.powf(split), slant.powf(1.0 - split));
        let [i, j, k] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]][(4.0 * rng.next()) as usize];
        h[j] = plus(h[j], rng.integer(s), h[i]);
        h[k] = plus(h[k], rng.integer(t), h[j]);
        h[k] = plus(h[k], rng.integer(slant.min(1024.0)), h[i]);
        if h.iter().flatten().all(|x| x.abs() < 1 << 53) {
            return h.map(to_f64);
        }
    }
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn n2(a: [f64; 3]) -> f64 {
    a[0] * a[0] + a[1] * a[1] + a[2] * a[2]
}

/// The image in the class of `near` within `tolerance` of `got`.
fn as_image(rel: &[Int], near: Int, got: [f64; 3], tolerance: f64) -> Option<Int> {
    let apart = plus(near, -1, got.map(|x| (x * GRID).round() as i128));
    let image = plus(near, -1, plus(apart, -1, nearest(rel, apart)));
    (n2(sub(to_f64(image), got)).sqrt() <= tolerance).then_some(image)
}

#[derive(Default, Debug)]
struct Tally {
    answers: u64,
    refusals: u64,
    needless: u64,
}

/// One pair on the periodic rows `rows` of a cell.
fn check(
    rows: &[[f64; 3]],
    rel: &[Int],
    slant: f64,
    p: [f64; 3],
    q: [f64; 3],
    got: Result<[f64; 3], Error>,
    tally: &mut Tally,
) {
    let d = plus(to_int(q), -1, to_int(p));
    let near = nearest(rel, d);
    let least = dot(near, near) as f64 / (GRID * GRID);
    let longest = rows.iter().map(|r| n2(*r).sqrt()).fold(0.0, f64::max);
    let reach = longest + n2(to_f64(d)).sqrt();
    match got {
        Ok(x) => {
            tally.answers += 1;
            let image = as_image(rel, near, x, 4e-16 * slant.max(16.0) * reach)
                .unwrap_or_else(|| panic!("{x:?} is no image: {rows:?} {p:?} {q:?}"));
            let length2 = dot(image, image) as f64 / (GRID * GRID);
            assert!(
                length2 <= least * (1.0 + 3e-12) + 1e-300,
                "{length2} against {least}: {rows:?} {p:?} {q:?}"
            );
            assert!(
                (n2(x) - length2).abs() <= 1e-9 * (length2 + 1e-3 * reach),
                "{x:?} for {image:?}: {rows:?}"
            );
        }
        Err(Error::UndecidedImage) => {
            tally.refusals += 1;
            // The runner-up is close enough for the rounding to matter:
            // each image moves by about its coefficients times half a
            // unit in the last place of the rows.
            let mut lengths: Vec<f64> = rel
                .iter()
                .map(|r| plus(near, -1, *r))
                .map(|x| dot(x, x) as f64 / (GRID * GRID))
                .collect();
            lengths.sort_by(f64::total_cmp);
            let widest = rel.iter().map(|r| dot(*r, *r)).max().unwrap() as f64;
            let moved = slant * reach * f64::EPSILON * widest.sqrt() / GRID;
            if lengths[0] - least > 1e3 * moved {
                tally.needless += 1;
            }
        }
        Err(e) => panic!("{e}"),
    }
}

fn cross(a: Int, b: Int) -> Int {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// The longest row over the smallest width between its faces.
fn slant_of(rows: &[Int], rel: &[Int]) -> f64 {
    let length = |v: Int| v.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt();
    let longest = rows.iter().map(|r| length(*r)).fold(0.0, f64::max);
    // `rel` starts with the sets {0}, {1}, {0, 1}, {2} of the superbasis.
    match *rows {
        [a, b] => longest * longest / length(cross(a, b)),
        [a, b, c] => {
            let n = cross(rel[0], rel[1]).map(|x| x as f64);
            let volume: f64 = (0..3).map(|i| n[i] * rel[3][i] as f64).sum();
            let area = [cross(a, b), cross(b, c), cross(c, a)]
                .iter()
                .map(|n| length(*n))
                .fold(0.0, f64::max);
            longest * area / volume.abs()
        }
        _ => 1.0,
    }
}

const MASKS: [[bool; 3]; 7] = [
    [true, true, true],
    [true, true, false],
    [true, false, true],
    [false, true, true],
    [true, false, false],
    [false, true, false],
    [false, false, true],
];

const SLANTS: [f64; 12] = [
    0.0, 1.0, 10.0, 100.0, 700.0, 1.5e3, 1e4, 1e5, 1e6, 3e6, 1e7, 3e7,
];

#[test]
fn every_answer_is_a_nearest_image() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    for slant in SLANTS {
        let mut tally = Tally::default();
        for round in 0..120 {
            let h = cell(&mut rng, slant, 1.0);
            for mask in MASKS {
                let Ok(partial) = PartialCell::from_ase(h, mask) else {
                    assert!(slant > 1e6, "{h:?} {mask:?}");
                    continue;
                };
                let rows: Vec<[f64; 3]> = (0..3).filter(|&i| mask[i]).map(|i| h[i]).collect();
                let ints: Vec<Int> = rows.iter().map(|r| to_int(*r)).collect();
                let rel = relevant(&ints);
                let spread = slant_of(&ints, &rel);
                for k in 0..24 {
                    let size = [1.0, 6.0, 40.0, 1e3][k % 4];
                    let p = rng.vector(size);
                    // Every sixth pair sits half a relevant vector apart.
                    let q = if k % 6 == 5 {
                        let r = rel[(rng.next() * rel.len() as f64) as usize];
                        to_f64(plus(to_int(p), 1, r.map(|x| x / 2)))
                    } else {
                        rng.vector(size)
                    };
                    let got = partial.try_displacement_euclidean(p, q);
                    if rows.len() == 1 || slant <= 700.0 && k % 6 != 5 {
                        assert!(got.is_ok(), "slant {slant} round {round}: {rows:?}");
                    }
                    check(&rows, &rel, spread, p, q, got, &mut tally);
                }
            }
        }
        println!("slant {slant:e}: {tally:?}");
        assert!(tally.answers > 1000, "{slant}: {tally:?}");
        assert!(tally.needless == 0, "{slant}: {tally:?}");
    }
}

/// A cell with a shear of `10^5` whose tolerance for "obtuse" was larger
/// than its own vectors: the slicer missed a relevant vector and returned
/// an image of length 9.08.
#[test]
fn a_shear_of_1e5_keeps_every_relevant_vector() {
    let rows = [
        [-7.60935319059809, 4.29679886370812, -9.858107524524147],
        [-760947.7085084086, 429666.89998765587, -985801.7136713648],
        [5.632663784221279, 8.247016434041901, 4.3174421949435375],
    ];
    let d = [10.254658623094187, -4.421472528683946, -16.100906394789227];
    // From integer arithmetic on the exact values of these doubles.
    let want = [-5.23560041413909, -1.3563906751234578, 5.070874765310351];
    let got = Cell::from_ase(rows)
        .unwrap()
        .try_displacement_euclidean([0.0; 3], d)
        .unwrap();
    assert!(n2(sub(got, want)).sqrt() < 1e-9, "{got:?}");
}

/// Differences up to `10^8` lengths, in every mask.
#[test]
fn far_differences_are_nearest_or_refused() {
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for size in [1e4, 1e6, 5e6, 5e7, 5e8] {
        let mut tally = Tally::default();
        for _ in 0..60 {
            let h = cell(&mut rng, 2.0, 1.0);
            for mask in MASKS {
                let partial = PartialCell::from_ase(h, mask).unwrap();
                let rows: Vec<[f64; 3]> = (0..3).filter(|&i| mask[i]).map(|i| h[i]).collect();
                let ints: Vec<Int> = rows.iter().map(|r| to_int(*r)).collect();
                let rel = relevant(&ints);
                for _ in 0..16 {
                    let (p, q) = (rng.vector(1.0), rng.vector(size));
                    let got = partial.try_displacement_euclidean(p, q);
                    check(&rows, &rel, slant_of(&ints, &rel), p, q, got, &mut tally);
                }
            }
        }
        println!("size {size:e}: {tally:?}");
        assert!(tally.answers > 1000, "{size}: {tally:?}");
    }
}

/// On a slanted cell the image stays nearest for every cell and pair that
/// round to the given ones.
#[test]
fn slanted_answers_hold_for_all_inputs_that_round_alike() {
    let mut rng = Rng(0xd1b5_4a32_d192_ed03);
    let mut answers = 0;
    for slant in [3e3, 1e5, 1e6, 1e7] {
        for _ in 0..150 {
            let h = cell(&mut rng, slant, 1.0);
            let Ok(cell) = Cell::from_ase(h) else {
                continue;
            };
            let ints = h.map(to_int);
            for _ in 0..12 {
                let (p, q) = (rng.vector(20.0), rng.vector(20.0));
                let (mut image, mut out) = ([[0; 3]], [0.0]);
                if dist2_euclidean_pairs_warm(&cell, &[p], &[q], &mut image, &mut out).is_err() {
                    continue;
                }
                answers += 1;
                for _ in 0..4 {
                    let moved = ints.map(|r| r.map(|x| rng.nudge(x)));
                    let d = plus(
                        to_int(q).map(|x| rng.nudge(x)),
                        -1,
                        to_int(p).map(|x| rng.nudge(x)),
                    );
                    let near = nearest(&relevant(&moved), d);
                    let x = (0..3).fold(d, |x, i| plus(x, -i128::from(image[0][i]), moved[i]));
                    let (got, least) = (dot(x, x) as f64, dot(near, near) as f64);
                    assert!(
                        got <= least * (1.0 + 2e-12),
                        "{got} against {least}: {h:?} {p:?} {q:?}"
                    );
                }
            }
        }
    }
    assert!(answers > 3000, "{answers}");
}

/// The batches return the per-pair bits, an error where the pair
/// is undecided, and shifts that name the image.
#[test]
fn batches_match_the_pair_calls_on_slanted_cells() {
    let mut rng = Rng(0x6a09_e667_f3bc_c909);
    let mut refusals = 0;
    for slant in [0.0, 100.0, 5e3, 1e5, 3e6, 3e7] {
        for _ in 0..40 {
            let Ok(cell) = Cell::from_ase(cell(&mut rng, slant, 1.0)) else {
                continue;
            };
            let n = 21;
            let p: Vec<[f64; 3]> = (0..n).map(|_| rng.vector(12.0)).collect();
            let mut q: Vec<[f64; 3]> = (0..n).map(|_| rng.vector(12.0)).collect();
            q[4] = rng.vector(5e8);
            q[9][1] = f64::NAN;
            q[17] = rng.vector(5e7);
            let want: Vec<Result<[f64; 3], Error>> = p
                .iter()
                .zip(&q)
                .map(|(p, q)| cell.try_displacement_euclidean(*p, *q))
                .collect();
            let status = |rows: &[Result<[f64; 3], Error>]| {
                rows.iter()
                    .find_map(|r| r.as_ref().err().copied())
                    .map_or(Ok(()), Err)
            };
            let plain: Vec<f64> = p
                .iter()
                .zip(&q)
                .map(|(p, q)| cell.dist2_euclidean(*p, *q))
                .collect();
            let same = |out: &[f64], rows: &[f64]| {
                for (got, want) in out.iter().zip(rows) {
                    if want.is_nan() {
                        assert!(got.is_nan());
                    } else {
                        assert_eq!(got.to_bits(), want.to_bits());
                    }
                }
            };
            refusals += want.iter().filter(|r| r.is_err()).count();

            let mut out = vec![0.0; n];
            assert_eq!(
                dist2_euclidean_pairs(&cell, &p, &q, &mut out),
                status(&want)
            );
            same(&out, &plain);

            let many: Vec<_> = q
                .iter()
                .map(|q| cell.try_displacement_euclidean(p[0], *q))
                .collect();
            assert_eq!(
                dist2_euclidean_many(&cell, p[0], &q, &mut out),
                status(&many)
            );
            let plain_many: Vec<f64> = q.iter().map(|q| cell.dist2_euclidean(p[0], *q)).collect();
            same(&out, &plain_many);

            let mut images = vec![[0; 3]; n];
            for _ in 0..2 {
                let warm = dist2_euclidean_pairs_warm(&cell, &p, &q, &mut images, &mut out);
                if warm == Err(Error::ImageShiftOverflow) {
                    assert!(status(&want).is_ok());
                } else {
                    assert_eq!(warm, status(&want));
                }
                for (k, (got, want)) in out.iter().zip(&plain).enumerate() {
                    if want.is_nan() {
                        assert!(got.is_nan(), "{k}")
                    } else {
                        assert!((got - want).abs() <= 1e-9 * (1.0 + want), "{k}")
                    }
                }
            }
        }
    }
    assert!(refusals > 20, "{refusals}");
}

/// Scaling every length by a power of two scales the answer and changes
/// nothing else, down to cells far below one length unit.
#[test]
fn the_length_unit_does_not_choose_the_image() {
    let mut rng = Rng(0xbb67_ae85_84ca_a73b);
    for slant in [0.0, 1.0, 100.0, 1e5] {
        for _ in 0..60 {
            let h = cell(&mut rng, slant, 1.0);
            for unit in [2f64.powi(-14), 2f64.powi(20)] {
                let scaled = h.map(|r| r.map(|x| x * unit));
                for mask in MASKS {
                    let (a, b) = (
                        PartialCell::from_ase(h, mask).unwrap(),
                        PartialCell::from_ase(scaled, mask).unwrap(),
                    );
                    for _ in 0..12 {
                        let d = rng.vector(20.0);
                        let x = a.try_displacement_euclidean([0.0; 3], d);
                        let y = b.try_displacement_euclidean([0.0; 3], d.map(|x| x * unit));
                        assert_eq!(x.map(|x| x.map(|x| x * unit)), y, "{h:?} {mask:?} {d:?}");
                    }
                }
            }
        }
    }
}

/// An undecided nearest image keeps the candidate the search kept, and
/// the certificate call still reports that it is undecided.
#[test]
fn an_undecided_image_keeps_its_candidate() {
    let cell = Cell::from_vectors(
        [4.1, 0.3, 0.0],
        [4.1e7, 3.0e6 + 6.0, 0.0],
        [0.0, 0.0, 7.0],
        [0.0; 3],
    )
    .unwrap();
    let half = [0.0, 3.0, 0.0];
    let dr = cell.displacement_euclidean([0.0; 3], half);
    assert!(dr.iter().all(|x| x.is_finite()), "{dr:?}");
    let d2 = cell.dist2_euclidean([0.0; 3], half);
    assert!((d2 - 9.0).abs() < 1e-6, "{d2}");
    assert_eq!(
        cell.try_displacement_euclidean([0.0; 3], half),
        Err(Error::UndecidedImage)
    );
    let mut out = [0.0; 1];
    assert_eq!(
        dist2_euclidean_many(&cell, [0.0; 3], &[half], &mut out),
        Err(Error::UndecidedImage)
    );
    assert_eq!(out[0].to_bits(), d2.to_bits());
}

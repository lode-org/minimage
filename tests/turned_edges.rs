//! A C caller counts shifts and fractions along the vectors it wrote into
//! `mi_cell` or gave to a constructor. The engine stores a box with
//! positive edges, so each call has to give the caller its own sign back.

#![cfg(feature = "capi")]

use minimage::{
    mi_cell, mi_image_pair, minimage_cell_from_ase, minimage_cell_from_con,
    minimage_cell_from_lammps, minimage_cell_from_lammps_bounds, minimage_cell_from_vectors,
    minimage_cell_from_vesin, minimage_dist2_fixed, minimage_dist2_fixed32,
    minimage_filter_shifted, minimage_fixed32_many, minimage_fixed_many,
    minimage_pairs_within_images, minimage_ring_centroid, minimage_visit_pairs_within_images,
};
use std::ffi::{c_int, c_void};
use std::ptr;

type Rows = [[f64; 3]; 3];

const EDGES: [f64; 3] = [10.0, 7.0, 5.0];
const ORIGIN: [f64; 3] = [0.25, -1.5, 3.0];
const ATOMS: [[f64; 3]; 5] = [
    [-0.5, 1.0, 2.0],
    [-9.5, 6.5, 2.25],
    [23.0, -3.0, 4.75],
    [4.0, 3.5, -0.125],
    [0.0, 0.0, 0.0],
];

fn raw(h: Rows) -> mi_cell {
    mi_cell {
        ax: h[0][0],
        ay: h[0][1],
        az: h[0][2],
        bx: h[1][0],
        by: h[1][1],
        bz: h[1][2],
        cx: h[2][0],
        cy: h[2][1],
        cz: h[2][2],
        ox: ORIGIN[0],
        oy: ORIGIN[1],
        oz: ORIGIN[2],
    }
}

/// Every sign of the three edges, for a box, two boxes that are off by
/// rounding (one of them lower triangular), and a sheared cell, whose
/// vectors the engine keeps.
fn cells() -> Vec<Rows> {
    let off = [
        [[0.0; 3]; 3],
        [[0.0; 3], [1e-12, 0.0, 0.0], [-2e-12, 1e-12, 0.0]],
        [
            [0.0, 1e-12, -1e-12],
            [2e-12, 0.0, 1e-12],
            [0.0, -1e-12, 0.0],
        ],
        [[0.0; 3], [2.0, 0.0, 0.0], [-1.0, 1.5, 0.0]],
    ];
    let mut all = Vec::new();
    for off in off {
        for signs in 0..8 {
            let mut h = off;
            for k in 0..3 {
                let negative = signs >> k & 1 == 1;
                h[k][k] = if negative { -EDGES[k] } else { EDGES[k] };
            }
            all.push(h);
        }
    }
    all
}

fn lattice(h: &Rows, s: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|c| s[0] * h[0][c] + s[1] * h[1][c] + s[2] * h[2][c])
}

fn n2(v: [f64; 3]) -> f64 {
    v[0] * v[0] + v[1] * v[1] + v[2] * v[2]
}

fn near(a: [f64; 3], b: [f64; 3]) -> bool {
    (0..3).all(|k| (a[k] - b[k]).abs() < 1e-10)
}

fn image_pairs(cell: &mi_cell, xyz: &[[f64; 3]], cutoff: f64, half: bool) -> Vec<mi_image_pair> {
    let (xyz, n) = (xyz.as_ptr().cast(), xyz.len());
    let half = c_int::from(half);
    let mut count = 0;
    let mut rows = Vec::new();
    unsafe {
        let none = ptr::null();
        let rc = minimage_pairs_within_images(
            cell,
            none,
            xyz,
            n,
            cutoff,
            half,
            ptr::null_mut(),
            0,
            &mut count,
        );
        assert_eq!(rc, 0);
        rows.resize(count, mi_image_pair::default());
        let rc = minimage_pairs_within_images(
            cell,
            none,
            xyz,
            n,
            cutoff,
            half,
            rows.as_mut_ptr(),
            count,
            &mut count,
        );
        assert_eq!((rc, count), (0, rows.len()));
    }
    rows
}

/// All shifts within reach, tried one by one along the caller's vectors.
fn tried(h: &Rows, cutoff: f64, half: bool) -> Vec<(i32, i32, [i32; 3])> {
    let mut found = Vec::new();
    for (i, p) in ATOMS.iter().enumerate() {
        for (j, q) in ATOMS.iter().enumerate().skip(if half { i } else { 0 }) {
            for a in -8..=8 {
                for b in -8..=8 {
                    for c in -8..=8 {
                        let t = lattice(h, [a, b, c].map(f64::from));
                        let d2 = n2([0, 1, 2].map(|k| p[k] - q[k] - t[k]));
                        let own = i == j && (d2 == 0.0 || (half && [a, b, c] < [0; 3]));
                        if d2 < cutoff * cutoff && !own {
                            found.push((i as i32, j as i32, [a, b, c]));
                        }
                    }
                }
            }
        }
    }
    found.sort_unstable();
    found
}

#[test]
fn image_pairs_count_along_the_callers_vectors() {
    let cutoff = 8.3;
    for h in cells() {
        for half in [true, false] {
            let rows = image_pairs(&raw(h), &ATOMS, cutoff, half);
            let mut keys = Vec::new();
            for r in &rows {
                let t = lattice(&h, r.shift.map(f64::from));
                let (p, q) = (ATOMS[r.i as usize], ATOMS[r.j as usize]);
                assert!(
                    near(r.d, [0, 1, 2].map(|k| p[k] - q[k] - t[k])),
                    "{h:?} {r:?}"
                );
                assert_eq!(r.dist2, n2(r.d), "{h:?} {r:?}");
                keys.push((r.i, r.j, r.shift));
            }
            keys.sort_unstable();
            assert_eq!(keys, tried(&h, cutoff, half), "{h:?} half {half}");
        }
    }
}

unsafe extern "C" fn collect(rows: *mut c_void, pair: *const mi_image_pair) -> c_int {
    let rows = unsafe { &mut *rows.cast::<Vec<mi_image_pair>>() };
    rows.push(unsafe { *pair });
    c_int::from(rows.len() == rows.capacity())
}

#[test]
fn the_visitor_gets_the_same_rows_and_can_stop() {
    for h in cells() {
        let cell = raw(h);
        let rows = image_pairs(&cell, &ATOMS, 6.0, true);
        for stop in [3, rows.len() + 100] {
            let mut seen: Vec<mi_image_pair> = Vec::with_capacity(stop);
            assert_eq!(seen.capacity(), stop);
            let mut count = 0;
            let rc = unsafe {
                minimage_visit_pairs_within_images(
                    &cell,
                    ptr::null(),
                    ATOMS.as_ptr().cast(),
                    ATOMS.len(),
                    6.0,
                    1,
                    Some(collect),
                    ptr::from_mut(&mut seen).cast(),
                    &mut count,
                )
            };
            assert_eq!((rc, count), (0, stop.min(rows.len())));
            assert_eq!(seen, rows[..count]);
        }
    }
}

struct Kept {
    shift: Vec<[i32; 3]>,
    dist2: Vec<f64>,
    vector: Vec<[f64; 3]>,
}

fn filter(cell: &mi_cell, xyz: &[[f64; 3]], shift: &[[i32; 3]], cut2: f64) -> Kept {
    let n = shift.len();
    let (ii, jj) = (vec![0u32; n], vec![1u32; n]);
    let (mut oi, mut oj) = (vec![9u32; n], vec![9u32; n]);
    let mut out = Kept {
        shift: vec![[0; 3]; n],
        dist2: vec![0.0; n],
        vector: vec![[0.0; 3]; n],
    };
    let mut kept = 0;
    let rc = unsafe {
        minimage_filter_shifted(
            cell,
            xyz.as_ptr().cast(),
            xyz.len(),
            ii.as_ptr(),
            jj.as_ptr(),
            shift.as_ptr().cast(),
            n,
            cut2,
            oi.as_mut_ptr(),
            oj.as_mut_ptr(),
            out.shift.as_mut_ptr().cast(),
            out.dist2.as_mut_ptr(),
            out.vector.as_mut_ptr().cast(),
            &mut kept,
        )
    };
    assert_eq!(rc, 0);
    assert!(oi[..kept].iter().all(|&i| i == 0) && oj[..kept].iter().all(|&j| j == 1));
    out.shift.truncate(kept);
    out.dist2.truncate(kept);
    out.vector.truncate(kept);
    out
}

#[test]
fn the_filter_reads_shifts_along_the_callers_vectors() {
    let xyz = &ATOMS[..2];
    let mut all = Vec::new();
    for a in -4..=4 {
        for b in -4..=4 {
            all.extend((-4..=4).map(|c| [a, b, c]));
        }
    }
    let cut2 = 90.0;
    for h in cells() {
        let kept = filter(&raw(h), xyz, &all, cut2);
        let expected: Vec<_> = all
            .iter()
            .map(|&s| {
                let t = lattice(&h, s.map(f64::from));
                (s, [0, 1, 2].map(|k| xyz[1][k] + t[k] - xyz[0][k]))
            })
            .filter(|(_, v)| n2(*v) < cut2)
            .collect();
        assert_eq!(kept.shift.len(), expected.len(), "{h:?}");
        for (k, (s, v)) in expected.into_iter().enumerate() {
            assert_eq!(kept.shift[k], s, "{h:?}");
            assert!(near(kept.vector[k], v), "{h:?} {s:?}");
            assert_eq!(kept.dist2[k], n2(kept.vector[k]));
        }
    }
}

#[test]
fn the_filter_takes_the_lowest_shift_along_a_negative_edge() {
    let h = [[-10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    // S = -2^31 along -10 moves the second atom by +10 * 2^31.
    let far = 10.0 * 2f64.powi(31);
    let xyz = [[far, 5.0, 5.0], [1.0, 5.0, 5.0]];
    let shift = [[i32::MIN, 0, 0], [i32::MAX, 0, 0]];
    let kept = filter(&raw(h), &xyz, &shift, 4.0);
    assert_eq!(kept.shift, [[i32::MIN, 0, 0]]);
    assert_eq!(kept.vector, [[1.0, 0.0, 0.0]]);
}

#[test]
fn an_image_shift_without_an_opposite_is_an_error() {
    let run = |ax: f64, x: f64, cutoff: f64| {
        let cell = raw([[ax, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]]);
        let xyz = [[x, 5.0, 5.0], [0.0, 5.0, 5.0]];
        let mut count = 0;
        let mut rows = [mi_image_pair::default(); 4];
        let rc = unsafe {
            minimage_pairs_within_images(
                &cell,
                ptr::null(),
                xyz.as_ptr().cast(),
                2,
                cutoff,
                1,
                rows.as_mut_ptr(),
                4,
                &mut count,
            )
        };
        let shifts: Vec<i32> = rows[..count].iter().map(|r| r.shift[0]).collect();
        (rc, shifts)
    };
    // The images of this pair are at -2^31 and -2^31 + 1 along +10, 6 and 4
    // away. Along -10 the first of them would be +2^31.
    let x = -10.0 * f64::from(i32::MAX) - 4.0;
    assert_eq!(run(10.0, x, 5.0), (0, vec![-i32::MAX]));
    assert_eq!(run(-10.0, x, 5.0), (0, vec![i32::MAX]));
    assert_eq!(run(10.0, x, 7.0), (0, vec![i32::MIN, -i32::MAX]));
    assert_eq!(run(-10.0, x, 7.0), (1, vec![]));
}

#[test]
fn fixed_fractions_count_along_the_callers_vectors() {
    let n = ATOMS.len();
    for h in cells() {
        let cell = raw(h);
        let (mut wide, mut short) = (vec![[0u64; 3]; n], vec![[0u32; 3]; n]);
        unsafe {
            let xyz = ATOMS.as_ptr().cast();
            assert_eq!(
                minimage_fixed_many(&cell, xyz, n, wide.as_mut_ptr().cast()),
                0
            );
            assert_eq!(
                minimage_fixed32_many(&cell, xyz, n, short.as_mut_ptr().cast()),
                0
            );
        }
        let positive = raw([0, 1, 2].map(|k| {
            let sign = h[k][k].signum();
            h[k].map(|x| sign * x)
        }));
        for (k, r) in ATOMS.iter().enumerate() {
            let s = wide[k].map(|x| x as f64 / 2f64.powi(64));
            let s32 = short[k].map(|x| f64::from(x) / 2f64.powi(32));
            for (s, tol) in [(s, 1e-10), (s32, 1e-7)] {
                // The position differs from `H s + origin` by whole vectors.
                let t = lattice(&h, s);
                let back = [0, 1, 2].map(|c| r[c] - ORIGIN[c] - t[c]);
                let whole = (0..512).any(|m| {
                    let step = [m & 7, m >> 3 & 7, m >> 6].map(|c| f64::from(c - 4));
                    n2([0, 1, 2].map(|c| back[c] - lattice(&h, step)[c])) < tol
                });
                assert!(whole, "{h:?} atom {k}: fractions {s:?}");
            }
        }
        // Distances between them do not depend on the sign of an edge.
        for k in 1..n {
            let (mut a, mut b) = (0.0, 0.0);
            unsafe {
                minimage_dist2_fixed(&cell, wide[0].as_ptr(), wide[k].as_ptr(), &mut a);
                minimage_dist2_fixed32(&cell, short[0].as_ptr(), short[k].as_ptr(), &mut b);
            }
            assert!((a - b).abs() < 1e-6);
            if h[1][0].abs() < 1.0 {
                let mut again = [[0u64; 3]; 2];
                let two = [ATOMS[0], ATOMS[k]];
                let mut c = 0.0;
                unsafe {
                    minimage_fixed_many(
                        &positive,
                        two.as_ptr().cast(),
                        2,
                        again.as_mut_ptr().cast(),
                    );
                    minimage_dist2_fixed(&positive, again[0].as_ptr(), again[1].as_ptr(), &mut c);
                }
                assert_eq!(a.to_bits(), c.to_bits(), "{h:?}");
            }
        }
    }
}

#[test]
fn short_fractions_are_the_rounded_wide_ones() {
    // 2^-33 of an edge of 8 is halfway between two 32-bit fractions.
    let half_step = 2f64.powi(-30);
    let mut rs: Vec<[f64; 3]> = (0..600)
        .map(|k| ORIGIN.map(|o| o + f64::from(2 * k + 1) * half_step))
        .collect();
    rs.extend(ATOMS);
    let n = rs.len();
    for signs in 0..8 {
        let edge = |k: usize| if signs >> k & 1 == 1 { -8.0 } else { 8.0 };
        let cell = raw([
            [edge(0), 0.0, 0.0],
            [0.0, edge(1), 0.0],
            [0.0, 0.0, edge(2)],
        ]);
        let (mut wide, mut short) = (vec![[0u64; 3]; n], vec![[0u32; 3]; n]);
        unsafe {
            let xyz = rs.as_ptr().cast();
            minimage_fixed_many(&cell, xyz, n, wide.as_mut_ptr().cast());
            minimage_fixed32_many(&cell, xyz, n, short.as_mut_ptr().cast());
        }
        for (w, s) in wide.iter().zip(&short) {
            let rounded = w.map(|x| (x.wrapping_add(1 << 31) >> 32) as u32);
            assert_eq!(*s, rounded, "signs {signs:03b}, wide {w:?}");
        }
    }
}

#[test]
fn ring_centroids_lie_in_the_callers_cell() {
    for h in cells() {
        let cell = raw(h);
        // Three beads per atom, spread over neighbouring cells.
        let step = |b: usize| lattice(&h, [b as f64, -(b as f64), 2.0 * b as f64]);
        let beads: Vec<[f64; 3]> = (0..3)
            .flat_map(|b| ATOMS.map(|r| [0, 1, 2].map(|k| r[k] + 0.125 * b as f64 + step(b)[k])))
            .collect();
        let mut out = vec![[0.0; 3]; ATOMS.len()];
        let rc = unsafe {
            minimage_ring_centroid(
                &cell,
                beads.as_ptr().cast(),
                3,
                ATOMS.len(),
                out.as_mut_ptr().cast(),
            )
        };
        assert_eq!(rc, 0);
        for (r, c) in ATOMS.iter().zip(&out) {
            // `H` is lower triangular up to rounding, so back substitution
            // gives the fractions.
            let d = [0, 1, 2].map(|k| c[k] - ORIGIN[k]);
            let sz = d[2] / h[2][2];
            let sy = (d[1] - sz * h[2][1]) / h[1][1];
            let sx = (d[0] - sz * h[2][0] - sy * h[1][0]) / h[0][0];
            for s in [sx, sy, sz] {
                assert!((-1e-9..1.0 + 1e-9).contains(&s), "{h:?} {c:?}");
            }
            let moved = [0, 1, 2].map(|k| c[k] - r[k] - 0.125);
            let sz = (moved[2] / h[2][2]).round();
            let sy = ((moved[1] - sz * h[2][1]) / h[1][1]).round();
            let sx = ((moved[0] - sz * h[2][0] - sy * h[1][0]) / h[0][0]).round();
            assert!(near(moved, lattice(&h, [sx, sy, sz])), "{h:?} {c:?}");
        }
    }
}

#[test]
fn a_ring_centroid_beside_a_face_is_inside() {
    for (a, ox) in [(10.0, 0.0), (-10.0, 0.0), (10.1, 0.25), (-10.1, 0.25)] {
        let mut cell = raw([[a, 0.0, 0.0], [0.0, 8.0, 0.0], [0.0, 0.0, 16.0]]);
        (cell.ox, cell.oy, cell.oz) = (ox, 0.0, 0.0);
        for n in -3..=3 {
            let face = ox + f64::from(n) * a;
            for x in [face, face.next_up(), face.next_down(), -1e-17, 1e-17] {
                let (bead, mut out) = ([x, 1.0, 1.0], [0.0; 3]);
                let rc =
                    unsafe { minimage_ring_centroid(&cell, bead.as_ptr(), 1, 1, out.as_mut_ptr()) };
                assert_eq!((rc, out[1], out[2]), (0, 1.0, 1.0));
                let s = (out[0] - ox) / a;
                assert!(
                    (0.0..1.0).contains(&s),
                    "a {a} origin {ox}: {x:e} gives {out:?}"
                );
                let whole = (out[0] - x) / a;
                assert!((whole - whole.round()).abs() < 1e-14, "{x:e} gives {out:?}");
            }
        }
    }
}

/// Each constructor that takes rows, called with `h` and [`ORIGIN`]. The
/// two for a dump take a lower triangular cell only.
fn constructed(h: Rows) -> Vec<(&'static str, mi_cell)> {
    let flat: [f64; 9] = [0, 1, 2, 3, 4, 5, 6, 7, 8].map(|k| h[k / 3][k % 3]);
    let mut all = Vec::new();
    let mut add = |name, origin: [f64; 3], call: &dyn Fn(*mut mi_cell) -> c_int| {
        let mut cell = raw([[0.0; 3]; 3]);
        assert_eq!(call(&mut cell), 0, "{name} {h:?}");
        assert_eq!([cell.ox, cell.oy, cell.oz], origin, "{name}");
        (cell.ox, cell.oy, cell.oz) = (ORIGIN[0], ORIGIN[1], ORIGIN[2]);
        all.push((name, cell));
    };
    unsafe {
        let [a, b, c] = [0, 1, 2].map(|k| h[k].as_ptr());
        add("vectors", ORIGIN, &|out| {
            minimage_cell_from_vectors(a, b, c, ORIGIN.as_ptr(), out)
        });
        let rows = flat.as_ptr();
        add("ase", ORIGIN, &|out| {
            minimage_cell_from_ase(rows, ORIGIN.as_ptr(), out)
        });
        add("con", [0.0; 3], &|out| minimage_cell_from_con(rows, out));
        add("vesin", [0.0; 3], &|out| {
            minimage_cell_from_vesin(rows, out)
        });
    }
    if [h[0][1], h[0][2], h[1][2]] == [0.0; 3] {
        let (xy, xz, yz) = (h[1][0], h[2][0], h[2][1]);
        // The bounds of a dump enclose the tilts.
        let low = [xy.min(xz).min(xy + xz).min(0.0), yz.min(0.0), 0.0];
        let high = [xy.max(xz).max(xy + xz).max(0.0), yz.max(0.0), 0.0];
        let lo = [0, 1, 2].map(|k| ORIGIN[k] + low[k]);
        let span = [0, 1, 2].map(|k| h[k][k] + high[k] - low[k]);
        let hi = [0, 1, 2].map(|k| lo[k] + span[k]);
        let close = |cell: &mut mi_cell| {
            // The spans round, so the edges come back to within that.
            for (x, want) in [
                (&mut cell.ax, h[0][0]),
                (&mut cell.by, h[1][1]),
                (&mut cell.cz, h[2][2]),
            ] {
                assert!((*x - want).abs() < 1e-13, "{h:?}: {x} for {want}");
                *x = want;
            }
            for (x, want) in [(&mut cell.ox, ORIGIN[0]), (&mut cell.oy, ORIGIN[1])] {
                assert!((*x - want).abs() < 1e-13);
                *x = want;
            }
        };
        add("lammps", ORIGIN, &|out| {
            let rc = minimage_cell_from_lammps(
                lo[0], hi[0], lo[1], hi[1], lo[2], hi[2], xy, xz, yz, out,
            );
            close(unsafe { &mut *out });
            rc
        });
        add("lammps_bounds", ORIGIN, &|out| {
            let rc = minimage_cell_from_lammps_bounds(
                span[0], span[1], span[2], xy, xz, yz, lo[0], lo[1], lo[2], out,
            );
            close(unsafe { &mut *out });
            rc
        });
    }
    all
}

#[test]
fn a_constructor_keeps_the_callers_vectors() {
    for h in cells() {
        let by_hand = raw(h);
        let cells = constructed(h);
        assert_eq!(cells.len(), if h[0][1] == 0.0 { 6 } else { 4 });
        for (name, cell) in cells {
            // `==` takes -0.0 for 0.0, which a constructor may write.
            assert_eq!(
                [cell.ax, cell.ay, cell.az, cell.bx, cell.by, cell.bz, cell.cx, cell.cy, cell.cz],
                [
                    by_hand.ax, by_hand.ay, by_hand.az, by_hand.bx, by_hand.by, by_hand.bz,
                    by_hand.cx, by_hand.cy, by_hand.cz
                ],
                "{name}"
            );
        }
    }
}

#[test]
fn shifts_of_a_constructed_cell_fit_the_callers_rows() {
    let xyz = [[-0.5, 5.0, 5.0], [-9.5, 5.0, 5.0]];
    let h = [[-10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 10.0]];
    for (name, cell) in constructed(h) {
        let kept = filter(&cell, &xyz, &[[-1, 0, 0], [1, 0, 0]], 4.0);
        assert_eq!(
            (kept.shift, kept.dist2),
            (vec![[-1, 0, 0]], vec![1.0]),
            "{name}"
        );
        let rows = image_pairs(&cell, &xyz, 2.0, true);
        assert_eq!(rows.len(), 1, "{name}");
        let t = lattice(&h, rows[0].shift.map(f64::from));
        assert_eq!(rows[0].d, [0, 1, 2].map(|k| xyz[0][k] - xyz[1][k] - t[k]));
        assert_eq!(rows[0].dist2, 1.0, "{name}");
    }
}

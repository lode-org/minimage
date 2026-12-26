//! `reduce_tilts` and `minkowski_reduce` on slanted cells. The edges are
//! integers, so the reduced edges have no rounding and the lattice they
//! span is compared in `i128`.

use minimage::{is_minkowski_reduced, minkowski_reduce, Cell, Error};

struct Rng(u64);

impl Rng {
    /// A uniform integer in `-n..=n`.
    fn int(&mut self, n: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % (2 * n as u64 + 1)) as i64 - n
    }

    /// A lower triangular cell whose tilts are within half an edge.
    fn compact(&mut self) -> [[i64; 3]; 3] {
        let mut edge = || {
            let l = 1000 + self.int(400);
            if self.int(1) == 0 {
                -l
            } else {
                l
            }
        };
        let (x, y, z) = (edge(), edge(), edge());
        [
            [x, 0, 0],
            [self.int(x.abs() / 2), y, 0],
            [self.int(x.abs() / 2), self.int(y.abs() / 2), z],
        ]
    }
}

fn row_add(h: &mut [[i64; 3]; 3], i: usize, j: usize, k: i64) {
    let src = h[j];
    for (dst, s) in h[i].iter_mut().zip(src) {
        *dst += k * s;
    }
}

fn det(h: [[i64; 3]; 3]) -> i128 {
    let h = h.map(|r| r.map(i128::from));
    h[0][0] * (h[1][1] * h[2][2] - h[1][2] * h[2][1])
        - h[0][1] * (h[1][0] * h[2][2] - h[1][2] * h[2][0])
        + h[0][2] * (h[1][0] * h[2][1] - h[1][1] * h[2][0])
}

fn cell(h: [[i64; 3]; 3], unit: f64) -> Cell {
    let v = h.map(|r| r.map(|x| x as f64 * unit));
    Cell::from_vectors(v[0], v[1], v[2], [0.0; 3]).unwrap()
}

fn integers(c: &Cell) -> [[i64; 3]; 3] {
    [c.a(), c.b(), c.c()].map(|r| {
        r.map(|x| {
            assert_eq!(x, x.trunc(), "{c:?}");
            x as i64
        })
    })
}

/// Both bases have the same volume, and every vector of `g` is an integer
/// combination of `h` (Cramer).
fn same_lattice(h: [[i64; 3]; 3], g: [[i64; 3]; 3]) -> bool {
    let d = det(h);
    det(g).abs() == d.abs()
        && g.iter().all(|&v| {
            (0..3).all(|i| {
                let mut m = h;
                m[i] = v;
                det(m) % d == 0
            })
        })
}

#[test]
fn tilts_of_any_size_are_reduced() {
    let mut rng = Rng(0x243f_6a88_85a3_08d3);
    for shear in [1, 15, 25, 1000, 100_000, 10_000_000] {
        for _ in 0..2000 {
            let mut h = rng.compact();
            let (k, l, m) = (rng.int(shear), rng.int(shear), rng.int(30));
            row_add(&mut h, 2, 1, m);
            row_add(&mut h, 1, 0, k);
            row_add(&mut h, 2, 0, l);
            let reduced = cell(h, 1.0).reduce_tilts().unwrap();
            assert!(reduced.tilts_reduced(), "{h:?} {reduced:?}");
            assert!(same_lattice(h, integers(&reduced)), "{h:?} {reduced:?}");
        }
    }
}

#[test]
fn a_tilt_just_past_half_an_edge_is_reduced() {
    let c = cell([[10_000, 0, 0], [5_004, 9_000, 0], [0, 0, 9_000]], 1.0);
    assert!(!c.tilts_reduced());
    let reduced = c.reduce_tilts().unwrap();
    assert!(reduced.tilts_reduced());
    assert_eq!(reduced.b(), [-4_996.0, 9_000.0, 0.0]);
}

#[test]
fn a_negative_edge_does_not_grow_the_tilts() {
    let c = cell([[-10, 0, 0], [6, 8, 0], [0, 3, 9]], 1.0);
    let reduced = c.reduce_tilts().unwrap();
    assert_eq!(reduced.b(), [-4.0, 8.0, 0.0]);
    assert_eq!(reduced.c(), [0.0, 3.0, 9.0]);
}

/// The tilts of a rotated cell are those of the cell before the rotation.
#[test]
fn a_general_slanted_cell_keeps_its_lattice() {
    let mut rng = Rng(0x1319_8a2e_0370_7344);
    // A rotation by an orthogonal integer matrix over 9.
    const R: [[i64; 3]; 3] = [[1, 8, -4], [4, -4, -7], [8, 1, 4]];
    for shear in [3, 1000, 1_000_000] {
        for _ in 0..2000 {
            let h = rng.compact();
            let mut g = h.map(|v| [0, 1, 2].map(|r| (0..3).map(|c| R[r][c] * v[c]).sum::<i64>()));
            row_add(&mut g, 1, 0, rng.int(shear));
            row_add(&mut g, 2, 1, rng.int(3));
            row_add(&mut g, 2, 0, rng.int(shear));
            let reduced = cell(g, 1.0).reduce_tilts().unwrap();
            assert!(reduced.tilts_reduced(), "{g:?} {reduced:?}");
            let b = reduced.b();
            let lx = 9.0 * h[0][0].abs() as f64;
            let turn = h[0][0].signum() as f64 * 9.0;
            let off = (b[0] - turn * h[1][0] as f64) / lx;
            assert!((off - off.round()).abs() < 1e-12, "{g:?} {reduced:?}");
            assert!((b[1] - 9.0 * h[1][1].abs() as f64).abs() < 1e-8);
            assert!((reduced.c()[2].abs() - 9.0 * h[2][2].abs() as f64).abs() < 1e-8);
        }
    }
}

#[test]
fn a_tilt_past_the_exact_integers_is_refused() {
    let v = [[1.0, 0.0, 0.0], [1e17, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let c = Cell::from_vectors(v[0], v[1], v[2], [0.0; 3]).unwrap();
    assert_eq!(c.reduce_tilts().unwrap_err(), Error::BadBox);
    assert_eq!(minkowski_reduce(&c).unwrap_err(), Error::BadBox);
}

#[test]
fn minkowski_reduction_keeps_the_lattice_and_is_shortest() {
    let mut rng = Rng(0xa409_3822_299f_31d0);
    let n2 = |v: [i64; 3]| {
        v.iter()
            .map(|&x| i128::from(x) * i128::from(x))
            .sum::<i128>()
    };
    for shear in [1, 30, 100_000, 10_000_000] {
        for _ in 0..1000 {
            let mut h = rng.compact();
            row_add(&mut h, 1, 0, rng.int(shear));
            row_add(&mut h, 2, 1, rng.int(3));
            row_add(&mut h, 0, 2, rng.int(3));
            let reduced = minkowski_reduce(&cell(h, 1.0)).unwrap();
            assert!(is_minkowski_reduced(&reduced));
            let g = integers(&reduced);
            assert!(same_lattice(h, g), "{h:?} {g:?}");
            // No combination with a unit coefficient on an edge is shorter.
            for code in 0..125 {
                let k = [code % 5 - 2, code / 5 % 5 - 2, code / 25 - 2];
                let v = [0, 1, 2].map(|c| (0..3).map(|i| k[i] * g[i][c]).sum::<i64>());
                for i in 0..3 {
                    if k[i].abs() == 1 && k[i + 1..].iter().all(|&x| x == 0) {
                        assert!(n2(v) >= n2(g[i]), "{h:?} {g:?} {k:?}");
                    }
                }
            }
        }
    }
}

/// A hexagonal prism is at the limit of the inequalities, so its test
/// rests on the tolerance.
#[test]
fn the_length_unit_does_not_change_the_minkowski_test() {
    let edge = |u: f64| {
        Cell::from_vectors(
            [10.0 * u, 0.0, 0.0],
            [5.0 * u, 8.660254037844386 * u, 0.0],
            [0.0, 0.0, 10.0 * u],
            [0.0; 3],
        )
        .unwrap()
    };
    for u in [1e-6, 1e-3, 1.0, 100.0, 1e5, 1e10] {
        assert!(is_minkowski_reduced(&edge(u)), "{u:e}");
    }
    let sheared = Cell::from_vectors(
        [1e-7, 0.0, 0.0],
        [5.3e-7, 1.1e-7, 0.0],
        [0.0, 0.0, 1e3],
        [0.0; 3],
    )
    .unwrap();
    let reduced = minkowski_reduce(&sheared).unwrap();
    assert!((reduced.b()[0].abs() - 3e-8).abs() < 1e-20, "{reduced:?}");
}

/// Only the coefficients of the reduced edges have to be exact. On the way
/// there `c - 2^30 b` holds `2^60` copies of `a`.
#[test]
fn a_large_step_on_the_way_is_not_a_refusal() {
    let (p30, p60) = (2f64.powi(30), 2f64.powi(60));
    let c =
        Cell::from_vectors([1.0, 0.0, 0.0], [p30, 1.0, 0.0], [p60, p30, 1.0], [0.0; 3]).unwrap();
    let reduced = c.reduce_tilts().unwrap();
    assert_eq!(reduced.b(), [0.0, 1.0, 0.0]);
    assert_eq!(reduced.c(), [0.0, 0.0, 1.0]);
}

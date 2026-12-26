//! `ring_centroid` in cells of any slant. Edges and beads are integers in
//! units of `1/128`, so every position is one double.

use minimage::{ring_centroid, Cell};

const UNIT: f64 = 1.0 / 128.0;
type Row = [i64; 3];

struct Rng(u64);

impl Rng {
    /// A uniform integer in `-n..=n`.
    fn int(&mut self, n: i64) -> i64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 % (2 * n as u64 + 1)) as i64 - n
    }

    fn row(&mut self, n: i64) -> Row {
        [self.int(n), self.int(n), self.int(n)]
    }
}

fn plus(a: Row, k: i64, b: Row) -> Row {
    [a[0] + k * b[0], a[1] + k * b[1], a[2] + k * b[2]]
}

fn real(v: Row) -> [f64; 3] {
    v.map(|x| x as f64 * UNIT)
}

/// Coefficients of `d` in the lower triangular rows `h`.
fn solve(h: [Row; 3], d: [f64; 3]) -> [f64; 3] {
    let h = h.map(real);
    let c = d[2] / h[2][2];
    let b = (d[1] - c * h[2][1]) / h[1][1];
    let a = (d[0] - c * h[2][0] - b * h[1][0]) / h[0][0];
    [a, b, c]
}

#[test]
fn the_centre_of_close_beads_is_found_at_every_slant() {
    let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
    let atoms = 5;
    for shear in [0, 1, 5, 100, 100_000, 10_000_000] {
        for _ in 0..200 {
            let compact = [
                [1000 + rng.int(300), 0, 0],
                [rng.int(300), 1000 + rng.int(300), 0],
                [rng.int(300), rng.int(300), 1000 + rng.int(300)],
            ];
            let [a, b, c] = compact;
            let slanted = [a, plus(b, rng.int(shear), a), plus(c, rng.int(shear), b)];
            let [ha, hb, hc] = slanted.map(real);
            let origin = real(rng.row(500));
            let cell = Cell::from_vectors(ha, hb, hc, origin).unwrap();

            let beads = 2 + rng.int(3).unsigned_abs() as usize;
            let centres: Vec<Row> = (0..atoms).map(|_| rng.row(1500)).collect();
            let mut sums = vec![[0i64; 3]; atoms];
            let mut xyz = Vec::new();
            for _ in 0..beads {
                for (centre, sum) in centres.iter().zip(&mut sums) {
                    let bead = plus(*centre, 1, rng.row(60));
                    *sum = plus(*sum, 1, bead);
                    let image = compact.iter().fold(bead, |r, v| plus(r, rng.int(2), *v));
                    xyz.push(real(image));
                }
            }

            let got = ring_centroid(&cell, beads, &xyz).unwrap();
            for (got, sum) in got.iter().zip(&sums) {
                let mean = sum.map(|x| x as f64 * UNIT / beads as f64);
                let n = solve(compact, [0, 1, 2].map(|k| got[k] - mean[k]));
                assert!(
                    n.iter().all(|x| (x - x.round()).abs() < 1e-6),
                    "{got:?} is no image of {mean:?} in {cell:?}"
                );
                // The fractions of a doubly sheared cell lose digits with
                // the square of the shear.
                let s = solve(slanted, [0, 1, 2].map(|k| got[k] - origin[k]));
                let tol = 1e-13 * (1.0 + shear as f64).powi(2);
                assert!(
                    s.iter().all(|s| (-tol..=1.0 + tol).contains(s)),
                    "{got:?} is outside {cell:?}"
                );
            }
        }
    }
}

#[test]
fn beads_in_one_place_keep_their_position() {
    let cell = Cell::from_vectors(
        [10.0, 0.0, 0.0],
        [45.0, 8.0, 0.0],
        [0.0, 0.0, 10.0],
        [0.0; 3],
    )
    .unwrap();
    let inside = [21.1, 3.3, 5.7];
    assert_eq!(ring_centroid(&cell, 3, &[inside; 3]), Ok(vec![inside]));
    assert_eq!(ring_centroid(&cell, 1, &[inside; 2]), Ok(vec![inside; 2]));
}

#[test]
fn an_undecided_bead_keeps_a_centroid() {
    let cell = Cell::from_vectors(
        [4.1, 0.3, 0.0],
        [4.1e7, 3.0e6 + 6.0, 0.0],
        [0.0, 0.0, 7.0],
        [0.0; 3],
    )
    .unwrap();
    let near = [4.2, 0.4, 0.0];
    let half = [0.0, 3.0, 0.0];
    assert!(ring_centroid(&cell, 2, &[[0.0; 3], near]).is_ok());
    let centre = ring_centroid(&cell, 2, &[[0.0; 3], half]).unwrap();
    assert!(centre[0].iter().all(|x| x.is_finite()), "{centre:?}");
}

/// `x` moved by `n` representable numbers.
fn moved(x: f64, n: i64) -> f64 {
    (0..n.abs()).fold(x, |x, _| if n < 0 { x.next_down() } else { x.next_up() })
}

#[test]
fn a_centre_beside_a_face_of_a_box_is_inside() {
    let edges = [[10.0, 8.0, 16.0], [10.1, 7.3, 5.9], [0.3, 1e-3, 1e5]];
    let origins = [
        [0.0; 3],
        [0.25, -1.5, 3.0],
        [0.1, -7.3, 1234.567],
        [-98765.4321, 3.3, -0.7],
    ];
    let mut rng = Rng(0x2545_f491_4f6c_dd1d);
    for edge in edges {
        for off in [0.0, 1e-14] {
            let edge_rows = [
                [edge[0], off * edge[1], 0.0],
                [-off * edge[0], edge[1], off * edge[2]],
                [0.0, off * edge[1], edge[2]],
            ];
            for origin in origins {
                let [a, b, c] = edge_rows;
                let cell = Cell::from_vectors(a, b, c, origin).unwrap();
                assert!(cell.is_ortho());
                for _ in 0..4000 {
                    let mut bead = [0, 1, 2].map(|k| origin[k] + 0.375 * edge[k]);
                    for k in 0..3 {
                        if rng.int(1) != 0 {
                            let face = origin[k] + rng.int(4) as f64 * edge[k];
                            bead[k] = moved(face, rng.int(3));
                            if face == 0.0 && rng.int(1) == 0 {
                                bead[k] = rng.int(9) as f64 * 1e-17;
                            }
                        }
                    }
                    let beads = 1 + rng.int(1).unsigned_abs() as usize * 2;
                    let got = ring_centroid(&cell, beads, &vec![bead; beads]).unwrap()[0];
                    let inside = |r: [f64; 3], k: usize| {
                        let s = (r[k] - origin[k]) / edge[k];
                        (0.0..1.0).contains(&s)
                    };
                    for k in 0..3 {
                        assert!(inside(got, k), "{got:?} from {bead:?} in {cell:?}");
                        let n = (bead[k] - got[k]) / edge[k];
                        let rounding = 1e-10 + 1e-14 * origin[k].abs() / edge[k];
                        assert!(
                            (n - n.round()).abs() < rounding,
                            "{got:?} from {bead:?} in {cell:?}"
                        );
                    }
                    if (0..3).all(|k| inside(bead, k)) {
                        assert_eq!(got.map(f64::to_bits), bead.map(f64::to_bits));
                    }
                }
            }
        }
    }
}

#[test]
fn a_centre_beside_the_flat_face_of_a_slanted_cell_is_inside() {
    // Only the face across c is flat, and the step over it moves x and y.
    let (a, b, c) = ([10.1, 0.0, 0.0], [3.0, 7.3, 0.0], [-2.0, 1.5, 5.9]);
    for oz in [0.0, 0.1, 0.25, 1234.567] {
        let cell = Cell::from_vectors(a, b, c, [0.0, 0.0, oz]).unwrap();
        for n in -3..=3 {
            for step in -3..=3 {
                let z = moved(oz + f64::from(n) * c[2], step);
                for z in [z, z - 1e-17] {
                    let bead = [4.0, 3.0, z];
                    let got = ring_centroid(&cell, 1, &[bead]).unwrap()[0];
                    assert!((0.0..1.0).contains(&((got[2] - oz) / c[2])), "{got:?}");
                    let d = [0, 1, 2].map(|k| got[k] - bead[k]);
                    let nc = (d[2] / c[2]).round();
                    let nb = ((d[1] - nc * c[1]) / b[1]).round();
                    let na = ((d[0] - nc * c[0] - nb * b[0]) / a[0]).round();
                    for k in 0..3 {
                        let whole = na * a[k] + nb * b[k] + nc * c[k];
                        assert!((d[k] - whole).abs() < 1e-11, "{got:?} from {bead:?}");
                    }
                }
            }
        }
    }
}

#[test]
fn a_centre_many_cells_away_comes_back_inside() {
    // The quotient is off by more than one here, the steps are not.
    let edge = 10.1;
    let cell = Cell::ortho(edge, 8.0, 16.0).unwrap();
    for far in [3.0e15, 3.0e17, -7.7e18, 1.0e20] {
        let got = ring_centroid(&cell, 1, &[[far, 1.0, 2.0]]).unwrap()[0];
        assert!((0.0..1.0).contains(&(got[0] / edge)), "{far}: {got:?}");
        assert_eq!(got[1..], [1.0, 2.0]);
    }
    let got = ring_centroid(&cell, 1, &[[3.0e17, 1.0, 2.0]]).unwrap()[0];
    // 3e17 less a whole number of 10.1, with every digit of the double 10.1.
    let bits = edge.to_bits();
    let (mantissa, exponent) = (
        (bits & ((1 << 52) - 1)) | 1 << 52,
        (bits >> 52) as i32 - 1075,
    );
    let unit = 2f64.powi(exponent);
    let x = 300_000_000_000_000_000_i128 << -exponent;
    assert_eq!(got[0], (x % i128::from(mantissa)) as f64 * unit);
}

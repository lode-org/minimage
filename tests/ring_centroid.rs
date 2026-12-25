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

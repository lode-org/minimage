//! Face widths of slanted cells against exact normals. The edges are
//! integers, so the normals and the determinant are exact in `i128`.

use minimage::{image_extents, Cell};

fn cross(u: [i64; 3], v: [i64; 3]) -> [i128; 3] {
    let m = |i: usize, j: usize| {
        i128::from(u[i]) * i128::from(v[j]) - i128::from(u[j]) * i128::from(v[i])
    };
    [m(1, 2), m(2, 0), m(0, 1)]
}

fn length(n: [i128; 3]) -> f64 {
    n.iter().map(|&x| (x as f64).powi(2)).sum::<f64>().sqrt()
}

fn cell(h: [[i64; 3]; 3]) -> Cell {
    let v = h.map(|r| r.map(|x| x as f64));
    Cell::from_vectors(v[0], v[1], v[2], [0.0; 3]).unwrap()
}

#[test]
fn widths_of_a_slanted_cell_are_exact() {
    let mut state = 0x4528_21e6_38d0_1377u64;
    let mut int = |n: i64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state % (2 * n as u64 + 1)) as i64 - n
    };
    for shear in [1i64, 100, 10_000, 1_000_000, 100_000_000, 10_000_000_000] {
        let mut tried = 0;
        while tried < 2000 {
            let mut h = [0; 3].map(|_| [0; 3].map(|_| int(900)));
            let volume: i128 = {
                let n = cross(h[1], h[2]);
                (0..3).map(|i| i128::from(h[0][i]) * n[i]).sum()
            };
            if volume.abs() < 100_000_000 {
                continue;
            }
            tried += 1;
            let (k, l) = (int(shear), int(shear));
            let [a, b, c] = &mut h;
            for ((bi, ci), ai) in b.iter_mut().zip(c.iter_mut()).zip(a.iter()) {
                *bi += k * *ai;
                *ci += l * *ai;
            }
            let got = cell(h).widths();
            let normal = [cross(h[1], h[2]), cross(h[2], h[0]), cross(h[0], h[1])];
            for axis in 0..3 {
                let want = volume.abs() as f64 / length(normal[axis]);
                let error = (got[axis] / want - 1.0).abs();
                assert!(error < 1e-9, "{h:?} axis {axis}: {} for {want}", got[axis]);
            }
        }
    }
}

/// Shearing `b` and `c` along `a` moves no lattice plane of `a` and `b`.
#[test]
fn an_image_list_of_a_slanted_cell_reaches_the_cutoff() {
    let sheared = |k: i64| {
        let a = [29, 41, 7];
        let along = |v: [i64; 3]| [0, 1, 2].map(|c| v[c] + k * a[c]);
        cell([a, along([-77, 53, 11]), along([19, 13, 89])])
    };
    for k in [0, 100_000_000, 400_000_000, 1_000_000_000] {
        let c = sheared(k);
        assert!((c.widths()[2] - 85.51849).abs() < 1e-5, "{k}: {c:?}");
        let extent = image_extents(&c, [false, false, true], 200.0).unwrap();
        assert_eq!(extent, [0, 0, 3], "{k}");
    }
}

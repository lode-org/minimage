use minimage::{wrap_many, wrap_many_from_ase, Cell};

fn rows(seed: u64, n: usize) -> Vec<[f64; 3]> {
    let mut s = seed;
    let mut r = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64 * 40.0 - 20.0
    };
    (0..n).map(|_| [r(), r(), r()]).collect()
}

fn cells() -> Vec<[[f64; 3]; 3]> {
    let mut v = vec![
        [[8.0, 0.4, 0.1], [0.2, 7.0, 0.3], [0.1, 0.2, 9.0]],
        [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
        [[-10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, -12.0]],
        [[10.0, 0.0, 0.0], [3.0, 9.0, 0.0], [1.0, 2.0, 8.0]],
        [[10.0, 1e-11, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
        [[10.0, 3e-9, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
        [[10.0, 1e-13, 0.0], [1e-13, 11.0, 0.0], [0.0, 0.0, 12.0]],
        [[0.0, 7.0, 0.1], [8.0, 0.4, 0.2], [0.1, 0.2, 9.0]],
        [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]],
        [[f64::NAN, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
        [[10.0, f64::NAN, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
        [[1e200, 1e199, 0.0], [0.0, 1e200, 0.0], [0.0, 1.0, 1e200]],
        [[-0.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]],
    ];
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut u = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 11) as f64 / (1u64 << 53) as f64 - 0.5
    };
    for k in 0..200 {
        let off = [1.0, 1e-3, 1e-9, 1e-11, 1e-13][k % 5];
        v.push([
            [6.0 + u(), off * u(), off * u()],
            [off * u(), 7.0 + u(), off * u()],
            [off * u(), off * u(), 8.0 + u()],
        ]);
    }
    v
}

#[test]
fn wrap_many_from_ase_matches_the_built_cell_bit_for_bit() {
    for (k, rows3) in cells().into_iter().enumerate() {
        for n in [0usize, 1, 3, 4, 7, 8, 19] {
            let d = rows(k as u64 + 1, n);
            let mut got = vec![[0.0; 3]; n];
            let short = wrap_many_from_ase(&rows3, &d, &mut got);
            let full = Cell::from_ase(rows3).and_then(|c| {
                let mut out = vec![[0.0; 3]; n];
                wrap_many(&c, &d, &mut out).map(|()| out)
            });
            match (short, full) {
                (Ok(()), Ok(want)) => {
                    let bits = |v: &[[f64; 3]]| {
                        v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>()
                    };
                    assert_eq!(bits(&got), bits(&want), "cell {k} n={n}");
                }
                (Err(a), Err(b)) => assert_eq!(a, b, "cell {k} n={n}"),
                (a, b) => panic!("cell {k} n={n}: {a:?} vs {:?}", b.map(|_| ())),
            }
        }
    }
}

#[test]
fn wrap_many_from_ase_checks_the_buffer() {
    let mut out = vec![[0.0; 3]; 2];
    let cell = [[8.0, 0.4, 0.1], [0.2, 7.0, 0.3], [0.1, 0.2, 9.0]];
    assert_eq!(
        wrap_many_from_ase(&cell, &[[1.0; 3]], &mut out),
        Err(minimage::Error::BufferSize)
    );
}

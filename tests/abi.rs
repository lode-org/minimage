#![cfg(feature = "capi")]
//! C ABI buffer contract. Feature `capi` is on by default.

use std::os::raw::c_int;

use minimage::{mi_cell, Cell};

extern "C" {
    fn mi_dist2(simbox: *const mi_cell, p: *const f64, q: *const f64, out: *mut f64) -> c_int;
    fn mi_displacement_euclidean(
        simbox: *const mi_cell,
        p: *const f64,
        q: *const f64,
        dr: *mut f64,
    ) -> c_int;
    fn mi_reduce_pairs(pairs: *const c_int, n: usize, out: *mut c_int, out_n: *mut usize) -> c_int;
    fn mi_cell_from_lammps_bounds(
        xspan: f64,
        yspan: f64,
        zspan: f64,
        xy: f64,
        xz: f64,
        yz: f64,
        xlo_b: f64,
        ylo_b: f64,
        zlo_b: f64,
        out: *mut mi_cell,
    ) -> c_int;
    fn mi_version() -> *const std::os::raw::c_char;
    fn mi_last_error() -> *const std::os::raw::c_char;
    fn mi_dist2_pairs(
        simbox: *const mi_cell,
        ps: *const f64,
        qs: *const f64,
        n: usize,
        out: *mut f64,
    ) -> c_int;
}

extern "C" {
    fn mi_dist2_euclidean_many(
        simbox: *const mi_cell,
        p: *const f64,
        qs: *const f64,
        n: usize,
        out: *mut f64,
    ) -> c_int;
    fn mi_dist2_euclidean_pairs(
        simbox: *const mi_cell,
        ps: *const f64,
        qs: *const f64,
        n: usize,
        out: *mut f64,
    ) -> c_int;
}

extern "C" {
    fn mi_dist2_euclidean_pairs_warm(
        simbox: *const mi_cell,
        ps: *const f64,
        qs: *const f64,
        n: usize,
        images: *mut i32,
        out: *mut f64,
    ) -> c_int;
}

#[test]
fn warm_abi_matches_rust() {
    let raw = hex_raw();
    let cell = Cell::from_vectors(
        [10.0, 0.0, 0.0],
        [5.0, 8.660254037844386, 0.0],
        [0.0, 0.0, 10.0],
        [0.0; 3],
    )
    .unwrap();
    let ps: Vec<[f64; 3]> = (0..29)
        .map(|k| [(k % 7) as f64, (k % 5) as f64 * 2.0, 1.5])
        .collect();
    let qs: Vec<[f64; 3]> = (0..29)
        .map(|k| {
            [
                (k * 11 % 23) as f64 - 6.0,
                (k * 3 % 13) as f64 * 1.75,
                (k % 4) as f64 * -7.0,
            ]
        })
        .collect();
    let mut images = vec![[0i32; 3]; ps.len()];
    let mut rust_images = images.clone();
    let mut out = vec![0.0; ps.len()];
    let mut want = vec![0.0; ps.len()];
    let rc = unsafe {
        mi_dist2_euclidean_pairs_warm(
            &raw,
            ps.as_ptr().cast(),
            qs.as_ptr().cast(),
            ps.len(),
            images.as_mut_ptr().cast(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0);
    minimage::dist2_euclidean_pairs_warm(&cell, &ps, &qs, &mut rust_images, &mut want).unwrap();
    assert_eq!(images, rust_images);
    for k in 0..ps.len() {
        assert_eq!(out[k].to_bits(), want[k].to_bits());
        assert!((out[k] - cell.dist2_euclidean(ps[k], qs[k])).abs() <= 1e-12 * (1.0 + out[k]));
    }
}

#[test]
fn euclidean_batches_abi_match_rust() {
    let raw = hex_raw();
    let cell = Cell::from_vectors(
        [10.0, 0.0, 0.0],
        [5.0, 8.660254037844386, 0.0],
        [0.0, 0.0, 10.0],
        [0.0; 3],
    )
    .unwrap();
    let ps: Vec<[f64; 3]> = (0..37)
        .map(|k| {
            [
                (k * 7 % 10) as f64,
                (k * 3 % 9) as f64,
                (k % 5) as f64 * 2.0,
            ]
        })
        .collect();
    let qs: Vec<[f64; 3]> = (0..37)
        .map(|k| {
            [
                (k * 13 % 17) as f64 - 4.0,
                (k * 5 % 11) as f64 * 1.5,
                (k % 7) as f64 - 9.0,
            ]
        })
        .collect();
    let mut out = vec![0.0; ps.len()];
    let rc = unsafe {
        mi_dist2_euclidean_pairs(
            &raw,
            ps.as_ptr().cast(),
            qs.as_ptr().cast(),
            ps.len(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0);
    for k in 0..ps.len() {
        assert_eq!(
            out[k].to_bits(),
            cell.dist2_euclidean(ps[k], qs[k]).to_bits()
        );
    }
    let rc = unsafe {
        mi_dist2_euclidean_many(
            &raw,
            ps[3].as_ptr(),
            qs.as_ptr().cast(),
            qs.len(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(rc, 0);
    for k in 0..qs.len() {
        assert_eq!(
            out[k].to_bits(),
            cell.dist2_euclidean(ps[3], qs[k]).to_bits()
        );
    }
    assert_ne!(
        unsafe {
            mi_dist2_euclidean_pairs(
                &raw,
                std::ptr::null(),
                qs.as_ptr().cast(),
                1,
                out.as_mut_ptr(),
            )
        },
        0
    );
}

extern "C" {
    fn mi_fixed_many(simbox: *const mi_cell, rs: *const f64, n: usize, out: *mut u64) -> c_int;
    fn mi_dist2_fixed(simbox: *const mi_cell, a: *const u64, b: *const u64, out: *mut f64)
        -> c_int;
    fn mi_dist2_pairs_fixed(
        simbox: *const mi_cell,
        ps: *const u64,
        qs: *const u64,
        n: usize,
        out: *mut f64,
    ) -> c_int;
}

#[test]
fn fixed_abi_matches_rust() {
    let raw = hex_raw();
    let cell = Cell::from_vectors(
        [10.0, 0.0, 0.0],
        [5.0, 8.660254037844386, 0.0],
        [0.0, 0.0, 10.0],
        [0.0; 3],
    )
    .unwrap();
    let rs = [
        [0.5, 0.25, 9.75],
        [9.5, 8.0, 0.5],
        [-3.0, 14.0, 22.0],
        [4.0, 4.0, 4.0],
        [1.0, 2.0, 3.0],
    ];
    let mut fx = [[0u64; 3]; 5];
    let status = unsafe { mi_fixed_many(&raw, rs.as_ptr().cast(), 5, fx.as_mut_ptr().cast()) };
    assert_eq!(status, 0);
    for (r, f) in rs.iter().zip(&fx) {
        assert_eq!(*f, cell.fixed(*r));
    }
    let mut d2 = 0.0;
    let status = unsafe { mi_dist2_fixed(&raw, fx[0].as_ptr(), fx[1].as_ptr(), &mut d2) };
    assert_eq!(status, 0);
    assert_eq!(d2.to_bits(), cell.dist2_fixed(fx[0], fx[1]).to_bits());
    let ps = [fx[0], fx[1], fx[2], fx[3], fx[4]];
    let qs = [fx[4], fx[3], fx[2], fx[1], fx[0]];
    let mut out = [0.0; 5];
    let status = unsafe {
        mi_dist2_pairs_fixed(
            &raw,
            ps.as_ptr().cast(),
            qs.as_ptr().cast(),
            5,
            out.as_mut_ptr(),
        )
    };
    assert_eq!(status, 0);
    for k in 0..5 {
        assert_eq!(out[k].to_bits(), cell.dist2_fixed(ps[k], qs[k]).to_bits());
        let float = cell.dist2(rs[k], rs[4 - k]);
        assert!((out[k] - float).abs() <= 1e-12 * (1.0 + float));
    }
}

fn hex_raw() -> mi_cell {
    mi_cell {
        ax: 10.0,
        ay: 0.0,
        az: 0.0,
        bx: 5.0,
        by: 8.660254037844386,
        bz: 0.0,
        cx: 0.0,
        cy: 0.0,
        cz: 10.0,
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    }
}

#[test]
fn error_slot_clears_on_the_next_success_and_cells_alternate() {
    let hex = hex_raw();
    let mut ortho = hex_raw();
    ortho.bx = 0.0;
    let bad = mi_cell {
        cz: 0.0,
        ..hex_raw()
    };
    let p = [0.5, 0.25, 9.75];
    let q = [9.5, 8.0, 0.5];
    let mut got = 0.0;
    assert_eq!(
        unsafe { mi_dist2(&bad, p.as_ptr(), q.as_ptr(), &mut got) },
        1
    );
    assert!(!unsafe { mi_last_error() }.is_null());
    assert_eq!(
        unsafe { mi_dist2(&hex, std::ptr::null(), q.as_ptr(), &mut got) },
        1
    );
    assert!(!unsafe { mi_last_error() }.is_null());
    for _ in 0..3 {
        for (raw, cell) in [
            (
                hex,
                Cell::from_vectors(
                    [10.0, 0.0, 0.0],
                    [5.0, 8.660254037844386, 0.0],
                    [0.0, 0.0, 10.0],
                    [0.0; 3],
                ),
            ),
            (ortho, Cell::ortho(10.0, 8.660254037844386, 10.0)),
        ] {
            let cell = cell.unwrap();
            assert_eq!(
                unsafe { mi_dist2(&raw, p.as_ptr(), q.as_ptr(), &mut got) },
                0
            );
            assert!(unsafe { mi_last_error() }.is_null());
            assert_eq!(got.to_bits(), cell.dist2(p, q).to_bits());
            let ps = [p, q, p, q, p];
            let qs = [q, p, p, q, [20.0, -20.0, 35.0]];
            let mut out = [0.0; 5];
            let status = unsafe {
                mi_dist2_pairs(
                    &raw,
                    ps.as_ptr().cast(),
                    qs.as_ptr().cast(),
                    5,
                    out.as_mut_ptr(),
                )
            };
            assert_eq!(status, 0);
            for k in 0..5 {
                assert_eq!(out[k].to_bits(), cell.dist2(ps[k], qs[k]).to_bits());
            }
        }
    }
}

#[test]
fn ortho_dist2_matches_rust() {
    let rust = Cell::ortho(10.0, 10.0, 10.0).unwrap();
    let raw = mi_cell {
        ax: 10.0,
        ay: 0.0,
        az: 0.0,
        bx: 0.0,
        by: 10.0,
        bz: 0.0,
        cx: 0.0,
        cy: 0.0,
        cz: 10.0,
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    };
    let p = [0.2, 0.0, 0.0];
    let q = [9.4, 0.0, 0.0];
    let mut got = -1.0;
    let status = unsafe { mi_dist2(&raw, p.as_ptr(), q.as_ptr(), &mut got) };
    assert_eq!(status, 0);
    assert!((got - rust.dist2(p, q)).abs() < 1e-15);
    assert!((got - 0.64).abs() < 1e-12);
}

#[test]
fn lammps_bounds_abi() {
    let mut raw = mi_cell {
        ax: 0.0,
        ay: 0.0,
        az: 0.0,
        bx: 0.0,
        by: 0.0,
        bz: 0.0,
        cx: 0.0,
        cy: 0.0,
        cz: 0.0,
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    };
    let status = unsafe {
        mi_cell_from_lammps_bounds(
            15.0,
            8.660254037844386,
            10.0,
            5.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            &mut raw,
        )
    };
    assert_eq!(status, 0);
    assert!((raw.ax - 10.0).abs() < 1e-12);
    assert!((raw.bx - 5.0).abs() < 1e-12);
}

#[test]
fn reduce_pairs_abi() {
    let pairs: [c_int; 8] = [0, 1, 0, 0, 0, 1, 2, 3];
    let mut out = [0; 8];
    let mut n = 0usize;
    let status = unsafe { mi_reduce_pairs(pairs.as_ptr(), 4, out.as_mut_ptr(), &mut n) };
    assert_eq!(status, 0);
    assert_eq!(n, 2);
    assert_eq!(&out[..4], &[0, 1, 2, 3]);
}

#[test]
fn version_is_nonempty() {
    let p = unsafe { mi_version() };
    assert!(!p.is_null());
}

#[test]
fn hex_body_diagonal_euclidean_abi_beats_fractional() {
    let rust = Cell::from_vectors(
        [10.0, 0.0, 0.0],
        [5.0, 8.660254037844386, 0.0],
        [0.0, 0.0, 10.0],
        [0.0, 0.0, 0.0],
    )
    .unwrap();
    let raw = mi_cell {
        ax: 10.0,
        ay: 0.0,
        az: 0.0,
        bx: 5.0,
        by: 8.660254037844386,
        bz: 0.0,
        cx: 0.0,
        cy: 0.0,
        cz: 10.0,
        ox: 0.0,
        oy: 0.0,
        oz: 0.0,
    };
    let p = [0.0, 0.0, 0.0];
    let q = rust.cartesian([0.49, 0.49, 0.49]);
    let mut dr = [0.0; 3];
    let status =
        unsafe { mi_displacement_euclidean(&raw, p.as_ptr(), q.as_ptr(), dr.as_mut_ptr()) };
    assert_eq!(status, 0);
    let want = rust.displacement_euclidean(p, q);
    assert!((dr[0] - want[0]).abs() < 1e-15);
    assert!((dr[1] - want[1]).abs() < 1e-15);
    assert!((dr[2] - want[2]).abs() < 1e-15);
    let frac = rust.displacement(p, q);
    let e2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
    let f2 = frac[0] * frac[0] + frac[1] * frac[1] + frac[2] * frac[2];
    assert!(e2 + 1e-8 < f2);
}

extern "C" {
    fn mi_fixed32_many(simbox: *const mi_cell, rs: *const f64, n: usize, out: *mut u32) -> c_int;
    fn mi_dist2_fixed32(
        simbox: *const mi_cell,
        a: *const u32,
        b: *const u32,
        out: *mut f64,
    ) -> c_int;
    fn mi_dist2_many_fixed32(
        simbox: *const mi_cell,
        p: *const u32,
        qs: *const u32,
        n: usize,
        out: *mut f64,
    ) -> c_int;
    fn mi_dist2_pairs_fixed32(
        simbox: *const mi_cell,
        ps: *const u32,
        qs: *const u32,
        n: usize,
        out: *mut f64,
    ) -> c_int;
}

#[test]
fn fixed32_abi_matches_rust() {
    let raw = hex_raw();
    let cell = Cell::from_vectors(
        [10.0, 0.0, 0.0],
        [5.0, 8.660254037844386, 0.0],
        [0.0, 0.0, 10.0],
        [0.0; 3],
    )
    .unwrap();
    let rs: Vec<[f64; 3]> = (0..21)
        .map(|k| {
            [
                (k * 7 % 13) as f64 - 2.5,
                (k * 5 % 11) as f64 * 1.25,
                (k % 6) as f64 * 3.5,
            ]
        })
        .collect();
    let mut fx = vec![[0u32; 3]; rs.len()];
    let status =
        unsafe { mi_fixed32_many(&raw, rs.as_ptr().cast(), rs.len(), fx.as_mut_ptr().cast()) };
    assert_eq!(status, 0);
    for (r, f) in rs.iter().zip(&fx) {
        assert_eq!(*f, cell.fixed32(*r));
    }
    let mut d2 = 0.0;
    let status = unsafe { mi_dist2_fixed32(&raw, fx[0].as_ptr(), fx[1].as_ptr(), &mut d2) };
    assert_eq!(status, 0);
    assert_eq!(d2.to_bits(), cell.dist2_fixed32(fx[0], fx[1]).to_bits());
    let qs: Vec<[u32; 3]> = fx.iter().rev().copied().collect();
    let mut out = vec![0.0; fx.len()];
    let status = unsafe {
        mi_dist2_pairs_fixed32(
            &raw,
            fx.as_ptr().cast(),
            qs.as_ptr().cast(),
            fx.len(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(status, 0);
    for k in 0..fx.len() {
        assert_eq!(out[k].to_bits(), cell.dist2_fixed32(fx[k], qs[k]).to_bits());
    }
    let status = unsafe {
        mi_dist2_many_fixed32(
            &raw,
            fx[2].as_ptr(),
            qs.as_ptr().cast(),
            qs.len(),
            out.as_mut_ptr(),
        )
    };
    assert_eq!(status, 0);
    for k in 0..qs.len() {
        assert_eq!(out[k].to_bits(), cell.dist2_fixed32(fx[2], qs[k]).to_bits());
    }
}

extern "C" {
    fn mi_cell_from_ase(rows: *const f64, origin: *const f64, out: *mut mi_cell) -> c_int;
    fn mi_pbc_cell_from_ase(
        rows: *const f64,
        pbc: *const c_int,
        origin: *const f64,
        out: *mut minimage::mi_pbc_cell,
    ) -> c_int;
    fn mi_displacement_euclidean_pbc(
        simbox: *const minimage::mi_pbc_cell,
        p: *const f64,
        q: *const f64,
        dr: *mut f64,
    ) -> c_int;
    fn mi_dist2_euclidean_pbc(
        simbox: *const minimage::mi_pbc_cell,
        p: *const f64,
        q: *const f64,
        out: *mut f64,
    ) -> c_int;
}

fn pbc_cell(rows: &[f64; 9], pbc: [c_int; 3]) -> (c_int, minimage::mi_pbc_cell) {
    let mut out = std::mem::MaybeUninit::<minimage::mi_pbc_cell>::zeroed();
    let status = unsafe {
        mi_pbc_cell_from_ase(
            rows.as_ptr(),
            pbc.as_ptr(),
            std::ptr::null(),
            out.as_mut_ptr(),
        )
    };
    (status, unsafe { out.assume_init() })
}

#[test]
fn pbc_abi_matches_rust_and_the_full_cell() {
    use minimage::PartialCell;
    let rows = [8.0, 0.0, 0.0, 3.0, 7.0, 0.0, 1.0, -2.0, 9.0];
    let nested = [[8.0, 0.0, 0.0], [3.0, 7.0, 0.0], [1.0, -2.0, 9.0]];
    let pairs = [
        ([0.1, 0.2, 0.3], [7.9, 6.5, -8.2]),
        ([4.0, -3.0, 2.0], [-9.0, 11.0, 30.0]),
        ([0.0, 0.0, 0.0], [4.0, 3.5, 4.5]),
    ];
    // All three periodic: bit for bit the mi_cell path.
    let mut full = std::mem::MaybeUninit::<mi_cell>::zeroed();
    assert_eq!(
        unsafe { mi_cell_from_ase(rows.as_ptr(), std::ptr::null(), full.as_mut_ptr()) },
        0
    );
    let full = unsafe { full.assume_init() };
    let (status, all) = pbc_cell(&rows, [1, 1, 1]);
    assert_eq!(status, 0);
    for (p, q) in pairs {
        let mut a = [0.0; 3];
        let mut b = [0.0; 3];
        assert_eq!(
            unsafe { mi_displacement_euclidean_pbc(&all, p.as_ptr(), q.as_ptr(), a.as_mut_ptr()) },
            0
        );
        assert_eq!(
            unsafe { mi_displacement_euclidean(&full, p.as_ptr(), q.as_ptr(), b.as_mut_ptr()) },
            0
        );
        assert_eq!(a.map(f64::to_bits), b.map(f64::to_bits));
    }
    // A slab and a wire match the Rust type.
    for mask in [[1, 1, 0], [0, 1, 1], [1, 0, 0]] {
        let (status, raw) = pbc_cell(&rows, mask);
        assert_eq!(status, 0);
        let cell = PartialCell::from_ase(nested, mask.map(|m| m != 0)).unwrap();
        for (p, q) in pairs {
            let mut d = [0.0; 3];
            let mut d2 = 0.0;
            assert_eq!(
                unsafe {
                    mi_displacement_euclidean_pbc(&raw, p.as_ptr(), q.as_ptr(), d.as_mut_ptr())
                },
                0
            );
            assert_eq!(
                unsafe { mi_dist2_euclidean_pbc(&raw, p.as_ptr(), q.as_ptr(), &mut d2) },
                0
            );
            assert_eq!(
                d.map(f64::to_bits),
                cell.displacement_euclidean(p, q).map(f64::to_bits)
            );
            assert_eq!(d2.to_bits(), cell.dist2_euclidean(p, q).to_bits());
        }
    }
}

#[test]
fn pbc_abi_refuses_bad_input_and_reports_it() {
    let parallel = [4.0, 0.0, 0.0, 8.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let (status, _) = pbc_cell(&parallel, [1, 1, 0]);
    assert_ne!(status, 0);
    assert!(!unsafe { mi_last_error() }.is_null());
    let rows = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 0.0];
    let mut out = std::mem::MaybeUninit::<minimage::mi_pbc_cell>::zeroed();
    assert_ne!(
        unsafe {
            mi_pbc_cell_from_ase(
                rows.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                out.as_mut_ptr(),
            )
        },
        0
    );
    let (status, slab) = pbc_cell(&rows, [1, 1, 0]);
    assert_eq!(status, 0);
    assert!(unsafe { mi_last_error() }.is_null());
    let p = [0.0; 3];
    let mut d2 = 0.0;
    assert_ne!(
        unsafe { mi_dist2_euclidean_pbc(&slab, p.as_ptr(), std::ptr::null(), &mut d2) },
        0
    );
    assert_ne!(
        unsafe { mi_dist2_euclidean_pbc(std::ptr::null(), p.as_ptr(), p.as_ptr(), &mut d2) },
        0
    );
    let q = [9.5, 0.5, 40.0];
    assert_eq!(
        unsafe { mi_dist2_euclidean_pbc(&slab, p.as_ptr(), q.as_ptr(), &mut d2) },
        0
    );
    assert!((d2 - (0.25 + 0.25 + 1600.0)).abs() < 1e-9);
}

/// An undecided image is status 1 with a message, and the output keeps
/// the candidate the search kept.
#[test]
fn the_abi_refuses_an_undecided_image() {
    let rows = [4.1, 0.3, 0.0, 4.1e7, 3.0e6 + 6.0, 0.0, 0.0, 0.0, 7.0];
    let (p, near, half) = ([0.0; 3], [4.2, 0.4, 0.0], [0.0, 3.0, 0.0]);
    let refused = |status: i32| {
        assert_eq!(status, 1);
        let message = unsafe { std::ffi::CStr::from_ptr(mi_last_error()) };
        assert!(message.to_str().unwrap().contains("undecided"));
    };
    let mut raw = std::mem::MaybeUninit::<mi_cell>::zeroed();
    assert_eq!(
        unsafe {
            minimage::minimage_cell_from_ase(rows.as_ptr(), std::ptr::null(), raw.as_mut_ptr())
        },
        0
    );
    let raw = unsafe { raw.assume_init() };
    let (mut dr, mut d2) = ([0.0; 3], 0.0);
    unsafe {
        let call = minimage::minimage_displacement_euclidean;
        refused(call(&raw, p.as_ptr(), half.as_ptr(), dr.as_mut_ptr()));
        assert!(dr.iter().all(|x| x.is_finite()));
        let n2 = dr[0] * dr[0] + dr[1] * dr[1] + dr[2] * dr[2];
        assert!((n2 - 9.0).abs() < 1e-6, "{dr:?}");
        assert_eq!(call(&raw, p.as_ptr(), near.as_ptr(), dr.as_mut_ptr()), 0);
        assert!((dr[0] - 0.1).abs() < 1e-6 && (dr[1] - 0.1).abs() < 1e-6);
    }
    let qs = [near, half];
    let mut out = [0.0; 2];
    unsafe {
        refused(minimage::minimage_dist2_euclidean_many(
            &raw,
            p.as_ptr(),
            qs.as_ptr().cast(),
            2,
            out.as_mut_ptr(),
        ));
    }
    assert!(
        (out[0] - 0.02).abs() < 1e-6 && (out[1] - 9.0).abs() < 1e-6,
        "{out:?}"
    );
    for periodic in [[1, 1, 1], [1, 1, 0]] {
        let (status, slab) = pbc_cell(&rows, periodic);
        assert_eq!(status, 0);
        unsafe {
            refused(mi_displacement_euclidean_pbc(
                &slab,
                p.as_ptr(),
                half.as_ptr(),
                dr.as_mut_ptr(),
            ));
            refused(mi_dist2_euclidean_pbc(
                &slab,
                p.as_ptr(),
                half.as_ptr(),
                &mut d2,
            ));
        }
        assert!(dr.iter().all(|x| x.is_finite()) && d2.is_finite());
    }
}

#[test]
fn filter_shifted_abi_reports_atom_index_out_of_bounds() {
    let raw = hex_raw();
    let xyz = [[0.2, 0.0, 0.0], [9.4, 0.0, 0.0]];
    let ii = [0u32];
    let jj = [2u32];
    let shift = [0i32, 0, 0];
    let mut out_i = [0u32; 1];
    let mut out_j = [0u32; 1];
    let mut out_shift = [0i32; 3];
    let mut out_dist2 = [0.0f64; 1];
    let mut kept = 0usize;
    let status = unsafe {
        minimage::minimage_filter_shifted(
            &raw,
            xyz.as_ptr().cast(),
            xyz.len(),
            ii.as_ptr(),
            jj.as_ptr(),
            shift.as_ptr(),
            1,
            1.0,
            out_i.as_mut_ptr(),
            out_j.as_mut_ptr(),
            out_shift.as_mut_ptr(),
            out_dist2.as_mut_ptr(),
            std::ptr::null_mut(),
            &mut kept,
        )
    };
    assert_eq!(status, 1);
    let err_ptr = unsafe { mi_last_error() };
    assert!(!err_ptr.is_null());
    let msg = unsafe { std::ffi::CStr::from_ptr(err_ptr) }
        .to_str()
        .unwrap();
    assert!(msg.contains("atom index >= n_atoms"), "got {msg:?}");
}

#[test]
fn pairs_within_images_abi_matches_rust() {
    let rows = [3.6, 0.0, 0.0, 1.8, 3.1, 0.0, 1.8, 1.0, 2.9];
    let mut raw = std::mem::MaybeUninit::<mi_cell>::zeroed();
    assert_eq!(
        unsafe { mi_cell_from_ase(rows.as_ptr(), std::ptr::null(), raw.as_mut_ptr()) },
        0
    );
    let raw = unsafe { raw.assume_init() };
    let cell = Cell::from_ase([[3.6, 0.0, 0.0], [1.8, 3.1, 0.0], [1.8, 1.0, 2.9]]).unwrap();
    let xyz = [[0.2, 0.3, 0.4], [1.7, 1.1, 0.8]];
    let pbc = [1, 1, 1];
    let cutoff = 5.0;
    let mut count = 0usize;
    let rc = unsafe {
        minimage::minimage_pairs_within_images(
            &raw,
            pbc.as_ptr(),
            xyz.as_ptr().cast(),
            xyz.len(),
            cutoff,
            1,
            std::ptr::null_mut(),
            0,
            &mut count,
        )
    };
    assert_eq!(rc, 0);
    assert!(count > 0);
    let mut out = vec![minimage::mi_image_pair::default(); count];
    let mut wrote = 0usize;
    let rc = unsafe {
        minimage::minimage_pairs_within_images(
            &raw,
            pbc.as_ptr(),
            xyz.as_ptr().cast(),
            xyz.len(),
            cutoff,
            1,
            out.as_mut_ptr(),
            count,
            &mut wrote,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(wrote, count);

    let sentinel = minimage::mi_image_pair {
        i: 123,
        ..Default::default()
    };
    let mut short = vec![sentinel; count - 1];
    let mut needed = 0usize;
    let rc = unsafe {
        minimage::minimage_pairs_within_images(
            &raw,
            pbc.as_ptr(),
            xyz.as_ptr().cast(),
            xyz.len(),
            cutoff,
            1,
            short.as_mut_ptr(),
            short.len(),
            &mut needed,
        )
    };
    assert_eq!(rc, 1);
    assert_eq!(needed, count);
    assert!(short.iter().all(|row| row.i == 123 && row.dist2 == 0.0));

    let mut want = Vec::new();
    minimage::pairs_within_images(&cell, [true, true, true], &xyz, cutoff, true, &mut want)
        .unwrap();
    assert_eq!(want.len(), count);
    for (got, exp) in out.iter().zip(&want) {
        assert_eq!((got.i, got.j, got.shift), (exp.i, exp.j, exp.shift));
        assert_eq!(got.d.map(f64::to_bits), exp.d.map(f64::to_bits));
        assert_eq!(got.dist2.to_bits(), exp.dist2.to_bits());
    }

    extern "C" fn collect_pair(
        userdata: *mut std::ffi::c_void,
        pair: *const minimage::mi_image_pair,
    ) -> std::ffi::c_int {
        let dst = unsafe { &mut *(userdata as *mut Vec<minimage::mi_image_pair>) };
        dst.push(unsafe { *pair });
        0
    }
    let mut visited = Vec::new();
    let mut visited_count = 0usize;
    let rc = unsafe {
        minimage::minimage_visit_pairs_within_images(
            &raw,
            pbc.as_ptr(),
            xyz.as_ptr().cast(),
            xyz.len(),
            cutoff,
            1,
            Some(collect_pair),
            (&mut visited as *mut Vec<minimage::mi_image_pair>).cast(),
            &mut visited_count,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(visited_count, count);
    assert_eq!(visited, out);

    struct StopAfter {
        seen: Vec<minimage::mi_image_pair>,
        limit: usize,
    }
    extern "C" fn stop_after(
        userdata: *mut std::ffi::c_void,
        pair: *const minimage::mi_image_pair,
    ) -> std::ffi::c_int {
        let state = unsafe { &mut *(userdata as *mut StopAfter) };
        state.seen.push(unsafe { *pair });
        std::ffi::c_int::from(state.seen.len() >= state.limit)
    }
    assert!(count > 3);
    let mut state = StopAfter {
        seen: Vec::new(),
        limit: 3,
    };
    let mut stopped_count = 0usize;
    let rc = unsafe {
        minimage::minimage_visit_pairs_within_images(
            &raw,
            pbc.as_ptr(),
            xyz.as_ptr().cast(),
            xyz.len(),
            cutoff,
            1,
            Some(stop_after),
            (&mut state as *mut StopAfter).cast(),
            &mut stopped_count,
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(stopped_count, 3);
    assert_eq!(state.seen, out[..3]);
}

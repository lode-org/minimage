# Changelog

<!-- towncrier release notes start -->

## 0.3.7 - 2026-12-24

### Fixed

The C ABI symbol check reads the cdylib under `CARGO_BUILD_TARGET`.

The cargo linker check reads `build.ninja` and `meson-info`.
When minimage is a subproject, Meson passes the top-level build.

The C ABI export test reads the cdylib under `CARGO_BUILD_TARGET`.

The CMake build copies Cargo outputs from under `CARGO_BUILD_TARGET`.

## 0.3.6 - 2026-12-23

### Added

`Cell::fixed_rows` returns the fixed-point coordinates of many positions in a new vector. `fixed_many` runs the same kernel into a slice of the caller and returns an error for a slice of another length.

`minimage_burn::try_to_vec` returns the error of a tensor that cannot be read back, for example of a quantized one. `to_vec` panics for such a tensor.

### Fixed

The Python package compiles with PyO3 0.30. The binding named the type `PyObject`, which that version no longer has, so 0.3.4 and 0.3.5 have no wheels on PyPI.

The crate compiles with Rust 1.70, as its manifest says. `wrap_ortho_half_strict` had a constant that needs Rust 1.83 since 0.3.4.

`filter_shifted` takes every cell shift of a box that is not orthorhombic. A component of `i32::MIN` led to an index outside the table of the products `H S` and ended the program that called `minimage_filter_shifted`.

## 0.3.5 - 2026-12-17

### Fixed

Meson leaves `CARGO_TARGET_<TRIPLE>_LINKER` unset when the C compiler uses MSVC argument syntax, so `rustc` keeps `link.exe` instead of passing `cl` to build scripts. `scripts/check-cargo-linker.py` checks the configured linker environment in `meson test` and CI across Linux, macOS, and Windows MSVC.

## 0.3.4 - 2026-12-17

### Fixed

Strict ortho wrap of a finite delta within two box lengths uses exact
additions when the length is normal and not huge. Other inputs keep the
fmod fold, so every result stays bit-identical and the tie sign is
unchanged. Each reduction applies to the running value, and the common
path does not branch on the sign of the input.

On x86_64 a zero fraction of -0 stays -0. Every other architecture,
including the Neon lane, uses a floor whose zero fraction is +0. A near
image of a -0 difference stays +0 on every wrap_many path.

## 0.3.1 - 2026-12-08

### Changed

Migrated Sphinx documentation to Org-mode only.

## 0.3.0 - 2026-11-29

### Added

A C interface for hosts that load the library at run time, beside the
existing entry points, which keep their names and behaviour. A host resolves
`minimage_abi_stamp`, `minimage_abi_compatible`, and `minimage_ops_get` by
name; compatible means the same `MINIMAGE_ABI_MAJOR` and
`MINIMAGE_ABI_LAYOUT_REVISION`, and the minor is informational. The
size-prefixed `minimage_ops` table holds lattice handles built from edges or
vectors with per-axis periodicity, the engine wrap and the nearest image of
many differences or pairs, and the wrap of many points into the cell. Each
returns an `int32_t` status with a stable code: `0` success, positive for a
recoverable failure such as `MINIMAGE_STATUS_BAD_CELL` or
`MINIMAGE_STATUS_UNSUPPORTED`, negative for misuse or a panic caught at the
boundary. `minimage_capabilities` reports what the library does, and a
missing capability is `MINIMAGE_STATUS_UNSUPPORTED`, never a different
result. `include/minimage_abi.hpp` is a header-only C++ wrapper over the
table, Meson provides the headers alone as `minimage-headers`, and
`packaging/wrapdb/minimage-headers.wrap` serves a host with no Rust
toolchain.

The C ABI adds `minimage_visit_pairs_within_images` and the
`mi_image_pair_visitor` callback type, and the C++ header adds
`minimage::visit_pairs_within_images`. They walk every periodic image within
a cutoff in one pass without allocating a pair buffer. A nonzero callback
return stops the C walk early, and a C++ visitor that throws stops the walk
and has its exception rethrown to the caller once the C call has returned.
`minimage::pairs_within_images` now collects through the same visitor.

Two C functions: `minimage_cell_from_con_box_exact` builds a cell from CON lengths and angles with an angle equal to 90 degrees taken as an exact right angle, so an orthogonal box is the diagonal of its lengths, and `minimage_unique_image_radius` returns the radius inside which a pair displacement has one nearest image.

`PeriodicSpace` and the `Metric` trait add independent optional periods to
N-dimensional feature vectors. Rust, C, and Python APIs wrap points and
differences, compute scalar and contiguous row-major batch distances,
and provide per-axis and point-to-AABB lower bounds for spatial-tree
pruning. The zero-sized `Euclidean` implementation uses the same trait.

`codemeta.json` and `.zenodo.json` describe minimage next to `CITATION.cff`, which now gives the author's email, affiliation and keywords, and `scripts/sync-version.py` and `scripts/check_version_lockstep.py` keep the version and release date of all three in step with `Cargo.toml`.

`pairs_within_images`, `visit_pairs_within_images`, `cutoff_exceeds_half_width`, `image_extents`, and `ImagePair` enumerate every periodic image of a point set strictly inside a cutoff for small or skewed cells where `2 * cutoff` reaches or exceeds a periodic face altitude. The C and C++ ABIs expose `mi_image_pair`, `minimage_pairs_within_images`, and `minimage::pairs_within_images`.

`wrap_ortho_half_strict` in Rust and `minimage::wrap_ortho_half_strict` in C++ wrap one orthorhombic component into the closed interval `[-L/2, L/2]`. The result is the exact nearest image, folded from the exact `fmod` remainder, so values one ulp inside `L/2`, decimal ties such as `0.45` against `0.3`, and large multiples such as `1e308` against `0.5` all stay finite and in range. An exact binary tie keeps the sign of the input. A non-finite component, or a non-finite or non-positive length, returns NaN in both languages.

### Changed

`Error::Empty` now reads `empty input` instead of `no pairs`. It covers
an empty or misaligned ring-polymer input and a zero-dimension
`PeriodicSpace`. The C API reports the same text through
`minimage_last_error`, and Python raises `ValueError` with that text
for `PeriodicSpace([])` instead of `periods must not be empty`.

`Error` gains `BadCutoff`, `NonFinite`, `ImageShiftOverflow`, `ImageExtent`, and `ImageCount` for the image-pair enumeration and the N-dimensional metrics. A `match` over `Error` without a wildcard arm has to handle them.

### Fixed

A diagonal cell built with a negative edge, such as
`Cell::ortho(-15.0, -15.0, 15.0)` or the same rows through
`minimage_cell_from_vectors` and `minimage_cell_from_ase`, kept the signed
edges in `H` and its inverse while the orthorhombic wrap, the fold, and
`lattice_shift` counted in `|edge|`. `cartesian(fractional(r))` then
returned a point that was no image of `r`, `lattice_shift(1, 0, 0)` was
not `a()`, and `filter_shifted` applied a shift along the opposite vector
to the one `H` named. An orthorhombic cell now stores each lattice vector
with a positive diagonal entry, which is the same lattice, so every stored
quantity and the `mi_cell` the C constructors write back agree. Sheared
cells were already consistent for any sign or handedness and keep the
vectors they were given. A brute-force scan over lattice images now checks
both.

`PeriodicSpace` displacements are now the exact minimum image of `q - p`,
rounded once. The same exact images feed `dist2`, `distance`, `dist2_many`,
`dist2_pairs`, `axis_min_dist2`, `aabb_min_dist2`, and the N-dimensional C
API's `minimage_nd_dist2`, `minimage_nd_distance`, `minimage_nd_dist2_many`,
`minimage_nd_axis_min_dist2`, and `minimage_nd_aabb_min_dist2`. On a
periodic axis, finite coordinates up to `+-f64::MAX` now give a
displacement component in `[-period / 2, period / 2]` instead of `inf` or
`NaN`, so squared distances stay finite when the periods are moderate.
Open axes still subtract directly and can overflow, and a squared
component above `f64::MAX` still rounds to `inf`. Large coordinates with
small periods no longer lose their image: with period `1e-6`, `-10 -> 0`
gives `4.525188817411374e-16`, not zero. Interval and box bounds never
exceed the correctly rounded exact minimum, nor `dist2` to any point in
the box.

## 0.2.3 - 2026-11-19

### Changed

Expanded Rust, C (`minimage_*`), C++, Python, and Burn API documentation
and the Diataxis org-mode site to cover units, defaults, triclinic cells,
conventions, error behaviour, and verified citations. Added CI checks for
rustdoc warnings and missing docs, doctests, HTML export and link
validation, C header Doxygen syntax, and `capi-compat-names` ABI tests.

### Fixed

A test now parses the C API catalog in `docs/orgmode/reference.org` and
compares it with the `minimage_*` symbols exported by the built cdylib.
A symbol that is documented but not exported, or exported but not
documented, fails `cargo test`.

The default C ABI now exports `minimage_*` function symbols, using the full
crate name to avoid collisions with mimalloc's `mi_*` symbols. The
non-default `capi-compat-names` feature provides deprecated thin aliases for
the old names during migration.

`Error::BufferSize` and `minimage_last_error()` after `minimage_filter_shifted`
now report `atom index >= n_atoms` when a candidate atom index is out of range,
and `Cell::tilts_reduced`, `reference.org`, and the hex body-diagonal examples
were updated to match the implementation.

## 0.2.1 - 2026-11-16

### Added

Release wheels cover Linux x86_64 and aarch64 (manylinux_2_28), macOS arm64 and Windows x86_64, each tested with pytest before upload, and the sdist is installed and tested too.

### Changed

The crates.io job runs `cargo publish --locked` without `--no-verify`, so the packaged crate builds before it uploads. Every workflow pins its actions by commit, and Dependabot proposes one grouped update a month for the actions and one for `Cargo.lock`. CI audits the release library's instructions against `isa-allow.toml` with rgpot's ISA audit on the x86-64 baseline; each dispatched SIMD kernel has an allow entry with its reason.

### Fixed

CITATION.cff gives 2026-11-15, the 0.2.0 release date. `sync-version.py --release` now sets date-released on the release commit.

The Python module builds against the stable ABI for CPython 3.10 and newer. `pip install minimage` from the 0.2.0 sdist failed on Python 3.14, which PyO3 0.23 rejects outside the stable ABI. The `test` extra now names numpy, which three of the four Python test files import.

The README asks CMake for `find_package(minimage 0.2)`. The package config accepts the same minor version only, so the 0.1 line it showed failed against an installed 0.2.0. The version sync and check now cover that line.

## 0.2.0 - 2026-11-15

### Added

`PartialCell` is periodic along some axes only: a slab periodic in two
directions, a wire in one, or an open system. The Euclidean nearest
image is searched over the lattice of the periodic vectors, with no
image along an open axis; a half-box tie keeps the engine wrap. With all
three axes periodic it is a `Cell` and returns the same bits. The C ABI
adds `mi_pbc_cell`, `mi_pbc_cell_from_ase`,
`mi_displacement_euclidean_pbc` and `mi_dist2_euclidean_pbc`; the
`mi_cell` functions and layout are unchanged.

`filter_shifted` keeps candidate rows whose shifted squared distance is
inside a cutoff. `ring_centroid` averages the beads of a ring polymer
after unwrapping each bead onto bead 0. The C ABI exposes both as
`mi_filter_shifted` and `mi_ring_centroid`.

Batch kernels choose one SIMD path per call: AVX-512F and DQ, AVX2,
AVX, NEON, or scalar. `MINIMAGE_SIMD` overrides the choice. NEON runs
two lanes of the scalar arithmetic for `dist2_many`, `dist2_pairs`,
`wrap_many`, `dist2_ortho_diffs`, and the fixed and fixed32 batches.

### Changed

The version is written by hand only in `[workspace.package]`.
Meson, CMake and maturin read it from `Cargo.toml` at build time.
`scripts/sync-version.py` regenerates the other copies.
The four Meson wrap snippets name the newest release tag, which `[workspace.metadata.release].tag` in `Cargo.toml` sets.
`cog bump` writes the version and that tag, then runs the sync and towncrier.
It checks the result before it tags the release commit.

`floor_fast` and `round_away` now use the x86_64 truncation on every
architecture. `floor_fast(-0.0)` is `+0.0`, so the fractional part of
`-0.0` is `-0.0`. On aarch64 this used to follow `f64::floor` and
`f64::round`, which keep the sign of zero. x86_64 results of these
two functions are unchanged.

## 0.1.4 - 2026-10-09

`fixed` and `fixed32` store a position as a fraction of the cell and
wrap by integer subtraction. `dist2_euclidean_many`,
`dist2_euclidean_pairs`, and `dist2_euclidean_pairs_warm` match
`dist2_euclidean` per pair, on the C, C++, and Python APIs.
Python batches read a DLPack array in place and return a numpy array.
`minimage-burn` is a separate crate and is not in the default build.

## 0.1.3 - 2026-10-04

Orthorhombic wrap is `d - L floor(d/L + 1/2)` for every image, and
keeps the `-L/2` tie. Restricted triclinic engine wrap is the
triangular lamda step. The structure-of-arrays orthorhombic kernel and the shifted bin
kernel run AVX when the CPU has it.
`displacement_euclidean` is Smith's half-altitude test, then the
McKilliam-Grant-Clarkson closest point on the Selling superbasis.
The superbasis is cached on the calling thread, keyed by H, and
built on the first query that fails the Smith test. Constructors
do not build it. A restricted cell keeps the three lamda reciprocals.
The ortho and restricted tests scale by the face widths, which
construction already computes, and do not take a second set of
square roots. Lagrange size reduction runs before the
Delone step, so a near-parallel cell does not take one iteration
per reciprocal of the angle. C `mi_dist2` / `mi_displacement` /
`mi_wrap_many` do not build that superbasis. Orthorhombic
`mi_dist2`, `mi_displacement`, `mi_wrap_many`, and `mi_dist2_many`
skip `Hinv` and use the per-axis wrap; the batch feeds the AVX kernel. `dist2_shifted_many`
and `mi_dist2_shifted_many` are Rapaport's one-shift bin pair for
linkcell. Constructors that only publish `mi_cell` skip Selling. A repeated
C call on the same twelve doubles reuses that inverse.
Orthorhombic `dist2` uses two comparisons inside one neighbouring
image and the floor form past that image. `dist2_pairs` and `mi_dist2_pairs` use that orthorhombic
structure-of-arrays kernel, and a repeated orthorhombic `mi_cell`
reuses the lengths and the reciprocals. `dist2_shifted_indexed`
gathers a linked-cell index list into the shifted kernel. The
gather was slower than the inlined subtract on a long index list,
so the production walk keeps that subtract.

## 0.1.2 - 2026-09-27

Python constructors and `dist2` / `displacement` accept numpy arrays
(`tolist` fallback). `wrap` / `wrap_many` batch difference vectors.
Orthorhombic `wrap_many` uses the signed `[-L/2, L/2)` kernel, not a
per-row `displacement` call.
`is_restricted` / `tilts_reduced` / `reduce_tilts` / `to_restricted`
follow GROMACS `correct_box` and LAMMPS general-to-restricted.
`displacement_euclidean` uses the Smith 1989 half-edge test, then
Minkowski reduction (Nguyen-Stehle 2009) plus a 27-image: that is
the nearest image for cutoff-free k-NN, where a hex-prism body
diagonal is a fractional wrap that is not nearest.
`displacement_cartesian` is the 27-image check on the caller's H.
Agreement tests cover LAMMPS `minimum_image`, HOOMD `minImage`,
GROMACS `pbc_dx`, and eOn.

## 0.1.1

Orthorhombic signed wrap keeps `-L/2` and maps `+L/2` onto `-L/2`,
matching dump `relDist`.

## 0.1.0

First release. `Cell` holds H and a dump-cell origin. Constructors
accept LAMMPS bounds plus `xy, xz, yz` tilts, a CON lattice or
length-angle box, an ASE-style 3x3 cell, and a vesin box.
Fractional minimum-image displacement and squared distance, batched
ortho and general pair lists, and reduction of a vesin image pair
list to one minimum-image pair with the self image excluded. C ABI
(`mi_*`), C++ header, Meson and CMake consumers, thin Python module.

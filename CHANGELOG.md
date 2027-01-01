# Changelog

<!-- towncrier release notes start -->

## 0.6.2 - 2027-01-01

### Fixed

The text index includes the same wrap tag, CMake requirement and SIMD
description as the README and the Org manual. The release script updates
the index when it writes the tag.

## 0.6.1 - 2027-01-01

### Fixed

The SIMD reference identifies the distance and wrapping kernels that
use rgsafemath on AVX-512. The timing table describes the local kernels.

## 0.6.0 - 2027-01-01

### Changed

All builds use rgsafemath for the angle functions and error-free sums and products in periodic cells. A Cargo build no longer needs a second checkout beside minimage.

CMake and Meson use the release lock file and leave it unchanged. CI builds the crate from the same registry sources as a downstream application.

### Fixed

The C and Rust interfaces share the batch distance loop. A Rust build without the C API compiles only the owned period descriptor.

`Cell::from_con_box` and `Cell::from_con_box_exact` refuse a `gamma`
less than `1e-10` degrees from a multiple of 180 degrees.
Before, angles such as 180 and 360 degrees could give a cell built from
rounding error.
Other cells are unchanged.

## 0.5.0 - 2026-12-31

### Changed

minimage requires rgsafemath-core 0.25.

Route `Cell::from_con_box` and `Cell::from_con_box_exact` trigonometry through `rgsafemath_core` certified kernels when the `rgsafemath` feature is enabled, and deny host `f64` elementary methods in library code via `clippy.toml`.

### Fixed

The Meson and CMake builds accept every rgsafemath-core that the manifest permits.
Earlier builds stopped when the workspace held a version outside `Cargo.lock`, such as 0.20.6 beside minimage 0.4.0.

## 0.4.0 - 2026-12-28

Use this version in place of 0.3.7, which stops linkcell 0.7.0 to 0.9.0 from compiling. The changes of 0.3.7 are part of this release.

### Added

In Python, `filter_shifted` warns once when it gets a box with a negative edge while a linkcell older than 0.10.0 is imported: update both together, because the two count such shifts in opposite directions. minimage only looks at what is already imported.

`wrap_many_from_ase` wraps one batch from the lattice rows with the bits of `Cell::from_ase` and `wrap_many`, without the face widths a short batch would pay for.

The default build enables `rgsafemath` beside `capi`.
That feature takes rgsafemath-core 0.14 through 0.20, so a project on 0.20 builds with one copy of it.
It uses `batchgeom`, which came with 0.14.0.

`MINIMAGE_STATUS_UNDECIDED` (5) is the status of a nearest-image batch of the loadable C ABI with an undecided row. Every row is written, and an undecided row keeps the candidate the search kept. The ABI is minor version 1.

`Cell::try_displacement_euclidean` and `PartialCell::try_displacement_euclidean` return `Error::UndecidedImage` where the rounding of the cell and of the positions leaves the nearest image open. `displacement_euclidean` and `dist2_euclidean` keep the candidate the search kept there.

### Changed

**Breaking in Rust:** the public enum `Error` has the new case `UndecidedImage`. A `match` on `Error` without a wildcard does not compile until it has an arm for it. linkcell 0.7.0 to 0.9.0 have such a `match`. They ask for minimage 0.3, so Cargo keeps them on 0.3.6. Use linkcell 0.10.0 with this version.

**Breaking in Rust:** `Error`, `FilterOut`, and `ImagePair` are `#[non_exhaustive]`, so a later error case or field breaks no build again. A `match` on `Error` in another crate needs a wildcard arm. Start a `FilterOut` from `FilterOut::default()`; an `ImagePair` comes only from the image list calls.

**Breaking for a cell with a negative edge:** in C, C++, and Python, shifts, fractions, and ring centroids now count along the edge that the caller gave, where they counted along its positive. Code that turned them itself has to stop doing so. Do not combine this version with a linkcell older than 0.10.0 for such a cell: that linkcell counts along the positive edge, and `filter_shifted` then drops valid pairs without an error.

The package manifest requires Rust 1.91.1.

The tests for a restricted cell, for reduced tilts, and for a tie are relative to the cell, so the length unit no longer changes the image that a very small cell returns.

The Euclidean batches and the C ABI report an undecided nearest image as an error, after they have written the candidate the search kept. C++ and Python return that candidate.

### Fixed

Closing or merging a pull request cancels the workflow runs of that pull request.
The run that the close starts does no job.

The Pages workflow gives `pages: write` and `id-token: write` to the deploy job alone.
The build job keeps read access.

The C ABI export test lists defined symbols with Apple `nm -gU` on macOS.
Other hosts keep `nm -g --defined-only`.

The `isa_golden` digests hash every NaN as `f64::NAN` and the fixed-point bits of a NaN as zero, because Rust leaves the sign and payload of a NaN result open, so the golden tests pass in release builds as well.

With the `rgsafemath` feature, `dist2_many`, `dist2_pairs` and `wrap_many` read the selected single-instruction multiple-data (SIMD) path before they call rgsafemath-core.
A forced path stays on its own kernel, and the rgsafemath-core kernels store the bits of the AVX-512 kernels they replace, past 1e6 boxes as well.

The C ABI symbol check reads the cdylib under `CARGO_BUILD_TARGET`.

The CMake build copies Cargo outputs from under `CARGO_BUILD_TARGET`.

The cargo linker check reads `build.ninja` and `meson-info`.
When minimage is a subproject, Meson passes the top-level build.

`is_minkowski_reduced` and `minkowski_reduce` compare lengths relative to the cell, so the length unit no longer changes the answer: a hexagonal prism with edges of 1000 was reported as not reduced. The reduction of a cell at the limit of the inequalities no longer runs 10,000 rounds.

`ring_centroid` averages each bead at its image nearest to bead 0 in a cell of any shape. It rounded the fractional differences before, so in a slanted cell the centre could be half a cell off without an error. An undecided image with a finite candidate keeps that candidate, and the mean follows it. `Error::UndecidedImage` is the result in Rust, C, C++, and Python when the inputs are finite and the candidate is not. The centre lies inside the cell: in a box `(x - origin) / edge` is in `[0, 1)` also for a mean that is within rounding of a face.

The Euclidean nearest image of a strongly slanted cell is the nearest one. The reduction of the lattice stopped against a tolerance that grew with the longest vector, so at a slant of `1e5` it could leave out a neighbour, and an image came back up to 1.7 length units too long. Past a slant of 1024, or a difference of hundreds of cells, minimage now reduces the lattice and evaluates the image with error-free sums and products. The error-free operations follow `rgsafemath`.

The face widths and the inverse of a strongly slanted cell keep their digits. The face normals were differences of long products, so with two edges sheared by `1e8` a width could be twice its value, and the cutoff check and `image_extents` followed it. Such a cell now takes the normals and the volume from error-free products. The lattice of the C ABI does the same for one, two, and three periodic vectors.

`reduce_tilts` reduces a tilt of any size. It stopped after 20 shifts and returned the cell with its tilts still large, left a tilt up to 0.1 percent past half an edge, and shifted away from the cell when an edge pointed along a negative axis. A cell whose reduced edges need `2^53` or more copies of an edge is now `Error::BadBox`.

`dist2_euclidean_pairs_warm` returns `Error::ImageShiftOverflow` for a shift that does not fit `i32`. It stored a clamped shift before, which named another image.

The C calls count along the edges of the caller's `mi_cell`. A box is stored with positive edges, and for an `mi_cell` that the caller filled with a negative edge the shifts and fractions followed the stored edge: `minimage_filter_shifted` dropped valid pairs, `minimage_pairs_within_images` and `minimage_visit_pairs_within_images` returned a shift of the wrong sign, `minimage_fixed_many` and `minimage_fixed32_many` returned `1 - s` for `s`, and `minimage_ring_centroid` placed the centre in the neighbouring cell. `minimage_cell_from_vectors`, `minimage_cell_from_ase`, `minimage_cell_from_con`, `minimage_cell_from_vesin`, `minimage_cell_from_lammps`, and `minimage_cell_from_lammps_bounds`, with the C++ `minimage::Cell` built on them, wrote a negative edge of a box as its positive, so the shifts did not fit the rows that the caller gave. They now write the edge as given, and shifts, fractions, and ring centroids of such a cell count along it. `mi_cell.ax` is then negative, where it was the length of the edge. A caller that turned these shifts itself has to stop doing so. Distances do not change. A Rust `Cell` stores such an edge as positive, as before.

`minimage_lattice_wrap_points` folds a point into the cell that the given vectors span. For a box with a negative edge it folded along the stored positive edge, so with `a = (-10, 0, 0)` the point `-0.5` inside the cell moved to `9.5`. A host that computes fractions from the positive edges in `minimage_lattice_info` now finds them in `(-1, 0]` for such an edge. A point exactly on the upper face now always moves to the lower one, which rounding prevented for some edges, such as 49, and for some origins other than zero, and a point inside the cell keeps its bits in a sheared cell and for a zero with a sign as well.

The Python calls count along the vectors that the `Cell` was given. A box kept positive edges only, so with a negative edge `filter_shifted` dropped valid pairs without an error when the shifts counted along the caller's rows, `pairs_within_images` returned a shift of the wrong sign for them, `Cell.fixed` and `Cell.fixed32` with their `_many` forms returned `1 - s` for the fraction `s`, and `ring_centroid` placed the centre in the neighbouring cell. `Cell.a`, `b`, `c`, `h`, and `hinv` now return a negative edge as it was given, where they returned its positive, and every shift, fraction, and ring centroid follows it. This holds for each constructor that takes vectors or lengths along the axes, for `PartialCell.full`, and for `reduce_tilts` and `to_restricted`. A caller that turned these shifts itself, or that read an edge length from `Cell.h`, has to change that. Distances, displacements, and wraps do not change, and neither does a sheared cell, which always kept its vectors. A Rust `Cell` still stores such an edge as positive.

`dist2_many`, `dist2_pairs`, and `wrap_many` on an orthorhombic cell return the same periodic image as the single-pair call, bit for bit, including next to a tie (a difference of an odd multiple of half an edge). Before, the AVX, AVX-512, and NEON batch kernels computed the image number by multiplying by the reciprocal of the edge, so within a few units in the last place of a tie a batch could pick the other of the two images that are equally near up to rounding. A wrapped row could then return that other image, and squared distances could differ in the last bits with a relative difference up to 2.0e-15 at half an edge and up to 1.6e-10 after 100,000 edges. On an AVX-512 CPU, the default build was not affected because the `rgsafemath` feature supplies its own AVX-512 kernels; the AVX and NEON kernels are the same with and without that feature.

`wrap_many_from_ase` returns the bits of `Cell::from_ase` followed by `wrap_many` in a strongly slanted general cell too. `Cell::from_ase` computes the inverse of such a cell with error-free products, and the shortcut took the plain ones, so the last digits differed and a row beside a tie could come back as another image. The shortcut now leaves such a cell to `Cell::from_ase`.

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

"""Shifts, fractions, and centres count along the edges the caller gave.

The engine stores a box with positive edges, so the binding has to give a
negative edge its sign back.
"""

import itertools
import math

import minimage
import pytest

EDGES = (10.0, 7.0, 5.0)
ORIGIN = [0.25, -1.5, 3.0]
ATOMS = [
    [-0.5, 1.0, 2.0],
    [-9.5, 6.5, 2.25],
    [23.0, -3.0, 4.75],
    [4.0, 3.5, -0.125],
    [0.0, 0.0, 0.0],
]
OFF_DIAGONAL = {
    "box": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
    "off by rounding": [[0.0, 0.0, 0.0], [1e-12, 0.0, 0.0], [-2e-12, 1e-12, 0.0]],
    "off by rounding, full": [[0.0, 1e-12, -1e-12], [2e-12, 0.0, 1e-12], [0.0, -1e-12, 0.0]],
    "sheared": [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [-1.0, 1.5, 0.0]],
    "sheared, full": [[0.0, 0.5, -0.25], [2.0, 0.0, 1.0], [-1.0, 1.5, 0.0]],
}
MASKS = list(itertools.product([True, False], repeat=3))


def _cells():
    for name, off in OFF_DIAGONAL.items():
        for signs in itertools.product([1.0, -1.0], repeat=3):
            h = [row[:] for row in off]
            for k in range(3):
                h[k][k] = signs[k] * EDGES[k]
            yield pytest.param(h, id=f"{name} {signs}")


cells = pytest.mark.parametrize("h", list(_cells()))


def lattice(h, s):
    return [sum(s[k] * h[k][c] for k in range(3)) for c in range(3)]


def minus(a, b):
    return [x - y for x, y in zip(a, b)]


def n2(v):
    return sum(x * x for x in v)


def near(a, b, tol=1e-10):
    return all(abs(x - y) < tol for x, y in zip(a, b))


def fractions(h, d):
    """Coefficients of `d` in the rows of `h`, by Cramer's rule."""

    def det(m):
        return sum(
            m[0][i] * (m[1][(i + 1) % 3] * m[2][(i + 2) % 3] - m[1][(i + 2) % 3] * m[2][(i + 1) % 3])
            for i in range(3)
        )

    return [det([d if k == i else h[k] for k in range(3)]) / det(h) for i in range(3)]


def is_box(h):
    return all(abs(h[i][j]) < 1e-9 for i in range(3) for j in range(3) if i != j)


def make(h):
    return minimage.Cell.from_vectors(h[0], h[1], h[2], ORIGIN)


@cells
def test_a_cell_keeps_the_vectors_it_was_given(h):
    cell = make(h)
    assert cell.is_ortho() == is_box(h)
    for got in (cell.h, [cell.a, cell.b, cell.c]):
        assert [list(row) for row in got] == h
    for i in range(3):
        for j in range(3):
            dual_dot_row = sum(cell.hinv[c][i] * h[j][c] for c in range(3))
            assert abs(dual_dot_row - (i == j)) < 1e-12
    assert min(cell.widths) > 0
    assert cell.origin == ORIGIN


@cells
def test_every_constructor_keeps_the_signs(h):
    built = {
        name: getattr(minimage.Cell, name)(h) for name in ("from_ase", "from_con", "from_vesin")
    }
    full = minimage.PartialCell.from_ase(h, [True] * 3).full()
    built["full"] = full
    if h[0][1] == h[0][2] == h[1][2] == 0.0:
        xy, xz, yz = h[1][0], h[2][0], h[2][1]
        low = [min(0.0, xy, xz, xy + xz), min(0.0, yz), 0.0]
        high = [max(0.0, xy, xz, xy + xz), max(0.0, yz), 0.0]
        span = [h[k][k] + high[k] - low[k] for k in range(3)]
        built["from_lammps_bounds"] = minimage.Cell.from_lammps_bounds(*span, xy, xz, yz, *low)
        ends = [x for k in range(3) for x in (low[k], low[k] + span[k])]
        built["from_lammps"] = minimage.Cell.from_lammps(*ends, xy, xz, yz)
    if OFF_DIAGONAL["box"] == [[h[i][j] if i != j else 0.0 for j in range(3)] for i in range(3)]:
        built["ortho"] = minimage.Cell.ortho(h[0][0], h[1][1], h[2][2])
    for name, cell in built.items():
        for got, given in zip(cell.h, h):
            assert near(got, given, 1e-13), name


def test_lengths_and_angles_give_positive_edges():
    for build in (minimage.Cell.from_con_box, minimage.Cell.from_con_box_exact):
        assert build([10.0, 7.0, 5.0], [90.0] * 3).h[2][2] == pytest.approx(5.0)
        with pytest.raises(ValueError):
            build([-10.0, 7.0, 5.0], [90.0] * 3)


@cells
@pytest.mark.parametrize("half", [True, False])
@pytest.mark.parametrize("periodic", MASKS)
def test_image_pairs_are_those_found_one_by_one(h, periodic, half):
    cutoff = 8.3
    out = minimage.pairs_within_images(make(h), list(periodic), ATOMS, cutoff, half)
    rows = list(zip(out["i"], out["j"], map(tuple, out["shift"]), out["d"], out["dist2"]))
    found = set()
    for i, j, shift, d, dist2 in rows:
        assert near(d, minus(minus(ATOMS[i], ATOMS[j]), lattice(h, shift)))
        assert dist2 == pytest.approx(n2(d))
        found.add((int(i), int(j), tuple(int(s) for s in shift)))
    assert len(found) == len(rows)

    tried = set()
    reach = [range(-7, 8) if p else [0] for p in periodic]
    for shift in itertools.product(*reach):
        t = lattice(h, shift)
        for i, p in enumerate(ATOMS):
            for j in range(i if half else 0, len(ATOMS)):
                if i == j and (shift == (0, 0, 0) or (half and shift < (0, 0, 0))):
                    continue
                if n2(minus(minus(p, ATOMS[j]), t)) < cutoff * cutoff:
                    tried.add((i, j, shift))
    assert found == tried


@cells
def test_the_filter_keeps_what_the_image_list_found(h):
    cell = make(h)
    cutoff = 8.3
    out = minimage.pairs_within_images(cell, [True] * 3, ATOMS, cutoff)
    # `d` is `p_i - p_j - H S`, so `p_j + H S - p_i` is its opposite.
    kept = minimage.filter_shifted(
        cell, ATOMS, out["i"], out["j"], out["shift"], cutoff**2, want_vector=True
    )
    assert len(kept["i"]) == len(out["i"]) > 0
    for v, d in zip(kept["vector"], out["d"]):
        assert near(v, [-x for x in d])


@cells
def test_the_filter_reads_every_shift_along_the_given_edges(h):
    np = pytest.importorskip("numpy")
    shifts = list(itertools.product(range(-4, 5), repeat=3))
    n, cut2 = len(shifts), 90.0
    want = {}
    for s in shifts:
        v = minus([q + t for q, t in zip(ATOMS[1], lattice(h, s))], ATOMS[0])
        if n2(v) < cut2:
            want[s] = v
    for xyz, table in ((ATOMS, [list(s) for s in shifts]), (np.array(ATOMS), np.array(shifts, "i4"))):
        out = minimage.filter_shifted(make(h), xyz, [0] * n, [1] * n, table, cut2, want_vector=True)
        got = {tuple(int(x) for x in s): v for s, v in zip(out["shift"], out["vector"])}
        assert got.keys() == want.keys()
        assert all(near(got[s], want[s]) for s in want)


def test_the_filter_takes_the_lowest_shift_along_a_negative_edge():
    cell = minimage.Cell.ortho(-10.0, 10.0, 10.0)
    xyz = [[10.0 * 2.0**31, 5.0, 5.0], [1.0, 5.0, 5.0]]
    shifts = [[-(2**31), 0, 0], [2**31 - 1, 0, 0]]
    out = minimage.filter_shifted(cell, xyz, [0, 0], [1, 1], shifts, 4.0, want_vector=True)
    assert [list(s) for s in out["shift"]] == [[-(2**31), 0, 0]]
    assert [list(v) for v in out["vector"]] == [[1.0, 0.0, 0.0]]


def test_an_image_shift_without_an_opposite_is_an_error():
    # The images of this pair are at -2^31 and -2^31 + 1 along +10, 6 and 4
    # away. Along -10 the first of them would be +2^31.
    xyz = [[-10.0 * (2**31 - 1) - 4.0, 5.0, 5.0], [0.0, 5.0, 5.0]]
    for edge, sign in ((10.0, -1), (-10.0, 1)):
        cell = minimage.Cell.ortho(edge, 10.0, 10.0)
        out = minimage.pairs_within_images(cell, [True] * 3, xyz, 5.0)
        assert [s[0] for s in out["shift"]] == [sign * (2**31 - 1)]
    assert len(minimage.pairs_within_images(minimage.Cell.ortho(10.0, 10.0, 10.0), [True] * 3, xyz, 7.0)["i"]) == 2
    with pytest.raises(ValueError):
        minimage.pairs_within_images(cell, [True] * 3, xyz, 7.0)


@cells
def test_fractions_count_along_the_given_edges(h):
    cell = make(h)
    wide, short = cell.fixed_many(ATOMS), cell.fixed32_many(ATOMS)
    positive = make([[math.copysign(1.0, h[k][k]) * x for x in h[k]] for k in range(3)])
    wide_p, short_p = positive.fixed_many(ATOMS), positive.fixed32_many(ATOMS)
    for k, r in enumerate(ATOMS):
        s = fractions(h, minus(r, ORIGIN))
        for axis in range(3):
            off = s[axis] - int(wide[k][axis]) / 2**64
            assert abs(off - round(off)) < 1e-10
            # The short fraction is the wide one, rounded half up.
            assert int(short[k][axis]) == (int(wide[k][axis]) + 2**31 >> 32) % 2**32
        assert list(cell.fixed(r)) == list(wide[k])
        assert list(cell.fixed32(r)) == list(short[k])
        if is_box(h):
            # A distance does not depend on the sign of an edge.
            assert cell.dist2_fixed(wide[0], wide[k]) == positive.dist2_fixed(wide_p[0], wide_p[k])
        want = cell.dist2(ATOMS[0], r)
        assert cell.dist2_fixed(wide[0], wide[k]) == pytest.approx(want, abs=1e-10)
        assert cell.dist2_fixed32(short[0], short[k]) == pytest.approx(want, abs=1e-6)
        assert positive.dist2_fixed32(short_p[0], short_p[k]) == pytest.approx(want, abs=1e-6)


def test_a_fraction_halfway_between_two_short_ones_is_turned_first():
    half_step = 2.0**-30  # 2^-33 of an edge of 8
    rs = [[(2 * k + 1) * half_step] * 3 for k in range(300)]
    for signs in itertools.product([8.0, -8.0], repeat=3):
        cell = minimage.Cell.ortho(*signs)
        for wide, short, r in zip(cell.fixed_many(rs), cell.fixed32_many(rs), rs):
            assert [int(x) for x in short] == [(int(x) + 2**31 >> 32) % 2**32 for x in wide]
            assert list(cell.fixed32(r)) == list(short)


@cells
def test_ring_centroids_lie_in_the_given_cell(h):
    np = pytest.importorskip("numpy")
    cell = make(h)
    # Three beads for each atom, spread over neighbouring cells.
    beads = [
        [r[k] + 0.125 * b + lattice(h, [b, -b, 2 * b])[k] for k in range(3)]
        for b in range(3)
        for r in ATOMS
    ]
    for xyz in (beads, np.array(beads)):
        for r, centre in zip(ATOMS, minimage.ring_centroid(cell, 3, xyz)):
            s = fractions(h, minus(centre, ORIGIN))
            assert all(-1e-9 <= x < 1 + 1e-9 for x in s)
            n = fractions(h, [c - x - 0.125 for c, x in zip(centre, r)])
            assert all(abs(x - round(x)) < 1e-9 for x in n)


@cells
def test_wraps_and_distances_do_not_depend_on_the_sign(h):
    cell = make(h)
    positive = make([[math.copysign(1.0, h[k][k]) * x for x in h[k]] for k in range(3)])
    ps, qs = ATOMS, ATOMS[1:] + ATOMS[:1]
    for p, q in zip(ps, qs):
        d = minus(q, p)
        calls = (("displacement", (p, q)), ("displacement_euclidean", (p, q)), ("wrap", (d,)))
        for name, args in calls:
            v = getattr(cell, name)(*args)
            n = fractions(h, minus(v, d))
            assert all(abs(x - round(x)) < 1e-9 for x in n), name
            assert n2(v) == pytest.approx(n2(getattr(positive, name)(*args)))
    for name in ("dist2_pairs", "dist2_euclidean_pairs"):
        assert list(getattr(cell, name)(ps, qs)) == pytest.approx(list(getattr(positive, name)(ps, qs)))


@cells
def test_warm_images_count_along_the_given_edges(h):
    cell = make(h)
    ps, qs = ATOMS, ATOMS[1:] + ATOMS[:1]
    start = [[1, -2, 0]] * len(ps)
    dist2, images = cell.dist2_euclidean_pairs_warm(ps, qs, start)
    assert list(dist2) == pytest.approx(list(cell.dist2_euclidean_pairs(ps, qs)))
    if is_box(h):
        assert [list(s) for s in images] == start
        return
    for p, q, s, d2 in zip(ps, qs, images, dist2):
        t = lattice(h, [int(x) for x in s])
        d = minus(q, p)
        assert min(n2(minus(d, t)), n2([x + y for x, y in zip(d, t)])) == pytest.approx(d2)


@pytest.mark.parametrize("signs", list(itertools.product([1.0, -1.0], repeat=3)))
def test_a_restricted_frame_keeps_the_handedness(signs):
    a, b, c = ([signs[k] * EDGES[k] * (i == k) for i in range(3)] for k in range(3))
    box = minimage.Cell.from_ase([a, b, c])
    assert box.to_restricted().h == box.h
    assert box.reduce_tilts().h == box.h

    # The same lattice with whole tilts: the reduction takes them off again.
    slanted = [a, [x + 3 * y for x, y in zip(b, a)], [x - 2 * y + z for x, y, z in zip(c, b, a)]]
    assert minimage.Cell.from_ase(slanted).reduce_tilts().h == box.h

    # Turned out of the restricted frame, it comes back with a and b along
    # their axes and c on the side that the volume says.
    turn = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    volume = math.prod(signs)
    for rows in ([a, b, c], slanted):
        cell = minimage.Cell.from_ase([[sum(t * x for t, x in zip(row, v)) for row in turn] for v in rows])
        back = cell.reduce_tilts()
        assert back.is_ortho()
        for k, edge in enumerate([EDGES[0], EDGES[1], volume * EDGES[2]]):
            assert near(back.h[k], [edge * (i == k) for i in range(3)])

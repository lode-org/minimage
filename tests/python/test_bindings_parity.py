"""Tests for PartialCell, Cell geometry/constructors, and batch/SIMD helpers."""

from __future__ import annotations

import math

import numpy as np
import pytest

import minimage


def test_cell_geometry_getters_and_constructors():
    hex_cell = minimage.Cell.from_con_box([10.0, 10.0, 10.0], [90.0, 90.0, 60.0])
    assert hex_cell.is_restricted()
    assert not hex_cell.is_ortho()
    np.testing.assert_allclose(hex_cell.a, [10.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(hex_cell.b, [5.0, 10.0 * math.sin(math.pi / 3.0), 0.0], atol=1e-12)
    np.testing.assert_allclose(hex_cell.c, [0.0, 0.0, 10.0], atol=1e-12)
    np.testing.assert_allclose(hex_cell.origin, [0.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(hex_cell.widths[2], 10.0, atol=1e-12)
    h = np.asarray(hex_cell.h)
    hinv = np.asarray(hex_cell.hinv)
    # h and hinv are stored column-major ([col0, col1, col2]), so H = h.T.
    np.testing.assert_allclose(h.T @ hinv.T, np.eye(3), atol=1e-12)

    ortho_exact = minimage.Cell.from_con_box_exact([10.0, 11.0, 12.0], [90.0, 90.0, 90.0])
    assert ortho_exact.is_ortho()
    assert ortho_exact.widths == [10.0, 11.0, 12.0]

    lmp = minimage.Cell.from_lammps(0.0, 15.0, 0.0, 8.660254037844386, 0.0, 10.0, 5.0, 0.0, 0.0)
    lmp_b = minimage.Cell.from_lammps_bounds(
        15.0, 8.660254037844386, 10.0, 5.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    np.testing.assert_allclose(lmp.h, lmp_b.h, atol=1e-12)
    np.testing.assert_allclose(lmp.origin, lmp_b.origin, atol=1e-12)


def test_partial_cell_open_wire_slab_and_full():
    open_cell = minimage.PartialCell.from_ase([[0.0] * 3] * 3, [False, False, False])
    assert open_cell.periodic_count == 0
    assert open_cell.full() is None
    assert open_cell.displacement_euclidean([1.0, 2.0, 3.0], [-4.0, 9.0, 0.5]) == [-5.0, 7.0, -2.5]
    assert open_cell.dist2_euclidean([0.0, 0.0, 0.0], [3.0, 4.0, 0.0]) == pytest.approx(25.0)

    wire = minimage.PartialCell.from_ase(
        [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 6.0]], [False, False, True]
    )
    assert wire.periodic_count == 1
    assert wire.full() is None
    assert wire.displacement_euclidean([0.0, 0.0, 0.0], [1.0, 2.0, 5.5]) == pytest.approx(
        [1.0, 2.0, -0.5]
    )

    slab = minimage.PartialCell.from_ase(
        [[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 0.0]], [True, True, False]
    )
    assert slab.periodic_count == 2
    assert slab.full() is None
    d = slab.displacement_euclidean([0.5, 0.5, 0.0], [9.5, 0.5, 30.0])
    np.testing.assert_allclose(d, [-1.0, 0.0, 30.0], atol=1e-12)

    full = minimage.PartialCell.from_ase(
        [[10.0, 0.0, 0.0], [0.0, 11.0, 0.0], [0.0, 0.0, 12.0]], [True, True, True]
    )
    assert full.periodic_count == 3
    inner = full.full()
    assert isinstance(inner, minimage.Cell)
    assert inner.widths == [10.0, 11.0, 12.0]

    with pytest.raises(ValueError):
        minimage.PartialCell.from_ase([[0.0] * 3] * 3, [True, False, False])


def test_dist2_ortho_diffs_and_shifted_many():
    dx = np.array([9.2, 0.8, 5.0, 11.0, -3.0])
    dy = np.zeros(5)
    dz = np.zeros(5)
    got = minimage.dist2_ortho_diffs(dx, dy, dz, 10.0, 10.0, 10.0)
    assert isinstance(got, np.ndarray)
    np.testing.assert_allclose(got, [0.64, 0.64, 25.0, 1.0, 9.0], atol=1e-12)
    got_list = minimage.dist2_ortho_diffs(dx.tolist(), dy.tolist(), dz.tolist(), 10.0, 10.0, 10.0)
    assert isinstance(got_list, list)
    np.testing.assert_allclose(got_list, got, atol=1e-12)

    with pytest.raises(ValueError):
        minimage.dist2_ortho_diffs([1.0], [0.0], [0.0], 0.0, 10.0, 10.0)

    cell = minimage.Cell.ortho(10.0, 10.0, 10.0)
    qs = np.array([[9.4, 0.0, 0.0], [1.0, 0.0, 0.0]])
    shifted = cell.dist2_shifted_many([0.2, 0.0, 0.0], qs, [-10.0, 0.0, 0.0])
    assert isinstance(shifted, np.ndarray)
    np.testing.assert_allclose(shifted[0], 0.64, atol=1e-12)


def test_filter_shifted_ring_centroid_and_pairs_within_images():
    cell = minimage.Cell.ortho(10.0, 10.0, 10.0)
    xyz = np.array([[0.2, 0.0, 0.0], [9.4, 0.0, 0.0], [5.0, 0.0, 0.0]])
    out = minimage.filter_shifted(
        cell, xyz, [0, 0], [1, 2], [[-1, 0, 0], [0, 0, 0]], 1.0, want_vector=True
    )
    np.testing.assert_array_equal(out["i"], [0])
    np.testing.assert_array_equal(out["j"], [1])
    np.testing.assert_allclose(out["dist2"], [0.64], atol=1e-12)
    np.testing.assert_allclose(out["vector"], [[-0.8, 0.0, 0.0]], atol=1e-12)

    with pytest.raises(ValueError):
        minimage.filter_shifted(cell, xyz, [99], [0], [[0, 0, 0]], 1.0)

    beads_xyz = np.array([[0.2, 1.0, 2.0], [9.8, 1.0, 2.0]])
    centroids = minimage.ring_centroid(cell, 2, beads_xyz)
    assert isinstance(centroids, np.ndarray) and centroids.shape == (1, 3)
    assert abs(centroids[0, 0]) < 1e-12 or abs(centroids[0, 0] - 10.0) < 1e-9
    np.testing.assert_allclose(centroids[0, 1:], [1.0, 2.0], atol=1e-12)

    with pytest.raises(ValueError):
        minimage.ring_centroid(cell, 0, beads_xyz)

    small = minimage.Cell.ortho(4.0, 4.0, 4.0)
    assert minimage.cutoff_exceeds_half_width(small, [True, True, True], 4.5)
    assert minimage.image_extents(small, [True, True, True], 4.5) == [2, 2, 2]
    res = minimage.pairs_within_images(small, [True, True, True], np.array([[0.4, 0.5, 0.6]]), 4.5)
    assert len(res["i"]) == 3
    np.testing.assert_array_equal(res["i"], [0, 0, 0])
    np.testing.assert_array_equal(res["j"], [0, 0, 0])
    np.testing.assert_allclose(res["dist2"], [16.0, 16.0, 16.0], atol=1e-12)

    full_res = minimage.pairs_within_images(
        small, [True, True, True], [[0.4, 0.5, 0.6]], 4.5, half=False
    )
    assert len(full_res["i"]) == 6


def test_simd_path_is_valid():
    assert minimage.simd_path() in {"scalar", "avx", "avx2", "avx512", "neon"}


def test_an_undecided_nearest_image_keeps_a_distance():
    rows = [[4.1, 0.3, 0.0], [4.1e7, 3.0e6 + 6.0, 0.0], [0.0, 0.0, 7.0]]
    zero, near, half = [0.0] * 3, [4.2, 0.4, 0.0], [0.0, 3.0, 0.0]
    cell = minimage.Cell.from_ase(rows)
    slab = minimage.PartialCell.from_ase(rows, [True, True, False])
    for c in (cell, slab):
        assert c.displacement_euclidean(zero, near) == pytest.approx([0.1, 0.1, 0.0], abs=1e-6)
        dr = c.displacement_euclidean(zero, half)
        assert sum(x * x for x in dr) == pytest.approx(9.0, abs=1e-6)
        assert c.dist2_euclidean(zero, half) == pytest.approx(9.0, abs=1e-6)
    assert cell.dist2_euclidean_many(zero, [near]) == pytest.approx([0.02], abs=1e-6)
    assert cell.dist2_euclidean_many(zero, [near, half]) == pytest.approx([0.02, 9.0], abs=1e-6)
    pairs = cell.dist2_euclidean_pairs([zero, zero], [near, half])
    assert pairs == pytest.approx([0.02, 9.0], abs=1e-6)
    warm, _ = cell.dist2_euclidean_pairs_warm([zero, zero], [near, half])
    assert warm == pytest.approx([0.02, 9.0], abs=1e-6)

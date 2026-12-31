"""filter_shifted refuses shifts from a linkcell that counts them another way.

Each stand-in for linkcell lists pairs as a published version does. The version
it reports is no help: a source build can carry any.
"""

import sys
import types

import minimage
import numpy as np
import pytest

LENGTH, CUTOFF = 10.0, 2.5


def box(*signs):
    return np.diag(np.array(signs, dtype=float) * LENGTH)


def search(xyz, cell, cutoff, sign=1):
    """Every image pair, with shifts along the edges, or against the negative ones."""
    found = minimage.pairs_within_images(minimage.Cell.from_ase(cell), [True] * 3, xyz, cutoff, half=False)
    turn = np.where(np.diag(cell) < 0.0, sign, 1).astype(np.int32)
    return found["i"], found["j"], found["shift"] * turn


def fits(xyz, cell, cutoff):
    return search(np.from_dlpack(xyz), np.from_dlpack(cell), cutoff)


def along_positives(xyz, cell, cutoff):
    return search(np.from_dlpack(xyz), np.from_dlpack(cell), cutoff, sign=-1)


def misses(xyz, cell, cutoff):
    i, j, shift = fits(xyz, cell, cutoff)
    inside = ~shift.any(axis=1)
    return i[inside], j[inside], shift[inside]


def other_arguments(xyz, cell):
    raise AssertionError("never called with two arguments")


@pytest.fixture
def imported(monkeypatch):
    def put(version, pairs_within):
        names = {"__version__": version, "pairs_within": pairs_within}
        stand_in = types.SimpleNamespace(**{k: v for k, v in names.items() if v is not None})
        monkeypatch.setitem(sys.modules, "linkcell", stand_in)

    return put


def atoms(cell, n=200):
    return np.random.default_rng(3).random((n, 3)) @ cell


def kept(cell, xyz, pairs, cutoff=CUTOFF):
    return len(minimage.filter_shifted(minimage.Cell.from_ase(cell), xyz, *pairs, cutoff**2)["i"])


@pytest.mark.parametrize("version", ["0.9.0", "0.10.0", "unknown", None])
@pytest.mark.parametrize("signs", [(-1, 1, 1), (1, -1, -1)])
def test_shifts_along_the_positive_raise_whatever_the_version(imported, version, signs):
    cell = box(*signs)
    xyz = atoms(cell)
    pairs = along_positives(xyz, cell, CUTOFF)
    imported(version, along_positives)
    with pytest.raises(ValueError, match=r"needs linkcell 0\.10\.0 or later.*along the positive"):
        kept(cell, xyz, pairs)
    with pytest.raises(ValueError, match="linkcell"):
        kept(cell, xyz.tolist(), [column.tolist() for column in pairs])


def test_a_linkcell_that_misses_pairs_raises(imported):
    cell = box(-1, 1, 1)
    xyz = atoms(cell)
    imported("0.6.0", misses)
    with pytest.raises(ValueError, match=r"needs linkcell 0\.10\.0 or later.*imported linkcell 0\.6\.0 misses pairs"):
        kept(cell, xyz, misses(xyz, cell, CUTOFF))


@pytest.mark.parametrize("version", ["0.9.0", "0.10.0", "unknown", None])
def test_a_linkcell_that_fits_passes_whatever_the_version(imported, version):
    cell = box(-1, 1, 1)
    xyz = atoms(cell)
    pairs = fits(xyz, cell, CUTOFF)
    imported(version, fits)
    assert kept(cell, xyz, pairs) == len(pairs[0])


@pytest.mark.parametrize("pairs_within", [along_positives, misses])
def test_positive_edges_pass(imported, pairs_within):
    cell = box(1, 1, 1)
    xyz = atoms(cell)
    pairs = along_positives(xyz, cell, CUTOFF)
    imported("0.9.0", pairs_within)
    assert kept(cell, xyz, pairs) == len(pairs[0])


def test_a_sheared_cell_passes(imported):
    cell = np.array([[-10.0, 0.0, 0.0], [2.0, 10.0, 0.0], [0.0, 0.0, 10.0]])
    imported("0.9.0", along_positives)
    assert kept(cell, [[-0.5, 5.0, 5.0], [-9.5, 5.0, 5.0]], ([0], [1], [[-1, 0, 0]])) == 1


def test_shifts_of_another_search_pass(imported):
    cell = box(-1, 1, 1)
    xyz = atoms(cell)
    pairs = fits(xyz, cell, 1.2 * CUTOFF)
    imported("0.9.0", along_positives)
    assert 0 < kept(cell, xyz, pairs) < len(pairs[0])


def test_pairs_that_do_not_cross_the_edge_pass(imported):
    imported("0.9.0", along_positives)
    xyz = [[-5.0, 5.0, 0.5], [-5.0, 5.0, 9.5]]
    assert kept(box(-1, 1, 1), xyz, ([0], [1], [[0, 0, -1]])) == 1


def test_a_box_smaller_than_the_cutoff_passes_or_raises(imported):
    """Both images of a pair are candidates there, so either reading can be right."""
    imported("0.9.0", along_positives)
    rng = np.random.default_rng(11)
    raised = 0
    for _ in range(200):
        cell = np.diag(rng.uniform(1.0, 6.0, 3) * [-1.0, 1.0, rng.choice([-1.0, 1.0])])
        xyz = rng.random((5, 3)) @ cell
        right = fits(xyz, cell, CUTOFF)
        assert kept(cell, xyz, right) == len(right[0])
        i, j, shift = turned = along_positives(xyz, cell, CUTOFF)
        rows = {(a, b, *s) for a, b, s in zip(i.tolist(), j.tolist(), shift.tolist())}
        if rows == {(a, b, *s) for a, b, s in zip(right[0].tolist(), right[1].tolist(), right[2].tolist())}:
            assert kept(cell, xyz, turned) == len(right[0])
        else:
            raised += 1
            with pytest.raises(ValueError, match="linkcell"):
                kept(cell, xyz, turned)
    assert 0 < raised < 200


@pytest.mark.parametrize(("version", "raises"), [("0.9.0", True), ("0.12.0", False), ("unknown", False)])
def test_a_linkcell_with_other_arguments_goes_by_its_version(imported, version, raises):
    cell = box(-1, 1, 1)
    xyz = atoms(cell)
    pairs = along_positives(xyz, cell, CUTOFF)
    imported(version, other_arguments)
    if raises:
        with pytest.raises(ValueError, match="linkcell"):
            kept(cell, xyz, pairs)
    else:
        kept(cell, xyz, pairs)


def test_a_linkcell_without_pair_lists_passes(imported):
    imported("0.3.2", None)
    assert kept(box(-1, 1, 1), [[-0.5, 5.0, 5.0], [-9.5, 5.0, 5.0]], ([0], [1], [[-1, 0, 0]])) == 1


def test_linkcell_is_not_imported(monkeypatch):
    monkeypatch.delitem(sys.modules, "linkcell", raising=False)
    kept(box(-1, 1, 1), [[-0.5, 5.0, 5.0]], ([], [], []))
    assert "linkcell" not in sys.modules

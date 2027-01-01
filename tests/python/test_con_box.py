"""Both CON constructors refuse a gamma that puts a and b on one line."""

from __future__ import annotations

import pytest

import minimage

BOXL = [10.0, 11.0, 12.0]


@pytest.mark.parametrize("build", [minimage.Cell.from_con_box, minimage.Cell.from_con_box_exact])
@pytest.mark.parametrize("alpha_beta", [(90.0, 90.0), (80.0, 100.0), (80.0, 80.0)])
@pytest.mark.parametrize("gamma", [0.0, 180.0, -180.0, 360.0])
def test_degenerate_gamma_is_refused(build, alpha_beta, gamma):
    with pytest.raises(ValueError):
        build(BOXL, [*alpha_beta, gamma])


@pytest.mark.parametrize("build", [minimage.Cell.from_con_box, minimage.Cell.from_con_box_exact])
def test_hexagonal_gamma_is_accepted(build):
    cell = build(BOXL, [90.0, 90.0, 120.0])
    assert cell.b[1] == pytest.approx(11.0 * 3.0**0.5 / 2.0)

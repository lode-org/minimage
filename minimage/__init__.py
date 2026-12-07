"""Minimum-image convention for a periodic parallelepiped.

Exports ``Cell``, ``PartialCell``, ``PeriodicSpace``, ``dist2_ortho_diffs``,
``filter_shifted``, ``ring_centroid``, ``pairs_within_images``,
``cutoff_exceeds_half_width``, ``image_extents``, ``reduce_image_pairs``,
``simd_path``, and ``__version__``.
Coordinates, lattice vectors, origins, and displacements share one
caller-chosen Cartesian length unit; squared distances use that unit
squared. Array arguments accept any CPU DLPack producer (such as NumPy,
PyTorch, JAX, or host CuPy) and return NumPy arrays when NumPy is
importable, or Python lists otherwise. Invalid boxes, shapes, or
dtypes raise ``ValueError``, ``TypeError``, or ``BufferError``.
"""

from minimage._lib import (
    Cell,
    PartialCell,
    PeriodicSpace,
    __version__,
    cutoff_exceeds_half_width,
    dist2_ortho_diffs,
    filter_shifted,
    image_extents,
    pairs_within_images,
    reduce_image_pairs,
    ring_centroid,
    simd_path,
)

__all__ = [
    "Cell",
    "PartialCell",
    "PeriodicSpace",
    "__version__",
    "cutoff_exceeds_half_width",
    "dist2_ortho_diffs",
    "filter_shifted",
    "image_extents",
    "pairs_within_images",
    "reduce_image_pairs",
    "ring_centroid",
    "simd_path",
]

`ring_centroid` returns a centre inside the cell also for a mean that is within rounding of a face: in a box `(x - origin) / edge` is in `[0, 1)`. A mean of `-1e-17` in an edge of 10 gave 10.

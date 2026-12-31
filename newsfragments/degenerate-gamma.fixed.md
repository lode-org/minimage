`Cell::from_con_box` and `Cell::from_con_box_exact` refuse a `gamma`
less than `1e-10` degrees from a multiple of 180 degrees.
Before, angles such as 180 and 360 degrees could give a cell built from
rounding error.
Other cells are unchanged.

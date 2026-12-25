The `isa_golden` digests hash every NaN as `f64::NAN`, because Rust leaves the sign and payload of a NaN result open, so the golden tests pass in release builds as well.

`minimage_burn::try_to_vec` returns the error of a tensor that cannot be read back, for example of a quantized one. `to_vec` panics for such a tensor.

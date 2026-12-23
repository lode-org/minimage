# Security Policy

## Supported versions

Security fixes are released on the newest `vX.Y.Z` tag of `main`. Please
upgrade to the newest release before you report a problem that `CHANGELOG.md`
already lists as fixed.

## Reporting a vulnerability

Please do not open a public GitHub issue for a vulnerability that is not fixed.
Write to the maintainer, Rohit Goswami, at `rgoswami@ieee.org` and include:

- the affected version, tag or commit;
- the steps that reproduce the problem, or a minimal example;
- the effect you observed and, if you have one, a proposed fix.

A report is answered within two working days and gets a first assessment within
five working days.

## Scope

In scope are coordinates, cells, shifts and index lists that make the Rust
crate, the C interface (`minimage.h`, `minimage.hpp`, `minimage_abi.hpp`) or
the Python module read or write memory outside the buffers of the caller. That
includes the kernels for AVX, AVX2, AVX-512 and NEON, and the arrays that the
Python module exchanges through DLPack.

Out of scope is a call of the C interface with a pointer or a length that
breaks what `minimage.h` asks of the caller.

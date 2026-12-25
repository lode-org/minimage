//! Error-free sums and products of doubles.
//!
//! The algorithms and their form follow `rgsafemath-core` (R. Goswami,
//! MIT, <https://github.com/OmniPotentRPC/rgsafemath>): Knuth's two-sum,
//! Dekker's fast two-sum, and Dekker's product on Veltkamp's split. That
//! crate needs a newer compiler than this one supports, so the few lines
//! used here are kept in the tree.

/// `(s, e)` with `s = fl(a + b)` and `s + e = a + b` exactly, unless the
/// sum overflows.
#[inline(always)]
pub(crate) fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let z = s - a;
    (s, (a - (s - z)) + (b - z))
}

/// [`two_sum`] for `|a| >= |b|` or `a == 0`.
#[inline(always)]
fn fast_two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    (s, b - (s - a))
}

/// `a` as the sum of two halves of at most 26 bits each. Overflows for
/// `|a|` above `2^996`.
#[inline(always)]
fn split(a: f64) -> (f64, f64) {
    const SPLITTER: f64 = 134_217_729.0;
    let c = SPLITTER * a;
    let hi = c - (c - a);
    (hi, a - hi)
}

/// `(p, e)` with `p = fl(a b)` and `p + e = a b` exactly, for factors
/// below `2^996` and a product that neither overflows nor falls below
/// `2^-969`.
#[inline(always)]
pub(crate) fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let (ah, al) = split(a);
    let (bh, bl) = split(b);
    (p, ((ah * bh - p) + ah * bl + al * bh) + al * bl)
}

/// An unevaluated sum of two doubles, about 106 bits.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Double {
    hi: f64,
    lo: f64,
}

impl From<f64> for Double {
    #[inline(always)]
    fn from(x: f64) -> Self {
        Self { hi: x, lo: 0.0 }
    }
}

impl Double {
    /// `a - b`, exactly.
    #[inline(always)]
    pub(crate) fn difference(a: f64, b: f64) -> Self {
        let (hi, lo) = two_sum(a, -b);
        Self { hi, lo }
    }

    #[inline(always)]
    fn plus(self, x: f64) -> Self {
        let (s, e) = two_sum(self.hi, x);
        let (hi, lo) = fast_two_sum(s, self.lo + e);
        Self { hi, lo }
    }

    /// `self + a b`, off by about `2^-105` of the largest partial sum.
    #[inline(always)]
    pub(crate) fn plus_product(self, a: f64, b: f64) -> Self {
        let (p, e) = two_prod(a, b);
        self.plus(p).plus(e)
    }

    /// The sum, rounded to one double.
    #[inline(always)]
    pub(crate) fn round(self) -> f64 {
        self.hi + self.lo
    }
}

/// `u x v` before rounding: the products of two nearly parallel vectors
/// cancel.
fn wide_cross(u: [f64; 3], v: [f64; 3]) -> [Double; 3] {
    let minor = |i: usize, j: usize| {
        Double::default()
            .plus_product(u[i], v[j])
            .plus_product(-u[j], v[i])
    };
    [minor(1, 2), minor(2, 0), minor(0, 1)]
}

/// `u x v`, each component rounded once.
pub(crate) fn cross(u: [f64; 3], v: [f64; 3]) -> [f64; 3] {
    wide_cross(u, v).map(Double::round)
}

/// `u . (v x w)`, rounded once.
pub(crate) fn triple(u: [f64; 3], v: [f64; 3], w: [f64; 3]) -> f64 {
    let n = wide_cross(v, w);
    let mut sum = Double::default();
    for i in 0..3 {
        sum = sum.plus_product(u[i], n[i].hi).plus_product(u[i], n[i].lo);
    }
    sum.round()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x` as an integer count of `2^-120`.
    fn fixed(x: f64) -> i128 {
        let scaled = x * 2f64.powi(60);
        let head = scaled.trunc();
        ((head as i128) << 60) + ((scaled - head) * 2f64.powi(60)) as i128
    }

    #[test]
    fn sums_and_products_keep_every_bit() {
        let mut state = 0x5be0_cd19_137e_2179u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for _ in 0..20_000 {
            // 53 random bits at a scale from 1 to 2^-20.
            let mut draw = || {
                let m = (next() >> 11) as f64 / (1u64 << 53) as f64;
                let e = (next() % 21) as i32;
                let s = if next() & 1 == 0 { 1.0 } else { -1.0 };
                s * m * 2f64.powi(-e)
            };
            let (a, b) = (draw(), draw());
            let (s, e) = two_sum(a, b);
            assert_eq!(fixed(s) + fixed(e), fixed(a) + fixed(b));

            // Integer factors, so that the product fits `i128` exactly.
            let (m, n) = ((a * 2f64.powi(50)).trunc(), (b * 2f64.powi(50)).trunc());
            let (p, e) = two_prod(m, n);
            assert_eq!(p as i128 + e as i128, m as i128 * n as i128);
        }
    }

    #[test]
    fn a_cancelling_sum_keeps_the_small_term() {
        let big = 2f64.powi(52) + 1.0;
        let h = 1.0 + 2f64.powi(-52);
        // big h - big h + 2^-60, with each product inexact in one double.
        let x = Double::difference(2f64.powi(-60), 0.0)
            .plus_product(big, h)
            .plus_product(-big, h);
        assert_eq!(x.round(), 2f64.powi(-60));
    }
}

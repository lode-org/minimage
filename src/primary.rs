//! Positions moved into the primary cell.

use crate::cell::Cell;
use crate::eft::Double;
use crate::kernel::dot;

/// The parallelepiped that the vectors of a [`Cell`] span from its origin,
/// with the lower face of each axis and without the upper one.
pub(crate) struct Primary {
    rows: [[f64; 3]; 3],
    /// `dual[i] . rows[j] / edge[i]` is the Kronecker delta.
    dual: [[f64; 3]; 3],
    origin: [f64; 3],
    /// The edge where the dual vector lies along its own axis, and one
    /// elsewhere. `dual` then holds the unit vector, so the fraction is a
    /// quotient: below one exactly when the component is below the edge,
    /// which a product with the rounded reciprocal can miss.
    edge: [f64; 3],
    /// The axes with a quotient. Their faces are flat in the coordinate of
    /// the axis.
    straight: [bool; 3],
}

impl Primary {
    pub(crate) fn of(cell: &Cell) -> Self {
        let (rows, hinv) = (cell.h(), cell.hinv());
        let mut dual = [0, 1, 2].map(|i| hinv.map(|column| column[i]));
        let mut edge = [1.0; 3];
        let mut straight = [false; 3];
        for i in 0..3 {
            // The faces of a box that is off by rounding count as flat.
            if cell.is_ortho() || (0..3).all(|k| k == i || dual[i][k] == 0.0) {
                dual[i] = [0.0; 3];
                dual[i][i] = 1.0;
                edge[i] = rows[i][i];
                straight[i] = true;
            }
        }
        Self {
            rows,
            dual,
            origin: cell.origin(),
            edge,
            straight,
        }
    }

    fn fractions(&self, r: [f64; 3]) -> [f64; 3] {
        let o = self.origin;
        let d = [r[0] - o[0], r[1] - o[1], r[2] - o[2]];
        [0, 1, 2].map(|i| dot(self.dual[i], d) / self.edge[i])
    }

    /// `r` less `counts` of each vector, rounded once.
    fn less(&self, r: [f64; 3], counts: [f64; 3]) -> [f64; 3] {
        if counts == [0.0; 3] {
            return r;
        }
        [0, 1, 2].map(|k| {
            let mut x = Double::from(r[k]);
            for (n, v) in counts.iter().zip(self.rows) {
                x = x.plus_product(-n, v[k]);
            }
            x.round()
        })
    }

    /// The image of `start` in the cell: a whole number of each vector is
    /// subtracted from the Cartesian position, so the result is an image in
    /// a slanted cell too, and a point already inside keeps its bits.
    ///
    /// Each fraction, as [`Self::fractions`] rounds it, is in `[0, 1)` on a
    /// straight axis. On another axis it can miss that range by rounding.
    pub(crate) fn image(&self, start: [f64; 3]) -> [f64; 3] {
        let inside = |s: &[f64; 3]| s.iter().all(|s| (0.0..1.0).contains(s));
        let s = self.fractions(start);
        if inside(&s) {
            return start;
        }
        let mut counts = s.map(f64::floor);
        let mut r = self.less(start, counts);
        let mut landed = self.fractions(r);
        if inside(&landed) {
            return r;
        }
        // A fraction just below one can round to one, which takes a point
        // inside out through the lower face. Count again from the start, so
        // that it comes back with its own bits.
        let below = landed.map(|s| s < 0.0);
        if below.contains(&true) {
            for i in 0..3 {
                if below[i] {
                    counts[i] += landed[i].floor();
                }
            }
            r = self.less(start, counts);
            landed = self.fractions(r);
        }
        // The subtraction rounds, so a point a rounding error below the
        // lower face lands on the upper one. Take that step back. An axis
        // that has just come back from below stays, unless the snap below
        // can finish the step.
        let over = [0, 1, 2].map(|i| landed[i] >= 1.0 && (self.straight[i] || !below[i]));
        if over.contains(&true) {
            r = self.less(
                r,
                [0, 1, 2].map(|i| if over[i] { landed[i].floor() } else { 0.0 }),
            );
            landed = self.fractions(r);
        }
        // Away from a zero origin the point beside a face can have no image
        // whose rounded fraction is in range: one is below the lower face
        // and the next one on the upper. The steps above leave the one
        // below, with the whole vector subtracted, so that only its rounding
        // is left to take off.
        for i in 0..3 {
            if self.straight[i] && (landed[i] < 0.0 || landed[i] >= 1.0) {
                r[i] = self.origin[i];
            }
        }
        r
    }
}

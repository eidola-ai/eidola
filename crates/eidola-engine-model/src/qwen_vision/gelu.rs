//! The encoder's two GELUs, each a table over every BF16 input.
//!
//! The layers use the tanh approximation and the merger the exact function, as the
//! reference does. Both are evaluated in f64 from `+ - * /` and
//! [`det_exp`], rounded to f32 and then to BF16.

use std::sync::LazyLock;

use crate::rounding::{bf16_round, det_exp};

const SQRT_TWO_OVER_PI: f64 = 0.7978845608028654;
const TWO_OVER_SQRT_PI: f64 = std::f64::consts::FRAC_2_SQRT_PI;
const ONE_OVER_SQRT_PI: f64 = 0.5641895835477563;

/// `x · (1 + tanh u) / 2` with `u = √(2/π) · (x + 0.044715 x³)`, as `x / (1 + e^-2u)`.
fn gelu_tanh(x: f64) -> f64 {
    let u = SQRT_TWO_OVER_PI * (x + 0.044715 * (x * x * x));
    x / (1.0 + det_exp(-2.0 * u))
}

/// `x · Φ(x)`, `Φ` the normal distribution function.
fn gelu(x: f64) -> f64 {
    let upper = half_erfc(x.abs() * std::f64::consts::FRAC_1_SQRT_2);
    x * if x < 0.0 { upper } else { 1.0 - upper }
}

/// `erfc(z) / 2` for `z ≥ 0`: under 2 from the series
/// `erf z = 2/√π · e^-z² · Σ (2z²)ⁿ z / (2n+1)!!`, whose terms are all positive, and
/// from there by the continued fraction `√π e^z² erfc z = 1/(z + ½/(z + 1/(z + …)))`.
fn half_erfc(z: f64) -> f64 {
    let decay = det_exp(-(z * z));
    if z < 2.0 {
        let (mut term, mut total) = (z, z);
        for n in 1..40 {
            term *= (2.0 * z * z) / (2 * n + 1) as f64;
            total += term;
        }
        0.5 * (1.0 - (TWO_OVER_SQRT_PI * decay) * total)
    } else {
        let mut f = z;
        for k in (1..=60).rev() {
            f = z + (0.5 * k as f64) / f;
        }
        0.5 * ((ONE_OVER_SQRT_PI * decay) / f)
    }
}

/// A function of a BF16 value, by its bits.
pub struct Table(Vec<f32>);

impl Table {
    fn of(f: fn(f64) -> f64) -> Table {
        let value = |bits: u32| f64::from(f32::from_bits(bits << 16));
        Table(
            (0..1 << 16)
                .map(|b| bf16_round(f(value(b)) as f32))
                .collect(),
        )
    }

    /// Replaces each BF16 value with the function's.
    pub fn apply(&self, x: &mut [f32]) {
        for v in x {
            debug_assert_eq!(v.to_bits() & 0xffff, 0, "{v} is not a BF16 value");
            *v = self.0[(v.to_bits() >> 16) as usize];
        }
    }
}

/// The layers' activation.
pub static GELU_TANH: LazyLock<Table> = LazyLock::new(|| Table::of(gelu_tanh));
/// The merger's activation.
pub static GELU: LazyLock<Table> = LazyLock::new(|| Table::of(gelu));

#[cfg(test)]
mod tests {
    use super::*;

    /// `x`, its exact GELU and its approximated one.
    #[rustfmt::skip]
    const KNOWN: [(f64, f64, f64); 9] = [
        (-9.0, -1.0157295653584566e-18, -1.3364595947348725e-28),
        (-3.0, -0.0040496940948902835, -0.0036373920817730186),
        (-2.75, -0.008194348896400031, -0.007723144073617969),
        (-1.0, -0.15865525393145705, -0.1588080093917233),
        (-0.125, -0.056282721896235885, -0.05628280137577661),
        (0.5, 0.34573123063700656, 0.34571400982514394),
        (2.75, 2.7418056511036, 2.742276855926382),
        (3.0, 2.99595030590511, 2.996362607918227),
        (6.0, 5.999999994080474, 5.9999999999156035),
    ];

    /// Values of a 40-digit evaluation, on both sides of each branch.
    #[test]
    fn both_match_known_values() {
        for (x, exact, tanh) in KNOWN {
            for (got, want) in [(gelu(x), exact), (gelu_tanh(x), tanh)] {
                assert!(
                    (got - want).abs() <= want.abs() * 1e-12,
                    "{x}: {got} {want}"
                );
            }
        }
    }

    #[test]
    fn the_ends_are_zero_and_the_identity() {
        let mut x = [0.0, -0.0, 40.0, -40.0, f32::MAX.min(1e30)].map(bf16_round);
        let same = x;
        for table in [&GELU, &GELU_TANH] {
            table.apply(&mut x);
            assert_eq!(x, [0.0, 0.0, 40.0, 0.0, same[4]]);
            x = same;
        }
    }
}

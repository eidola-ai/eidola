//! Gated full attention: RoPE, the attention core and the output gate. The
//! rotation and the core are the crate's shared [`crate::attention`]
//! (re-exported here); this module reads their geometry from the
//! configuration.

pub use crate::attention::{apply_rope, attend, rope_cos_sin};

use super::config::AttentionSpec;

/// `inv_freq_i = 1 / θ^(2i/d)` for `i < d/2`, `d` the rotary width.
pub fn inv_freq(spec: &AttentionSpec) -> Vec<f32> {
    crate::attention::inv_freq_of(spec.rope_theta, spec.rotary_dim)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rounding::bf16_round;

    fn spec() -> AttentionSpec {
        AttentionSpec {
            num_q_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            rotary_dim: 4,
            rope_theta: 1e7,
            softmax_scale: 0.5,
        }
    }

    #[test]
    fn position_zero_is_the_identity_and_the_tail_passes_through() {
        let f = inv_freq(&spec());
        assert_eq!(f[0], 1.0);
        let (c, s) = rope_cos_sin(&f, 0);
        let mut h = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        apply_rope(&mut h, &c, &s);
        assert_eq!(h, [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
        let (c, s) = rope_cos_sin(&f, 3);
        apply_rope(&mut h, &c, &s);
        assert_eq!(&h[4..], &[5.0, 6.0, 7.0, 8.0]);
        // Dimension 0 pairs with dimension 2 (half the rotary width), not 1.
        let mut a = [1.0, 0.0, 0.0, 0.0];
        apply_rope(&mut a, &c, &s);
        assert_eq!(a[1], 0.0);
        assert_eq!(a[2], bf16_round(s[2]));
    }

    #[test]
    fn one_key_returns_its_value() {
        let mut out = [0.0f32; 2];
        attend(&[1.0, 0.0], &[&[3.0, 1.0]], &[&[2.0, -4.0]], 0.5, &mut out);
        assert_eq!(out, [2.0, -4.0]);
    }
}

//! Exact comparison of a 3D binary64 affine squared norm against a radius squared.
//!
//! Decodes each finite IEEE-754 binary64 value as a signed 53-bit integer
//! significand times `2^-1074` shifted by at most 2045 bits. Each component
//! `q_k - p_k + sum_j H_{j,k} s_j` with `s_j: i32` has magnitude strictly
//! below `2^2132` in units of `2^-1074`, so 34 `u64` words (2176 bits) hold
//! the signed two's-complement sum without overflow, and 68 `u64` words
//! (4352 bits) hold the exact sum of three squared magnitudes with zero heap
//! allocation across the entire finite binary64 range.

use std::cmp::Ordering;

const WORDS: usize = 34;
const WIDE_WORDS: usize = 2 * WORDS;

fn decode_f64(x: f64) -> Option<(bool, u64, usize)> {
    let bits = x.to_bits();
    let exp = ((bits >> 52) & 0x7ff) as usize;
    if exp == 0x7ff {
        return None;
    }
    let frac = bits & ((1u64 << 52) - 1);
    Some((
        (bits >> 63) != 0,
        if exp == 0 { frac } else { frac | (1u64 << 52) },
        exp.saturating_sub(1),
    ))
}

fn add_word(acc: &mut [u64; WORDS], mut idx: usize, mut val: u64, negative: bool) {
    while val != 0 && idx < WORDS {
        let (sum, carry) = if negative {
            acc[idx].overflowing_sub(val)
        } else {
            acc[idx].overflowing_add(val)
        };
        acc[idx] = sum;
        val = u64::from(carry);
        idx += 1;
    }
}

fn add_term(acc: &mut [u64; WORDS], x: f64, coeff: i64) -> Option<()> {
    let (neg, mant, shift) = decode_f64(x)?;
    let prod = u128::from(mant) * u128::from(coeff.unsigned_abs());
    if prod == 0 {
        return Some(());
    }
    let negative = neg ^ (coeff < 0);
    let word = shift / 64;
    let rem = shift % 64;
    let lo = prod as u64;
    let hi = (prod >> 64) as u64;
    if rem == 0 {
        add_word(acc, word, lo, negative);
        add_word(acc, word + 1, hi, negative);
    } else {
        add_word(acc, word, lo << rem, negative);
        add_word(acc, word + 1, (lo >> (64 - rem)) | (hi << rem), negative);
        add_word(acc, word + 2, hi >> (64 - rem), negative);
    }
    Some(())
}

fn magnitude(mut acc: [u64; WORDS]) -> [u64; WORDS] {
    if (acc[WORDS - 1] >> 63) != 0 {
        let mut carry = true;
        for word in &mut acc {
            let (val, next) = (!*word).overflowing_add(u64::from(carry));
            *word = val;
            carry = next;
        }
    }
    acc
}

fn accumulate_square(out: &mut [u64; WIDE_WORDS], mag: &[u64; WORDS]) {
    let Some(lo) = mag.iter().position(|&w| w != 0) else {
        return;
    };
    let hi = mag.iter().rposition(|&w| w != 0).unwrap_or(lo) + 1;
    for i in lo..hi {
        if mag[i] == 0 {
            continue;
        }
        let mut carry = 0u128;
        for j in lo..hi {
            let k = i + j;
            let v = u128::from(mag[i]) * u128::from(mag[j]) + u128::from(out[k]) + carry;
            out[k] = v as u64;
            carry = v >> 64;
        }
        let mut k = i + hi;
        while carry != 0 && k < WIDE_WORDS {
            let v = u128::from(out[k]) + carry;
            out[k] = v as u64;
            carry = v >> 64;
            k += 1;
        }
        debug_assert_eq!(carry, 0);
    }
}

/// Compare `||q - p + sum_j s_j h[j]||_2^2` against `radius^2` exactly in real arithmetic.
///
/// Returns `None` if any coordinate, lattice entry, or `radius` is non-finite, or if
/// `radius` is strictly negative (including negative subnormals).
pub(crate) fn compare(
    p: [f64; 3],
    q: [f64; 3],
    h: [[f64; 3]; 3],
    s: [i32; 3],
    radius: f64,
) -> Option<Ordering> {
    let rbits = std::hint::black_box(radius.to_bits());
    if ((rbits >> 52) & 0x7ff) == 0x7ff || ((rbits >> 63) != 0 && (rbits << 1) != 0) {
        return None;
    }
    let mut total = [0u64; WIDE_WORDS];
    for k in 0..3 {
        let mut acc = [0u64; WORDS];
        add_term(&mut acc, q[k], 1)?;
        add_term(&mut acc, p[k], -1)?;
        for j in 0..3 {
            add_term(&mut acc, h[j][k], i64::from(s[j]))?;
        }
        accumulate_square(&mut total, &magnitude(acc));
    }
    let mut r_acc = [0u64; WORDS];
    add_term(&mut r_acc, radius, 1)?;
    let mut rhs = [0u64; WIDE_WORDS];
    accumulate_square(&mut rhs, &r_acc);
    Some(total.iter().rev().cmp(rhs.iter().rev()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use num_rational::BigRational as Q;

    fn f(x: f64) -> Q {
        Q::from_float(x).unwrap()
    }

    fn oracle(p: [f64; 3], q: [f64; 3], h: [[f64; 3]; 3], s: [i32; 3], r: f64) -> Ordering {
        let v: Vec<Q> = (0..3)
            .map(|k| f(q[k]) - f(p[k]) + (0..3).map(|j| f(h[j][k]) * f(s[j] as f64)).sum::<Q>())
            .collect();
        v.iter().map(|x| x * x).sum::<Q>().cmp(&(f(r) * f(r)))
    }

    #[test]
    fn full_range_affine_squared_norm_exact() {
        let mut z = 0x90bd71b931f3a2d7_u64;
        let mut rand = || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            z
        };
        for k in 0..3000 {
            let mut gen = || {
                let b = rand();
                let bits = if k % 3 == 0 {
                    b & !0x7ff0_0000_0000_0000
                } else {
                    (b & !0x7ff0_0000_0000_0000) | ((b % 2047) << 52)
                };
                f64::from_bits(bits)
            };
            let p = std::array::from_fn(|_| gen());
            let q = std::array::from_fn(|_| gen());
            let h = std::array::from_fn(|_| std::array::from_fn(|_| gen()));
            let r = gen().abs();
            let s = std::array::from_fn(|_| rand() as i32);
            assert_eq!(compare(p, q, h, s, r), Some(oracle(p, q, h, s, r)));
        }
        // Deliberate near ties and cancellation at exponents where floating
        // intermediate squared terms overflow or underflow.
        let h = [[f64::MAX, 0.0, 0.0], [-f64::MAX, 0.0, 0.0], [0.0, 0.0, 1.0]];
        for r in [0.0, f64::from_bits(1), f64::from_bits(2), 1.0, f64::MAX] {
            let p = [0.0, 0.0, 0.0];
            let q = [f64::from_bits(1), 0.0, 0.0];
            for s in [
                [i32::MIN, i32::MIN, 0],
                [i32::MAX, i32::MAX, 1],
                [1, 0, 0],
                [0, 0, 0],
            ] {
                assert_eq!(compare(p, q, h, s, r), Some(oracle(p, q, h, s, r)));
            }
        }
        assert_eq!(
            compare([0.0; 3], [1.0, 0.0, 0.0], [[0.0; 3]; 3], [0; 3], 1.0),
            Some(Ordering::Equal)
        );
        assert_eq!(
            compare(
                [0.0; 3],
                [1.0_f64.next_down(), 0.0, 0.0],
                [[0.0; 3]; 3],
                [0; 3],
                1.0
            ),
            Some(Ordering::Less)
        );
        assert_eq!(
            compare(
                [0.0; 3],
                [1.0_f64.next_up(), 0.0, 0.0],
                [[0.0; 3]; 3],
                [0; 3],
                1.0
            ),
            Some(Ordering::Greater)
        );
        // Reject negative subnormals and non-finite inputs cleanly.
        assert_eq!(
            compare(
                [0.0; 3],
                [0.0; 3],
                [[0.0; 3]; 3],
                [0; 3],
                -f64::from_bits(1)
            ),
            None
        );
        assert_eq!(
            compare([0.0; 3], [0.0; 3], [[0.0; 3]; 3], [0; 3], -0.0),
            Some(Ordering::Equal)
        );
    }
}

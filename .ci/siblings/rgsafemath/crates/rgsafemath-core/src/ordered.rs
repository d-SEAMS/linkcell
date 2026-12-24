// MIT License
// Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

//! Binary64 values indexed by logical position rather than arrival order.
use alloc::{collections::BTreeMap, vec::Vec};

const SIGN: u64 = 1 << 63;
const FRAC: u64 = (1 << 52) - 1;
const INF: u64 = 0x7ff0_0000_0000_0000;
const NAN: u64 = 0x7ff8_0000_0000_0000;
const ONE: u64 = 0x3ff0_0000_0000_0000;
const MAGIC: &[u8; 4] = b"RGO1";
const HEADER_LEN: usize = 32;
const BLOCK_LEN: usize = 24;

/// Each internal node rounds exactly once to binary64 nearest-even.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(u8)]
pub enum OrderedOp {
    Sum = 0,
    Product = 1,
    Difference = 2,
}

impl TryFrom<u8> for OrderedOp {
    type Error = OrderedError;
    fn try_from(value: u8) -> Result<Self, Self::Error> {
        match value {
            0 => Ok(Self::Sum),
            1 => Ok(Self::Product),
            2 => Ok(Self::Difference),
            _ => Err(OrderedError::Invalid),
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum OrderedError {
    Invalid = 1,
    OutOfRange = 2,
    Overlap = 3,
    Incompatible = 4,
    Incomplete = 5,
    Buffer = 6,
    Wire = 7,
}

impl core::fmt::Display for OrderedError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Invalid => "invalid ordered operation or empty difference",
            Self::OutOfRange => "logical index out of range",
            Self::Overlap => "duplicate or overlapping logical indices",
            Self::Incompatible => "ordered states have different stream, shape, or operation",
            Self::Incomplete => "one or more logical positions are missing",
            Self::Buffer => "output buffer is too small",
            Self::Wire => "invalid or noncanonical RGO1 state",
        })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Block {
    level: u8,
    bits: u64,
}

impl Block {
    fn len(self) -> u64 {
        1_u64 << self.level
    }
}

/// A mergeable partial binary64 expression over a declared ordered domain.
///
/// Cover [0,len) exactly once to evaluate. The operation acts at each node
/// of the same left-before-right dyadic tree, independently of insertion,
/// fragment boundaries, merge order, hardware FMA and host rounding mode.
/// Missing indices and duplicate ownership are errors, not numerical zeros.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OrderedF64 {
    stream: u64,
    len: u64,
    op: OrderedOp,
    filled: u64,
    blocks: BTreeMap<u64, Block>,
}

impl OrderedF64 {
    pub fn new(stream: u64, len: u64, op: OrderedOp) -> Result<Self, OrderedError> {
        if len == 0 && op == OrderedOp::Difference {
            return Err(OrderedError::Invalid);
        }
        Ok(Self {
            stream,
            len,
            op,
            filled: 0,
            blocks: BTreeMap::new(),
        })
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    /// Insert one logical operand. Bit encoding is independent of language conversions.
    pub fn push_bits(&mut self, index: u64, bits: u64) -> Result<(), OrderedError> {
        if index >= self.len {
            return Err(OrderedError::OutOfRange);
        }
        if self.overlaps(index, index + 1) {
            return Err(OrderedError::Overlap);
        }
        self.insert_block(
            index,
            Block {
                level: 0,
                bits: canonical(bits),
            },
        );
        self.filled += 1;
        Ok(())
    }

    pub fn push(&mut self, index: u64, value: f64) -> Result<(), OrderedError> {
        self.push_bits(index, value.to_bits())
    }

    /// Insert one contiguous fragment. Its interior is reduced directly,
    /// so only maximal aligned blocks touch the frontier map.
    pub fn push_span_bits(&mut self, start: u64, data: &[u64]) -> Result<(), OrderedError> {
        self.push_span_impl(start, data.len(), |i| data[i])
    }

    pub fn push_span(&mut self, start: u64, data: &[f64]) -> Result<(), OrderedError> {
        self.push_span_impl(start, data.len(), |i| data[i].to_bits())
    }

    fn push_span_impl(
        &mut self,
        start: u64,
        n: usize,
        get_bits: impl Fn(usize) -> u64,
    ) -> Result<(), OrderedError> {
        let len = u64::try_from(n).map_err(|_| OrderedError::OutOfRange)?;
        let end = start.checked_add(len).ok_or(OrderedError::OutOfRange)?;
        if end > self.len {
            return Err(OrderedError::OutOfRange);
        }
        if n == 0 {
            return Ok(());
        }
        if self.overlaps(start, end) {
            return Err(OrderedError::Overlap);
        }
        let mut pos = start;
        let mut off = 0;
        while pos != end {
            // The next subtree must both fit the remaining suffix and align
            // with its logical offset in the global tree.
            let level = (63 - (end - pos).leading_zeros()).min(pos.trailing_zeros());
            let size = 1_usize << level;
            let bits = evaluate_block(self.op, &get_bits, off, size);
            self.insert_block(
                pos,
                Block {
                    level: level as u8,
                    bits,
                },
            );
            off += size;
            pos += size as u64;
        }
        self.filled += len;
        Ok(())
    }

    fn overlaps(&self, start: u64, end: u64) -> bool {
        if self
            .blocks
            .range(..=start)
            .next_back()
            .is_some_and(|(&a, &block)| a + block.len() > start)
        {
            return true;
        }
        self.blocks.range(start..end).next().is_some()
    }

    fn insert_block(&mut self, mut start: u64, mut block: Block) {
        while block.level < 63 {
            let sib = start ^ block.len();
            let Some(other) = self.blocks.get(&sib).copied() else {
                break;
            };
            if other.level != block.level {
                break;
            }
            self.blocks.remove(&sib);
            block.bits = if start < sib {
                combine(self.op, block.bits, other.bits)
            } else {
                combine(self.op, other.bits, block.bits)
            };
            block.level += 1;
            start = start.min(sib);
        }
        self.blocks.insert(start, block);
    }

    /// Combine nonoverlapping coverage of the same stream. On error self is unchanged.
    pub fn merge(&mut self, other: &Self) -> Result<(), OrderedError> {
        if (self.stream, self.len, self.op) != (other.stream, other.len, other.op) {
            return Err(OrderedError::Incompatible);
        }
        for (&i, &block) in &other.blocks {
            if self.overlaps(i, i + block.len()) {
                return Err(OrderedError::Overlap);
            }
        }
        for (&i, &block) in &other.blocks {
            self.insert_block(i, block);
        }
        self.filled += other.filled;
        Ok(())
    }

    pub fn finish_bits(&self) -> Result<u64, OrderedError> {
        if self.filled != self.len {
            return Err(OrderedError::Incomplete);
        }
        let mut right = self.blocks.values().rev();
        let Some(last) = right.next() else {
            return Ok(if self.op == OrderedOp::Product {
                ONE
            } else {
                0
            });
        };
        // The occupied prefix may end inside a larger subtree. The binary
        // decomposition of its length gives the remaining canonical roots.
        Ok(right.fold(last.bits, |acc, b| combine(self.op, b.bits, acc)))
    }

    pub fn finish(&self) -> Result<f64, OrderedError> {
        self.finish_bits().map(f64::from_bits)
    }

    pub fn wire_size(&self) -> Option<usize> {
        self.blocks
            .len()
            .checked_mul(BLOCK_LEN)?
            .checked_add(HEADER_LEN)
    }

    /// Canonical little-endian partial state; not an authentication protocol.
    pub fn write_wire(&self, dst: &mut [u8]) -> Result<usize, OrderedError> {
        let n = self.wire_size().ok_or(OrderedError::Buffer)?;
        let d = dst.get_mut(..n).ok_or(OrderedError::Buffer)?;
        d.fill(0);
        d[..4].copy_from_slice(MAGIC);
        d[4] = self.op as u8;
        put(d, 8, self.stream);
        put(d, 16, self.len);
        put(d, 24, self.blocks.len() as u64);
        for (record, (&start, &block)) in d[HEADER_LEN..]
            .as_chunks_mut::<BLOCK_LEN>()
            .0
            .iter_mut()
            .zip(&self.blocks)
        {
            put(record, 0, start);
            record[8] = block.level;
            put(record, 16, block.bits);
        }
        Ok(n)
    }

    pub fn to_wire(&self) -> Result<Vec<u8>, OrderedError> {
        let mut dst = alloc::vec![0; self.wire_size().ok_or(OrderedError::Buffer)?];
        self.write_wire(&mut dst)?;
        Ok(dst)
    }

    /// Decode a sorted, aligned, disjoint, maximally coalesced frontier.
    /// Receiving code must trust the producer's values, as with ordinary floats.
    pub fn from_wire(src: &[u8]) -> Result<Self, OrderedError> {
        if src.len() < HEADER_LEN || &src[..4] != MAGIC || src[5..8] != [0; 3] {
            return Err(OrderedError::Wire);
        }
        let op = OrderedOp::try_from(src[4]).map_err(|_| OrderedError::Wire)?;
        let mut state = Self::new(get(src, 8), get(src, 16), op).map_err(|_| OrderedError::Wire)?;
        let count = usize::try_from(get(src, 24)).map_err(|_| OrderedError::Wire)?;
        let want = count
            .checked_mul(BLOCK_LEN)
            .and_then(|n| n.checked_add(HEADER_LEN));
        if want != Some(src.len()) {
            return Err(OrderedError::Wire);
        }
        let mut prev_end = 0;
        for record in src[HEADER_LEN..].as_chunks::<BLOCK_LEN>().0 {
            let start = get(record, 0);
            let block = Block {
                level: record[8],
                bits: get(record, 16),
            };
            if block.level >= 64 || record[9..16] != [0; 7] || block.bits != canonical(block.bits) {
                return Err(OrderedError::Wire);
            }
            let len = block.len();
            let end = start.checked_add(len).ok_or(OrderedError::Wire)?;
            if start & (len - 1) != 0 || start < prev_end || end > state.len {
                return Err(OrderedError::Wire);
            }
            state.insert_block(start, block);
            state.filled += len;
            prev_end = end;
        }
        if state.blocks.len() != count {
            return Err(OrderedError::Wire);
        }
        Ok(state)
    }
}

fn evaluate_block(op: OrderedOp, read: &impl Fn(usize) -> u64, off: usize, n: usize) -> u64 {
    if n == 1 {
        return canonical(read(off));
    }
    let mid = n / 2;
    let left = evaluate_block(op, read, off, mid);
    let right = evaluate_block(op, read, off + mid, mid);
    combine(op, left, right)
}

fn put(bytes: &mut [u8], at: usize, x: u64) {
    bytes[at..at + 8].copy_from_slice(&x.to_le_bytes());
}

fn get(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes([
        bytes[at],
        bytes[at + 1],
        bytes[at + 2],
        bytes[at + 3],
        bytes[at + 4],
        bytes[at + 5],
        bytes[at + 6],
        bytes[at + 7],
    ])
}

fn canonical(bits: u64) -> u64 {
    if bits & !SIGN > INF { NAN } else { bits }
}

fn finite_parts(abs: u64) -> (u128, i32) {
    let e = (abs >> 52) as i32;
    if e == 0 {
        (u128::from(abs & FRAC), -1074)
    } else {
        (u128::from((abs & FRAC) | (1 << 52)), e - 1075)
    }
}

fn round_dyadic(m: u128, e: i32, s: u64) -> u64 {
    if m == 0 {
        return s;
    }
    let n = (128 - m.leading_zeros()) as i32;
    let sh = 0.max(n - 53).max(-1074 - e) as u32;
    let mut q = m.checked_shr(sh).unwrap_or(0);
    if sh > 0 && sh <= 128 {
        let half = 1_u128 << (sh - 1);
        if m & half != 0 && ((m & (half - 1)) != 0 || (q & 1) != 0) {
            q += 1;
        }
    }
    if q == 0 {
        return s;
    }
    let qe = e + sh as i32;
    let qb = (128 - q.leading_zeros()) as i32;
    let top = qe + qb - 1;
    if top > 1023 {
        return s | INF;
    }
    if top < -1022 {
        return s | ((q as u64) << (qe + 1074));
    }
    let norm = if qb > 53 {
        q >> (qb - 53)
    } else {
        q << (53 - qb)
    };
    s | (((top + 1023) as u64) << 52) | ((norm as u64) & FRAC)
}

fn combine(op: OrderedOp, x: u64, y: u64) -> u64 {
    let mut b = y;
    let mut a = x;
    let aa = a & !SIGN;
    let bb = b & !SIGN;
    if aa > INF || bb > INF {
        return NAN;
    }
    if op == OrderedOp::Product {
        let s = (a ^ b) & SIGN;
        if aa == INF || bb == INF {
            return if aa == 0 || bb == 0 { NAN } else { s | INF };
        }
        let (x, e) = finite_parts(aa);
        let (y, f) = finite_parts(bb);
        return round_dyadic(x * y, e + f, s);
    }
    if op == OrderedOp::Difference {
        b ^= SIGN;
    }
    if aa == INF {
        return if bb == INF && a != b { NAN } else { a };
    }
    if bb == INF {
        return b;
    }
    if aa == 0 && bb == 0 {
        return a & b;
    }
    if aa == 0 {
        return b;
    }
    if bb == 0 {
        return a;
    }
    if aa < bb {
        core::mem::swap(&mut a, &mut b);
    }
    let (x, e) = finite_parts(a & !SIGN);
    let (y, f) = finite_parts(b & !SIGN);
    let gap = e - f;
    // With a gap >74 the smaller operand is strictly below the distance
    // from the larger representable operand to either rounding midpoint.
    if gap > (128 - 54) {
        return a;
    }
    let p = x << gap;
    let z = if (a ^ b) & SIGN == 0 { p + y } else { p - y };
    if z == 0 {
        return 0;
    }
    round_dyadic(z, f, a & SIGN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binary64_nodes_match_nearest_even() {
        let mut seed = 0xd730_7a57_471c_b67b_u64;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        for _ in 0..100_000 {
            let (a, b) = (next(), next());
            let (x, y) = (
                core::hint::black_box(f64::from_bits(a)),
                core::hint::black_box(f64::from_bits(b)),
            );
            for (op, want) in [
                (OrderedOp::Sum, x + y),
                (OrderedOp::Difference, x - y),
                (OrderedOp::Product, x * y),
            ] {
                assert_eq!(
                    combine(op, a, b),
                    canonical(want.to_bits()),
                    "{op:?} {a:x} {b:x}"
                );
            }
        }
        for &(a, b) in &[
            (1, 0x3fe0_0000_0000_0000),
            (SIGN | 1, 0x3fe0_0000_0000_0000),
            (INF - 1, 0x4000_0000_0000_0000),
            (INF, 0),
            (NAN | 23, ONE),
        ] {
            assert_eq!(
                combine(OrderedOp::Product, a, b),
                canonical((f64::from_bits(a) * f64::from_bits(b)).to_bits())
            );
        }
    }

    #[test]
    fn fragmentation_and_wire_normalization() {
        let mut direct = OrderedF64::new(123, 37, OrderedOp::Difference).unwrap();
        let mut a = direct.clone();
        let mut b = direct.clone();
        for i in 0..37 {
            direct.push(i, i as f64 + 1.).unwrap();
            (if i % 2 == 0 { &mut a } else { &mut b })
                .push(i, i as f64 + 1.)
                .unwrap();
        }
        assert_eq!(direct.block_count(), 3);
        let mut got = OrderedF64::from_wire(&b.to_wire().unwrap()).unwrap();
        assert_eq!(got.finish(), Err(OrderedError::Incomplete));
        got.merge(&a).unwrap();
        assert_eq!(got.to_wire().unwrap(), direct.to_wire().unwrap());
        let copy = got.clone();
        assert_eq!(got.merge(&a), Err(OrderedError::Overlap));
        assert_eq!(got, copy);
        let other = OrderedF64::new(124, 37, OrderedOp::Difference).unwrap();
        assert_eq!(got.merge(&other), Err(OrderedError::Incompatible));
        assert_eq!(got.push(37, 1.), Err(OrderedError::OutOfRange));
        let mut malformed = direct.to_wire().unwrap();
        malformed[5] = 1;
        assert_eq!(OrderedF64::from_wire(&malformed), Err(OrderedError::Wire));
        // Replace a canonical width with a misaligned start.
        malformed[5] = 0;
        malformed[32] = 1;
        assert_eq!(OrderedF64::from_wire(&malformed), Err(OrderedError::Wire));
    }
}

//! Batch lanes of the args of a call.
//!
//! Every arg is lane-major: lane `b` of an arg with lane length `n` is `arg[b * n..(b + 1) * n]`.
//! A call runs over `nlanes` lanes, the largest lane count of its args. An arg with `a` lanes
//! (`a` must divide `nlanes`) feeds lane `l` of the call from its lane `l * a / nlanes`, so each of
//! its lanes is repeated over `nlanes / a` contiguous lanes of the call (one lane broadcasts to
//! every lane). Args with a lane length of zero are not batched.

use std::marker::PhantomData;
use std::ops::Range;

/// The length, lane length and name of an arg, and if the call writes it.
#[derive(Clone, Copy, Debug)]
pub struct ArgShape {
    pub len: usize,
    pub lane_len: usize,
    pub mutable: bool,
    pub name: &'static str,
}

/// The lanes of a call.
#[derive(Clone, Copy, Debug)]
pub struct Lanes<const N: usize> {
    nlanes: usize,
    arg_lanes: [usize; N],
    lane_len: [usize; N],
    nchunks: usize,
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

impl<const N: usize> Lanes<N> {
    /// Panics if an arg is not a whole, non-zero number of lanes, or if its lane count does not
    /// divide the lane count of the call.
    pub fn new(shapes: &[ArgShape; N]) -> Self {
        let arg_lanes = shapes.map(|s| {
            if s.lane_len == 0 {
                return 0;
            }
            if s.len == 0 || s.len % s.lane_len != 0 {
                panic!(
                    "Expected arg {} has len a multiple of {}, got {}",
                    s.name, s.lane_len, s.len
                );
            }
            s.len / s.lane_len
        });
        let nlanes = arg_lanes.iter().copied().max().unwrap_or(0).max(1);
        for (s, &a) in shapes.iter().zip(&arg_lanes) {
            if a != 0 && nlanes % a != 0 {
                panic!(
                    "Expected arg {} has a number of lanes that divides {}, got {}",
                    s.name, nlanes, a
                );
            }
        }
        // a chunk of lanes writes lanes of the mutable args that no other chunk writes
        let nchunks = shapes
            .iter()
            .zip(&arg_lanes)
            .filter(|(s, &a)| s.mutable && a != 0)
            .fold(nlanes, |g, (_, &a)| gcd(g, a));
        Self {
            nlanes,
            arg_lanes,
            lane_len: shapes.map(|s| s.lane_len),
            nchunks,
        }
    }

    pub fn nlanes(&self) -> usize {
        self.nlanes
    }

    /// The lane count of arg `i` (zero if it is not batched).
    pub fn arg_lanes(&self, i: usize) -> usize {
        self.arg_lanes[i]
    }

    /// Offset into arg `i` of the lane that feeds lane `l` of the call.
    pub fn offset(&self, i: usize, l: usize) -> usize {
        let a = self.arg_lanes[i];
        if a == 0 {
            return 0;
        }
        l * a / self.nlanes * self.lane_len[i]
    }

    /// The number of chunks of contiguous lanes that can run in parallel.
    pub fn nchunks(&self) -> usize {
        self.nchunks
    }

    pub fn chunk(&self, c: usize) -> Range<usize> {
        c * self.nlanes / self.nchunks..(c + 1) * self.nlanes / self.nchunks
    }
}

/// An arg of a call, with its shape.
#[derive(Clone, Copy)]
pub(crate) struct LaneArg<'a, T> {
    pub(crate) ptr: *mut T,
    shape: ArgShape,
    _marker: PhantomData<&'a [T]>,
}

impl<'a, T> LaneArg<'a, T> {
    pub(crate) fn new(arg: &'a [T], lane_len: usize, name: &'static str) -> Self {
        Self {
            ptr: arg.as_ptr() as *mut T,
            shape: ArgShape {
                len: arg.len(),
                lane_len,
                mutable: false,
                name,
            },
            _marker: PhantomData,
        }
    }

    /// Marks the arg as written by the call.
    pub(crate) fn mutable(mut self) -> Self {
        self.shape.mutable = true;
        self
    }

    pub(crate) fn shape(&self) -> ArgShape {
        self.shape
    }
}

#[derive(Clone, Copy)]
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}

#[derive(Clone, Copy)]
pub(crate) struct SendPtrs<T, const N: usize>(pub(crate) [*mut T; N]);
unsafe impl<T, const N: usize> Send for SendPtrs<T, N> {}
unsafe impl<T, const N: usize> Sync for SendPtrs<T, N> {}

impl<T, const N: usize> SendPtrs<T, N> {
    /// A method, so that a closure captures the whole struct, not its non-`Send` field.
    pub(crate) fn get(self) -> [*mut T; N] {
        self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shape(len: usize, lane_len: usize, mutable: bool) -> ArgShape {
        ArgShape {
            len,
            lane_len,
            mutable,
            name: "x",
        }
    }

    #[test]
    fn grouped_broadcast() {
        // x has 2 lanes, data 2, y 6: k = 3 directions per batch lane
        let lanes = Lanes::new(&[shape(4, 2, false), shape(10, 5, true), shape(12, 2, true)]);
        assert_eq!(lanes.nlanes(), 6);
        assert_eq!(
            (0..6).map(|l| lanes.offset(0, l)).collect::<Vec<_>>(),
            [0, 0, 0, 2, 2, 2]
        );
        assert_eq!(
            (0..6).map(|l| lanes.offset(2, l)).collect::<Vec<_>>(),
            [0, 2, 4, 6, 8, 10]
        );
        // the mutable data arg has 2 lanes, so 2 chunks of 3 lanes
        assert_eq!(lanes.nchunks(), 2);
        assert_eq!(lanes.chunk(1), 3..6);
    }

    #[test]
    fn single_lane_and_unbatched() {
        let lanes = Lanes::new(&[shape(3, 3, false), shape(0, 0, true), shape(1, 1, true)]);
        assert_eq!(lanes.nlanes(), 1);
        assert_eq!(lanes.nchunks(), 1);
        assert_eq!(lanes.offset(1, 0), 0);
    }

    #[test]
    fn chunks_never_share_a_mutable_lane() {
        let lanes = Lanes::new(&[shape(4, 2, true), shape(3, 1, true), shape(6, 1, false)]);
        assert_eq!(lanes.nchunks(), 1);
    }

    #[test]
    #[should_panic(expected = "has len a multiple of 3")]
    fn partial_lane() {
        Lanes::new(&[shape(4, 3, false)]);
    }

    #[test]
    #[should_panic(expected = "divides 6")]
    fn lanes_not_dividing() {
        Lanes::new(&[shape(6, 1, true), shape(4, 1, false)]);
    }
}

//! Batch lanes of the args of a call.
//!
//! Every arg is lane-major: lane `b` of an arg with lane length `n` is the `n` elements from
//! `b * stride`. The stride of a slice is `n`; [LaneSlice::from_raw_parts] and
//! [LaneSliceMut::from_raw_parts] give a larger one, with padding between the lanes.
//! A call runs over `nlanes` lanes, the largest lane count of its args. An arg with `a` lanes
//! (`a` must divide `nlanes`) feeds lane `l` of the call from its lane `l * a / nlanes`, so each of
//! its lanes is repeated over `nlanes / a` contiguous lanes of the call (one lane broadcasts to
//! every lane). Args with a lane length of zero are not batched.

use std::marker::PhantomData;
#[cfg(any(test, feature = "rayon"))]
use std::ops::Range;

/// How the lanes of an arg are placed in memory.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Layout {
    /// `len` elements, with no padding between lanes.
    Contiguous { len: usize },
    /// `nlanes` lanes of `lane_len` elements, with lane `b` at `b * stride`.
    Strided {
        lane_len: usize,
        nlanes: usize,
        stride: usize,
    },
}

/// The batch lanes of an arg read by a call: a slice, or lanes with padding between them.
#[derive(Clone, Copy)]
pub struct LaneSlice<'a, T> {
    ptr: *const T,
    layout: Layout,
    _marker: PhantomData<&'a [T]>,
}

impl<'a, T> LaneSlice<'a, T> {
    /// `nlanes` lanes of `lane_len` elements, with lane `b` at `ptr + b * stride`.
    ///
    /// # Safety
    /// For each `b < nlanes`, `ptr + b * stride` must be valid for reads
    /// of `lane_len` initialised elements for `'a`. The elements between lanes are never accessed
    /// and may be uninitialised.
    pub unsafe fn from_raw_parts(
        ptr: *const T,
        lane_len: usize,
        stride: usize,
        nlanes: usize,
    ) -> Self {
        Self {
            ptr,
            layout: Layout::Strided {
                lane_len,
                nlanes,
                stride,
            },
            _marker: PhantomData,
        }
    }
}

impl<'a, T> From<&'a [T]> for LaneSlice<'a, T> {
    fn from(s: &'a [T]) -> Self {
        Self {
            ptr: s.as_ptr(),
            layout: Layout::Contiguous { len: s.len() },
            _marker: PhantomData,
        }
    }
}

impl<'a, T> From<&'a Vec<T>> for LaneSlice<'a, T> {
    fn from(s: &'a Vec<T>) -> Self {
        s.as_slice().into()
    }
}

impl<'a, T, const N: usize> From<&'a [T; N]> for LaneSlice<'a, T> {
    fn from(s: &'a [T; N]) -> Self {
        s.as_slice().into()
    }
}

impl<'a, T> From<&'a mut [T]> for LaneSlice<'a, T> {
    fn from(s: &'a mut [T]) -> Self {
        (&*s).into()
    }
}

impl<'a, T> From<&'a mut Vec<T>> for LaneSlice<'a, T> {
    fn from(s: &'a mut Vec<T>) -> Self {
        s.as_slice().into()
    }
}

impl<'a, T, const N: usize> From<&'a mut [T; N]> for LaneSlice<'a, T> {
    fn from(s: &'a mut [T; N]) -> Self {
        s.as_slice().into()
    }
}

impl<'a, T> From<LaneSliceMut<'a, T>> for LaneSlice<'a, T> {
    fn from(s: LaneSliceMut<'a, T>) -> Self {
        Self {
            ptr: s.ptr,
            layout: s.layout,
            _marker: PhantomData,
        }
    }
}

/// The batch lanes of an arg written by a call: a slice, or lanes with padding between them.
///
/// A call takes it by value: pass [LaneSliceMut::reborrow] to use it again after the call.
pub struct LaneSliceMut<'a, T> {
    ptr: *mut T,
    layout: Layout,
    _marker: PhantomData<&'a mut [T]>,
}

impl<'a, T> LaneSliceMut<'a, T> {
    /// `nlanes` lanes of `lane_len` elements, with lane `b` at `ptr + b * stride`.
    ///
    /// # Safety
    /// For each `b < nlanes`, `ptr + b * stride` must be valid for reads and writes of `lane_len`
    /// initialised elements for `'a`, with no other access to them. The elements between lanes are
    /// never accessed and may be uninitialised.
    pub unsafe fn from_raw_parts(
        ptr: *mut T,
        lane_len: usize,
        stride: usize,
        nlanes: usize,
    ) -> Self {
        Self {
            ptr,
            layout: Layout::Strided {
                lane_len,
                nlanes,
                stride,
            },
            _marker: PhantomData,
        }
    }

    /// The same lanes, borrowed from `self`.
    pub fn reborrow(&mut self) -> LaneSliceMut<'_, T> {
        LaneSliceMut {
            ptr: self.ptr,
            layout: self.layout,
            _marker: PhantomData,
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        match self.layout {
            Layout::Contiguous { len } => len == 0,
            Layout::Strided {
                lane_len, nlanes, ..
            } => lane_len == 0 || nlanes == 0,
        }
    }
}

impl<'a, T> From<&'a mut [T]> for LaneSliceMut<'a, T> {
    fn from(s: &'a mut [T]) -> Self {
        Self {
            ptr: s.as_mut_ptr(),
            layout: Layout::Contiguous { len: s.len() },
            _marker: PhantomData,
        }
    }
}

impl<'a, T> From<&'a mut Vec<T>> for LaneSliceMut<'a, T> {
    fn from(s: &'a mut Vec<T>) -> Self {
        s.as_mut_slice().into()
    }
}

impl<'a, T, const N: usize> From<&'a mut [T; N]> for LaneSliceMut<'a, T> {
    fn from(s: &'a mut [T; N]) -> Self {
        s.as_mut_slice().into()
    }
}

/// The layout and name of an arg, the lane length that the model expects, and if the call writes it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ArgShape {
    pub layout: Layout,
    pub lane_len: usize,
    pub mutable: bool,
    pub name: &'static str,
}

impl ArgShape {
    /// True if the arg is exactly one lane of the length that the model expects.
    #[inline]
    pub(crate) fn is_one_lane(&self) -> bool {
        match self.layout {
            Layout::Contiguous { len } => len == self.lane_len,
            Layout::Strided {
                lane_len, nlanes, ..
            } => nlanes == 1 && lane_len == self.lane_len,
        }
    }

    /// The lane count (zero if the arg is not batched) and stride.
    #[inline]
    fn lanes(&self) -> (usize, usize) {
        match self.layout {
            Layout::Contiguous { .. } if self.lane_len == 0 => (0, 0),
            Layout::Contiguous { len } => {
                if len == 0 || len % self.lane_len != 0 {
                    panic!(
                        "Expected arg {} has len a multiple of {}, got {}",
                        self.name, self.lane_len, len
                    );
                }
                (len / self.lane_len, self.lane_len)
            }
            Layout::Strided {
                lane_len,
                nlanes,
                stride,
            } => {
                if lane_len != self.lane_len {
                    panic!(
                        "Expected arg {} has lanes of len {}, got {}",
                        self.name, self.lane_len, lane_len
                    );
                }
                if lane_len == 0 {
                    return (0, 0);
                }
                if nlanes == 0 {
                    panic!("Expected arg {} has at least one lane", self.name);
                }
                if nlanes > 1 && stride < lane_len {
                    panic!(
                        "Expected arg {} has a stride of at least {}, got {}",
                        self.name, lane_len, stride
                    );
                }
                (nlanes, stride)
            }
        }
    }
}

/// The lanes of a call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Lanes<const N: usize> {
    nlanes: usize,
    arg_lanes: [usize; N],
    stride: [usize; N],
    #[cfg_attr(not(feature = "rayon"), allow(dead_code))]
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
    /// Panics if an arg is not a whole, non-zero number of lanes of the length that the model
    /// expects, if its lanes overlap, or if its lane count does not divide that of the call.
    pub fn new(shapes: &[ArgShape; N]) -> Self {
        let lanes = shapes.map(|s| s.lanes());
        let arg_lanes = lanes.map(|(nlanes, _)| nlanes);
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
            stride: lanes.map(|(_, stride)| stride),
            nchunks,
        }
    }

    pub fn nlanes(&self) -> usize {
        self.nlanes
    }

    /// The lane count of arg `i` (zero if it is not batched).
    #[cfg(feature = "cuda")]
    pub fn arg_lanes(&self, i: usize) -> usize {
        self.arg_lanes[i]
    }

    /// Offset into arg `i` of the lane that feeds lane `l` of the call.
    pub fn offset(&self, i: usize, l: usize) -> usize {
        let a = self.arg_lanes[i];
        if a == 0 {
            return 0;
        }
        l * a / self.nlanes * self.stride[i]
    }

    /// The number of chunks of contiguous lanes that can run in parallel.
    #[cfg(any(test, feature = "rayon"))]
    pub fn nchunks(&self) -> usize {
        self.nchunks
    }

    #[cfg(any(test, feature = "rayon"))]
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
    #[inline(always)]
    pub(crate) fn new(arg: LaneSlice<'a, T>, lane_len: usize, name: &'static str) -> Self {
        Self {
            ptr: arg.ptr as *mut T,
            shape: ArgShape {
                layout: arg.layout,
                lane_len,
                mutable: false,
                name,
            },
            _marker: PhantomData,
        }
    }

    /// An arg written by the call.
    #[inline(always)]
    pub(crate) fn new_mut(arg: LaneSliceMut<'a, T>, lane_len: usize, name: &'static str) -> Self {
        let mut arg = Self::new(arg.into(), lane_len, name);
        arg.shape.mutable = true;
        arg
    }

    pub(crate) fn shape(&self) -> ArgShape {
        self.shape
    }
}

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
            layout: Layout::Contiguous { len },
            lane_len,
            mutable,
            name: "x",
        }
    }

    /// An arg of a model that expects lanes of 3 elements.
    fn strided(lane_len: usize, stride: usize, nlanes: usize) -> ArgShape {
        ArgShape {
            layout: Layout::Strided {
                lane_len,
                nlanes,
                stride,
            },
            lane_len: 3,
            mutable: true,
            name: "x",
        }
    }

    #[test]
    fn strided_grouped_broadcast() {
        let lanes = Lanes::new(&[strided(3, 4, 2), shape(12, 3, false), strided(3, 8, 4)]);
        assert_eq!(lanes.nlanes(), 4);
        let offsets = |i| (0..4).map(|l| lanes.offset(i, l)).collect::<Vec<_>>();
        assert_eq!(offsets(0), [0, 0, 4, 4]);
        assert_eq!(offsets(1), [0, 3, 6, 9]);
        assert_eq!(offsets(2), [0, 8, 16, 24]);
        assert_eq!(lanes.nchunks(), 2);
    }

    #[test]
    fn one_lane() {
        for s in [shape(3, 3, true), shape(0, 0, true), strided(3, 0, 1)] {
            assert!(s.is_one_lane());
            assert_eq!(Lanes::new(&[s]).nlanes(), 1);
        }
        for s in [
            shape(6, 3, true),
            shape(0, 3, true),
            strided(3, 4, 2),
            strided(2, 4, 1),
            strided(3, 4, 0),
        ] {
            assert!(!s.is_one_lane());
        }
    }

    #[test]
    fn stride_of_one_lane_is_unused() {
        let lanes = Lanes::new(&[strided(3, 0, 1), shape(6, 3, true)]);
        assert_eq!((lanes.offset(0, 0), lanes.offset(0, 1)), (0, 0));
    }

    #[test]
    #[should_panic(expected = "has a stride of at least 3, got 2")]
    fn overlapping_lanes() {
        Lanes::new(&[strided(3, 2, 2)]);
    }

    #[test]
    #[should_panic(expected = "has lanes of len 3, got 2")]
    fn wrong_lane_len() {
        Lanes::new(&[strided(2, 4, 2)]);
    }

    #[test]
    #[should_panic(expected = "has at least one lane")]
    fn no_lanes() {
        Lanes::new(&[strided(3, 4, 0)]);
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

# Strided batch lanes in diffsl

**Problem.** `Compiler` functions take each batched arg as one `&[T]`, with lane `b` at `b * lane_len`. A batched
`FaerVec` is a `faer::Mat` with one column per lane, and faer pads columns for alignment: lane `b` starts at
`b * col_stride`, with `col_stride >= lane_len`. The padding may be uninitialised, so diffsol cannot make a `&[T]` over
the whole matrix. Today it must copy, or call diffsl once per lane and lose the parallel lanes.

**Change.** Let each arg carry its own stride and lane count.

1. Add public arg types in `execution/lanes.rs`:

   ```rust
   pub struct LaneSlice<'a, T> { ptr: *const T, layout: Layout, _marker: PhantomData<&'a [T]> }
   pub struct LaneSliceMut<'a, T> { ptr: *mut T, layout: Layout, _marker: PhantomData<&'a mut [T]> }

   enum Layout {
       Contiguous { len: usize },                                  // lane count = len / lane_len, as now
       Strided { lane_len: usize, nlanes: usize, stride: usize },  // lane b starts at b * stride
   }

   impl<'a, T> LaneSlice<'a, T> {
       /// # Safety
       /// For each b < nlanes, `ptr + b * stride` must be valid for `lane_len` elements for 'a.
       /// The elements between lanes are never accessed and may be uninitialised.
       pub unsafe fn from_raw_parts(ptr: *const T, lane_len: usize, stride: usize, nlanes: usize) -> Self;
   }
   // the same for LaneSliceMut, with exclusive access
   ```

2. Change the batched `Compiler` functions from `&[T]` / `&mut [T]` to `impl Into<LaneSlice<'_, T>>` /
   `impl Into<LaneSliceMut<'_, T>>`. Add `From` for slices, and for references to `Vec<T>` and `[T; N]`: callers that pass
   `&mut vec` rely on deref coercion, which does not happen for `impl Into`.
3. `ArgShape`: add `stride` and take the lane count from the layout. For a contiguous arg, `stride = lane_len`.
4. `Lanes::new`: for a strided arg, check that `lane_len` is the model's dimension and that `stride >= lane_len` when
   `nlanes > 1`. The divisibility check is unchanged.
5. `Lanes::offset`: return `l * a / nlanes * stride`. `nchunks` and `for_each_lane` need no change, because strided lanes
   are still disjoint.
6. Never build a `&[T]` over more than one lane of a strided arg, because of the padding. `for_each_lane` already uses
   only pointers.

**CUDA.** Not needed for diffsol, because `CudaVec` is contiguous. The kernels use the `lane_len` slot of each pointer
only to compute the lane offset, so passing `stride` there would be enough, with no codegen change.

**Compiled code.** No change to the JIT functions or the external module ABI: each still receives one lane's pointer.

**Tests.**
- `rhs`, `rhs_grad`, `rhs_rgrad` and `set_inputs` with `stride > lane_len` equal the contiguous results, serial and multi-threaded.
- Padding filled with a sentinel is not changed.
- Mixed layouts in one call, and grouped broadcast (`B` lanes of `yy`, `B * K` of `dyy`).
- `stride < lane_len` with more than one lane panics.

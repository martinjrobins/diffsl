//! Runs diffsl models on every backend: Cranelift, LLVM and CUDA.

#[path = "support/compiler_backend.rs"]
mod compiler_backend;

use std::{
    sync::Arc,
    thread,
    time::{SystemTime, UNIX_EPOCH},
};

use approx::{assert_relative_eq, RelativeEq};
#[allow(unused_imports)]
use compiler_backend::*;
#[allow(unused_imports)]
use diffsl::Compiler;
use diffsl::{
    discretise::DiscreteModel,
    execution::{
        compiler::{CompilerMode, CompilerOptions},
        lanes::{LaneSlice, LaneSliceMut},
        module::{CodegenModuleCompile, CodegenModuleJit},
        scalar::Scalar,
    },
    parser::parse_ds_string,
};
use num_traits::ToPrimitive;
use paste::paste;

fn write_temp_tns(name: &str, contents: &str) -> String {
    let unique = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("diffsl_{name}_{unique}.tns"));
    std::fs::write(&path, contents).unwrap();
    path.to_string_lossy().into_owned()
}

/// Generates `{test_fn}_{backend}_{f64,f32}` for each backend, calling `test_fn::<C, T>()`. Any
/// attributes after the name (e.g. `#[should_panic]`) are added to every test.
macro_rules! generate_tests {
    ($test_fn:ident $(, #[$attr:meta])*) => {
        generate_tests!(@impl $test_fn, cranelift_f64, Cranelift<f64>, f64, feature = "cranelift" $(, $attr)*);
        generate_tests!(@impl $test_fn, cranelift_f32, Cranelift<f32>, f32, feature = "cranelift" $(, $attr)*);
        generate_tests!(@impl $test_fn, llvm_f64, Llvm<f64>, f64, feature = "llvm" $(, $attr)*);
        generate_tests!(@impl $test_fn, llvm_f32, Llvm<f32>, f32, feature = "llvm" $(, $attr)*);
        generate_tests!(@impl $test_fn, cuda_f64, Cuda<f64>, f64, all(feature = "cuda", feature = "llvm") $(, $attr)*);
        generate_tests!(@impl $test_fn, cuda_f32, Cuda<f32>, f32, all(feature = "cuda", feature = "llvm") $(, $attr)*);
    };
    (@impl $test_fn:ident, $variant:ident, $backend:ty, $scalar:ty, $cfg:meta $(, $attr:meta)*) => {
        paste! {
            #[cfg($cfg)]
            #[test]
            $(#[$attr])*
            fn [<$test_fn _ $variant>]() {
                $test_fn::<$backend, $scalar>();
            }
        }
    };
}

/// [generate_tests] for an f64 test, `{test_fn}_{backend}` calling `test_fn::<C>()`.
macro_rules! generate_tests_f64 {
    ($test_fn:ident $(, #[$attr:meta])*) => {
        generate_tests_f64!(@impl $test_fn, cranelift, Cranelift<f64>, feature = "cranelift" $(, $attr)*);
        generate_tests_f64!(@impl $test_fn, llvm, Llvm<f64>, feature = "llvm" $(, $attr)*);
        generate_tests_f64!(@impl $test_fn, cuda, Cuda<f64>, all(feature = "cuda", feature = "llvm") $(, $attr)*);
    };
    (@impl $test_fn:ident, $variant:ident, $backend:ty, $cfg:meta $(, $attr:meta)*) => {
        paste! {
            #[cfg($cfg)]
            #[test]
            $(#[$attr])*
            fn [<$test_fn _ $variant>]() {
                $test_fn::<$backend>();
            }
        }
    };
}

/// Threaded modes need the `rayon` feature.
#[allow(dead_code)]
fn lane_modes() -> Vec<CompilerMode> {
    let mut modes = vec![CompilerMode::SingleThreaded];
    if cfg!(feature = "rayon") {
        // 8: a pool larger than the 3 threads that split a lane
        modes.extend([2, 8].map(|n| CompilerMode::MultiThreaded(Some(n))));
    }
    modes
}

generate_tests!(test_constants);
generate_tests!(test_batched_lanes);

/// Batched calls, with per-lane inputs and `nk = 2` directions per batch lane, give the same
/// results as one call per lane.
#[allow(dead_code)]
fn test_batched_lanes<C: Backend<T>, T: Scalar + RelativeEq>() {
    let text = "
    in_i { a = 1, b = 2 }
    u_i { x = 1, y = 2, z = 3 }
    s_i { a * u_i }
    F_i { -s_i + b * sin(u_i) }
    out_i { x + y, z * a }
    ";
    let model = parse_ds_string(text).unwrap();
    let discrete_model = DiscreteModel::build("batched", &model).unwrap();
    let val = |i: usize| T::from_f64(0.1 * (i as f64 + 1.0)).unwrap();
    let zeros = |n: usize| vec![T::zero(); n];
    let assert_lane = |a: &[T], b: &[T]| {
        for (a, b) in a.iter().zip(b) {
            assert_relative_eq!(*a, *b);
        }
    };
    let t = T::from_f64(0.5).unwrap();
    for mode in lane_modes() {
        let options = CompilerOptions {
            mode,
            ..Default::default()
        };
        let compiler = C::from_discrete_model(&discrete_model, options, Some(text)).unwrap();
        let (n, np, nout, nd, _, _, _) = compiler.get_dims();
        let (nb, nk) = (3, 2);

        let inputs: Vec<T> = (0..np * nb).map(val).collect();
        let mut data = zeros(nd * nb);
        compiler.set_inputs(&inputs, &mut data, 0);
        let mut yy = zeros(n * nb);
        compiler.set_u0(&mut yy, &mut data);
        yy.iter_mut()
            .enumerate()
            .for_each(|(i, y)| *y = *y + val(i));
        let mut rr = zeros(n * nb);
        compiler.rhs(t, &yy, &mut data, &mut rr);
        let mut out = zeros(nout * nb);
        compiler.calc_out(t, &yy, &mut data, &mut out);
        let dyy: Vec<T> = (0..n * nb * nk).map(val).collect();
        let mut ddata = zeros(nd * nb * nk);
        let mut drr = zeros(n * nb * nk);
        compiler.rhs_grad(t, &yy, &dyy, &mut data, &mut ddata, &rr, &mut drr);
        let mut inputs_back = zeros(np * nb);
        compiler.get_inputs(&mut inputs_back, &data);
        assert_lane(&inputs_back, &inputs);

        for b in 0..nb {
            let mut d = compiler.get_new_data();
            compiler.set_inputs(&inputs[b * np..][..np], &mut d, 0);
            let mut y0 = zeros(n);
            compiler.set_u0(&mut y0, &mut d);
            let y = &yy[b * n..][..n];
            let mut r = zeros(n);
            compiler.rhs(t, y, &mut d, &mut r);
            assert_lane(&r, &rr[b * n..][..n]);
            let mut o = zeros(nout);
            compiler.calc_out(t, y, &mut d, &mut o);
            assert_lane(&o, &out[b * nout..][..nout]);
            for k in 0..nk {
                let lane = b * nk + k;
                let (mut dd, mut dr) = (zeros(nd), zeros(n));
                compiler.rhs_grad(t, y, &dyy[lane * n..][..n], &mut d, &mut dd, &r, &mut dr);
                assert_lane(&dr, &drr[lane * n..][..n]);
            }
        }

        // one lane of inputs broadcasts to every lane of data
        let mut data_b = zeros(nd * nb);
        compiler.set_inputs(&inputs[..np], &mut data_b, 0);
        let mut inputs_b = zeros(np * nb);
        compiler.get_inputs(&mut inputs_b, &data_b);
        for b in 0..nb {
            assert_lane(&inputs_b[b * np..][..np], &inputs[..np]);
        }
    }
}

generate_tests_f64!(
    batched_partial_lane_panics,
    #[should_panic(expected = "Expected arg rr has len a multiple of 3")]
);

#[allow(dead_code)]
fn batched_partial_lane_panics<C: Backend<f64>>() {
    let text = "u_i { x = 1, y = 2, z = 3 } F_i { u_i }";
    let model = parse_ds_string(text).unwrap();
    let discrete_model = DiscreteModel::build("batched", &model).unwrap();
    let compiler = C::from_discrete_model(&discrete_model, Default::default(), Some(text)).unwrap();
    let mut data = compiler.get_new_data();
    compiler.rhs(0.0, &[0.0; 3], &mut data, &mut [0.0; 4]);
}

/// Lanes of `lane_len` elements, with `pad` NaNs after each.
#[allow(dead_code)]
struct Strided {
    buf: Vec<f64>,
    lane_len: usize,
    pad: usize,
}

#[allow(dead_code)]
impl Strided {
    fn new(lanes: &[f64], lane_len: usize, pad: usize) -> Self {
        let buf = lanes
            .chunks(lane_len)
            .flat_map(|l| l.iter().copied().chain(std::iter::repeat_n(f64::NAN, pad)))
            .collect();
        Self { buf, lane_len, pad }
    }
    fn stride(&self) -> usize {
        self.lane_len + self.pad
    }
    fn get(&self) -> LaneSlice<'_, f64> {
        let nlanes = self.buf.len() / self.stride();
        unsafe {
            LaneSlice::from_raw_parts(self.buf.as_ptr(), self.lane_len, self.stride(), nlanes)
        }
    }
    fn get_mut(&mut self) -> LaneSliceMut<'_, f64> {
        let (stride, nlanes) = (self.stride(), self.buf.len() / self.stride());
        unsafe {
            LaneSliceMut::from_raw_parts(self.buf.as_mut_ptr(), self.lane_len, stride, nlanes)
        }
    }
    /// The lanes are `expected`, and the padding is not written.
    fn assert_lanes(&self, expected: &[f64]) {
        assert_eq!(
            self.buf.len() / self.stride(),
            expected.len() / self.lane_len
        );
        for (a, b) in self
            .buf
            .chunks(self.stride())
            .zip(expected.chunks(self.lane_len))
        {
            for (a, b) in a.iter().zip(b) {
                // not exact: threads that split a lane sum its adjoints in any order
                assert_relative_eq!(*a, *b, max_relative = 1e-13);
            }
            assert!(a[self.lane_len..].iter().all(|x| x.is_nan()));
        }
    }
}

/// Strided args, alone and mixed with contiguous args, give the same results as contiguous args.
#[allow(dead_code)]
fn strided_lanes<M: CodegenModuleCompile + CodegenModuleJit>() {
    let text = "
    in_i { a = 1, b = 2 }
    u_i { x = 1, y = 2, z = 3 }
    s_i { a * u_i }
    F_i { -s_i + b * sin(u_i) }
    ";
    let vals = |n: usize| (0..n).map(|i| 0.1 * (i as f64 + 1.0)).collect::<Vec<_>>();
    let (t, nb, nk, pad) = (0.5, 3, 2, 3);
    for mode in lane_modes() {
        let options = CompilerOptions {
            mode,
            ..Default::default()
        };
        let c = Compiler::<M, f64>::from_discrete_str(text, options).unwrap();
        let (n, np, _, nd, _, _, _) = c.get_dims();
        let zeros = |lane_len: usize, nlanes: usize| {
            let z = vec![0.0; lane_len * nlanes];
            let s = Strided::new(&z, lane_len, pad);
            (z, s)
        };

        let inputs = vals(np * nb);
        let (mut data, mut data_s) = zeros(nd, nb);
        c.set_inputs(&inputs, &mut data, 0);
        c.set_inputs(Strided::new(&inputs, np, pad).get(), data_s.get_mut(), 0);
        data_s.assert_lanes(&data);

        let (mut yy, mut yy_s) = zeros(n, nb);
        c.set_u0(&mut yy, &mut data);
        c.set_u0(yy_s.get_mut(), data_s.get_mut());
        yy_s.assert_lanes(&yy);

        let yy = vals(n * nb);
        let yy_s = Strided::new(&yy, n, pad);
        let (mut rr, mut rr_s) = zeros(n, nb);
        c.rhs(t, &yy, &mut data, &mut rr);
        c.rhs(t, yy_s.get(), data_s.get_mut(), rr_s.get_mut());
        rr_s.assert_lanes(&rr);
        data_s.assert_lanes(&data);

        // `nk` directions per batch lane, with `data` and `rr` contiguous
        let seed = vals(n * nb * nk);
        let seed_s = Strided::new(&seed, n, pad);
        let (mut ddata, mut ddata_s) = zeros(nd, nb * nk);
        let (mut drr, mut drr_s) = zeros(n, nb * nk);
        c.rhs_grad(t, &yy, &seed, &mut data, &mut ddata, &rr, &mut drr);
        c.rhs_grad(
            t,
            yy_s.get(),
            seed_s.get(),
            &mut data,
            ddata_s.get_mut(),
            &rr,
            drr_s.get_mut(),
        );
        drr_s.assert_lanes(&drr);
        ddata_s.assert_lanes(&ddata);

        if !c.supports_reverse_autodiff() {
            continue;
        }
        let (mut dyy, mut dyy_s) = zeros(n, nb * nk);
        let (mut ddata, mut ddata_s) = zeros(nd, nb * nk);
        let (mut drr, mut drr_s) = (seed, seed_s);
        c.rhs_rgrad(t, &yy, &mut dyy, &mut data, &mut ddata, &rr, &mut drr);
        c.rhs_rgrad(
            t,
            yy_s.get(),
            dyy_s.get_mut(),
            data_s.get_mut(),
            ddata_s.get_mut(),
            rr_s.get(),
            drr_s.get_mut(),
        );
        assert!(dyy.iter().any(|x| *x != 0.0));
        dyy_s.assert_lanes(&dyy);
        ddata_s.assert_lanes(&ddata);
    }
}

/// Mutable args can be read by a call, and used again after it.
#[cfg(feature = "cranelift")]
#[test]
fn mutable_args_are_reused() {
    type C = Compiler<diffsl::CraneliftJitModule, f64>;
    fn slices(c: &C, y: &mut [f64], data: &mut [f64], rr: &mut [f64]) {
        c.set_u0(&mut *y, &mut *data);
        c.rhs(0.0, y, data, rr);
    }
    fn lanes(c: &C, mut y: LaneSliceMut<f64>, mut data: LaneSliceMut<f64>, rr: &mut Vec<f64>) {
        c.set_u0(y.reborrow(), data.reborrow());
        c.rhs(0.0, y, data, rr);
    }
    let c = C::from_discrete_str("u_i { x = 1, y = 2 } F_i { -u_i }", Default::default()).unwrap();
    let (mut y, mut data, mut rr) = ([0.0; 2], c.get_new_data(), vec![0.0; 2]);
    slices(&c, &mut y, &mut data, &mut rr);
    assert_eq!(rr, [-1.0, -2.0]);
    rr.fill(0.0);
    lanes(&c, (&mut y).into(), (&mut data).into(), &mut rr);
    assert_eq!(rr, [-1.0, -2.0]);
}

#[cfg(feature = "cranelift")]
#[test]
fn strided_lanes_cranelift() {
    strided_lanes::<diffsl::CraneliftJitModule>();
}

#[cfg(feature = "llvm")]
#[test]
fn strided_lanes_llvm() {
    strided_lanes::<diffsl::LlvmModule>();
}

#[allow(dead_code)]
fn test_constants<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    in { a = 1 }
    b { 2 }
    a2 { a * a }
    b2 { b * b }
    u_i { y = 1 }
    F_i { y * b }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
    // b and b2 should already be set
    let mut data = compiler.get_new_data();
    let b = compiler.get_constants_data("b").unwrap();
    let b2 = compiler.get_constants_data("b2").unwrap();
    assert_relative_eq!(b[0], T::from_f64(2.0).unwrap());
    assert_relative_eq!(b2[0], T::from_f64(4.0).unwrap());
    // a and a2 should not be set (be 0)
    let a = compiler.get_tensor_data("in", &data).unwrap();
    let a2 = compiler.get_tensor_data("a2", &data).unwrap();
    assert_relative_eq!(a[0], T::zero());
    assert_relative_eq!(a2[0], T::zero());
    // set the inputs and u0
    let inputs = vec![T::one()];
    compiler.set_inputs(&inputs, data.as_mut_slice(), 0);
    let mut u0 = vec![T::zero()];
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    // now a and a2 should be set
    let a = compiler.get_tensor_data("in", &data).unwrap();
    let a2 = compiler.get_tensor_data("a2", &data).unwrap();
    assert_relative_eq!(a[0], T::one());
    assert_relative_eq!(a2[0], T::one());
}

generate_tests!(test_frostt_sparse_import_constants);

#[allow(dead_code)]
fn test_frostt_sparse_import_constants<C: Backend<T>, T: Scalar + RelativeEq>() {
    let path = write_temp_tns(
        "compiler_sparse_import",
        "
        # intentionally out of order
        2 3 5.0
        1 1 2.0
        ",
    );
    let full_text = format!(
        "
        C_ij {{ (0:3, 0:3): read('{path}') }}
        zeros_i {{ (0:3): 0 }}
        u_i {{ 1, 2, 3 }}
        F_i {{ C_ij * u_j + zeros_i }}
        "
    );
    let model = parse_ds_string(&full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(&full_text)).unwrap();

    let c = compiler.get_constants_data("C").unwrap();
    assert_relative_eq!(c[0], T::from_f64(2.0).unwrap());
    assert_relative_eq!(c[1], T::from_f64(5.0).unwrap());

    let mut data = compiler.get_new_data();
    let mut u0 = vec![T::zero(); 3];
    let mut res = vec![T::zero(); 3];
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        res.as_mut_slice(),
    );
    assert_relative_eq!(res[0], T::from_f64(2.0).unwrap());
    assert_relative_eq!(res[1], T::from_f64(15.0).unwrap());
    assert_relative_eq!(res[2], T::zero());
}

generate_tests!(test_from_discrete_str_common);

#[allow(dead_code)]
fn test_from_discrete_str_common<C: Backend<T>, T: Scalar + RelativeEq>() {
    let text1 = "
    u { y = 1 }
    F { -y }
    out { y }
    ";
    let text2 = "
    p { 1 }
    u { p }
    F { -u }
    out { u }
    ";
    for text in [text2, text1] {
        let compiler = C::from_discrete_str(text, Default::default()).unwrap();
        let (n_states, n_inputs, n_outputs, _n_data, n_stop, has_mass, has_reset) =
            compiler.get_dims();
        assert_eq!(n_states, 1);
        assert_eq!(n_inputs, 0);
        assert_eq!(n_outputs, 1);
        assert_eq!(n_stop, 0);
        assert!(!has_mass);
        assert!(!has_reset);

        let mut u0 = vec![T::zero()];
        let mut res = vec![T::zero()];
        let mut data = compiler.get_new_data();
        compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
        assert_relative_eq!(u0.as_slice(), vec![T::one()].as_slice());
        compiler.rhs(
            T::zero(),
            u0.as_slice(),
            data.as_mut_slice(),
            res.as_mut_slice(),
        );
        assert_relative_eq!(res.as_slice(), vec![-T::one()].as_slice());
    }
}

generate_tests!(test_stop);
generate_tests!(test_stop_gradients);
generate_tests!(test_reset);
generate_tests!(test_reset_gradients);
generate_tests!(test_reset_without_reset_tensor_is_noop);
generate_tests!(test_interp1d_autodiff_input_uniform);
generate_tests!(test_interp1d_autodiff_input_nonuniform);
generate_tests!(test_interp1d_autodiff_state);
generate_tests!(test_interp1d_autodiff_segments);
generate_tests!(test_interp1d_debug);
generate_tests!(test_interp1d_tensor_named_constants);

#[allow(clippy::too_many_arguments)]
fn run_interp1d_autodiff<C: Backend<T>, T: Scalar + RelativeEq>(
    model_text: &str,
    input_val: f64,
    u0_val: f64,
    forward_val: f64,
    gradient_val: f64,
    u0_grad_val: f64,
    check_forward_grad: bool,
    check_reverse: bool,
) {
    let model = parse_ds_string(model_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler = C::from_discrete_model(
        &discrete_model,
        CompilerOptions {
            mode: CompilerMode::SingleThreaded,
            debug: false,
            constants_use_jit: true,
            second_order: false,
        },
        None,
    )
    .unwrap();

    let n_states = compiler.number_of_states();
    let n_inputs = compiler.number_of_parameters();
    let mut u0 = vec![T::from_f64(u0_val).unwrap(); n_states];
    let mut res = vec![T::zero(); n_states];
    let inputs = vec![T::from_f64(input_val).unwrap(); n_inputs];
    let mut data = compiler.get_new_data();
    compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        res.as_mut_slice(),
    );

    let r_val = compiler.get_tensor_data("r", data.as_slice()).unwrap();
    assert_relative_eq!(r_val[0], T::from_f64(forward_val).unwrap());

    if check_forward_grad {
        let mut ddata = compiler.get_new_data();
        let dinputs = vec![T::one(); n_inputs];
        compiler.set_inputs_grad(
            inputs.as_slice(),
            dinputs.as_slice(),
            data.as_slice(),
            ddata.as_mut_slice(),
            0,
        );
        let du0 = vec![T::from_f64(u0_grad_val).unwrap(); n_states];
        let mut du0_zero = vec![T::zero(); n_states];
        compiler.set_u0_grad(
            u0.as_mut_slice(),
            du0_zero.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
        );
        let mut dres = vec![T::zero(); n_states];
        compiler.rhs_grad(
            T::zero(),
            u0.as_slice(),
            du0.as_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            res.as_slice(),
            dres.as_mut_slice(),
        );
        let r_fwd = compiler.get_tensor_data("r", ddata.as_slice()).unwrap();
        assert_relative_eq!(r_fwd[0], T::from_f64(gradient_val).unwrap());
    }

    if compiler.supports_reverse_autodiff() && check_reverse {
        let mut ddata = compiler.get_new_data();
        let dtensor = compiler
            .get_tensor_data_mut("r", ddata.as_mut_slice())
            .unwrap();
        dtensor[0] = T::one();
        let mut du0_rev = vec![T::zero(); n_states];
        let mut dres_rev = vec![T::zero(); n_states];
        let out = vec![T::zero()];
        let mut dout_rev = vec![T::zero()];
        compiler.calc_out_rgrad(
            T::zero(),
            u0.as_slice(),
            du0_rev.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            out.as_slice(),
            dout_rev.as_mut_slice(),
        );
        compiler.rhs_rgrad(
            T::zero(),
            u0.as_slice(),
            du0_rev.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            res.as_slice(),
            dres_rev.as_mut_slice(),
        );
        compiler.set_u0_rgrad(
            u0.as_mut_slice(),
            du0_rev.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
        );
        let mut dinputs_rev = vec![T::zero(); n_inputs];
        compiler.get_inputs(dinputs_rev.as_mut_slice(), ddata.as_slice());
        assert_relative_eq!(dinputs_rev[0], T::from_f64(gradient_val).unwrap());
    }
}

#[allow(dead_code)]
fn test_interp1d_autodiff_input_uniform<C: Backend<T>, T: Scalar + RelativeEq>() {
    run_interp1d_autodiff::<C, T>(
        "
            in { p = 5 }
            xs_i { 0.0, 10.0, 20.0 }
            ys_i { 1.0,  5.0, 15.0 }
            u_i { z = 1 }
            F_i { z }
            out { z }
            r { interp1d(xs_i, ys_i, p) }
        ",
        5.0,
        0.0,
        3.0,
        0.4,
        0.0,
        true,
        true,
    );
}

#[allow(dead_code)]
fn test_interp1d_autodiff_input_nonuniform<C: Backend<T>, T: Scalar + RelativeEq>() {
    run_interp1d_autodiff::<C, T>(
        "
            in { p = 7 }
            xs_i { 0.0, 3.0, 10.0, 20.0 }
            ys_i { 0.0, 6.0, 20.0, 40.0 }
            u_i { z = 1 }
            F_i { z }
            out { z }
            r { interp1d(xs_i, ys_i, p) }
        ",
        7.0,
        0.0,
        14.0,
        2.0,
        0.0,
        true,
        true,
    );
}

/// A tensor with the name `constants` does not hide the constants of the model
#[allow(dead_code)]
fn test_interp1d_tensor_named_constants<C: Backend<T>, T: Scalar + RelativeEq>() {
    run_interp1d_autodiff::<C, T>(
        "
            in { p = 7 }
            xs_i { 0.0, 3.0, 10.0, 20.0 }
            constants { 2 }
            ys_i { 0.0, 6.0, 20.0, 40.0 }
            u_i { z = 1 }
            F_i { constants * z }
            out { z }
            r { interp1d(xs_i, ys_i, p) }
        ",
        7.0,
        0.0,
        14.0,
        2.0,
        0.0,
        true,
        true,
    );
}

/// The helper functions of interp1d must have debug info if the model has
#[allow(dead_code)]
fn test_interp1d_debug<C: Backend<T>, T: Scalar + RelativeEq>() {
    let text = "
        xs_i { 0.0, 3.0, 20.0 }
        u { y = 1 }
        F { interp1d(xs_i, xs_i, y) }
    ";
    let model = parse_ds_string(text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let options = CompilerOptions {
        debug: true,
        ..Default::default()
    };
    C::from_discrete_model(&discrete_model, options, Some(text)).unwrap();
}

#[allow(dead_code)]
fn test_interp1d_autodiff_state<C: Backend<T>, T: Scalar + RelativeEq>() {
    run_interp1d_autodiff::<C, T>(
        "
            xs_i { 0.0, 10.0, 20.0 }
            ys_i { 1.0,  5.0, 15.0 }
            u { z = 5 }
            r { interp1d(xs_i, ys_i, z) }
            F { r }
            out { z }
        ",
        1.0,
        5.0,
        3.0,
        0.4,
        1.0,
        true,
        false,
    );
}

/// The derivative with respect to the query, in each segment and out of range
#[allow(dead_code)]
fn test_interp1d_autodiff_segments<C: Backend<T>, T: Scalar + RelativeEq>() {
    for (xs, p, value, gradient) in [
        ("0.0, 10.0, 20.0", 15.0, 10.0, 1.0),
        ("0.0, 10.0, 20.0", 100.0, 15.0, 0.0),
        ("0.0, 10.0, 20.0", -5.0, 1.0, 0.0),
        ("0.0, 10.0, 30.0", 20.0, 10.0, 0.5),
        ("0.0, 10.0, 30.0", 100.0, 15.0, 0.0),
        ("0.0, 10.0, 30.0", -5.0, 1.0, 0.0),
    ] {
        let text = format!(
            "
            in {{ p = 5 }}
            xs_i {{ {xs} }}
            ys_i {{ 1.0,  5.0, 15.0 }}
            u_i {{ z = 1 }}
            F_i {{ z }}
            out {{ z }}
            r {{ interp1d(xs_i, ys_i, p) }}
            "
        );
        run_interp1d_autodiff::<C, T>(&text, p, 0.0, value, gradient, 0.0, true, true);
    }
}

#[allow(dead_code)]
fn test_stop<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    u_i {
        y = 1,
    }
    dudt_i {
        dydt = 0,
    }
    M_i {
        dydt,
    }
    F_i {
        y * (1 - y),
    }
    stop_i {
        y - 0.5,
    }
    out {
        y,
    }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
    let mut u0 = vec![T::one()];
    let mut res = vec![T::zero()];
    let mut stop = vec![T::zero()];
    let mut data = compiler.get_new_data();
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        res.as_mut_slice(),
    );
    compiler.calc_stop(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        stop.as_mut_slice(),
    );
    assert_relative_eq!(stop[0], T::from_f64(0.5).unwrap());
    assert_eq!(stop.len(), 1);
}

#[allow(dead_code)]
fn test_stop_gradients<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    in {
        a = 1,
    }
    u_i {
        y = a,
        z = 2,
    }
    F_i {
        y,
        z,
    }
    stop_i {
        2 * y + a,
        z + a,
    }
    out_i {
        y,
        z,
    }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let mut data = compiler.get_new_data();
    let inputs = vec![T::from_f64(3.0).unwrap()];
    compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);

    let mut yy = vec![T::zero(), T::zero()];
    compiler.set_u0(yy.as_mut_slice(), data.as_mut_slice());

    let mut stop = vec![T::zero(), T::zero()];
    compiler.calc_stop(
        T::zero(),
        yy.as_slice(),
        data.as_mut_slice(),
        stop.as_mut_slice(),
    );
    assert_relative_eq!(stop[0], T::from_f64(9.0).unwrap());
    assert_relative_eq!(stop[1], T::from_f64(5.0).unwrap());

    let mut ddata = compiler.get_new_data();
    let dinputs = vec![T::one()];
    compiler.set_inputs_grad(
        inputs.as_slice(),
        dinputs.as_slice(),
        data.as_slice(),
        ddata.as_mut_slice(),
        0,
    );
    let dyy = vec![T::one(), T::zero()];
    let mut dstop = vec![T::zero(), T::zero()];
    compiler.calc_stop_grad(
        T::zero(),
        yy.as_slice(),
        dyy.as_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
        stop.as_slice(),
        dstop.as_mut_slice(),
    );
    assert_relative_eq!(dstop[0], T::from_f64(3.0).unwrap());
    assert_relative_eq!(dstop[1], T::from_f64(1.0).unwrap());

    if compiler.supports_reverse_autodiff() {
        let mut dyy_rev = vec![T::zero(), T::zero()];
        let mut ddata_rev = compiler.get_new_data();
        let mut dstop_rev = vec![T::one(), T::one()];
        compiler.calc_stop_rgrad(
            T::zero(),
            yy.as_slice(),
            dyy_rev.as_mut_slice(),
            data.as_mut_slice(),
            ddata_rev.as_mut_slice(),
            stop.as_slice(),
            dstop_rev.as_mut_slice(),
        );
        assert_relative_eq!(dyy_rev[0], T::from_f64(2.0).unwrap());
        assert_relative_eq!(dyy_rev[1], T::one());

        let mut dinputs_rev = vec![T::zero(); inputs.len()];
        compiler.set_inputs_rgrad(
            inputs.as_slice(),
            dinputs_rev.as_mut_slice(),
            data.as_slice(),
            ddata_rev.as_mut_slice(),
            0,
        );
        assert_relative_eq!(dinputs_rev[0], T::from_f64(2.0).unwrap());

        let mut ddata_s = compiler.get_new_data();
        let dinputs_s = vec![T::one(); inputs.len()];
        compiler.set_inputs(dinputs_s.as_slice(), ddata_s.as_mut_slice(), 0);
        let mut dstop_s = vec![T::zero(), T::zero()];
        compiler.calc_stop_sgrad(
            T::zero(),
            yy.as_slice(),
            data.as_mut_slice(),
            ddata_s.as_mut_slice(),
            stop.as_slice(),
            dstop_s.as_mut_slice(),
        );
        assert_relative_eq!(dstop_s[0], T::one());
        assert_relative_eq!(dstop_s[1], T::one());

        let mut ddata_sr = compiler.get_new_data();
        let mut dstop_sr = vec![T::one(), T::one()];
        compiler.calc_stop_srgrad(
            T::zero(),
            yy.as_slice(),
            data.as_mut_slice(),
            ddata_sr.as_mut_slice(),
            stop.as_slice(),
            dstop_sr.as_mut_slice(),
        );

        let mut dinputs_sr = vec![T::zero(); inputs.len()];
        compiler.set_inputs_rgrad(
            inputs.as_slice(),
            dinputs_sr.as_mut_slice(),
            data.as_slice(),
            ddata_sr.as_mut_slice(),
            0,
        );
        assert_relative_eq!(dinputs_sr[0], T::from_f64(2.0).unwrap());
    }
}

#[allow(dead_code)]
fn test_reset<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    u_i {
        y = 1,
        z = 2,
    }
    dudt_i {
        dydt = 0,
        dzdt = 0,
    }
    M_i {
        dydt,
        dzdt,
    }
    F_i {
        y,
        z,
    }
    reset_i {
        2 * y,
        z + 10,
    }
    stop_i {
        y - 0.5,
    }
    out_i {
        y,
        z,
    }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let (_n_states, _n_inputs, _n_outputs, _n_data, _n_stop, _has_mass, has_reset) =
        compiler.get_dims();
    assert!(has_reset);

    let mut u0 = vec![T::zero(), T::zero()];
    let mut reset = vec![T::zero(), T::zero()];
    let mut data = compiler.get_new_data();
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.reset(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        reset.as_mut_slice(),
    );

    assert_relative_eq!(u0[0], T::from_f64(1.0).unwrap());
    assert_relative_eq!(u0[1], T::from_f64(2.0).unwrap());
    assert_relative_eq!(reset[0], T::from_f64(2.0).unwrap());
    assert_relative_eq!(reset[1], T::from_f64(12.0).unwrap());
    assert_eq!(reset.len(), 2);
}

#[allow(dead_code)]
fn test_reset_gradients<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    in {
        a = 1,
    }
    u_i {
        y = a,
        z = 2,
    }
    F_i {
        y,
        z,
    }
    reset_i {
        2 * y + a,
        z + a,
    }
    stop_i {
        y - 0.5,
        z - 1,
    }
    out_i {
        y,
        z,
    }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let mut data = compiler.get_new_data();
    let inputs = vec![T::from_f64(3.0).unwrap()];
    compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);

    let mut yy = vec![T::zero(), T::zero()];
    compiler.set_u0(yy.as_mut_slice(), data.as_mut_slice());

    let mut reset = vec![T::zero(), T::zero()];
    compiler.reset(
        T::zero(),
        yy.as_slice(),
        data.as_mut_slice(),
        reset.as_mut_slice(),
    );
    assert_relative_eq!(reset[0], T::from_f64(9.0).unwrap());
    assert_relative_eq!(reset[1], T::from_f64(5.0).unwrap());

    let mut ddata = compiler.get_new_data();
    let dinputs = vec![T::one()];
    compiler.set_inputs_grad(
        inputs.as_slice(),
        dinputs.as_slice(),
        data.as_slice(),
        ddata.as_mut_slice(),
        0,
    );
    let dyy = vec![T::one(), T::zero()];
    let mut dreset = vec![T::zero(), T::zero()];
    compiler.reset_grad(
        T::zero(),
        yy.as_slice(),
        dyy.as_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
        reset.as_slice(),
        dreset.as_mut_slice(),
    );
    assert_relative_eq!(dreset[0], T::from_f64(3.0).unwrap());
    assert_relative_eq!(dreset[1], T::from_f64(1.0).unwrap());

    if compiler.supports_reverse_autodiff() {
        let mut dyy_rev = vec![T::zero(), T::zero()];
        let mut ddata_rev = compiler.get_new_data();
        let mut dreset_rev = vec![T::one(), T::one()];
        compiler.reset_rgrad(
            T::zero(),
            yy.as_slice(),
            dyy_rev.as_mut_slice(),
            data.as_mut_slice(),
            ddata_rev.as_mut_slice(),
            reset.as_slice(),
            dreset_rev.as_mut_slice(),
        );
        assert_relative_eq!(dyy_rev[0], T::from_f64(2.0).unwrap());
        assert_relative_eq!(dyy_rev[1], T::one());

        let mut dinputs_rev = vec![T::zero(); inputs.len()];
        compiler.set_inputs_rgrad(
            inputs.as_slice(),
            dinputs_rev.as_mut_slice(),
            data.as_slice(),
            ddata_rev.as_mut_slice(),
            0,
        );
        assert_relative_eq!(dinputs_rev[0], T::from_f64(2.0).unwrap());

        let mut ddata_s = compiler.get_new_data();
        let dinputs_s = vec![T::one(); inputs.len()];
        compiler.set_inputs(dinputs_s.as_slice(), ddata_s.as_mut_slice(), 0);
        let mut dreset_s = vec![T::zero(), T::zero()];
        compiler.reset_sgrad(
            T::zero(),
            yy.as_slice(),
            data.as_mut_slice(),
            ddata_s.as_mut_slice(),
            reset.as_slice(),
            dreset_s.as_mut_slice(),
        );
        assert_relative_eq!(dreset_s[0], T::one());
        assert_relative_eq!(dreset_s[1], T::one());

        let mut ddata_sr = compiler.get_new_data();
        let mut dreset_sr = vec![T::one(), T::one()];
        compiler.reset_srgrad(
            T::zero(),
            yy.as_slice(),
            data.as_mut_slice(),
            ddata_sr.as_mut_slice(),
            reset.as_slice(),
            dreset_sr.as_mut_slice(),
        );

        let mut dinputs_sr = vec![T::zero(); inputs.len()];
        compiler.set_inputs_rgrad(
            inputs.as_slice(),
            dinputs_sr.as_mut_slice(),
            data.as_slice(),
            ddata_sr.as_mut_slice(),
            0,
        );
        assert_relative_eq!(dinputs_sr[0], T::from_f64(2.0).unwrap());
    }
}

#[allow(dead_code)]
fn test_reset_without_reset_tensor_is_noop<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    u_i {
        y = 1,
    }
    F_i {
        y,
    }
    out_i {
        y,
    }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let mut u0 = vec![T::zero()];
    let mut reset: Vec<T> = vec![];
    let mut data = compiler.get_new_data();
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());

    compiler.reset(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        reset.as_mut_slice(),
    );
    assert_eq!(reset.len(), 0);
}

generate_tests!(test_out_depends_on_internal_tensor);

generate_tests!(test_model_index_n_depends_on_model_index);
generate_tests!(test_model_index_n_dynamic_index_grad);
generate_tests!(test_model_index_n_dynamic_range_width_const);

#[allow(dead_code)]
fn test_model_index_n_depends_on_model_index<C: Backend<T>, T: Scalar + RelativeEq>() {
    // RED test for issue #112:
    // - `N` is a reserved model index
    // - `%` is supported in expressions
    // - tensor indexing can use expression indices, e.g. amp_i[N % 2]
    //
    // Expected behavior once implemented:
    // - N is taken from model_index.
    // - model_index = 0 => N % 2 = 0
    // - model_index = 1 => N % 2 = 1
    let full_text = "
    amp_i { 0, 10 }
    dur_i { 10, 5 }
    u_i { x = 1, tclock = 0 }
    F_i { amp_i[N % 2] - x, 1 }
    stop_i { dur_i[N % 2] - tclock }
    out_i { x, tclock }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let mut u0 = vec![T::zero(); 2];
    let mut rr0 = vec![T::zero(); 2];
    let mut rr1 = vec![T::zero(); 2];
    let mut stop0 = vec![T::zero(); 1];
    let mut stop1 = vec![T::zero(); 1];
    let mut data = compiler.get_new_data();

    compiler.set_inputs(&[], data.as_mut_slice(), 0);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        rr0.as_mut_slice(),
    );
    compiler.calc_stop(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        stop0.as_mut_slice(),
    );

    compiler.set_inputs(&[], data.as_mut_slice(), 1);
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        rr1.as_mut_slice(),
    );
    compiler.calc_stop(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        stop1.as_mut_slice(),
    );

    assert_relative_eq!(u0[0], T::from_f64(1.0).unwrap());
    assert_relative_eq!(u0[1], T::from_f64(0.0).unwrap());

    assert_relative_eq!(rr0[0], T::from_f64(-1.0).unwrap());
    assert_relative_eq!(rr0[1], T::from_f64(1.0).unwrap());
    assert_relative_eq!(stop0[0], T::from_f64(10.0).unwrap());

    assert_relative_eq!(rr1[0], T::from_f64(9.0).unwrap());
    assert_relative_eq!(rr1[1], T::from_f64(1.0).unwrap());
    assert_relative_eq!(stop1[0], T::from_f64(5.0).unwrap());

    assert_ne!(rr0[0], rr1[0]);
    assert_ne!(stop0[0], stop1[0]);
}

#[allow(dead_code)]
fn test_model_index_n_dynamic_index_grad<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    u_i { y = 3, z = 5 }
    F_i { u_i[N % 2], 0 }
    out_i { y, z }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let mut u0 = vec![T::zero(); 2];
    let mut rr0 = vec![T::zero(); 2];
    let mut rr1 = vec![T::zero(); 2];
    let mut drr0 = vec![T::zero(); 2];
    let mut drr1 = vec![T::zero(); 2];
    let mut data = compiler.get_new_data();
    let mut ddata0 = compiler.get_new_data();
    let mut ddata1 = compiler.get_new_data();

    compiler.set_inputs(&[], data.as_mut_slice(), 0);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        rr0.as_mut_slice(),
    );
    compiler.set_inputs(&[], data.as_mut_slice(), 1);
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        rr1.as_mut_slice(),
    );

    assert_relative_eq!(rr0[0], T::from_f64(3.0).unwrap());
    assert_relative_eq!(rr1[0], T::from_f64(5.0).unwrap());

    let dyy0 = vec![T::one(), T::zero()];
    let dyy1 = vec![T::zero(), T::one()];
    compiler.set_inputs(&[], data.as_mut_slice(), 0);
    compiler.rhs_grad(
        T::zero(),
        u0.as_slice(),
        dyy0.as_slice(),
        data.as_mut_slice(),
        ddata0.as_mut_slice(),
        rr0.as_slice(),
        drr0.as_mut_slice(),
    );
    compiler.set_inputs(&[], data.as_mut_slice(), 1);
    compiler.rhs_grad(
        T::zero(),
        u0.as_slice(),
        dyy1.as_slice(),
        data.as_mut_slice(),
        ddata1.as_mut_slice(),
        rr1.as_slice(),
        drr1.as_mut_slice(),
    );

    assert_relative_eq!(drr0[0], T::one());
    assert_relative_eq!(drr0[1], T::zero());
    assert_relative_eq!(drr1[0], T::one());
    assert_relative_eq!(drr1[1], T::zero());
}

#[allow(dead_code)]
fn test_model_index_n_dynamic_range_width_const<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    amp_i { 0, 10, 20 }
    u_i { x = 1, y = 1 }
    F_i { amp_i[N:N+2] - u_i }
    out_i { x, y }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let mut u0 = vec![T::zero(); 2];
    let mut rr0 = vec![T::zero(); 2];
    let mut rr1 = vec![T::zero(); 2];
    let mut data = compiler.get_new_data();

    compiler.set_inputs(&[], data.as_mut_slice(), 0);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        rr0.as_mut_slice(),
    );
    compiler.set_inputs(&[], data.as_mut_slice(), 1);
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        rr1.as_mut_slice(),
    );

    assert_relative_eq!(rr0[0], T::from_f64(-1.0).unwrap());
    assert_relative_eq!(rr0[1], T::from_f64(9.0).unwrap());
    assert_relative_eq!(rr1[0], T::from_f64(9.0).unwrap());
    assert_relative_eq!(rr1[1], T::from_f64(19.0).unwrap());
}

generate_tests_f64!(test_model_indexed_scalar_tensor_does_not_panic);

#[allow(dead_code)]
fn test_model_indexed_scalar_tensor_does_not_panic<C: Backend<f64>>() {
    let full_text = "
    pace_i { 0, 10 }
    rate { pace_i[N % 2] }
    u { x = 1 }
    F { rate - x }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let rate_expr = model
        .tensors
        .iter()
        .find_map(|tensor| {
            let tensor = tensor.kind.as_array()?;
            if tensor.name() == "rate" {
                Some(
                    tensor.elmts()[0]
                        .kind
                        .as_tensor_elmt()
                        .unwrap()
                        .expr
                        .as_ref(),
                )
            } else {
                None
            }
        })
        .unwrap();
    assert!(rate_expr.get_dependents().contains("N"));

    let discrete_model = DiscreteModel::build("test_model_indexed_scalar_tensor", &model).unwrap();

    assert_eq!(
        discrete_model
            .constant_defns()
            .iter()
            .map(|tensor| tensor.name())
            .collect::<Vec<_>>(),
        ["pace"]
    );
    assert_eq!(
        discrete_model
            .input_dep_defns()
            .iter()
            .map(|tensor| tensor.name())
            .collect::<Vec<_>>(),
        ["rate"]
    );

    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let mut u0 = vec![0.0; 1];
    let mut rr0 = vec![0.0; 1];
    let mut rr1 = vec![0.0; 1];
    let mut data = compiler.get_new_data();

    compiler.set_inputs(&[], data.as_mut_slice(), 0);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(0.0, u0.as_slice(), data.as_mut_slice(), rr0.as_mut_slice());

    compiler.set_inputs(&[], data.as_mut_slice(), 1);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(0.0, u0.as_slice(), data.as_mut_slice(), rr1.as_mut_slice());

    assert_relative_eq!(u0.as_slice(), vec![1.0].as_slice());
    assert_relative_eq!(rr0.as_slice(), vec![-1.0].as_slice());
    assert_relative_eq!(rr1.as_slice(), vec![9.0].as_slice());
}

#[allow(dead_code)]
fn test_out_depends_on_internal_tensor<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    u_i { y = 1 }
    twoy_i { 2 * y }
    F_i { y * (1 - y), }
    out_i { twoy_i }
    stop_i { twoy_i - 0.5 }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
    let mut u0 = vec![T::one()];
    let mut data = compiler.get_new_data();
    // need this to set the constants
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    let mut out = vec![T::zero()];
    compiler.calc_out(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        out.as_mut_slice(),
    );
    assert_relative_eq!(out[0], T::from_f64(2.).unwrap());
    u0[0] = T::from_f64(2.).unwrap();
    compiler.calc_out(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        out.as_mut_slice(),
    );
    assert_relative_eq!(out[0], T::from_f64(4.).unwrap());
    let mut stop = vec![T::zero()];
    compiler.calc_stop(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        stop.as_mut_slice(),
    );
    assert_relative_eq!(stop[0], T::from_f64(3.5).unwrap());
    u0[0] = T::from_f64(0.5).unwrap();
    compiler.calc_stop(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        stop.as_mut_slice(),
    );
    assert_relative_eq!(stop[0], T::from_f64(0.5).unwrap());
}

generate_tests_f64!(test_vector_add_scalar);

#[allow(dead_code)]
fn test_vector_add_scalar<C: Backend<f64>>() {
    let n = 1;
    let u = vec![1.0; n];
    let full_text = format!(
        "
        u_i {{
            {} 
        }}
        F_i {{
            u_i + 1.0,
        }}
        out_i {{
            u_i 
        }}
        ",
        (0..n)
            .map(|i| format!("x{} = {},", i, u[i]))
            .collect::<Vec<_>>()
            .join("\n"),
    );
    let model = parse_ds_string(&full_text).unwrap();
    let name = "$name";
    let discrete_model = DiscreteModel::build(name, &model).unwrap();
    let _ = env_logger::builder().is_test(true).try_init();
    let _compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(&full_text)).unwrap();
}

#[allow(dead_code)]
fn tensor_test_common<C: Backend<T>, T: Scalar + RelativeEq + ToPrimitive>(
    discrete_model: &DiscreteModel,
    tensor_name: &str,
    mode: CompilerMode,
) -> Vec<Vec<f64>> {
    let jit_results = tensor_test_common_impl::<C, T>(discrete_model, tensor_name, mode, true);
    let precomputed_results =
        tensor_test_common_impl::<C, T>(discrete_model, tensor_name, mode, false);

    assert_eq!(jit_results.len(), precomputed_results.len());
    let constants_path_epsilon = if std::mem::size_of::<T>() == std::mem::size_of::<f32>() {
        1e-6
    } else {
        1e-12
    };
    for (jit_result, precomputed_result) in jit_results.iter().zip(precomputed_results.iter()) {
        assert_relative_eq!(
            jit_result.as_slice(),
            precomputed_result.as_slice(),
            epsilon = constants_path_epsilon
        );
    }

    jit_results
}

#[allow(dead_code)]
fn tensor_test_common_impl<C: Backend<T>, T: Scalar + RelativeEq + ToPrimitive>(
    discrete_model: &DiscreteModel,
    tensor_name: &str,
    mode: CompilerMode,
    constants_use_jit: bool,
) -> Vec<Vec<f64>> {
    let compiler = C::from_discrete_model(
        discrete_model,
        CompilerOptions {
            mode,
            debug: false,
            constants_use_jit,
            second_order: false,
        },
        None,
    )
    .unwrap();
    tensor_test_common_with_compiler(compiler, tensor_name)
        .into_iter()
        .map(|v| {
            v.into_iter()
                .map(|x: T| x.to_f64().unwrap())
                .collect::<Vec<f64>>()
        })
        .collect()
}

#[allow(dead_code)]
fn tensor_test_common_with_compiler<C: Backend<T>, T: Scalar + RelativeEq>(
    compiler: C,
    tensor_name: &str,
) -> Vec<Vec<T>> {
    let (n_states, n_inputs, n_outputs, _n_data, _n_stop, _has_mass, _has_reset) =
        compiler.get_dims();
    let mut u0 = vec![T::one(); n_states];
    let mut res = vec![T::zero(); n_states];
    let mut data = compiler.get_new_data();
    let mut results = Vec::new();
    let inputs = vec![T::one(); n_inputs];
    let mut out = vec![T::zero(); n_outputs];
    compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        res.as_mut_slice(),
    );
    compiler.calc_out(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        out.as_mut_slice(),
    );
    let (tensor_len, tensor_is_constant) =
        if let Some(tensor_data) = compiler.get_tensor_data(tensor_name, data.as_slice()) {
            results.push(tensor_data.to_vec());
            (tensor_data.len(), false)
        } else if let Some(tensor_data) = compiler.get_constants_data(tensor_name) {
            results.push(tensor_data.to_vec());
            (tensor_data.len(), true)
        } else {
            panic!(
                "{} is not a valid tensor name, tensors are {:?} and constants are {:?}",
                tensor_name,
                compiler.get_tensors(),
                compiler.get_constants()
            );
        };

    // forward mode
    let mut dinputs = vec![T::zero(); n_inputs];
    dinputs.fill(T::one());
    let mut ddata = compiler.get_new_data();
    let mut du0 = vec![T::zero(); n_states];
    let mut dres = vec![T::zero(); n_states];
    let mut dout = vec![T::zero(); n_outputs];
    compiler.set_inputs_grad(
        inputs.as_slice(),
        dinputs.as_slice(),
        data.as_slice(),
        ddata.as_mut_slice(),
        0,
    );
    compiler.set_u0_grad(
        u0.as_mut_slice(),
        du0.as_mut_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
    );
    compiler.rhs_grad(
        T::zero(),
        u0.as_slice(),
        du0.as_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
        res.as_mut_slice(),
        dres.as_mut_slice(),
    );
    compiler.calc_out_grad(
        T::zero(),
        u0.as_slice(),
        du0.as_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
        out.as_slice(),
        dout.as_mut_slice(),
    );
    if let Some(tensor_data) = compiler.get_tensor_data(tensor_name, ddata.as_slice()) {
        results.push(tensor_data.to_vec());
    } else {
        results.push(vec![T::zero(); tensor_len]);
    }
    // reverse-mode
    if compiler.supports_reverse_autodiff() && !tensor_is_constant {
        let mut ddata = compiler.get_new_data();
        let dtensor = compiler
            .get_tensor_data_mut(tensor_name, ddata.as_mut_slice())
            .unwrap();
        dtensor.fill(T::one());

        let mut du0 = vec![T::zero(); n_states];
        let mut dres = vec![T::zero(); n_states];
        let mut dinputs = vec![T::zero(); n_inputs];
        let mut dout = vec![T::zero(); n_outputs];

        // reverse pass (already done the forward pass)
        compiler.calc_out_rgrad(
            T::zero(),
            u0.as_slice(),
            du0.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            out.as_slice(),
            dout.as_mut_slice(),
        );
        compiler.rhs_rgrad(
            T::zero(),
            u0.as_slice(),
            du0.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            res.as_slice(),
            dres.as_mut_slice(),
        );
        compiler.set_u0_rgrad(
            u0.as_mut_slice(),
            du0.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
        );
        compiler.get_inputs(dinputs.as_mut_slice(), ddata.as_slice());
        results.push(dinputs.to_vec());

        // forward mode sens (rhs)
        let mut ddata = compiler.get_new_data();
        let mut dres = vec![T::zero(); n_states];
        let dinputs = vec![T::one(); n_inputs];
        compiler.set_inputs(dinputs.as_slice(), ddata.as_mut_slice(), 0);
        compiler.rhs_sgrad(
            T::zero(),
            u0.as_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            res.as_slice(),
            dres.as_mut_slice(),
        );
        results.push(
            compiler
                .get_tensor_data(tensor_name, ddata.as_slice())
                .unwrap()
                .to_vec(),
        );

        // forward mode sens (calc_out)
        let mut ddata = compiler.get_new_data();
        let dinputs = vec![T::one(); n_inputs];
        compiler.set_inputs(dinputs.as_slice(), ddata.as_mut_slice(), 0);
        compiler.calc_out_sgrad(
            T::zero(),
            u0.as_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            out.as_slice(),
            dout.as_mut_slice(),
        );
        results.push(
            compiler
                .get_tensor_data(tensor_name, ddata.as_slice())
                .unwrap()
                .to_vec(),
        );

        // reverse mode sens (rhs)
        let mut ddata = compiler.get_new_data();
        let dtensor = compiler
            .get_tensor_data_mut(tensor_name, ddata.as_mut_slice())
            .unwrap();
        dtensor.fill(T::one());
        let mut dres = vec![T::zero(); n_states];
        let mut dinputs = vec![T::zero(); n_inputs];
        compiler.rhs_srgrad(
            T::zero(),
            u0.as_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            res.as_slice(),
            dres.as_mut_slice(),
        );
        compiler.set_inputs_rgrad(
            inputs.as_slice(),
            dinputs.as_mut_slice(),
            data.as_slice(),
            ddata.as_mut_slice(),
            0,
        );
        results.push(dinputs.to_vec());

        // reverse mode sens (calc_out)
        let mut ddata = compiler.get_new_data();
        let dtensor = compiler
            .get_tensor_data_mut(tensor_name, ddata.as_mut_slice())
            .unwrap();
        dtensor.fill(T::one());
        let mut dinputs = vec![T::zero(); n_inputs];
        compiler.calc_out_srgrad(
            T::zero(),
            u0.as_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            out.as_slice(),
            dout.as_mut_slice(),
        );
        compiler.set_inputs_rgrad(
            inputs.as_slice(),
            dinputs.as_mut_slice(),
            data.as_slice(),
            ddata.as_mut_slice(),
            0,
        );
        results.push(dinputs.to_vec());
    } else {
        results.push(vec![T::zero(); n_inputs]);
        results.push(vec![T::zero(); tensor_len]);
        results.push(vec![T::zero(); tensor_len]);
        results.push(vec![T::zero(); n_inputs]);
        results.push(vec![T::zero(); n_inputs]);
    }
    results
}

macro_rules! tensor_test {
    ($($name:ident: $text:literal expect $tensor_name:literal $expected_value:expr,)*) => {
        paste! {
            tensor_test_typed! {
                $([<$name _f64>] : $text expect $tensor_name $expected_value ; f64,)*
                $([<$name _f32>] : $text expect $tensor_name $expected_value ; f32,)*
            }
        }
    }
}

macro_rules! tensor_test_typed {
    ($($name:ident: $text:literal expect $tensor_name:literal $expected_value:expr ; $scalar_type:ty ,)*) => {
    $(
        #[test]
        fn $name() {
            let full_text = format!("
                {}
                u_i {{
                    y = 1,
                }}
                F_i {{
                    y,
                }}
                out_i {{
                    y,
                }}
            ", $text);

            let model = parse_ds_string(full_text.as_str()).unwrap();
            #[allow(unused_variables)]
            let discrete_model = match DiscreteModel::build("$name", &model) {
                Ok(model) => model,
                Err(e) => {
                    panic!("{}", e.as_error_message(full_text.as_str()));
                }
            };

            #[cfg(feature = "llvm")]
            {
                let results = tensor_test_common::<Llvm<$scalar_type>, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
            }

            #[cfg(all(feature = "cuda", feature = "llvm"))]
            {
                let results = tensor_test_common::<Cuda<$scalar_type>, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                let results = tensor_test_common::<Cuda<$scalar_type>, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
            }

            #[cfg(feature = "cranelift")]
            {
                let results = tensor_test_common::<Cranelift<$scalar_type>, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
            }

            #[cfg(not(feature = "cranelift"))]
            {
                let model = parse_ds_string(full_text.as_str()).unwrap();
                match DiscreteModel::build("$name", &model) {
                    Ok(model) => model,
                    Err(e) => {
                        panic!("{}", e.as_error_message(full_text.as_str()));
                    }
                };
            }

            #[cfg(feature = "rayon")]
            {
                #[cfg(feature = "cranelift")]
                {
                    let results = tensor_test_common::<Cranelift<$scalar_type>, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                }

                #[cfg(feature = "llvm")]
                {
                    let results = tensor_test_common::<Llvm<$scalar_type>, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                }
            }
        }
    )*
    }
}

#[cfg(not(any(feature = "inkwell-191", feature = "inkwell-181")))]
tensor_test! {
    indexing2: "a_i { 0.0, 1.0, 2.0, 3.0 } r_i { a_i[1:3] }" expect "r" vec![1.0, 2.0],
    indexing3: "a_i { 0.0, 1.0, 2.0, 3.0 } r_i { a_i[1..3] }" expect "r" vec![1.0, 2.0],
    indexing_mat_mul: "a_ij { (0:2, 0:2): 1.0 } b_j { 1, 2, 3 } r_i { a_ij * b_j[1:3] }" expect "r" vec![5.0, 5.0],
}
tensor_test_typed! {
    arccosh_function_f64: "r { arccosh(2) }" expect "r" vec![f64::acosh(2.0)] ; f64,
    arcosh_function_f32: "r { arccosh(2) }" expect "r" vec![f32::acosh(2.0_f32).into()] ; f32,
    exp_function_f64: "r { exp(2) }" expect "r" vec![f64::exp(2.0)] ; f64,
    exp_function_f32: "r { exp(2) }" expect "r" vec![f32::exp(2.0_f32).into()] ; f32,
    pow_function_f64: "r { pow(4.3245, 0.5) }" expect "r" vec![f64::powf(4.3245, 0.5)] ; f64,
    pow_function_f32: "r { pow(4.3245, 0.5) }" expect "r" vec![f32::powf(4.3245_f32, 0.5).into()] ; f32,
    tan_function_f64: "r { tan(0.234) }" expect "r" vec![f64::tan(0.234)] ; f64,
    arcsinh_function_f64: "r { arcsinh(0.5) }" expect "r" vec![f64::asinh(0.5)] ; f64,
    // todo: why does this fail?
    //arcsinh_function_f32: "r { arcsinh(0.5) }" expect "r" vec![f32::asinh(0.5_f32).into()] ; f32,
    tanh_function_f64: "r { tanh(0.5) }" expect "r" vec![f64::tanh(0.5)] ; f64,
    // todo: why does this fail?
    //tanh_function_f32: "r { tanh(0.5) }" expect "r" vec![f32::tanh(0.5_f32).into()] ; f32,
    sinh_function_f64: "r { sinh(0.5) }" expect "r" vec![f64::sinh(0.5)] ; f64,
    sinh_function_f32: "r { sinh(0.5) }" expect "r" vec![f32::sinh(0.5_f32).into()] ; f32,
    cosh_function_f64: "r { cosh(0.5) }" expect "r" vec![f64::cosh(0.5)] ; f64,
    cosh_function_f32: "r { cosh(0.5) }" expect "r" vec![f32::cosh(0.5_f32).into()] ; f32,
    exp_function_time: "r { exp(t) }" expect "r" vec![f64::exp(0.0)] ; f64,
    exp_function_time_f32: "r { exp(t) }" expect "r" vec![f32::exp(0.0_f32).into()] ; f32,
    sigmoid_function_f64: "r { sigmoid(0.1) }" expect "r" vec![1.0 / (1.0 + f64::exp(-0.1))] ; f64,
    sigmoid_function_f32: "r { sigmoid(0.1) }" expect "r" vec![ (1.0_f32 / (1.0_f32 + f32::exp(-0.1_f32))).into()] ; f32,
    expression: "r_i {2 + 3, 3 * 2, arcsinh(1.2 + 1.0 / max(1.2, 1.0) * 2.0 + tanh(2.0))}" expect "r" vec![5., 6., f64::asinh(1.2 + 1.0 / f64::max(1.2, 1.0) * 2.0 + f64::tanh(2.0))] ; f64,
    pybamm_expression: "
    constant0_i { (0:19): 0.0, (19:20): 0.0006810238128045524,}
    constant1_i { (0:19): 0.0, (19:20): -0.0011634665332403958,}
    constant2_ij { (0,18): -25608.96286546366, (0,19): 76826.88859639116,}
    constant3_ij {(0,18): -0.4999999999999983, (0,19): 1.4999999999999984,}
    constant4_ij {(0,18): -0.4999999999999983, (0,19): 1.4999999999999982,}
    constant7_ij { (0,18): -12491.630996921805, (0,19): 37474.892990765504,}
    xaveragednegativeparticleconcentrationmolm3_i { 0.245049, 0.244694, 0.243985, 0.242921, 0.241503, 0.239730, 0.237603, 0.235121, 0.232284, 0.229093, 0.225547, 0.221647, 0.217392, 0.212783, 0.207819, 0.202500, 0.196827, 0.190799, 0.184417, 0.177680, }
    xaveragedpositiveparticleconcentrationmolm3_i { 0.939986, 0.940066, 0.940228, 0.940471, 0.940795, 0.941200, 0.941685, 0.942252, 0.942899, 0.943628, 0.944437, 0.945328, 0.946299, 0.947351, 0.948485, 0.949699, 0.950994, 0.952370, 0.953827, 0.955365, }
    varying2_i {(constant2_ij * xaveragedpositiveparticleconcentrationmolm3_j),}
    varying3_i {(constant4_ij * xaveragedpositiveparticleconcentrationmolm3_j),}
    varying4_i {(constant7_ij * xaveragednegativeparticleconcentrationmolm3_j),}
    varying5_i {(constant3_ij * xaveragednegativeparticleconcentrationmolm3_j),}
    r_i {(((0.05138515824298745 * arcsinh((-0.7999999999999998 / ((1.8973665961010275e-05 * pow(max(min(varying2_i, 51217.92521874824), 0.000512179257309275), 0.5)) * pow((51217.9257309275 - max(min(varying2_i, 51217.92521874824), 0.000512179257309275)), 0.5))))) + (((((((2.16216 + (0.07645 * tanh((30.834 - (57.858397200000006 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (2.1581 * tanh((52.294 - (53.412228 * max(min(varying3_i, 0.9999999999), 1e-10)))))) - (0.14169 * tanh((11.0923 - (21.0852666 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (0.2051 * tanh((1.4684 - (5.829105600000001 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (0.2531 * tanh((4.291641337386018 - (8.069908814589667 * max(min(varying3_i, 0.9999999999), 1e-10)))))) - (0.02167 * tanh((-87.5 + (177.0 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (1e-06 * ((1.0 / max(min(varying3_i, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + max(min(varying3_i, 0.9999999999), 1e-10))))))) - ((0.05138515824298745 * arcsinh((0.6666666666666666 / ((0.0006324555320336759 * pow(max(min(varying4_i, 24983.261744011077), 0.000249832619938437), 0.5)) * pow((24983.2619938437 - max(min(varying4_i, 24983.261744011077), 0.000249832619938437)), 0.5))))) + ((((((((((0.194 + (1.5 * exp((-120.0 * max(min(varying5_i, 0.9999999999), 1e-10))))) + (0.0351 * tanh((-3.44578313253012 + (12.048192771084336 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.0045 * tanh((-7.1344537815126055 + (8.403361344537815 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.035 * tanh((-18.466 + (20.0 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.0147 * tanh((-14.705882352941176 + (29.41176470588235 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.102 * tanh((-1.3661971830985917 + (7.042253521126761 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.022 * tanh((-54.8780487804878 + (60.975609756097555 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.011 * tanh((-5.486725663716814 + (44.24778761061947 * max(min(varying5_i, 0.9999999999), 1e-10)))))) + (0.0155 * tanh((-3.6206896551724133 + (34.48275862068965 * max(min(varying5_i, 0.9999999999), 1e-10)))))) + (1e-06 * ((1.0 / max(min(varying5_i, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + max(min(varying5_i, 0.9999999999), 1e-10)))))))),}
    " expect "r" vec![3.191533267340602] ; f64,
    pybamm_subexpression: "
        constant2_ij { (0,18): -25608.96286546366, (0,19): 76826.88859639116,}
        st_i { (0:20): xaveragednegativeparticleconcentrationmolm3 = 0.8000000000000016, (20:40): xaveragedpositiveparticleconcentrationmolm3 = 0.6000000000000001, }
        varying2_i {(constant2_ij * xaveragedpositiveparticleconcentrationmolm3_j),}
    " expect "varying2" vec![-25608.96286546366 * 0.6000000000000001 + 76826.88859639116 * 0.6000000000000001] ; f64,
    pybamm_subexpression2: "
        constant4_ij {(0,18): -0.4999999999999983, (0,19): 1.4999999999999982,}
        st_i { (0:20): xaveragednegativeparticleconcentrationmolm3 = 0.8000000000000016, (20:40): xaveragedpositiveparticleconcentrationmolm3 = 0.6000000000000001, }
        varying3_i {(constant4_ij * xaveragedpositiveparticleconcentrationmolm3_j),}
    " expect "varying3" vec![-0.4999999999999983 * 0.6000000000000001 + 1.4999999999999982 * 0.6000000000000001] ; f64,
    pybamm_subexpression3: "
        constant7_ij { (0,18): -12491.630996921805, (0,19): 37474.892990765504,}
        st_i { (0:20): xaveragednegativeparticleconcentrationmolm3 = 0.8000000000000016, (20:40): xaveragedpositiveparticleconcentrationmolm3 = 0.6000000000000001, }
        varying4_i {(constant7_ij * xaveragednegativeparticleconcentrationmolm3_j),}
    " expect "varying4" vec![-12491.630996921805 * 0.8000000000000016 + 37474.892990765504 * 0.8000000000000016] ; f64,
    pybamm_subexpression4: "
        varying2_i {30730.7554386,}
        varying3_i {0.6,}
        varying4_i {19986.6095951,}
        varying5_i {0.8,}
        r_i {(((0.05138515824298745 * arcsinh((-0.7999999999999998 / ((1.8973665961010275e-05 * pow(max(min(varying2_i, 51217.92521874824), 0.000512179257309275), 0.5)) * pow((51217.9257309275 - max(min(varying2_i, 51217.92521874824), 0.000512179257309275)), 0.5))))) + (((((((2.16216 + (0.07645 * tanh((30.834 - (57.858397200000006 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (2.1581 * tanh((52.294 - (53.412228 * max(min(varying3_i, 0.9999999999), 1e-10)))))) - (0.14169 * tanh((11.0923 - (21.0852666 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (0.2051 * tanh((1.4684 - (5.829105600000001 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (0.2531 * tanh((4.291641337386018 - (8.069908814589667 * max(min(varying3_i, 0.9999999999), 1e-10)))))) - (0.02167 * tanh((-87.5 + (177.0 * max(min(varying3_i, 0.9999999999), 1e-10)))))) + (1e-06 * ((1.0 / max(min(varying3_i, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + max(min(varying3_i, 0.9999999999), 1e-10))))))) - ((0.05138515824298745 * arcsinh((0.6666666666666666 / ((0.0006324555320336759 * pow(max(min(varying4_i, 24983.261744011077), 0.000249832619938437), 0.5)) * pow((24983.2619938437 - max(min(varying4_i, 24983.261744011077), 0.000249832619938437)), 0.5))))) + ((((((((((0.194 + (1.5 * exp((-120.0 * max(min(varying5_i, 0.9999999999), 1e-10))))) + (0.0351 * tanh((-3.44578313253012 + (12.048192771084336 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.0045 * tanh((-7.1344537815126055 + (8.403361344537815 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.035 * tanh((-18.466 + (20.0 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.0147 * tanh((-14.705882352941176 + (29.41176470588235 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.102 * tanh((-1.3661971830985917 + (7.042253521126761 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.022 * tanh((-54.8780487804878 + (60.975609756097555 * max(min(varying5_i, 0.9999999999), 1e-10)))))) - (0.011 * tanh((-5.486725663716814 + (44.24778761061947 * max(min(varying5_i, 0.9999999999), 1e-10)))))) + (0.0155 * tanh((-3.6206896551724133 + (34.48275862068965 * max(min(varying5_i, 0.9999999999), 1e-10)))))) + (1e-06 * ((1.0 / max(min(varying5_i, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + max(min(varying5_i, 0.9999999999), 1e-10)))))))),}
    " expect "r" vec![(((0.05138515824298745 * f64::asinh(-0.7999999999999998 / ((1.897_366_596_101_027_5e-5 * f64::powf(f64::max(f64::min(30730.7554386, 51217.92521874824), 0.000512179257309275), 0.5)) * f64::powf(51217.9257309275 - f64::max(f64::min(30730.7554386, 51217.92521874824), 0.000512179257309275), 0.5)))) + (((((((2.16216 + (0.07645 * f64::tanh(30.834 - (57.858397200000006 * f64::max(f64::min(0.6, 0.9999999999), 1e-10))))) + (2.1581 * f64::tanh(52.294 - (53.412228 * f64::max(f64::min(0.6, 0.9999999999), 1e-10))))) - (0.14169 * f64::tanh(11.0923 - (21.0852666 * f64::max(f64::min(0.6, 0.9999999999), 1e-10))))) + (0.2051 * f64::tanh(1.4684 - (5.829105600000001 * f64::max(f64::min(0.6, 0.9999999999), 1e-10))))) + (0.2531 * f64::tanh(4.291641337386018 - (8.069908814589667 * f64::max(f64::min(0.6, 0.9999999999), 1e-10))))) - (0.02167 * f64::tanh(-87.5 + (177.0 * f64::max(f64::min(0.6, 0.9999999999), 1e-10))))) + (1e-06 * ((1.0 / f64::max(f64::min(0.6, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + f64::max(f64::min(0.6, 0.9999999999), 1e-10))))))) - ((0.05138515824298745 * f64::asinh(0.6666666666666666 / ((0.0006324555320336759 * f64::powf(f64::max(f64::min(19986.6095951, 24983.261744011077), 0.000249832619938437), 0.5)) * f64::powf(24983.2619938437 - f64::max(f64::min(19986.6095951, 24983.261744011077), 0.000249832619938437), 0.5)))) + ((((((((((0.194 + (1.5 * f64::exp(-120.0 * f64::max(f64::min(0.8, 0.9999999999), 1e-10)))) + (0.0351 * f64::tanh(-3.44578313253012 + (12.048192771084336 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) - (0.0045 * f64::tanh(-7.1344537815126055 + (8.403361344537815 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) - (0.035 * f64::tanh(-18.466 + (20.0 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) - (0.0147 * f64::tanh(-14.705882352941176 + (29.41176470588235 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) - (0.102 * f64::tanh(-1.3661971830985917 + (7.042253521126761 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) - (0.022 * f64::tanh(-54.8780487804878 + (60.975609756097555 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) - (0.011 * f64::tanh(-5.486725663716814 + (44.24778761061947 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) + (0.0155 * f64::tanh(-3.6206896551724133 + (34.48275862068965 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))))) + (1e-06 * ((1.0 / f64::max(f64::min(0.8, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + f64::max(f64::min(0.8, 0.9999999999), 1e-10))))))))] ; f64,
    pybamm_subexpression5: "r_i { (1.0 / max(min(0.6, 0.9999999999), 1e-10)),}" expect "r" vec![1.0 / f64::max(f64::min(0.6, 0.9999999999), 1e-10)] ; f64,
    pybamm_subexpression6: "r_i { arcsinh(1.8973665961010275e-05), }" expect "r" vec![f64::asinh(1.897_366_596_101_027_5e-5)] ; f64,
    pybamm_subexpression7: "r_i { (1.5 * exp(-120.0 * max(min(0.8, 0.9999999999), 1e-10))), }" expect "r" vec![1.5 * f64::exp(-120.0 * f64::max(f64::min(0.8, 0.9999999999), 1e-10))] ; f64,
    pybamm_subexpression8: "r_i { (0.07645 * tanh(30.834 - (57.858397200000006 * max(min(0.6, 0.9999999999), 1e-10)))), }" expect "r" vec![0.07645 * f64::tanh(30.834 - (57.858397200000006 * f64::max(f64::min(0.6, 0.9999999999), 1e-10)))] ; f64,
    pybamm_subexpression9: "r_i { (1e-06 * ((1.0 / max(min(0.8, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + max(min(0.8, 0.9999999999), 1e-10))))), }" expect "r" vec![1e-06 * ((1.0 / f64::max(f64::min(0.8, 0.9999999999), 1e-10)) + (1.0 / (-1.0 + f64::max(f64::min(0.8, 0.9999999999), 1e-10))))] ; f64,
    pybamm_subexpression10: "r_i { (1.0 / (-1.0 + max(min(0.8, 0.9999999999), 1e-10))), }" expect "r" vec![1.0 / (-1.0 + f64::max(f64::min(0.8, 0.9999999999), 1e-10))] ; f64,
    unary_negate_in_expr: "r_i { 1.0 / (-1.0 + 1.1) }" expect "r" vec![1.0 / (-1.0 + 1.1)] ; f64,
    exp_sparse_vec: "a_i { (1): 1 } r_i { exp(a_i) }" expect "r" vec![f64::exp(0.0), f64::exp(1.0)] ; f64,
    log_sparse_vec: "a_i { (1): 1 } r_i { log(a_i + 1) }" expect "r" vec![f64::ln(1.0), f64::ln(2.0)] ; f64,
}

tensor_test! {
    interp1d_scalar: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, ys_i, 5.0) }
    " expect "r" vec![3.0],
    interp1d_left: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, ys_i, 0.0) }
    " expect "r" vec![1.0],
    interp1d_clamp: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, ys_i, 100.0) }
    " expect "r" vec![15.0],
    interp1d_clamp_below: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, ys_i, -5.0) }
    " expect "r" vec![1.0],
    interp1d_endpoint: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, ys_i, 10.0) }
    " expect "r" vec![5.0],
    interp1d_five_points: "
        xs_i { 0.0, 1.0, 2.0, 3.0, 4.0 }
        ys_i { 0.0, 2.0, 4.0, 6.0, 8.0 }
        r { interp1d(xs_i, ys_i, 1.5) }
    " expect "r" vec![3.0],
    interp1d_batched: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        q_j { 0.0, 5.0, 10.0, 15.0, 20.0 }
        r_j { interp1d(xs_i, ys_i, q_j) }
    " expect "r" vec![1.0, 3.0, 5.0, 10.0, 15.0],
    interp1d_expr_x: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i * 2.0, ys_i, 5.0) }
    " expect "r" vec![2.0],
    interp1d_expr_y: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, ys_i + 1.0, 5.0) }
    " expect "r" vec![4.0],
    interp1d_expr_both: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i * 2.0, ys_i + 1.0, 5.0) }
    " expect "r" vec![3.0],
    interp1d_expr_self: "
        xs_i { 0.0, 5.0, 10.0 }
        ys_i { 0.0, 10.0, 20.0 }
        r { interp1d(xs_i + xs_i, ys_i, 5.0) }
    " expect "r" vec![5.0],
    interp1d_nonuniform: "
        xs_i { 0.0, 3.0, 10.0, 20.0 }
        ys_i { 0.0, 6.0, 20.0, 40.0 }
        r { interp1d(xs_i, ys_i, 7.0) }
    " expect "r" vec![14.0],
    interp1d_nonuniform_batched: "
        xs_i { 0.0, 3.0, 10.0, 20.0 }
        ys_i { 0.0, 6.0, 20.0, 40.0 }
        q_j { 1.0, 7.0, 15.0 }
        r_j { interp1d(xs_i, ys_i, q_j) }
    " expect "r" vec![2.0, 14.0, 30.0],
    interp1d_scaled_x: "
        a { 2.0 }
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(a * xs_i, a * ys_i, 10.0) }
    " expect "r" vec![6.0],
    interp1d_slices: "
        a_i { 0.0, 10.0, 20.0, 1.0, 5.0, 15.0 }
        r { interp1d(a_i[0:3], a_i[3:6], 15.0) }
    " expect "r" vec![10.0],
    interp1d_named_blocks: "
        a_i { (0:3): xs = 1.0, (3:6): ys = 2.0 }
        b_i { 0.0, 10.0, 20.0 }
        r { interp1d(xs_i + b_i, ys_i + b_i, 6.0) }
    " expect "r" vec![7.0],
    interp1d_sparse_term_in_y: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        zs_i { (2): 10.0 }
        r { interp1d(xs_i, ys_i + zs_i, 15.0) }
    " expect "r" vec![15.0],
    interp1d_nested_in_y: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, interp1d(xs_i, ys_i, xs_i + 5.0), 5.0) }
    " expect "r" vec![6.5],
    interp1d_time_y: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0, 5.0, 15.0 }
        r { interp1d(xs_i, ys_i + 2.0 * cos(t), 5.0) }
    " expect "r" vec![5.0],
    interp1d_time: "
        xs_i { 0.0, 10.0, 20.0 }
        ys_i { 1.0,  5.0, 15.0 }
        r { interp1d(xs_i, ys_i, t) }
    " expect "r" vec![1.0],
}

tensor_test! {
    piecewise_single: "r { piecewise(5.0, 42.0, 0.0) }" expect "r" vec![42.0],
    piecewise_first_true: "r { piecewise(1.0, 10.0, -1.0, 20.0, 30.0) }" expect "r" vec![10.0],
    piecewise_second_true: "r { piecewise(-1.0, 10.0, 1.0, 20.0, 30.0) }" expect "r" vec![20.0],
    piecewise_fallback: "r { piecewise(-1.0, 10.0, -2.0, 20.0, 30.0) }" expect "r" vec![30.0],
    piecewise_zero_check: "r { piecewise(0.0, 100.0, 200.0) }" expect "r" vec![100.0],
    piecewise_expr: "r { piecewise(-3.0, 1.0 + 2.0, 3.0, 3.0 * 4.0, 5.0 + 6.0) }" expect "r" vec![12.0],
    piecewise_heaviside_equiv: "
        x { 0.5 }
        r { piecewise(x - 1.0, x * x, -x) }
    " expect "r" vec![-0.5],
    piecewise_var_check: "
        x { 0.5 }
        r { piecewise(x, 100.0, 200.0) }
    " expect "r" vec![100.0],
}

tensor_test! {
    scalar_vec_index_bug: "a_i { b = 1 } c_i { (0:2): 0, (2:3): 0.5 } d_i { (0:1): 2 } r_i { c_i * (d * b), c_i * (d_i * b) }" expect "r" vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
    sparse_mat_mul12: "A_ij { (0,0):1, (0,1):1, (1,1):1, (2,2):1, (3,3):1, (4,4):1, (5,5):1 } b2_i { (1:6): 1 } r_i { A_ij * b2_j }" expect "r" vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    sparse_mat_mul8: "A_ij { (0,1): -0.5, (0,0): 1.5, (6,5): 1.5, (6,4): -0.5 } b_i { (0:6): 1 } r_i { A_ij * b_j } A1_ij { (0,1): 1, (0,2): 1, (1,1): 1, (2,2): 1, (3,3): 1, (4,4): 1, (5,5): 1, (6,6): 1 } b2_i { (0:7): 1 } b3_i { (0:7):2 } r2_i { A1_ij * (r_j + b2_j) * b3_j }" expect "r2" vec![4.0, 2.0, 2.0, 2.0, 2.0, 2.0, 4.0],
    sparse_dense_concat: "a_i { (0): 1, (2): 3 } b_i { 4, 5 } r_i { a_i, b_i }" expect "r" vec![1., 3., 4., 5.],
    sparse_mat_mul9: "A_ij { (0,1): -0.5, (0,0): 1.5, (1,1): 0, (2,2): 0, (3,3): 0, (4,4): 0, (5,5): 0, (6,5): 1.5, (6,4): -0.5 } b_i { (0:6): 1 } r_i { A_ij * b_j }" expect "r" vec![1.0, 1.0],
    sparse_mat_mul10: "A_ij { (0,0): 1.5, (0,1): -0.5, (6,4): -0.5, (6,5): 1.5 } b_i { (0:6): 1 } r_i { A_ij * b_j }" expect "r" vec![1.0, 1.0],
    sparse_mat_mul11: "A_ij { (0,0): 1.5, (0,1): -0.5, (1,1): 0, (2,2): 0, (3,3): 0, (4,4): 0, (5,5): 0, (6,4): -0.5, (6,5): 1.5 } b_i { (0:6): 1 } r_i { A_ij * b_j }" expect "r" vec![1.0, 1.0],
    sparse_nonsquare_mat_vec_mul: "A_ij { (0, 0): 1, (0, 1): 4, (1, 2): 2 } b_j { (0:3): 5 } r_i { A_ij * b_j }" expect "r" vec![25.0, 10.0],
    sparse_nonsquare_mat_vec_mul2: "A_ij { (0, 0): 1, (0, 1): 4, (1, 2): 2 } b_j { (2): 5 } r_i { A_ij * b_j } B_ij { (0..2,0..2): 1 } s_i { B_ij * max(r_j, 1) }" expect "s" vec![1.0, 10.0],
    max_sparse_vec: "A_ij { (0..2,0..2): 1 } b_j { (1): 5 } r_i { A_ij * max(b_j, 1) }" expect "r" vec![1.0, 5.0],
    row_vec_col_vec_mul: "a_ij { (0, 1): 1, (0, 2): 2, (0, 3): 3 } b_i { 4, 5, 6, 7 } r_i { a_ij * b_j }" expect "r" vec![5. + 12. + 21.],
    max_sparse_scalar: "a_i { (0): 1, (2): 3 } r_i { max(a_i, 2) }" expect "r" vec![2., 2., 3.],
    contract_to_mat_vec: "A_ij { (0, 0): 1, (1, 0): 3, (1, 1): 4 } B_ij { (1, 1): 2 } b_i { B_ij } r_i { A_ij * b_j }" expect "r" vec![8.],
    sparse_mat_vec_mul7: "A_ij { (0, 1): 4, (1, 2): 2, (2, 2): 1 } b_i { (2): 5 } r_i { A_ij * (1 + b_j) }" expect "r" vec![4., 12., 6.],
    sparse_mat_vec_mul6: "A_ij { (0, 1): 4, (1, 2): 2, (2, 2): 1 } b_i { (2): 5 } r_i { A_ij * (1 * b_j) }" expect "r" vec![10., 5.],
    sparse_mat_vec_mul3: "A_ij { (0, 1): 4, (1, 2): 2, (2, 2): 0 } b_i { (2): 5 } c_j { (0:3): 1 } r_i { A_ij * (b_j + c_j) }" expect "r" vec![4., 12.],
    sparse_mat_vec_mul5: "A_ij { (1, 1): 2 } b_j { (1): 3 } r_i { A_ij * (1 * b_j) }" expect "r" vec![6.0],
    sparse_mat_vec_mul4: "A_ij { (0, 1): 4, (1, 2): 2, (2, 2): 0 } b_i { (0): 2, (2): 5 } c_j { (0:3): 1 } r_i { A_ij * (b_j + c_j) }" expect "r" vec![4., 12.],
    sparse_mat_vec_mul2: "A_ij { (0, 1): 4, (1, 0): 2 } b_i { (1): 5 } c_j { (0:1): 1, (1:2): 1 } r_i { A_ij * (b_j + c_j) }" expect "r" vec![24.0, 2.0],
    sparse_mat_vec_mul: "A_ij { (1, 1): 2 } b_j { (1): 3 } r_i { A_ij * b_j }" expect "r" vec![6.0],
    sparse_broadcast_to_sparse: "A_i { (1): 2 } B_ij { (0:2, 0:2): A_i }" expect "B" vec![2.0],
    sparse_broadcast_to_sparse2: "A_i { (0): 1, (2): 3 } B_ij { (0:3, 0:4): 2 * A_i }" expect "B" vec![2.0, 6.0],
    sparse_broadcast_to_sparse_add: "A_i { (1): 2 } C_ij { (1, 1): 1 } B_ij { (0:2, 0:2): A_i + C_ij }" expect "B" vec![2.0, 3.0],
    sparse_contract_to_sparse: "A_ij { (1, 1): 2 } B_i { A_ij }" expect "B" vec![2.0],
    diag_sparse_add: "A_ij { (0..2, 0..2): 1 } B_ij { (1, 1): 3 } R_ij { A_ij + B_ij }" expect "R" vec![1.0, 4.0],
    diag_sparse_add2: "A_ij { (0..2, 0..2): 1 } B_ij { (1, 1): 3 } R_ij { A_ij + B_ji }" expect "R" vec![1.0, 4.0],
    diag_sparse_mul: "A_ij { (0..2, 0..2): 1 } B_ij { (1, 1): 3 } R_ij { A_ij * B_ij }" expect "R" vec![3.0],
    diag_dense_add: "A_ij { (0..2, 0..2): 1 } B_ij { (0:2, 0:2): 2 } R_ij { A_ij + B_ij }" expect "R" vec![3.0, 2.0, 2.0, 3.0],
    diag_dense_mul: "A_ij { (0..2, 0..2): 2 } B_ij { (0:2, 0:2): 3 } R_ij { A_ij * B_ij }" expect "R" vec![6.0, 6.0],
    sparse_sparse_mat_add2: "A_ij { (0, 0): 1, (1, 0): 5, (1, 1): 2 } B_ij { (0, 1): 3, (1, 1): 4 } R_ij { A_ij + B_ij }" expect "R" vec![1.0, 3.0, 5.0, 6.0],
    sparse_sparse_mat_add3: "A_ij { (0, 0): 1, (1, 0): 5, (1, 1): 2 } B_ij { (0, 1): 3, (1, 1): 4 } R_ij { A_ij + B_ji }" expect "R" vec![1.0, 8.0, 6.0],
    sparse_sparse_mat_add: "A_ij { (1, 1): 2 } B_ij { (0, 1): 3, (1, 1): 4 } R_ij { A_ij + B_ij }" expect "R" vec![3.0, 6.0],
    sparse_dense_mat_add: "A_ij { (1, 1): 2 } B_ij { (0:2, 0:2): 3 } R_ij { A_ij + B_ij }" expect "R" vec![3.0, 3.0, 3.0, 5.0],
    sparse_dense_mat_mul: "A_ij { (1, 1): 2 } B_ij { (0:2, 0:2): 3 } R_ij { A_ij * B_ij }" expect "R" vec![6.0],
    sparse_dense_mat_mul2: "A_ij { (1, 0): 1, (1, 1): 2 } B_ij { (0:2, 0:2): 3 } R_ij { A_ij * B_ij }" expect "R" vec![3.0, 6.0],
    diag_dense_mat_mul: "A_ij { (0, 0): 1, (1, 1): 2 } B_ij { (0:2, 0:2): 3 } R_ij { A_ij * B_ij }" expect "R" vec![3.0, 6.0],
    sparse_sparse_vec_add: "a_i { (0): 1, (2): 2 } b_i { (2): 4 } r_i { a_i + b_i }" expect "r" vec![1.0, 6.0],
    sparse_sparse_vec_add2: "a_i { (0): 1, (2): 2 } b_i { (1): 2, (2): 4 } r_i { a_i + b_i }" expect "r" vec![1.0, 2.0, 6.0],
    sparse_sparse_vec_mul: "a_i { (0): 1, (2): 2 } b_i { (2): 4 } r_i { a_i * b_i }" expect "r" vec![8.0],
    sparse_sparse_vec_div: "a_i { (2): 2 } b_i { (2): 4 } r_i { a_i / b_i }" expect "r" vec![0.5],
    sparse_sparse_vec_mul2: "a_i { (0): 1, (2): 2 } b_i { (2): 4 } r_i { b_i * a_i }" expect "r" vec![8.0],
    sparse_dense_vec_add:  "a_i { (0): 1, (2): 2 } b_i { (0:3): 3 } r_i { a_i + b_i }" expect "r" vec![4.0, 3.0, 5.0],
    sparse_dense_vec_add2: "a_i { (0): 1, (2): 2 } b_i { (0:3): 3 } r_i { b_i + a_i }" expect "r" vec![4.0, 3.0, 5.0],
    sparse_dense_vec_mul: "a_i { (0): 1, (2): 2 } b_i { (0:3): 3 } r_i { b_i * a_i }" expect "r" vec![3.0, 6.0],
    sparse_dense_vec_mul2: "a_i { (0): 1, (2): 2 } b_i { (0:3): 3 } r_i { a_i * b_i }" expect "r" vec![3.0, 6.0],
    sparse_vec_vec_mul: "a_i { (0): 1, (2): 2 } b_i { (2): 4 } r_i { a_i * b_i }" expect "r" vec![8.0],
    sparse_vec_vec_add: "a_i { (0): 1, (2): 2 } b_i { (2): 4 } r_i { a_i + b_i }" expect "r" vec![1.0, 6.0],
    contraction_2d_to_vector: "a_ij { (0:3, 0:3): 1.0 } r_i { a_ij }" expect "r" vec![3.0, 3.0, 3.0],
    contraction_1d_to_scalar: "a_i { (0:3): 1.0 } r { a_i }" expect "r" vec![3.0],
    contraction_1d_to_scalar_diag: "a_i { (0..3): 1.0 } r { a_i }" expect "r" vec![3.0],
    contraction_1d_to_scalar_sparse: "a_i { (0): 1.0, (2): 3.0 } r { a_i }" expect "r" vec![4.0],
    contraction_1d_to_scalar_var: "a_i { 1.0, 2.0, 3.0 } r { a_i }" expect "r" vec![6.0],
    contraction_1d_to_scalar_binary: "a_i { 1.0, 2.0 } b_i { 3.0, 4.0 } r { a_i * b_i }" expect "r" vec![11.0],
    contraction_3d_to_2d: "a_ijk { (0:2, 0:3, 0:4): 2.0 } r_ij { a_ijk }" expect "r" vec![8.0, 8.0, 8.0, 8.0, 8.0, 8.0],
    contraction_3d_to_2d_sparse: "a_ijk { (0, 0, 0): 1.0, (1, 2, 3): 2.0 } r_ij { a_ijk }" expect "r" vec![1.0, 2.0],
    contraction_3d_to_2d_diag: "a_ijk { (0..3, 0..3, 0..3): 2.0 } r_ij { a_ijk }" expect "r" vec![2.0, 2.0, 2.0],
    col_vec: "a_ij { (0, 0): 1, (1, 0): 2 } b_i { (0:2): a_ij }" expect "b" vec![1.0, 2.0],
    indexing1: "a_i { 0.0, 1.0, 2.0, 3.0 } r { a_i[2] }" expect "r" vec![2.0],
    heaviside_function0: "r { heaviside(-0.1) }" expect "r" vec![0.0],
    heaviside_function1: "r { heaviside(0.0) }" expect "r" vec![1.0],
    abs_function: "r { abs(-2) }" expect "r" vec![f64::abs(-2.0)],
    min_function: "r { min(2, 3) }" expect "r" vec![2.0],
    max_function: "r { max(2, 3) }" expect "r" vec![3.0],
    n_expression_scalar: "r { 2.0 * N + 1.0 }" expect "r" vec![1.0],
    n_expression_vector: "r_i { 2.0 * N + 1.0, 3.0 * N + 2.0 }" expect "r" vec![1.0, 2.0],
    scalar: "r {2}" expect "r" vec![2.0,],
    constant: "r_i {2, 3}" expect "r" vec![2., 3.],
    derived: "r_i {2, 3} k_i { 2 * r_i }" expect "k" vec![4., 6.],
    concatenate: "r_i {2, 3} k_i { r_i, 2 * r_i }" expect "k" vec![2., 3., 4., 6.],
    ones_matrix_dense: "I_ij { (0:2, 0:2): 1 }" expect "I" vec![1., 1., 1., 1.],
    dense_matrix: "A_ij { (0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4 }" expect "A" vec![1., 2., 3., 4.],
    dense_vector: "x_i { (0:4): 1, (4:5): 2 }" expect "x" vec![1., 1., 1., 1., 2.],
    identity_matrix_diagonal: "I_ij { (0..2, 0..2): 1 }" expect "I" vec![1., 1.],
    concatenate_diagonal: "A_ij { (0..2, 0..2): 1 } B_ij { (0:2, 0:2): A_ij, (2:4, 2:4): A_ij }" expect "B" vec![1., 1., 1., 1.],
    identity_matrix_sparse: "I_ij { (0, 0): 1, (1, 1): 2 }" expect "I" vec![1., 2.],
    concatenate_sparse: "A_ij { (0, 0): 1, (1, 1): 2 } B_ij { (0:2, 0:2): A_ij, (2:4, 2:4): A_ij }" expect "B" vec![1., 2., 1., 2.],
    sparse_rearrange: "A_ij { (0, 0): 1, (1, 1): 2, (0, 1): 3 }" expect "A" vec![1., 3., 2.],
    sparse_rearrange2: "A_ij { (0, 1): 1, (1, 1): 2, (1, 0): 3, (2, 2): 4, (2, 1): 5 }" expect "A" vec![1., 3., 2., 5., 4.],
    sparse_expression: "A_ij { (0, 0): 1, (0, 1): 2, (1, 1): 3 } B_ij { 2 * A_ij }" expect "B" vec![2., 4., 6.],
    sparse_matrix_vect_multiply: "A_ij { (0, 0): 1, (1, 0): 2, (1, 1): 3 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" vec![1., 8.],
    sparse_rearrange_matrix_vect_multiply: "A_ij { (0, 1): 1, (1, 1): 2, (1, 0): 3, (2, 2): 4, (2, 1): 5 } x_i { 1, 2, 3 } b_i { A_ij * x_j }" expect "b" vec![2., 7., 22.],
    diag_matrix_vect_multiply: "A_ij { (0, 0): 1, (1, 1): 3 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" vec![1., 6.],
    dense_matrix_vect_multiply: "A_ij {  (0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" vec![5., 11.],
    sparse_matrix_vect_multiply_zero_row: "A_ij { (0, 1): 2 } x_i { 1, 2 } b_i { A_ij * x_j }" expect "b" vec![4.],
    broadcast_vector1: "a_i { 1, 2 } b_ij { (0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4 } c_ij { b_ij * a_j }" expect "c" vec![1., 4., 3., 8.],
    broadcast_vector2: "a_i { 1, 2 } b_ij { (0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4 } c_ij { a_j * b_ij }" expect "c" vec![1., 4., 3., 8.],
    broadcast_vector3: "a_i { 1, 2 } b_ij { (0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4 } c_ij { b_ij * a_i }" expect "c" vec![1., 2., 6., 8.],
    broadcast_vector4: "a_i { 1, 2 } b_ij { (0, 0): 1, (0, 1): 2, (1, 0): 3, (1, 1): 4 } c_ij { a_i * b_ij }" expect "c" vec![1., 2., 6., 8.],
    bidiagonal: "A_ij { (0..3, 0..3): 1, (1..3, 0..2): 2 }" expect "A" vec![1., 2., 1., 2., 1.],
}

macro_rules! tensor_grad_test {
    ($($name:ident: $text:literal expect $tensor_name:literal $expected_grad:expr ; $expected_rgrad:expr; $expected_sgrad:expr; $expected_srgrad:expr,)*) => {
    $(
        #[test]
        fn $name() {
            let full_text = format!("
                in {{ p = 1 }}
                u_i {{
                    y = p,
                }}
                dudt_i {{
                    dydt = p,
                }}
                {}
                M_i {{
                    dydt,
                }}
                F_i {{
                    y,
                }}
                out_i {{
                    y,
                }}
            ", $text);

            let model = parse_ds_string(full_text.as_str()).unwrap();
            #[allow(unused_variables)]
            let discrete_model = match DiscreteModel::build("$name", &model) {
                Ok(model) => model,
                Err(e) => {
                    panic!("{}", e.as_error_message(full_text.as_str()));
                }
            };

            #[cfg(feature = "rayon")]
            {
                #[cfg(feature = "llvm")]
                {
                    let results = tensor_test_common::<Llvm<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                    assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                    assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                    let results = tensor_test_common::<Llvm<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                    assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                    assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
                }

                #[cfg(feature = "cranelift")]
                {
                    let results = tensor_test_common::<Cranelift<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    let results = tensor_test_common::<Cranelift<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                }
            }

            #[cfg(feature = "llvm")]
            {
                let results = tensor_test_common::<Llvm<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                let results = tensor_test_common::<Llvm<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
            }

            #[cfg(all(feature = "cuda", feature = "llvm"))]
            {
                let results = tensor_test_common::<Cuda<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                let results = tensor_test_common::<Cuda<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
                let results = tensor_test_common::<Cuda<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                let results = tensor_test_common::<Cuda<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
            }

            #[cfg(feature = "cranelift")]
            {
                let results = tensor_test_common::<Cranelift<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                let results = tensor_test_common::<Cranelift<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
            }

        }
    )*
    }
}

tensor_grad_test! {
    const_grad: "r { 3 }" expect "r" vec![0.] ; vec![0.] ; vec![0.] ; vec![0.],
    const_vec_grad: "r_i { 3, 4 }" expect "r" vec![0., 0.] ; vec![0.] ; vec![0., 0.] ; vec![0.],
    input_grad: "r { 2 * p * p }" expect "r" vec![4.] ; vec![4.] ;  vec![4.] ; vec![4.],
    input_vec_grad: "r_i { 2 * p * p, 3 * p }" expect "r" vec![4., 3.] ; vec![7.] ;  vec![4., 3.] ; vec![7.],
    state_grad: "r { 2 * y }" expect "r" vec![2.] ; vec![2.] ; vec![0.] ; vec![0.],
    state_grad_with_n: "a_i { 3, 2 } r { 2 * a_i[N] * y }" expect "r" vec![6.] ; vec![6.] ; vec![0.] ; vec![0.],
    input_and_state_grad: "r { 2 * y * p }" expect "r" vec![4.] ; vec![4.] ; vec![2.] ; vec![2.],
    state_and_const_grad1: "r_i { 2 * y, 3 }" expect "r" vec![2., 0.] ; vec![2.] ;  vec![0., 0.] ; vec![0.],
    state_and_const_grad2: "r_i { 3 * y, 2 * y }" expect "r" vec![3., 2.] ; vec![5.] ;  vec![0., 0.] ; vec![0.],
    state_and_const_grad3: "r_i { 2 * p, 3 }" expect "r" vec![2., 0.] ; vec![2.] ;  vec![2., 0.] ; vec![2.],
    state_and_const_grad4: "r_i { 3 * p, 2 * p }" expect "r" vec![3., 2.] ; vec![5.] ;  vec![3., 2.] ; vec![5.],
    pow_zero_grad: "r { pow(y - p, p) }" expect "r" vec![0.] ; vec![0.] ; vec![-1.] ; vec![-1.],
    unary_plus_grad: "r { +y }" expect "r" vec![1.] ; vec![1.] ; vec![0.] ; vec![0.],
}

macro_rules! tensor_test_big_state {
    ($($name:ident: $text:literal expect $tensor_name:literal $expected_value:expr ; $expected_grad:expr ; $expected_rgrad:expr ; $expected_sgrad:expr ; $expected_srgrad:expr,)*) => {
    $(
        #[test]
        fn $name() {
            let full_text = format!("
                in {{ p = 1 }}
                u_i {{
                    (0:50):   x = p,
                    (50:100): y = p,
                }}
                {}
                F_i {{ x_i, y_i, }}
            ", $text);
            let model = parse_ds_string(full_text.as_str()).unwrap();
            #[allow(unused_variables)]
            let discrete_model = match DiscreteModel::build("$name", &model) {
                Ok(model) => model,
                Err(e) => {
                    panic!("{}", e.as_error_message(full_text.as_str()));
                }
            };

            #[cfg(feature = "llvm")]
            {
                let results = tensor_test_common::<Llvm<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                let results = tensor_test_common::<Llvm<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
            }

            #[cfg(all(feature = "cuda", feature = "llvm"))]
            {
                let results = tensor_test_common::<Cuda<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                let results = tensor_test_common::<Cuda<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
                let results = tensor_test_common::<Cuda<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                let results = tensor_test_common::<Cuda<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
            }

            #[cfg(feature = "cranelift")]
            {
                let results = tensor_test_common::<Cranelift<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());


                let results = tensor_test_common::<Cranelift<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
            }

            #[cfg(feature = "rayon")]
            {
                #[cfg(feature = "cranelift")]
                {
                    let results = tensor_test_common::<Cranelift<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    let results = tensor_test_common::<Cranelift<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                }

                // todo: multi-threaded llvm not working on macos
                #[cfg(not(target_os = "macos"))]
                #[cfg(feature = "llvm")]
                {
                    let results = tensor_test_common::<Llvm<f32>, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                    assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                    //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                    //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                    let results = tensor_test_common::<Llvm<f64>, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                    assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                    //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                    //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
                }
            }
        }
    )*
    }
}

tensor_test_big_state! {
    big_state_expr: "r_i { x_i + y_i }" expect "r" vec![2.; 50] ; vec![2.; 50] ; vec![100.] ; vec![0.; 50] ; vec![0.],
    big_state_expr_with_n: "a_i { 1, 2 } r_i { a_i[N] * (x_i + y_i) }" expect "r" vec![2.; 50] ; vec![2.; 50] ; vec![100.] ; vec![0.; 50] ; vec![0.],
    big_state_multi: "r_i { x_i + y_i } b_i { x_i, r_i - y_i }" expect "b" vec![1.; 100] ; vec![1.; 100] ; vec![100.] ; vec![0.; 100] ; vec![0.],
    big_state_multi_w_scalar: "r { 1.0 + 1.0 } b_i { x_i, r - y_i }" expect "b" vec![1.; 100] ; vec![1.; 50].into_iter().chain(vec![-1.; 50].into_iter()).collect::<Vec<_>>() ; vec![0.] ; vec![0.; 100] ; vec![0.],
    big_state_diag: "b_ij { (0..100, 0..100): 3.0 } r_i { b_ij * u_j }" expect "r" vec![3.; 100] ; vec![3.; 100] ; vec![300.] ; vec![0.; 100] ; vec![0.],
    big_state_tridiag: "b_ij { (0..100, 0..100): 3.0, (0..99, 1..100): 2.0, (1..100, 0..99): 1.0, (0, 99): 1.0, (99, 0): 2.0 } r_i { b_ij * u_j }" expect "r" vec![6.; 100]; vec![6.; 100]; vec![600.] ; vec![0.; 100]; vec![0.],
    big_state_tridiag2: "b_ij { (0..100, 0..100): p + 2.0, (0..99, 1..100): 2.0, (1..100, 0..99): 1.0, (0, 99): 1.0, (99, 0): 2.0 } r_i { b_ij * u_j }" expect "r" vec![6.; 100]; vec![7.; 100]; vec![700.] ; vec![1.; 100]; vec![100.],
}

generate_tests!(test_repeated_grad_common);

#[allow(dead_code)]
fn test_repeated_grad_common<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
        in { p = 1 }
        u_i {
            y = p,
        }
        dudt_i {
            dydt = 1,
        }
        r {
            2 * y * p,
        }
        M_i {
            dydt,
        }
        F_i {
            r,
        }
        out_i {
            y,
        }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = match DiscreteModel::build("test_repeated_grad", &model) {
        Ok(model) => model,
        Err(e) => {
            panic!("{}", e.as_error_message(full_text));
        }
    };
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
    let mut u0 = vec![T::one()];
    let mut du0 = vec![T::one()];
    let mut res = vec![T::zero()];
    let mut dres = vec![T::zero()];
    let mut data = compiler.get_new_data();
    let mut ddata = compiler.get_new_data();
    let (_n_states, n_inputs, _n_outputs, _n_data, _n_stop, _has_mass, _has_reset) =
        compiler.get_dims();
    let inputs = vec![T::from_f64(2.).unwrap(); n_inputs];
    compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        res.as_mut_slice(),
    );

    for _i in 0..3 {
        let dinputs = vec![T::one(); n_inputs];
        compiler.set_inputs_grad(
            inputs.as_slice(),
            dinputs.as_slice(),
            data.as_slice(),
            ddata.as_mut_slice(),
            0,
        );
        compiler.set_u0_grad(
            u0.as_mut_slice(),
            du0.as_mut_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
        );
        compiler.rhs_grad(
            T::zero(),
            u0.as_slice(),
            du0.as_slice(),
            data.as_mut_slice(),
            ddata.as_mut_slice(),
            res.as_mut_slice(),
            dres.as_mut_slice(),
        );
        assert_relative_eq!(dres.as_slice(), vec![T::from_f64(8.).unwrap()].as_slice());
    }
}

#[test]
fn test_constant_and_input_deps() {
    let code = "
        in  { k = 1, }
        l { k } m { l }
        u { 1 }
        F { u }
    ";
    let model = parse_ds_string(code).unwrap();
    let discrete_model = DiscreteModel::build("test_constant_and_input_deps", &model).unwrap();
    assert!(discrete_model
        .input_dep_defns()
        .iter()
        .any(|defn| defn.name() == "m"));
}

generate_tests_f64!(test_repeated_rhs_sparse_contraction);

#[allow(dead_code)]
fn test_repeated_rhs_sparse_contraction<C: Backend<f64>>() {
    let code = "
        A_ij { (0, 0): 1, (0, 1): 2, (3, 3): 3 }
        u_i {
            (0:4): x = 1,
        }
        zeros_i {
            (0:4): 0,
        }
        c_i { A_ij * u_j  + zeros_i }
        F_i {
            c_i,
        }
    ";
    let model = parse_ds_string(code).unwrap();
    let discrete_model =
        DiscreteModel::build("test_repeated_rhs_sparse_contraction", &model).unwrap();
    let compiler = C::from_discrete_model(&discrete_model, Default::default(), Some(code)).unwrap();
    let mut u = vec![0.0; 4];
    let mut res = vec![0.0; 4];
    let mut data = compiler.get_new_data();
    let (_n_states, _n_inputs, _n_outputs, _n_data, _n_stop, _has_mass, _has_reset) =
        compiler.get_dims();
    compiler.set_u0(u.as_mut_slice(), data.as_mut_slice());
    compiler.rhs(0.0, u.as_slice(), data.as_mut_slice(), res.as_mut_slice());
    assert_relative_eq!(res.as_slice(), vec![3.0, 0.0, 0.0, 3.0].as_slice());
    compiler.rhs(0.0, u.as_slice(), data.as_mut_slice(), res.as_mut_slice());
    assert_relative_eq!(res.as_slice(), vec![3.0, 0.0, 0.0, 3.0].as_slice());
}

generate_tests_f64!(test_additional_functions);

#[allow(dead_code)]
fn test_additional_functions<C: Backend<f64>>() {
    let full_text = "
        in  { k = 1, }
        u_i {
            y = 1,
            x = 2,
        }
        dudt_i {
            dydt = 0,
            0,
        }
        M_i {
            dydt,
            0,
        }
        F_i {
            y - 1,
            x - 2,
        }
        out_i {
            y,
            x,
            2*x,
        }
    ";
    let model = parse_ds_string(full_text).unwrap();
    #[allow(unused_variables)]
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();

    {
        let compiler =
            C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
        let (n_states, n_inputs, n_outputs, n_data, _n_stop, _has_mass, _has_reset) =
            compiler.get_dims();
        assert_eq!(n_states, 2);
        assert_eq!(n_inputs, 1);
        assert_eq!(n_outputs, 3);
        assert_eq!(n_data, compiler.data_len());

        let mut data = compiler.get_new_data();
        let inputs = vec![1.1];
        compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);

        let inputs = compiler.get_tensor_data("in", data.as_slice()).unwrap();
        assert_relative_eq!(inputs, vec![1.1].as_slice());

        let mut id = vec![0.0, 0.0];
        compiler.set_id(id.as_mut_slice());
        assert_eq!(id, vec![1.0, 0.0]);

        let mut u = vec![0., 0.];
        compiler.set_u0(u.as_mut_slice(), data.as_mut_slice());
        assert_relative_eq!(u.as_slice(), vec![1., 2.].as_slice());

        let mut rr = vec![1., 1.];
        compiler.rhs(0., u.as_slice(), data.as_mut_slice(), rr.as_mut_slice());
        assert_relative_eq!(rr.as_slice(), vec![0., 0.].as_slice());

        let up = vec![2., 3.];
        rr = vec![1., 1.];
        compiler.mass(0., up.as_slice(), data.as_mut_slice(), rr.as_mut_slice());
        assert_relative_eq!(rr.as_slice(), vec![2., 0.].as_slice());

        let mut out = vec![0.; 3];
        compiler.calc_out(0., u.as_slice(), data.as_mut_slice(), out.as_mut_slice());
        assert_relative_eq!(out.as_slice(), vec![1., 2., 4.].as_slice());
    }
}

generate_tests_f64!(test_inputs);

#[allow(dead_code)]
fn test_inputs<C: Backend<f64>>() {
    let full_text = "
        in_i  { a = 1, (1:3): b = 1, c = 1, }
        u { y = 0 }
        F { y }
        out { y }
    ";
    let model = parse_ds_string(full_text).unwrap();
    #[allow(unused_variables)]
    let discrete_model = DiscreteModel::build("test_inputs", &model).unwrap();
    assert_eq!(discrete_model.input().unwrap().layout().nnz(), 4);

    {
        let compiler =
            C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
        let mut data = compiler.get_new_data();
        let inputs = vec![1.0, 2.0, 3.0, 4.0];
        compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);

        let inputs = compiler.get_tensor_data("in", data.as_slice()).unwrap();
        assert_relative_eq!(inputs, vec![1.0, 2.0, 3.0, 4.0].as_slice());
    }
}

generate_tests_f64!(test_mass);

#[allow(dead_code)]
fn test_mass<C: Backend<f64>>() {
    let full_text = "
        dudt_i { dxdt = 1, dydt = 1, dzdt = 1 }
        u_i { x = 1, y = 2, z = 3 }
        F_i { x, y, z }
        M_i { dxdt + dydt, dydt, dzdt }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("test_mass", &model).unwrap();

    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
    let mut data = compiler.get_new_data();
    let mut u0 = vec![0.0, 0.0, 0.0];
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    let mut mv = vec![0.0, 0.0, 0.0];
    let mut v = vec![1.0, 1.0, 1.0];
    compiler.mass(0.0, v.as_slice(), data.as_mut_slice(), mv.as_mut_slice());
    assert_relative_eq!(mv.as_slice(), vec![2.0, 1.0, 1.0].as_slice());
    if !compiler.supports_reverse_autodiff() {
        return;
    }
    mv = vec![1.0, 1.0, 1.0];
    let mut ddata = compiler.get_new_data();
    compiler.mass_rgrad(
        0.0,
        v.as_mut_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
        mv.as_mut_slice(),
    );
    assert_relative_eq!(v.as_slice(), vec![2.0, 3.0, 2.0].as_slice());
}

generate_tests!(test_send_sync);

#[allow(dead_code)]
fn test_send_sync<C: Backend<T>, T: Scalar + RelativeEq + 'static>() {
    let full_text = "
        u { y = 1 }
        F { -y }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("test_sens_sync", &model).unwrap();

    let compiler = Arc::new(
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap(),
    );

    let compiler_clone = Arc::clone(&compiler);
    let handle = thread::spawn(move || {
        let mut data = compiler_clone.get_new_data();
        let mut u0 = vec![T::zero()];
        compiler_clone.set_u0(u0.as_mut_slice(), data.as_mut_slice());
        let mut res = vec![T::zero()];
        compiler_clone.rhs(
            T::zero(),
            u0.as_slice(),
            data.as_mut_slice(),
            res.as_mut_slice(),
        );
        assert_relative_eq!(res.as_slice(), vec![-T::one()].as_slice());
    });

    handle.join().unwrap();
}

generate_tests!(test_u0_sgrad);

#[allow(dead_code)]
fn test_u0_sgrad<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
        in  { a = 1, }
        u { 2 * a * a }
        F { -u }
        ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("test_u0_sgrad", &model).unwrap();
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();
    if !compiler.supports_reverse_autodiff() {
        return;
    }
    let mut data = compiler.get_new_data();
    let mut ddata = compiler.get_new_data();
    let a = vec![T::from_f64(0.6).unwrap()];
    let da = vec![T::one()];
    compiler.set_inputs(a.as_slice(), data.as_mut_slice(), 0);
    compiler.set_inputs_grad(
        a.as_slice(),
        da.as_slice(),
        data.as_slice(),
        ddata.as_mut_slice(),
        0,
    );
    let mut u0 = vec![T::zero()];
    let mut du0 = vec![T::zero()];
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
    compiler.set_u0_sgrad(
        u0.as_mut_slice(),
        du0.as_mut_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
    );
    assert_relative_eq!(
        u0.as_slice(),
        vec![T::from_f64(2.0).unwrap() * a[0] * a[0]].as_slice()
    );
    assert_relative_eq!(
        du0.as_slice(),
        vec![T::from_f64(4.0).unwrap() * a[0] * da[0]].as_slice()
    );
}

generate_tests_f64!(test_blah);

#[allow(dead_code)]
fn test_blah<C: Backend<f64>>() {
    let n = 10;
    let full_text = format!(
        "
    a_ij {{
        (0..{},1..{}): 1.0,
        (0..{},0..{}): 1.0,
        (1..{},0..{}): 1.0
    }}
    u_i {{
        (0:{}): 1
    }}
    F_i {{
        a_ij * u_j
    }}
    out_i {{
        u_i
    }}
    ",
        n - 1,
        n,
        n,
        n,
        n,
        n - 1,
        n,
    );
    let model = parse_ds_string(&full_text).unwrap();
    let discrete_model = DiscreteModel::build("blah", &model).unwrap();
    C::from_discrete_model(&discrete_model, Default::default(), Some(&full_text)).unwrap();
}

generate_tests!(test_input_times_constant_tensor);

// Regression test for issue #1: multiplying a runtime input by a *constant* tensor
// inside F (e.g. `F_i { b * sows_i }`) used to crash the LLVM/Enzyme backend with a
// SIGSEGV while compiling the reverse-mode gradient. Reverse-differentiating the
// multiply reloads the constant from the `enzyme_const_constants` global, and Enzyme
// tagged that load with `!invariant.group`, which made LLVM's ADCE pass null-deref.
// The cranelift backend (which uses a different AD path) was always fine. This checks
// that the model compiles on every backend and that the primal value and the
// forward-mode derivative `dF/db = sows` are correct.
#[allow(dead_code)]
fn test_input_times_constant_tensor<C: Backend<T>, T: Scalar + RelativeEq>() {
    let full_text = "
    in_i { b = 0.0685 }
    sows_i { 100.0, 50.0, 25.0 }
    u_i { 0.0, 0.0, 0.0 }
    F_i { b * sows_i }
    out_i { u_i }
    ";
    let model = parse_ds_string(full_text).unwrap();
    let discrete_model = DiscreteModel::build("$name", &model).unwrap();
    // compiling the reverse-mode gradient is where the SIGSEGV used to happen
    let compiler =
        C::from_discrete_model(&discrete_model, Default::default(), Some(full_text)).unwrap();

    let (n_states, n_inputs, _n_out, _nd, _ns, _hm, _hr) = compiler.get_dims();
    let mut data = compiler.get_new_data();
    let inputs = vec![T::from_f64(0.0685).unwrap(); n_inputs];
    compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);
    let mut u0 = vec![T::zero(); n_states];
    compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());

    // primal F = b * sows
    let mut rr = vec![T::zero(); n_states];
    compiler.rhs(
        T::zero(),
        u0.as_slice(),
        data.as_mut_slice(),
        rr.as_mut_slice(),
    );
    assert_relative_eq!(rr[0], T::from_f64(6.85).unwrap());
    assert_relative_eq!(rr[1], T::from_f64(3.425).unwrap());
    assert_relative_eq!(rr[2], T::from_f64(1.7125).unwrap());

    // forward-mode derivative wrt the input b: dF/db = sows
    let mut ddata = compiler.get_new_data();
    let dinputs = vec![T::one(); n_inputs];
    compiler.set_inputs_grad(
        inputs.as_slice(),
        dinputs.as_slice(),
        data.as_slice(),
        ddata.as_mut_slice(),
        0,
    );
    let du0 = vec![T::zero(); n_states];
    let mut drr = vec![T::zero(); n_states];
    compiler.rhs_grad(
        T::zero(),
        u0.as_slice(),
        du0.as_slice(),
        data.as_mut_slice(),
        ddata.as_mut_slice(),
        rr.as_mut_slice(),
        drr.as_mut_slice(),
    );
    assert_relative_eq!(drr[0], T::from_f64(100.0).unwrap());
    assert_relative_eq!(drr[1], T::from_f64(50.0).unwrap());
    assert_relative_eq!(drr[2], T::from_f64(25.0).unwrap());

    // reverse-mode gradient must also compile and run without crashing; F has no
    // dependence on u, so the adjoint wrt u is zero.
    if compiler.supports_reverse_autodiff() {
        let mut ddata_r = compiler.get_new_data();
        let mut du = vec![T::zero(); n_states];
        let mut drr_r = vec![T::one(); n_states];
        compiler.rhs_rgrad(
            T::zero(),
            u0.as_slice(),
            du.as_mut_slice(),
            data.as_mut_slice(),
            ddata_r.as_mut_slice(),
            rr.as_mut_slice(),
            drr_r.as_mut_slice(),
        );
        for v in du.iter() {
            assert_relative_eq!(*v, T::zero());
        }
    }
}

/// Models and functions for the tests of the first-order and second-order derivatives. Each
/// first-order function gets new `data` from [gradient_check::data_at], with no call of the
/// primal function.
#[cfg(any(feature = "llvm", feature = "cranelift"))]
mod gradient_check {
    use super::*;

    pub const T0: f64 = 0.3;

    // the compiled code reads `s_i[N]` back from data
    pub const STATE_TENSOR: &str = "
        in_i { a = 1, b = 3 }
        u_i { y = 1 }
        s_i { a * y * y, b * y }
        F_i { s_i[N] * y }
        reset_i { s_i[N] * a }
        stop_i { s_i[N] * y - 2 }
        out_i { s_i[N] * s_i[N] }
    ";

    // tables of interp1d that depend on the inputs, the time and the state, with uniform and
    // non-uniform x, and queries in and out of range
    pub const INTERP1D_TABLES: &str = "
        in_i { a = 1, b = 3 }
        u_i { (0:3): y = 1 }
        xs_i { 0.0, 0.5, 2.0 }
        zs_i { 0.0, 0.5, 1.0 }
        r_i { a, a * b * b, exp(b) }
        w_i { r_i * sin(t) + y_i }
        F_i { interp1d(xs_i, b * r_i, y_i) + interp1d(zs_i, w_i * w_i, a) }
        reset_i { interp1d(zs_i, y_i * y_i, y_i * b) }
        stop_i { interp1d(xs_i, r_i * t, t) * y_i }
        out_i { interp1d(zs_i, r_i, interp1d(xs_i, w_i, y_i)) }
    ";
    pub const INTERP1D_TABLES_U: [f64; 3] = [0.2, 0.7, -0.4];

    // the table is a block of the input
    pub const INTERP1D_INPUT_TABLE: &str = "
        in_i { (0:2): ys = 1 }
        u_i { y = 1 }
        xs_i { 0.0, 1.0 }
        F_i { interp1d(xs_i, ys_i, t) * y }
        reset_i { interp1d(xs_i, ys_i * ys_i, y) }
        stop_i { interp1d(xs_i, ys_i, y) - 2 }
        out_i { interp1d(xs_i, y * ys_i, y) }
    ";

    // the compiled code reads `r_i` back from data in a different loop
    pub fn loop_text(n: usize) -> String {
        format!(
            "
            in_i {{ a = 1, b = 3 }}
            u_i {{ (0:{n}): y = 1 }}
            r_i {{ a * y_i * y_i }}
            F_i {{ r_i * y_i }}
            reset_i {{ r_i * b }}
            stop_i {{ r_i * y_i - 2 }}
            out_i {{ r_i * r_i }}
            "
        )
    }

    // contractions to a scalar in an input-, a time- and a state-dependent tensor
    pub fn scalar_contraction_text(n: usize) -> String {
        let last = n - 1;
        format!(
            "
            in_i {{ a = 1, b = 3 }}
            u_i {{ (0:{n}): y = 1 }}
            o_i {{ (0:{n}): 1 }}
            k_i {{ a * b * o_i }}
            p {{ k_i * k_i }}
            w_i {{ t * a * o_i }}
            q {{ w_i * k_i }}
            r {{ y_i * y_i }}
            z_i {{ (0): 1, ({last}): 2 }}
            s {{ z_i * y_i }}
            F_i {{ (p + q + r + s) * y_i }}
            reset_i {{ (p + r + s) * y_i }}
            stop_i {{ (q + r) * y_i - 2 }}
            out_i {{ p, q, r, s }}
            "
        )
    }

    /// Long chains of tensors that read each other element by element. Each thread calculates
    /// its elements of a full chain, with no barrier between the tensors.
    pub fn stages_text(n: usize) -> String {
        format!(
            "
            in_i {{ a = 1, b = 3 }}
            u_i {{ (0:{n}): y = 1 }}
            o_i {{ (0:{n}): 1 }}
            s_i {{ 2 * o_i }}
            z_i {{ (0:{n}): 3 }}
            j_i {{ s_i * z_i }}
            k_i {{ a * b * o_i }}
            l_i {{ a * k_i * j_i }}
            m_i {{ b * o_i }}
            w_i {{ t * a * o_i }}
            v_i {{ t * w_i }}
            x_i {{ t * b * o_i }}
            c_i {{ y_i * y_i * k_i }}
            d_i {{ c_i * l_i }}
            e_i {{ y_i * w_i }}
            f_i {{ c_i * v_i }}
            g_i {{ d_i * f_i + e_i }}
            h_i {{ y_i * m_i * x_i }}
            p_i {{ g_i * c_i }}
            q_i {{ p_i * y_i }}
            r_i {{ h_i * c_i }}
            F_i {{ g_i + h_i }}
            reset_i {{ g_i * h_i }}
            stop_i {{ d_i + e_i - 2 }}
            out_i {{ q_i + r_i }}
            "
        )
    }

    /// State-dependent tensors that read elements of other threads, thus barriers are necessary
    /// between them: matrix products, blocks of different lengths, slices, and scalars.
    pub fn merged_stages_text(n: usize) -> String {
        let (m, k) = (3 * n / 4, n / 4);
        let last = n - 1;
        format!(
            "
            in_i {{ a = 1, b = 3 }}
            u_i {{ (0:{n}): y = 1 }}
            o_i {{ (0:{n}): 1 }}
            A_ij {{ (0..{n},0..{n}): 2, (0..{last},1..{n}): 0.5, (1..{n},0..{last}): -0.3 }}
            c_i {{ a * y_i * y_i }}
            d_i {{ 2 * c_i + b }}
            e_i {{ A_ij * d_j }}
            f_i {{ e_i * d_i }}
            g_i {{ (0:{m}): f_i[0:{m}], ({m}:{n}): 3 * f_i[{m}:{n}] }}
            h_i {{ g_i[0:{m}] * o_i[0:{m}], g_i[{m}:{n}] }}
            l_i {{ h_i[0:{k}] + g_i[{m}:{n}] }}
            p_i {{ g_i + h_i }}
            s {{ p_i * d_i }}
            r {{ 0.001 * s }}
            v_i {{ r * p_i + y_i }}
            w_i {{ A_ij * v_j }}
            z_i {{ w_i * v_i }}
            F_i {{ z_i + d_i }}
            reset_i {{ z_i * y_i }}
            stop_i {{ l_i - 2 }}
            out_i {{ z_i + w_i }}
            "
        )
    }

    pub fn compile<C: Backend<f64>>(
        text: &str,
        second_order: bool,
        mode: CompilerMode,
    ) -> anyhow::Result<C> {
        let model = parse_ds_string(text).unwrap();
        let discrete_model = DiscreteModel::build("gradient_check", &model).unwrap();
        C::from_discrete_model(
            &discrete_model,
            CompilerOptions {
                mode,
                debug: false,
                constants_use_jit: true,
                second_order,
            },
            Some(text),
        )
    }

    /// A compiled model and the model index `N` of the check
    pub struct Case<C: Backend<f64>> {
        pub c: C,
        pub n: u32,
    }

    impl<C: Backend<f64>> std::ops::Deref for Case<C> {
        type Target = C;
        fn deref(&self) -> &Self::Target {
            &self.c
        }
    }

    pub fn direction(n: usize, seed: f64) -> Vec<f64> {
        (0..n)
            .map(|i| 0.5 + 0.4 * ((i as f64 + 1.0) * seed).sin())
            .collect()
    }

    pub fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b).map(|(x, y)| x * y).sum()
    }

    pub fn assert_close(a: &[f64], b: &[f64], what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let tol = 1e-5 * (1.0 + x.abs().max(y.abs()));
            assert!((x - y).abs() <= tol, "{what}[{i}]: {x} != {y}");
        }
    }

    /// central finite difference of `f(u, p)` in direction `(b_u, b_p)`
    pub fn fd(
        f: impl Fn(&[f64], &[f64]) -> Vec<f64>,
        u: &[f64],
        p: &[f64],
        b_u: &[f64],
        b_p: &[f64],
    ) -> Vec<f64> {
        let h = 1e-6;
        let shift = |x: &[f64], d: &[f64], s: f64| -> Vec<f64> {
            x.iter().zip(d).map(|(x, d)| x + s * h * d).collect()
        };
        let fp = f(&shift(u, b_u, 1.0), &shift(p, b_p, 1.0));
        let fm = f(&shift(u, b_u, -1.0), &shift(p, b_p, -1.0));
        fp.iter()
            .zip(&fm)
            .map(|(a, b)| (a - b) / (2.0 * h))
            .collect()
    }

    #[derive(Clone, Copy, Debug, PartialEq)]
    pub enum Target {
        Rhs,
        Out,
        Reset,
        Stop,
    }

    pub fn out_len<C: Backend<f64>>(c: &Case<C>, target: Target) -> usize {
        match target {
            Target::Rhs => c.number_of_states(),
            Target::Out => c.number_of_outputs(),
            Target::Reset => c.number_of_states(),
            Target::Stop => c.number_of_stop(),
        }
    }

    // data after set_params in diffsol: inputs, then the input-dependent tensors
    pub fn data_at<C: Backend<f64>>(c: &Case<C>, p: &[f64]) -> Vec<f64> {
        let mut data = c.get_new_data();
        c.set_inputs(p, &mut data, c.n);
        let mut u0 = vec![0.0; c.number_of_states()];
        c.set_u0(&mut u0, &mut data);
        data
    }

    // seed for an input direction (set_inputs is a linear copy)
    pub fn input_seed<C: Backend<f64>>(c: &Case<C>, v: &[f64]) -> Vec<f64> {
        let mut ddata = c.get_new_data();
        c.set_inputs(v, &mut ddata, c.n);
        ddata
    }

    // adjoint of the inputs (the transpose of set_inputs)
    pub fn input_adjoint<C: Backend<f64>>(c: &Case<C>, ddata: &[f64]) -> Vec<f64> {
        let mut dp = vec![0.0; c.number_of_parameters()];
        c.get_inputs(&mut dp, ddata);
        dp
    }

    /// The result of the primal function of `target`
    pub fn primal<C: Backend<f64>>(c: &Case<C>, target: Target, u: &[f64], p: &[f64]) -> Vec<f64> {
        let mut data = data_at(c, p);
        let mut rr = vec![0.0; out_len(c, target)];
        match target {
            Target::Rhs => c.rhs(T0, u, &mut data, &mut rr),
            Target::Out => c.calc_out(T0, u, &mut data, &mut rr),
            Target::Reset => c.reset(T0, u, &mut data, &mut rr),
            Target::Stop => c.calc_stop(T0, u, &mut data, &mut rr),
        }
        rr
    }

    // forward, in the state direction `a_u` and the data direction `ddata`
    pub fn grad<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        a_u: &[f64],
        mut ddata: Vec<f64>,
    ) -> Vec<f64> {
        let mut data = data_at(c, p);
        let rr = vec![0.0; out_len(c, target)];
        let mut drr = rr.clone();
        match target {
            Target::Rhs => c.rhs_grad(T0, u, a_u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Out => c.calc_out_grad(T0, u, a_u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Reset => c.reset_grad(T0, u, a_u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Stop => c.calc_stop_grad(T0, u, a_u, &mut data, &mut ddata, &rr, &mut drr),
        }
        drr
    }

    // forward, in the input direction `a_p`: dF/dp [a_p]
    pub fn sgrad<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        a_p: &[f64],
    ) -> Vec<f64> {
        let mut data = data_at(c, p);
        let mut ddata = input_seed(c, a_p);
        let rr = vec![0.0; out_len(c, target)];
        let mut drr = rr.clone();
        match target {
            Target::Rhs => c.rhs_sgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Out => c.calc_out_sgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Reset => c.reset_sgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Stop => c.calc_stop_sgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
        }
        drr
    }

    // reverse, in the inputs: dF/dp^T lam
    pub fn srgrad<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        lam: &[f64],
    ) -> Vec<f64> {
        let mut data = data_at(c, p);
        let mut ddata = c.get_new_data();
        let rr = vec![0.0; lam.len()];
        let mut drr = lam.to_vec();
        match target {
            Target::Rhs => c.rhs_srgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Out => c.calc_out_srgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Reset => c.reset_srgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
            Target::Stop => c.calc_stop_srgrad(T0, u, &mut data, &mut ddata, &rr, &mut drr),
        }
        input_adjoint(c, &ddata)
    }

    // reverse, in the state: dF/du^T lam
    pub fn rgrad<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        lam: &[f64],
    ) -> Vec<f64> {
        let mut data = data_at(c, p);
        let mut ddata = c.get_new_data();
        let mut du = vec![0.0; u.len()];
        let rr = vec![0.0; lam.len()];
        let mut drr = lam.to_vec();
        match target {
            Target::Rhs => c.rhs_rgrad(T0, u, &mut du, &mut data, &mut ddata, &rr, &mut drr),
            Target::Out => c.calc_out_rgrad(T0, u, &mut du, &mut data, &mut ddata, &rr, &mut drr),
            Target::Reset => c.reset_rgrad(T0, u, &mut du, &mut data, &mut ddata, &rr, &mut drr),
            Target::Stop => c.calc_stop_rgrad(T0, u, &mut du, &mut data, &mut ddata, &rr, &mut drr),
        }
        du
    }
}

/// The gradient functions need only `set_inputs` and `set_u0` on `data`. These tests do not
/// call the primal function on the `data` that a gradient function gets.
#[cfg(any(feature = "llvm", feature = "cranelift"))]
mod first_order {
    use super::gradient_check::*;
    use super::*;

    const TIME_TENSOR: &str = "
        in_i { a = 1, b = 3 }
        u_i { y = b }
        q_i { t * a, t * t }
        F_i { q_i[N] * y * y }
        reset_i { q_i[N] * y * a }
        stop_i { q_i[N] * y - 2 }
        out_i { q_i[N] * y * b }
    ";

    /// compare all first-order functions with finite differences, for each model index in `ns`
    fn first_order_check<C: Backend<f64>>(text: &str, u: &[f64], ns: &[u32], mode: CompilerMode) {
        let c = compile::<C>(text, false, mode).unwrap();
        let mut c = Case { c, n: 0 };
        let p = [0.8, 1.3];
        let (nu, np) = (u.len(), p.len());
        let (a_u, a_p) = (direction(nu, 1.3), direction(np, 0.7));
        let (z_u, z_p) = (vec![0.0; nu], vec![0.0; np]);

        for &n in ns {
            c.n = n;
            for target in [Target::Rhs, Target::Out, Target::Reset, Target::Stop] {
                let len = out_len(&c, target);
                let primal = |u: &[f64], p: &[f64]| primal(&c, target, u, p);
                let name = |f: &str| format!("{target:?} {f} N={n}");

                // the input-dependent tensors also need a tangent
                let mut ddata = input_seed(&c, &a_p);
                c.set_u0_grad(&z_u, &mut z_u.clone(), &mut data_at(&c, &p), &mut ddata);
                let drr = grad(&c, target, u, &p, &a_u, ddata);
                assert_close(&drr, &fd(primal, u, &p, &a_u, &a_p), &name("grad"));

                if !c.supports_reverse_autodiff() {
                    continue;
                }
                let fd_u = fd(primal, u, &p, &a_u, &z_p);
                let fd_p = fd(primal, u, &p, &z_u, &a_p);
                assert_close(&sgrad(&c, target, u, &p, &a_p), &fd_p, &name("sgrad"));

                let lam = direction(len, 0.9);
                let du = rgrad(&c, target, u, &p, &lam);
                assert_close(&[dot(&a_u, &du)], &[dot(&lam, &fd_u)], &name("rgrad"));
                let dp = srgrad(&c, target, u, &p, &lam);
                assert_close(&[dot(&a_p, &dp)], &[dot(&lam, &fd_p)], &name("srgrad"));
            }
        }
    }

    /// The primal functions give the same results with 4 threads as with 1 thread
    #[cfg(feature = "rayon")]
    fn threaded_primal_check<C: Backend<f64>>(text: &str, u: &[f64]) {
        let case = |mode| Case {
            c: compile::<C>(text, false, mode).unwrap(),
            n: 0,
        };
        let serial = case(CompilerMode::SingleThreaded);
        let threaded = case(CompilerMode::MultiThreaded(Some(4)));
        for target in [Target::Rhs, Target::Out, Target::Reset, Target::Stop] {
            let eval = |c| primal(c, target, u, &[0.8, 1.3]);
            assert_close(&eval(&threaded), &eval(&serial), &format!("{target:?}"));
        }
    }

    /// Checks the primal and the first-order functions with 4 threads, for a model with `n`
    /// states
    #[cfg(feature = "rayon")]
    fn threaded_check<C: Backend<f64>>(text: &str, n: usize) {
        let u = direction(n, 0.4);
        threaded_primal_check::<C>(text, &u);
        first_order_check::<C>(text, &u, &[0], CompilerMode::MultiThreaded(Some(4)));
    }

    macro_rules! first_order_tests {
        ($backend:ident, $module:ty) => {
            mod $backend {
                use super::*;

                #[test]
                fn first_order_state_tensor() {
                    let mode = CompilerMode::SingleThreaded;
                    first_order_check::<$module>(STATE_TENSOR, &[0.7], &[0, 1], mode);
                }

                #[test]
                fn first_order_interp1d_tables() {
                    let mode = CompilerMode::SingleThreaded;
                    let u = &INTERP1D_TABLES_U;
                    first_order_check::<$module>(INTERP1D_TABLES, u, &[0], mode);
                    first_order_check::<$module>(INTERP1D_INPUT_TABLE, &[0.7], &[0], mode);
                }

                #[cfg(feature = "rayon")]
                #[test]
                fn interp1d_tables_threaded() {
                    let mode = CompilerMode::MultiThreaded(Some(2));
                    let u = &INTERP1D_TABLES_U;
                    threaded_primal_check::<$module>(INTERP1D_TABLES, u);
                    first_order_check::<$module>(INTERP1D_TABLES, u, &[0], mode);
                }

                #[test]
                fn first_order_time_tensor() {
                    let mode = CompilerMode::SingleThreaded;
                    first_order_check::<$module>(TIME_TENSOR, &[0.7], &[0, 1], mode);
                }

                #[test]
                fn first_order_tensor_in_other_loop() {
                    let mode = CompilerMode::SingleThreaded;
                    first_order_check::<$module>(&loop_text(20), &direction(20, 0.4), &[0], mode);
                }

                #[cfg(feature = "rayon")]
                #[test]
                fn first_order_tensor_in_other_loop_threaded() {
                    let mode = CompilerMode::MultiThreaded(Some(2));
                    first_order_check::<$module>(&loop_text(40), &direction(40, 0.4), &[0], mode);
                }

                #[cfg(feature = "rayon")]
                #[test]
                fn stages_threaded() {
                    threaded_check::<$module>(&stages_text(40), 40);
                }

                #[cfg(feature = "rayon")]
                #[test]
                fn merged_stages_threaded() {
                    threaded_check::<$module>(&merged_stages_text(40), 40);
                    // some blocks have fewer elements than there are threads
                    threaded_primal_check::<$module>(&merged_stages_text(4), &direction(4, 0.4));
                }

                #[cfg(feature = "rayon")]
                #[test]
                fn scalar_contraction_threaded() {
                    threaded_check::<$module>(&scalar_contraction_text(40), 40);
                }
            }
        };
    }

    #[cfg(feature = "llvm")]
    first_order_tests!(llvm, Llvm<f64>);
    #[cfg(feature = "cranelift")]
    first_order_tests!(cranelift, Cranelift<f64>);
    #[cfg(all(feature = "cuda", feature = "llvm"))]
    first_order_tests!(cuda, Cuda<f64>);

    generate_tests_f64!(first_order_mass_rgrad);

    #[allow(dead_code)]
    fn first_order_mass_rgrad<C: Backend<f64>>() {
        let text = "
            in_i { a = 2, b = 3 }
            u_i { x = 1, y = 1 }
            dudt_i { dxdt = 0, dydt = 0 }
            q_i { t * a, t * t }
            M_i { q_i[N] * (dxdt + 2 * dydt), q_i[N] * dydt }
            F_i { x, y }
            out_i { x }
        ";
        let c = compile::<C>(text, false, CompilerMode::SingleThreaded).unwrap();
        if !c.supports_reverse_autodiff() {
            return;
        }
        for n in [0, 1] {
            let mut data = c.get_new_data();
            c.set_inputs(&[0.8, 1.3], &mut data, n);
            c.set_u0(&mut [0.0; 2], &mut data);
            let mut primal_data = data.clone();
            let lam = [0.6, -0.9];
            let mut dv = vec![0.0; 2];
            let mut ddata = c.get_new_data();
            c.mass_rgrad(T0, &mut dv, &mut data, &mut ddata, &mut lam.clone());
            for (j, dv) in dv.iter().enumerate() {
                let mut e = [0.0; 2];
                e[j] = 1.0;
                let mut me = [0.0; 2];
                c.mass(T0, &e, &mut primal_data, &mut me);
                assert_close(&[*dv], &[dot(&lam, &me)], &format!("mass_rgrad[{j}]"));
            }
        }
    }
}

#[cfg(feature = "llvm")]
mod second_order {
    use super::gradient_check::*;
    use super::*;

    const LOGISTIC: &str = "
        in_i { r = 1, k = 1 }
        u_i { y = 0.1 * k * k }
        F_i { r * y * (1 - y / k) }
        out_i { r * y * y, k * y }
    ";

    const ROBERTSON: &str = "
        in_i { k1 = 0.04, k2 = 10000, k3 = 30000000 }
        u_i { x = 1, y = 0, z = 0 }
        F_i {
            -k1 * x + k2 * y * z,
            k1 * x - k2 * y * z - k3 * y * y,
            k3 * y * y,
        }
    ";

    // nonlinear input-dependent data tensors, to test the set_inputs chain
    const NONLINEAR_DATA: &str = "
        in_i { p1 = 0.5, p2 = 1.5 }
        a { p1 * p1 * p2 }
        b { exp(p2) / (1 + p1) }
        u_i { x = a * b, y = sin(p1) }
        F_i { a * x * y - b * x, sin(x) * b + a * y * y }
        out_i { a * x * x, b * y + x * y }
    ";

    // first-order forward: dF/du [a_u] + dF/dp [a_p]
    fn fwd<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        a_u: &[f64],
        a_p: &[f64],
    ) -> Vec<f64> {
        let drr_u = grad(c, target, u, p, a_u, c.get_new_data());
        let drr_p = sgrad(c, target, u, p, a_p);
        drr_u.iter().zip(&drr_p).map(|(a, b)| a + b).collect()
    }

    // first-order reverse: (dF/du^T lam, dF/dp^T lam)
    fn rev<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        lam: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        (rgrad(c, target, u, p, lam), srgrad(c, target, u, p, lam))
    }

    // forward-over-forward: returns (first-order result, second-order result)
    #[allow(clippy::too_many_arguments)]
    fn fwd_fwd<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        a_u: &[f64],
        a_p: &[f64],
        b_u: &[f64],
        b_p: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut data = c.get_new_data();
        c.set_inputs(p, &mut data, c.n);
        let mut data_t = input_seed(c, b_p);
        let mut ddata = input_seed(c, a_p);
        let mut ddata_t = c.get_new_data();
        let n = out_len(c, target);
        let zeros_u = vec![0.0; u.len()];
        let rr = vec![0.0; n];
        let mut rr_t = vec![0.0; n];
        let mut drr = vec![0.0; n];
        let mut drr_t = vec![0.0; n];
        let f = match target {
            Target::Rhs => C::rhs_grad_grad,
            Target::Out => C::calc_out_grad_grad,
            Target::Reset => C::reset_grad_grad,
            Target::Stop => C::calc_stop_grad_grad,
        };
        f(
            c,
            T0,
            u,
            b_u,
            a_u,
            &zeros_u,
            &mut data,
            &mut data_t,
            &mut ddata,
            &mut ddata_t,
            &rr,
            &mut rr_t,
            &mut drr,
            &mut drr_t,
        );
        (drr, drr_t)
    }

    // forward-over-reverse: returns ((du, dp), (du_t, dp_t))
    #[allow(clippy::type_complexity)]
    fn fwd_rev<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        lam: &[f64],
        b_u: &[f64],
        b_p: &[f64],
    ) -> ((Vec<f64>, Vec<f64>), (Vec<f64>, Vec<f64>)) {
        let mut data = c.get_new_data();
        c.set_inputs(p, &mut data, c.n);
        let mut data_t = input_seed(c, b_p);
        let mut ddata = c.get_new_data();
        let mut ddata_t = c.get_new_data();
        let mut du = vec![0.0; u.len()];
        let mut du_t = vec![0.0; u.len()];
        let rr = vec![0.0; lam.len()];
        let mut rr_t = vec![0.0; lam.len()];
        let mut drr = lam.to_vec();
        let mut drr_t = vec![0.0; lam.len()];
        let f = match target {
            Target::Rhs => C::rhs_rgrad_grad,
            Target::Out => C::calc_out_rgrad_grad,
            Target::Reset => C::reset_rgrad_grad,
            Target::Stop => C::calc_stop_rgrad_grad,
        };
        f(
            c,
            T0,
            u,
            b_u,
            &mut du,
            &mut du_t,
            &mut data,
            &mut data_t,
            &mut ddata,
            &mut ddata_t,
            &rr,
            &mut rr_t,
            &mut drr,
            &mut drr_t,
        );
        (
            (du, input_adjoint(c, &ddata)),
            (du_t, input_adjoint(c, &ddata_t)),
        )
    }

    // sens forward-over-reverse: returns (dp, dp_t)
    fn fwd_srev<C: Backend<f64>>(
        c: &Case<C>,
        target: Target,
        u: &[f64],
        p: &[f64],
        lam: &[f64],
        b_u: &[f64],
        b_p: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut data = c.get_new_data();
        c.set_inputs(p, &mut data, c.n);
        let mut data_t = input_seed(c, b_p);
        let mut ddata = c.get_new_data();
        let mut ddata_t = c.get_new_data();
        let rr = vec![0.0; lam.len()];
        let mut rr_t = vec![0.0; lam.len()];
        let mut drr = lam.to_vec();
        let mut drr_t = vec![0.0; lam.len()];
        let f = match target {
            Target::Rhs => C::rhs_srgrad_grad,
            Target::Out => C::calc_out_srgrad_grad,
            Target::Reset => C::reset_srgrad_grad,
            Target::Stop => C::calc_stop_srgrad_grad,
        };
        f(
            c,
            T0,
            u,
            b_u,
            &mut data,
            &mut data_t,
            &mut ddata,
            &mut ddata_t,
            &rr,
            &mut rr_t,
            &mut drr,
            &mut drr_t,
        );
        (input_adjoint(c, &ddata), input_adjoint(c, &ddata_t))
    }

    fn fwd_u0<C: Backend<f64>>(c: &Case<C>, p: &[f64], a_p: &[f64]) -> Vec<f64> {
        let mut data = data_at(c, p);
        let mut ddata = input_seed(c, a_p);
        let n = c.number_of_states();
        let yy = vec![0.0; n];
        let mut dyy = vec![0.0; n];
        c.set_u0_grad(&yy, &mut dyy, &mut data, &mut ddata);
        dyy
    }

    fn rev_u0<C: Backend<f64>>(c: &Case<C>, p: &[f64], lam: &[f64]) -> Vec<f64> {
        let mut data = data_at(c, p);
        let mut ddata = c.get_new_data();
        let yy = vec![0.0; lam.len()];
        let mut dyy = lam.to_vec();
        c.set_u0_rgrad(&yy, &mut dyy, &mut data, &mut ddata);
        input_adjoint(c, &ddata)
    }

    fn fwd_fwd_u0<C: Backend<f64>>(
        c: &Case<C>,
        p: &[f64],
        a_p: &[f64],
        b_p: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut data = c.get_new_data();
        c.set_inputs(p, &mut data, c.n);
        let mut data_t = input_seed(c, b_p);
        let mut ddata = input_seed(c, a_p);
        let mut ddata_t = c.get_new_data();
        let n = c.number_of_states();
        let yy = vec![0.0; n];
        let mut yy_t = vec![0.0; n];
        let mut dyy = vec![0.0; n];
        let mut dyy_t = vec![0.0; n];
        c.set_u0_grad_grad(
            &yy,
            &mut yy_t,
            &mut dyy,
            &mut dyy_t,
            &mut data,
            &mut data_t,
            &mut ddata,
            &mut ddata_t,
        );
        (dyy, dyy_t)
    }

    fn fwd_rev_u0<C: Backend<f64>>(
        c: &Case<C>,
        p: &[f64],
        lam: &[f64],
        b_p: &[f64],
    ) -> (Vec<f64>, Vec<f64>) {
        let mut data = c.get_new_data();
        c.set_inputs(p, &mut data, c.n);
        let mut data_t = input_seed(c, b_p);
        let mut ddata = c.get_new_data();
        let mut ddata_t = c.get_new_data();
        let yy = vec![0.0; lam.len()];
        let mut yy_t = vec![0.0; lam.len()];
        let mut dyy = lam.to_vec();
        let mut dyy_t = vec![0.0; lam.len()];
        c.set_u0_rgrad_grad(
            &yy,
            &mut yy_t,
            &mut dyy,
            &mut dyy_t,
            &mut data,
            &mut data_t,
            &mut ddata,
            &mut ddata_t,
        );
        (input_adjoint(c, &ddata), input_adjoint(c, &ddata_t))
    }

    /// check all second-order functions, for each model index in `ns`
    fn second_order_check<C: Backend<f64>>(
        text: &str,
        u: &[f64],
        p: &[f64],
        ns: &[u32],
        mode: CompilerMode,
    ) {
        let c = compile::<C>(text, true, mode).unwrap();
        let mut c = Case { c, n: 0 };
        assert!(c.supports_second_order_autodiff());
        let (nu, np) = (c.number_of_states(), c.number_of_parameters());
        assert_eq!((nu, np), (u.len(), p.len()));
        let (a_u, a_p) = (direction(nu, 1.3), direction(np, 0.7));
        let (b_u, b_p) = (direction(nu, 2.1), direction(np, 1.9));

        let mut targets = vec![Target::Rhs];
        if c.number_of_outputs() > 0 {
            targets.push(Target::Out);
        }
        if c.has_reset() {
            targets.push(Target::Reset);
        }
        if c.number_of_stop() > 0 {
            targets.push(Target::Stop);
        }
        for &n in ns {
            c.n = n;
            for &target in &targets {
                let name = match target {
                    Target::Rhs => "rhs",
                    Target::Out => "out",
                    Target::Reset => "reset",
                    Target::Stop => "stop",
                };
                let lam = direction(out_len(&c, target), 0.9);

                // first-order reverse vs forward
                let (du_ref, dp_ref) = rev(&c, target, u, p, &lam);
                for j in 0..nu {
                    let mut e = vec![0.0; nu];
                    e[j] = 1.0;
                    let jv = fwd(&c, target, u, p, &e, &vec![0.0; np]);
                    let expect = dot(&lam, &jv);
                    assert_close(&[du_ref[j]], &[expect], &format!("{name}_rgrad du[{j}]"));
                }
                for j in 0..np {
                    let mut e = vec![0.0; np];
                    e[j] = 1.0;
                    let jv = fwd(&c, target, u, p, &vec![0.0; nu], &e);
                    let expect = dot(&lam, &jv);
                    assert_close(&[dp_ref[j]], &[expect], &format!("{name}_rgrad dp[{j}]"));
                }

                // forward-over-forward vs finite differences of forward
                let (first, second) = fwd_fwd(&c, target, u, p, &a_u, &a_p, &b_u, &b_p);
                assert_close(&first, &fwd(&c, target, u, p, &a_u, &a_p), name);
                let expect = fd(|u, p| fwd(&c, target, u, p, &a_u, &a_p), u, p, &b_u, &b_p);
                assert_close(&second, &expect, &format!("{name}_grad_grad"));

                // symmetry: H[a, b] == H[b, a]
                let (_, second_swap) = fwd_fwd(&c, target, u, p, &b_u, &b_p, &a_u, &a_p);
                assert_close(&second_swap, &second, &format!("{name}_grad_grad swap"));

                // forward-over-reverse vs finite differences of reverse
                let ((du, dp), (du_t, dp_t)) = fwd_rev(&c, target, u, p, &lam, &b_u, &b_p);
                let (du_ref, dp_ref) = rev(&c, target, u, p, &lam);
                assert_close(&du, &du_ref, &format!("{name}_rgrad du"));
                assert_close(&dp, &dp_ref, &format!("{name}_rgrad dp"));
                let expect_u = fd(|u, p| rev(&c, target, u, p, &lam).0, u, p, &b_u, &b_p);
                let expect_p = fd(|u, p| rev(&c, target, u, p, &lam).1, u, p, &b_u, &b_p);
                assert_close(&du_t, &expect_u, &format!("{name}_rgrad_grad du_t"));
                assert_close(&dp_t, &expect_p, &format!("{name}_rgrad_grad dp_t"));

                // sens forward-over-reverse
                let (dp_s, dp_s_t) = fwd_srev(&c, target, u, p, &lam, &b_u, &b_p);
                assert_close(&dp_s, &srgrad(&c, target, u, p, &lam), name);
                assert_close(&dp_s_t, &expect_p, &format!("{name}_srgrad_grad dp_t"));

                // symmetry: lam . H[a, b] == a . (d/db J^T lam)
                let lhs = dot(&lam, &second);
                let rhs = dot(&a_u, &du_t) + dot(&a_p, &dp_t);
                assert!(
                    (lhs - rhs).abs() <= 1e-8 * (1.0 + lhs.abs()),
                    "{name} symmetry: {lhs} != {rhs}"
                );
            }

            // initial state (depends on the inputs only)
            let lam = direction(nu, 0.9);
            let zeros_u = vec![0.0; nu];
            let (first, second) = fwd_fwd_u0(&c, p, &a_p, &b_p);
            assert_close(&first, &fwd_u0(&c, p, &a_p), "set_u0_grad");
            let expect = fd(|_, p| fwd_u0(&c, p, &a_p), u, p, &zeros_u, &b_p);
            assert_close(&second, &expect, "set_u0_grad_grad");
            let (dp, dp_t) = fwd_rev_u0(&c, p, &lam, &b_p);
            assert_close(&dp, &rev_u0(&c, p, &lam), "set_u0_rgrad");
            let expect = fd(|_, p| rev_u0(&c, p, &lam), u, p, &zeros_u, &b_p);
            assert_close(&dp_t, &expect, "set_u0_rgrad_grad");
            let lhs = dot(&lam, &second);
            let rhs = dot(&a_p, &dp_t);
            assert!(
                (lhs - rhs).abs() <= 1e-8 * (1.0 + lhs.abs()),
                "set_u0 symmetry: {lhs} != {rhs}"
            );
        }
    }

    /// Batched calls, with 2 directions for each of the 3 lanes of `yy` and `data`, give the same
    /// results as one call per lane.
    fn batched_check<C: Backend<f64>>(mode: CompilerMode) {
        type Call<C> = fn(&C, [&[f64]; 6]) -> Vec<Vec<f64>>;
        // args: yy, yy_t, seed (`dyy` or `drr`), data, data_t, ddata
        fn forward<C: Backend<f64>>(
            c: &C,
            [yy, yy_t, dyy, data, data_t, ddata]: [&[f64]; 6],
        ) -> Vec<Vec<f64>> {
            let z = || vec![0.0; yy_t.len()];
            let (mut data, mut data_t, mut ddata) =
                (data.to_vec(), data_t.to_vec(), ddata.to_vec());
            let mut ddata_t = vec![0.0; ddata.len()];
            let (mut rr_t, mut drr, mut drr_t) = (z(), z(), z());
            c.rhs_grad_grad(
                T0,
                yy,
                yy_t,
                dyy,
                &z(),
                &mut data,
                &mut data_t,
                &mut ddata,
                &mut ddata_t,
                &z(),
                &mut rr_t,
                &mut drr,
                &mut drr_t,
            );
            vec![drr, drr_t]
        }
        fn reverse<C: Backend<f64>>(
            c: &C,
            [yy, yy_t, lam, data, data_t, _]: [&[f64]; 6],
        ) -> Vec<Vec<f64>> {
            let z = || vec![0.0; yy_t.len()];
            let (mut data, mut data_t) = (data.to_vec(), data_t.to_vec());
            let (mut ddata, mut ddata_t) = (vec![0.0; data_t.len()], vec![0.0; data_t.len()]);
            let (mut dyy, mut dyy_t, mut rr_t, mut drr, mut drr_t) =
                (z(), z(), z(), lam.to_vec(), z());
            c.rhs_rgrad_grad(
                T0,
                yy,
                yy_t,
                &mut dyy,
                &mut dyy_t,
                &mut data,
                &mut data_t,
                &mut ddata,
                &mut ddata_t,
                &z(),
                &mut rr_t,
                &mut drr,
                &mut drr_t,
            );
            let lanes = yy_t.len() / c.number_of_states();
            let mut dp = vec![0.0; lanes * c.number_of_parameters()];
            let mut dp_t = dp.clone();
            c.get_inputs(&mut dp, &ddata);
            c.get_inputs(&mut dp_t, &ddata_t);
            vec![dyy, dyy_t, dp, dp_t]
        }

        let c = compile::<C>(&loop_text(20), true, mode).unwrap();
        let (n, np, nd) = (c.number_of_states(), c.number_of_parameters(), c.data_len());
        let (nb, nk) = (3, 2);
        let l = nb * nk;
        let seed = |p: &[f64], lanes: usize| {
            let mut data = vec![0.0; nd * lanes];
            c.set_inputs(p, &mut data, 0);
            data
        };
        let yy = direction(n * nb, 0.4);
        let (yy_t, dyy) = (direction(n * l, 1.3), direction(n * l, 2.1));
        let data = seed(&direction(np * nb, 0.6), nb);
        let data_t = seed(&direction(np * l, 0.7), l);
        let ddata = seed(&direction(np * l, 1.9), l);

        for (name, call) in [
            ("forward", forward::<C> as Call<C>),
            ("reverse", reverse::<C>),
        ] {
            let batched = call(&c, [&yy, &yy_t, &dyy, &data, &data_t, &ddata]);
            for lane in 0..l {
                let b = lane / nk;
                let single = call(
                    &c,
                    [
                        &yy[b * n..][..n],
                        &yy_t[lane * n..][..n],
                        &dyy[lane * n..][..n],
                        &data[b * nd..][..nd],
                        &data_t[lane * nd..][..nd],
                        &ddata[lane * nd..][..nd],
                    ],
                );
                for (i, (batched, single)) in batched.iter().zip(&single).enumerate() {
                    let len = single.len();
                    let what = format!("{name} result {i} lane {lane}");
                    assert!(single.iter().any(|x| *x != 0.0), "{what} is zero");
                    assert_close(&batched[lane * len..][..len], single, &what);
                }
            }
        }
    }

    // reset and stop functions, nonlinear in the state, the inputs and an
    // input-dependent tensor
    const RESET_STOP: &str = "
        in_i { p1 = 0.5, p2 = 1.5 }
        a { p1 * p2 * p2 }
        u_i { x = 1, y = p1 }
        F_i { -a * x * y, p2 * x - y }
        reset_i { a * x * x * y, sin(p1 * y) + x }
        stop_i { x * y - p2 * p2, exp(a * y) - 2 }
        out_i { x * y }
    ";

    /// The second-order checks on backend `$backend` with compiler mode `$mode`
    macro_rules! second_order_tests {
        ($name:ident, $backend:ty, $mode:expr) => {
            mod $name {
                use super::*;

                #[test]
                fn second_order_logistic() {
                    second_order_check::<$backend>(LOGISTIC, &[0.4], &[1.2, 2.5], &[0], $mode);
                }

                #[test]
                fn second_order_robertson() {
                    second_order_check::<$backend>(
                        ROBERTSON,
                        &[0.9, 1e-3, 0.1],
                        &[0.04, 1e4, 3e7],
                        &[0],
                        $mode,
                    );
                }

                #[test]
                fn second_order_nonlinear_data() {
                    second_order_check::<$backend>(
                        NONLINEAR_DATA,
                        &[0.7, -0.4],
                        &[0.8, 1.3],
                        &[0],
                        $mode,
                    );
                }

                #[test]
                fn second_order_interp1d_tables() {
                    let (u, p) = (&INTERP1D_TABLES_U, &[0.8, 1.3]);
                    second_order_check::<$backend>(INTERP1D_TABLES, u, p, &[0], $mode);
                    second_order_check::<$backend>(INTERP1D_INPUT_TABLE, &[0.7], p, &[0], $mode);
                }

                #[test]
                fn second_order_reset_stop() {
                    second_order_check::<$backend>(
                        RESET_STOP,
                        &[0.7, -0.4],
                        &[0.8, 1.3],
                        &[0],
                        $mode,
                    );
                }

                // The compiled code reads a tensor back from data if the index is `N`, or if the
                // tensor is calculated in a different loop.
                #[test]
                fn second_order_model_index_input_tensor() {
                    let text = "
                    in_i { a = 1, b = 3 }
                    r_i { a, b }
                    u_i { y = 1 }
                    F_i { r_i[N] * y }
                    reset_i { r_i[N] * y * y }
                    stop_i { r_i[N] * y - 2 }
                    out_i { r_i[N] * y, y }
                ";
                    second_order_check::<$backend>(text, &[0.7], &[0.8, 1.3], &[0, 1], $mode);
                }

                #[test]
                fn second_order_model_index_nonlinear_tensor() {
                    let text = "
                    in_i { a = 1, b = 3 }
                    r_i { a * b, exp(b) }
                    u_i { y = r_i[N] * r_i[N] }
                    F_i { r_i[N] * r_i[N] * y }
                    reset_i { r_i[N] * r_i[N] * y * y }
                    stop_i { r_i[N] * r_i[N] * y - 2 }
                    out_i { r_i[N] * r_i[N] * y, sin(y) }
                ";
                    second_order_check::<$backend>(text, &[0.7], &[0.8, 1.3], &[0, 1], $mode);
                }

                #[test]
                fn second_order_model_index_state_tensor() {
                    second_order_check::<$backend>(
                        STATE_TENSOR,
                        &[0.7],
                        &[0.8, 1.3],
                        &[0, 1],
                        $mode,
                    );
                }

                #[test]
                fn second_order_tensor_in_other_loop() {
                    second_order_check::<$backend>(
                        &loop_text(20),
                        &direction(20, 0.4),
                        &[0.8, 1.3],
                        &[0],
                        $mode,
                    );
                }

                #[test]
                fn second_order_stages() {
                    second_order_check::<$backend>(
                        &stages_text(40),
                        &direction(40, 0.4),
                        &[0.8, 1.3],
                        &[0],
                        $mode,
                    );
                }

                #[test]
                fn second_order_merged_stages() {
                    second_order_check::<$backend>(
                        &merged_stages_text(40),
                        &direction(40, 0.4),
                        &[0.8, 1.3],
                        &[0],
                        $mode,
                    );
                }

                #[test]
                fn second_order_scalar_contraction() {
                    second_order_check::<$backend>(
                        &scalar_contraction_text(20),
                        &direction(20, 0.4),
                        &[0.8, 1.3],
                        &[0],
                        $mode,
                    );
                }

                #[test]
                fn second_order_batched() {
                    batched_check::<$backend>($mode);
                }
            }
        };
    }

    second_order_tests!(llvm, Llvm<f64>, CompilerMode::SingleThreaded);
    #[cfg(feature = "rayon")]
    second_order_tests!(
        llvm_threaded,
        Llvm<f64>,
        CompilerMode::MultiThreaded(Some(4))
    );
    #[cfg(feature = "cuda")]
    second_order_tests!(cuda, Cuda<f64>, CompilerMode::SingleThreaded);
    #[cfg(feature = "cuda")]
    second_order_tests!(
        cuda_threaded,
        Cuda<f64>,
        CompilerMode::MultiThreaded(Some(4))
    );

    #[test]
    fn second_order_reset_stop_has_reset_and_stop() {
        let c = compile::<Llvm<f64>>(RESET_STOP, true, CompilerMode::SingleThreaded).unwrap();
        assert!(c.has_reset());
        assert_eq!(c.number_of_stop(), 2);
    }

    #[test]
    fn second_order_not_compiled_by_default() {
        let c = compile::<Llvm<f64>>(LOGISTIC, false, CompilerMode::SingleThreaded).unwrap();
        assert!(!c.supports_second_order_autodiff());
    }

    #[test]
    #[should_panic(expected = "module does not support second-order autograd")]
    fn second_order_not_compiled_panics() {
        let c = compile::<Llvm<f64>>(LOGISTIC, false, CompilerMode::SingleThreaded).unwrap();
        let c = Case { c, n: 0 };
        fwd_fwd(
            &c,
            Target::Rhs,
            &[0.4],
            &[1.2, 2.5],
            &[1.0],
            &[1.0, 1.0],
            &[1.0],
            &[1.0, 1.0],
        );
    }
}

#[cfg(feature = "cranelift")]
#[test]
#[should_panic(expected = "module does not support second-order autograd")]
fn second_order_cranelift_not_supported() {
    let text = "
        in_i { r = 1 }
        u_i { y = 1 }
        F_i { r * y * y }
    ";
    let model = parse_ds_string(text).unwrap();
    let discrete_model = DiscreteModel::build("second_order", &model).unwrap();
    let c = Compiler::<diffsl::CraneliftJitModule, f64>::from_discrete_model(
        &discrete_model,
        CompilerOptions {
            second_order: true,
            constants_use_jit: true,
            ..Default::default()
        },
        Some(text),
    )
    .unwrap();
    assert!(!c.supports_second_order_autodiff());
    let mut data = c.get_new_data();
    let mut data_t = c.get_new_data();
    let mut ddata = c.get_new_data();
    let mut ddata_t = c.get_new_data();
    let mut rr_t = vec![0.0];
    let mut drr = vec![0.0];
    let mut drr_t = vec![0.0];
    c.rhs_grad_grad(
        0.0,
        &[1.0],
        &[1.0],
        &[1.0],
        &[0.0],
        &mut data,
        &mut data_t,
        &mut ddata,
        &mut ddata_t,
        &[0.0],
        &mut rr_t,
        &mut drr,
        &mut drr_t,
    );
}

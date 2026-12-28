//! `CudaCompiler` against the batched CPU `Compiler`, on device 0.
#![cfg(all(feature = "cuda", feature = "llvm"))]

use std::sync::Arc;

use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DeviceRepr};
use diffsl::execution::scalar::Scalar;
use diffsl::{Compiler, CudaCompiler, DeviceSlice, LlvmModule};

/// Several stages (`s` before `F`), libdevice math, per-lane inputs and an output.
const MODEL: &str = "
in_i { a = 1, b = 2 }
u_i { x = 1, y = 2, z = 3 }
s_i { a * sin(u_i) }
r { s_i[0] + s_i[1] + exp(-z) }
F_i { -s_i + b * r * u_i }
out_i { x + y, z * a * r }
";

struct Device {
    stream: Arc<CudaStream>,
}

impl Device {
    fn new() -> Self {
        let ctx = CudaContext::new(0).unwrap();
        Self {
            stream: ctx.default_stream(),
        }
    }
    fn upload<T: DeviceRepr>(&self, v: &[T]) -> CudaSlice<T> {
        self.stream.clone_htod(v).unwrap()
    }
    fn download<T: DeviceRepr>(&self, s: &CudaSlice<T>) -> Vec<T> {
        self.stream.clone_dtoh(s).unwrap()
    }
    fn slice<T: DeviceRepr>(&self, s: &CudaSlice<T>) -> DeviceSlice<T> {
        let (ptr, _sync) = s.device_ptr(&self.stream);
        DeviceSlice::new(ptr, s.len())
    }
}

fn assert_close<T: Scalar + Into<f64>>(a: &[T], b: &[T], name: &str) {
    assert_eq!(a.len(), b.len(), "{name}");
    for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
        let (x, y): (f64, f64) = (x.into(), y.into());
        assert!(
            (x - y).abs() <= 1e-5 + 1e-4 * y.abs(),
            "{name}[{i}]: {x} != {y}"
        );
    }
}

fn check<T: Scalar + DeviceRepr + Into<f64>>() {
    let device = Device::new();
    let stream = device.stream.cu_stream();
    let cpu = Compiler::<LlvmModule, T>::from_discrete_str(MODEL, Default::default()).unwrap();
    let mut gpu = CudaCompiler::<T>::from_discrete_str(MODEL, Default::default(), 0).unwrap();
    let (n, np, nout, nd, _, _, _) = cpu.get_dims();
    assert_eq!(gpu.get_dims(), cpu.get_dims());
    // 37 lanes: not a whole number of blocks for any threads per lane
    let (nb, nk) = (37, 3);
    let l = nb * nk;
    let val = |i: usize| T::from_f64(0.3 + 0.01 * (i % 50) as f64).unwrap();
    let zeros = |n: usize| vec![T::zero(); n];
    let t = T::from_f64(0.5).unwrap();

    let inputs: Vec<T> = (0..np * nb).map(val).collect();
    let mut data = zeros(nd * nb);
    cpu.set_inputs(&inputs, &mut data, 0);
    let mut yy = zeros(n * nb);
    cpu.set_u0(&mut yy, &mut data);
    let y0 = yy.clone();
    yy.iter_mut()
        .enumerate()
        .for_each(|(i, y)| *y = *y + val(i));
    let mut rr = zeros(n * nb);
    cpu.rhs(t, &yy, &mut data, &mut rr);
    let mut out = zeros(nout * nb);
    cpu.calc_out(t, &yy, &mut data, &mut out);
    let dyy: Vec<T> = (0..n * l).map(val).collect();
    let mut ddata = zeros(nd * l);
    let mut drr = zeros(n * l);
    cpu.rhs_grad(t, &yy, &dyy, &mut data, &mut ddata, &rr, &mut drr);
    let mut ryy = zeros(n * l);
    let mut rdata = zeros(nd * l);
    let mut adj: Vec<T> = (0..n * l).map(val).collect();
    cpu.rhs_rgrad(t, &yy, &mut ryy, &mut data, &mut rdata, &rr, &mut adj);
    let mut sdata = zeros(nd * l);
    cpu.set_inputs_grad(&inputs, &dyy[..np * nb], &data, &mut sdata, 0);
    let mut sdrr = zeros(n * l);
    cpu.rhs_sgrad(t, &yy, &mut data, &mut sdata, &rr, &mut sdrr);

    for tpl in [1, 2, 32, 256] {
        gpu.set_threads_per_lane(Some(tpl));
        let d_inputs = device.upload(&inputs);
        let d_data = device.upload(&zeros(nd * nb));
        gpu.set_inputs(device.slice(&d_inputs), device.slice(&d_data), 0, stream);
        let d_y0 = device.upload(&zeros(n * nb));
        gpu.set_u0(device.slice(&d_y0), device.slice(&d_data), stream);
        assert_close(&device.download(&d_y0), &y0, "set_u0");

        let d_yy = device.upload(&yy);
        let d_rr = device.upload(&zeros(n * nb));
        gpu.rhs(
            t,
            device.slice(&d_yy),
            device.slice(&d_data),
            device.slice(&d_rr),
            stream,
        );
        assert_close(&device.download(&d_rr), &rr, "rhs");

        let d_out = device.upload(&zeros(nout * nb));
        gpu.calc_out(
            t,
            device.slice(&d_yy),
            device.slice(&d_data),
            device.slice(&d_out),
            stream,
        );
        assert_close(&device.download(&d_out), &out, "calc_out");

        let d_dyy = device.upload(&dyy);
        let d_ddata = device.upload(&zeros(nd * l));
        let d_drr = device.upload(&zeros(n * l));
        gpu.rhs_grad(
            t,
            device.slice(&d_yy),
            device.slice(&d_dyy),
            device.slice(&d_data),
            device.slice(&d_ddata),
            device.slice(&d_rr),
            device.slice(&d_drr),
            stream,
        );
        assert_close(&device.download(&d_drr), &drr, "rhs_grad");

        let d_ryy = device.upload(&zeros(n * l));
        let d_rdata = device.upload(&zeros(nd * l));
        let d_adj = device.upload(&(0..n * l).map(val).collect::<Vec<_>>());
        gpu.rhs_rgrad(
            t,
            device.slice(&d_yy),
            device.slice(&d_ryy),
            device.slice(&d_data),
            device.slice(&d_rdata),
            device.slice(&d_rr),
            device.slice(&d_adj),
            stream,
        );
        assert_close(&device.download(&d_ryy), &ryy, "rhs_rgrad");

        let d_dinputs = device.upload(&dyy[..np * nb]);
        let d_sdata = device.upload(&zeros(nd * l));
        gpu.set_inputs_grad(
            device.slice(&d_inputs),
            device.slice(&d_dinputs),
            device.slice(&d_data),
            device.slice(&d_sdata),
            0,
            stream,
        );
        let d_sdrr = device.upload(&zeros(n * l));
        gpu.rhs_sgrad(
            t,
            device.slice(&d_yy),
            device.slice(&d_data),
            device.slice(&d_sdata),
            device.slice(&d_rr),
            device.slice(&d_sdrr),
            stream,
        );
        assert_close(&device.download(&d_sdrr), &sdrr, "rhs_sgrad");
    }
}

#[test]
fn cuda_matches_cpu_f64() {
    check::<f64>();
}

#[test]
fn cuda_matches_cpu_f32() {
    check::<f32>();
}

#[test]
#[should_panic(expected = "must have the 6 lanes of the call")]
fn cuda_rejects_a_written_arg_with_fewer_lanes() {
    let device = Device::new();
    let gpu = CudaCompiler::<f64>::from_discrete_str(MODEL, Default::default(), 0).unwrap();
    let (n, _, _, nd, _, _, _) = gpu.get_dims();
    let yy = device.upload(&vec![0.0; n * 6]);
    let data = device.upload(&vec![0.0; nd * 6]);
    let rr = device.upload(&vec![0.0; n * 3]);
    let (yy, data, rr) = (device.slice(&yy), device.slice(&data), device.slice(&rr));
    gpu.rhs_grad(0.0, yy, yy, data, data, rr, rr, device.stream.cu_stream());
}

#[test]
fn cuda_compiles_a_large_model() {
    let n = 100;
    let code = format!(
        "D_ij {{ (0..{m},1..{n}): 1.0, (0..{n},0..{n}): -2.0, (1..{n},0..{m}): 1.0 }}
        u_i {{ (0:{n}): 1 }}
        F_i {{ D_ij * u_j }}",
        m = n - 1
    );
    let gpu = CudaCompiler::<f64>::from_discrete_str(&code, Default::default(), 0).unwrap();
    assert_eq!(gpu.number_of_states(), n);
}

#[test]
fn cuda_mass_matches_cpu() {
    let code = "
        in_i { a = 2, b = 3 }
        u_i { x = 1, y = 1 }
        dudt_i { dxdt = 0, dydt = 0 }
        q_i { t * a, t * t * b }
        M_i { q_i[N] * (dxdt + 2 * dydt), q_i[N] * sin(dydt) }
        F_i { x, y }
        out_i { x }
    ";
    let device = Device::new();
    let stream = device.stream.cu_stream();
    let cpu = Compiler::<LlvmModule, f64>::from_discrete_str(code, Default::default()).unwrap();
    let mut gpu = CudaCompiler::<f64>::from_discrete_str(code, Default::default(), 0).unwrap();
    let (n, np, _, nd, _, has_mass, _) = cpu.get_dims();
    assert!(has_mass && gpu.has_mass());
    let (nb, nk) = (37, 3);
    let l = nb * nk;
    let val = |i: usize| 0.3 + 0.01 * (i % 50) as f64;
    let t = 0.7;

    let inputs: Vec<f64> = (0..np * nb).map(val).collect();
    let mut data = vec![0.0; nd * nb];
    cpu.set_inputs(&inputs, &mut data, 0);
    let v: Vec<f64> = (0..n * nb).map(val).collect();
    let mut mv = vec![0.0; n * nb];
    cpu.mass(t, &v, &mut data, &mut mv);
    let lam: Vec<f64> = (0..n * l).map(|i| val(i) - 0.5).collect();
    let mut dv = vec![0.0; n * l];
    let mut ddata = vec![0.0; nd * l];
    cpu.mass_rgrad(t, &mut dv, &mut data, &mut ddata, &mut lam.clone());

    for tpl in [1, 2, 32] {
        gpu.set_threads_per_lane(Some(tpl));
        let d_inputs = device.upload(&inputs);
        let d_data = device.upload(&vec![0.0; nd * nb]);
        gpu.set_inputs(device.slice(&d_inputs), device.slice(&d_data), 0, stream);
        let d_v = device.upload(&v);
        let d_mv = device.upload(&vec![0.0; n * nb]);
        gpu.mass(
            t,
            device.slice(&d_v),
            device.slice(&d_data),
            device.slice(&d_mv),
            stream,
        );
        assert_close(&device.download(&d_mv), &mv, "mass");

        let d_dv = device.upload(&vec![0.0; n * l]);
        let d_ddata = device.upload(&vec![0.0; nd * l]);
        let d_lam = device.upload(&lam);
        gpu.mass_rgrad(
            t,
            device.slice(&d_dv),
            device.slice(&d_data),
            device.slice(&d_ddata),
            device.slice(&d_lam),
            stream,
        );
        assert_close(&device.download(&d_dv), &dv, "mass_rgrad");
    }
}

#[test]
#[should_panic(expected = "Model does not have a mass function")]
fn cuda_mass_rgrad_without_mass_panics() {
    let device = Device::new();
    let gpu = CudaCompiler::<f64>::from_discrete_str(MODEL, Default::default(), 0).unwrap();
    let s = device.slice(&device.upload(&[0.0; 3]));
    gpu.mass_rgrad(0.0, s, s, s, s, device.stream.cu_stream());
}

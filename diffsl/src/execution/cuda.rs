//! Models compiled to PTX and run on a CUDA device, with the same functions as [crate::Compiler].

use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use cudarc::driver::{result, sys, CudaContext, CudaFunction, CudaModule, CudaSlice, DevicePtr};
use cudarc::nvrtc::Ptx;

use super::compiler::CompilerOptions;
use super::lanes::{ArgShape, Lanes};
use super::llvm::codegen::LlvmModule;
use super::scalar::Scalar;
use crate::discretise::DiscreteModel;
use crate::parser::parse_ds_string;

/// Threads per block of every launch.
const BLOCK_SIZE: u32 = 256;

/// `len` elements of type `T` at the device address `ptr`.
#[derive(Clone, Copy, Debug)]
pub struct DeviceSlice<T> {
    pub ptr: sys::CUdeviceptr,
    pub len: usize,
    _marker: PhantomData<T>,
}

impl<T> DeviceSlice<T> {
    pub fn new(ptr: sys::CUdeviceptr, len: usize) -> Self {
        Self {
            ptr,
            len,
            _marker: PhantomData,
        }
    }
}

/// An arg of a kernel, after the `(nlanes, threads_per_lane)` args.
enum KernelArg<T> {
    Real(T),
    Int(u32),
    Slice {
        slice: DeviceSlice<T>,
        lane_len: usize,
        mutable: bool,
        name: &'static str,
    },
    /// A pointer arg that the function does not read.
    Null,
}

/// A model compiled for a CUDA device. The functions have the args of the [crate::Compiler]
/// functions of the same name, with device memory for each slice, and batch lanes in the same
/// way (see [crate::execution::lanes]). They enqueue a kernel on `stream`, a stream of the
/// primary context of the device, and return at once.
///
/// One kernel runs a lane with a group of threads of one block. Several lanes of the call that
/// read one lane of `data` all write the same values to it, which is safe; every other arg that
/// the function writes must have every lane of the call.
pub struct CudaCompiler<T: Scalar> {
    ctx: Arc<CudaContext>,
    _module: Arc<CudaModule>,
    kernels: HashMap<String, CudaFunction>,
    dims: (usize, usize, usize, usize, usize, bool, bool),
    threads_per_lane: Option<u32>,
    /// One lane of zero states, the primal `v` of `mass_rgrad`, and its address.
    _zero_state: CudaSlice<u8>,
    zero_state_ptr: sys::CUdeviceptr,
    _marker: PhantomData<T>,
}

impl<T: Scalar> CudaCompiler<T> {
    pub fn from_discrete_str(code: &str, options: CompilerOptions, ordinal: usize) -> Result<Self> {
        let model = parse_ds_string(code).map_err(|e| anyhow!(e.to_string()))?;
        let model = DiscreteModel::build("diffsl_cuda", &model)
            .map_err(|e| anyhow!(e.as_error_message(code)))?;
        Self::from_discrete_model(&model, options, ordinal, Some(code))
    }

    /// Compiles `model` for device `ordinal`, at the device's compute capability.
    pub fn from_discrete_model(
        model: &DiscreteModel,
        options: CompilerOptions,
        ordinal: usize,
        code: Option<&str>,
    ) -> Result<Self> {
        let ctx = CudaContext::new(ordinal)?;
        let (major, minor) = ctx.compute_capability()?;
        let arch = format!("sm_{major}{minor}");
        let ptx = LlvmModule::to_ptx(model, options, T::as_real_type(), &arch, code)?;
        let module = ctx.load_module(Ptx::from_src(ptx.ptx))?;
        let kernels = super::llvm::codegen::KERNEL_FUNCTIONS
            .iter()
            .filter_map(|name| {
                let kernel = module.load_function(&format!("{name}_kernel")).ok()?;
                Some((name.to_string(), kernel))
            })
            .collect();
        let stream = ctx.default_stream();
        let zero_state = stream.alloc_zeros::<u8>((ptx.dims.0 * size_of::<T>()).max(1))?;
        stream.synchronize()?;
        let zero_state_ptr = zero_state.device_ptr(&stream).0;
        Ok(Self {
            ctx,
            _module: module,
            kernels,
            dims: ptx.dims,
            threads_per_lane: None,
            _zero_state: zero_state,
            zero_state_ptr,
            _marker: PhantomData,
        })
    }

    /// Runs each lane with `n` threads (a power of two up to 256), rather than the default for the
    /// model. `None` restores the default.
    pub fn set_threads_per_lane(&mut self, n: Option<u32>) {
        if let Some(n) = n {
            assert!(
                n.is_power_of_two() && n <= BLOCK_SIZE,
                "threads per lane must be a power of two up to {BLOCK_SIZE}, got {n}"
            );
        }
        self.threads_per_lane = n;
    }

    /// The threads that run each lane.
    pub fn threads_per_lane(&self) -> u32 {
        self.threads_per_lane
            .unwrap_or_else(|| default_threads_per_lane(self.number_of_states()))
    }

    /// `(n_states, n_inputs, n_outputs, n_data, n_stop, has_mass, has_reset)`
    pub fn get_dims(&self) -> (usize, usize, usize, usize, usize, bool, bool) {
        self.dims
    }
    pub fn number_of_states(&self) -> usize {
        self.dims.0
    }
    pub fn number_of_parameters(&self) -> usize {
        self.dims.1
    }
    pub fn number_of_outputs(&self) -> usize {
        self.dims.2
    }
    pub fn data_len(&self) -> usize {
        self.dims.3
    }
    pub fn has_mass(&self) -> bool {
        self.dims.5
    }
    pub fn has_reset(&self) -> bool {
        self.dims.6
    }

    fn slice(&self, s: DeviceSlice<T>, lane_len: usize, name: &'static str) -> KernelArg<T> {
        KernelArg::Slice {
            slice: s,
            lane_len,
            mutable: false,
            name,
        }
    }
    fn slice_mut(&self, s: DeviceSlice<T>, lane_len: usize, name: &'static str) -> KernelArg<T> {
        KernelArg::Slice {
            slice: s,
            lane_len,
            mutable: true,
            name,
        }
    }
    fn state(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.0, name)
    }
    fn state_mut(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice_mut(s, self.dims.0, name)
    }
    fn data(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.3, name)
    }
    fn data_mut(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice_mut(s, self.dims.3, name)
    }
    fn inputs(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.1, name)
    }
    fn inputs_mut(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice_mut(s, self.dims.1, name)
    }
    fn out_mut(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice_mut(s, self.dims.2, name)
    }
    fn stop_mut(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice_mut(s, self.dims.4, name)
    }

    /// Enqueues `<name>_kernel` with `args`, over the lanes of the call.
    fn launch<const N: usize>(&self, name: &str, args: [KernelArg<T>; N], stream: sys::CUstream) {
        let kernel = self
            .kernels
            .get(name)
            .unwrap_or_else(|| panic!("model has no {name} function"));
        let shapes: Vec<ArgShape> = args
            .iter()
            .filter_map(|a| match a {
                KernelArg::Slice {
                    slice,
                    lane_len,
                    mutable,
                    name,
                } => Some(ArgShape {
                    len: slice.len,
                    lane_len: *lane_len,
                    mutable: *mutable,
                    name,
                }),
                _ => None,
            })
            .collect();
        let shapes: [ArgShape; N] = std::array::from_fn(|i| {
            shapes.get(i).copied().unwrap_or(ArgShape {
                len: 0,
                lane_len: 0,
                mutable: false,
                name: "",
            })
        });
        let lanes = Lanes::new(&shapes);
        let nlanes = lanes.nlanes();
        for (i, s) in shapes.iter().enumerate() {
            let arg_lanes = lanes.arg_lanes(i);
            if s.mutable && arg_lanes != 0 && arg_lanes != nlanes && s.name != "data" {
                panic!(
                    "On a CUDA device, arg {} must have the {} lanes of the call, got {}",
                    s.name, nlanes, arg_lanes
                );
            }
        }
        let unthreaded = name.starts_with("set_inputs") || name == "get_inputs";
        let tpl = if unthreaded {
            1
        } else {
            self.threads_per_lane()
        };
        let nthreads = u32::try_from(nlanes as u64 * tpl as u64).expect("too many lanes");

        // one 8-byte slot per kernel parameter, holding its value
        let mut slots: Vec<u64> = vec![nlanes as u64, tpl as u64];
        let mut shape_index = 0;
        for arg in &args {
            match arg {
                KernelArg::Real(v) => slots.push(to_slot(*v)),
                KernelArg::Int(v) => slots.push(*v as u64),
                KernelArg::Slice {
                    slice, lane_len, ..
                } => {
                    slots.push(slice.ptr);
                    slots.push(lanes.arg_lanes(shape_index) as u64);
                    slots.push(*lane_len as u64);
                    shape_index += 1;
                }
                KernelArg::Null => slots.extend([0, 0, 0]),
            }
        }
        let mut params: Vec<*mut c_void> = slots
            .iter_mut()
            .map(|s| s as *mut u64 as *mut c_void)
            .collect();
        let grid = (nthreads.div_ceil(BLOCK_SIZE), 1, 1);
        self.ctx
            .bind_to_thread()
            .expect("Failed to bind the CUDA context");
        // SAFETY: the slots follow the kernel's params (see `compile_kernel`), each value at the
        // start of its slot, and the shapes checked above keep every lane inside its slice
        unsafe {
            result::launch_kernel(
                kernel.cu_function(),
                grid,
                (BLOCK_SIZE, 1, 1),
                0,
                stream,
                &mut params,
            )
        }
        .unwrap_or_else(|e| panic!("Failed to launch {name}_kernel: {e}"));
    }

    pub fn set_u0(&self, yy: DeviceSlice<T>, data: DeviceSlice<T>, stream: sys::CUstream) {
        let args = [self.state_mut(yy, "yy"), self.data_mut(data, "data")];
        self.launch("set_u0", args, stream);
    }

    pub fn rhs(
        &self,
        t: T,
        yy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        rr: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        let args = [
            KernelArg::Real(t),
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.state_mut(rr, "rr"),
        ];
        self.launch("rhs", args, stream);
    }

    pub fn mass(
        &self,
        t: T,
        v: DeviceSlice<T>,
        data: DeviceSlice<T>,
        mv: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        if !self.has_mass() {
            panic!("Model does not have a mass function");
        }
        let args = [
            KernelArg::Real(t),
            self.state(v, "v"),
            self.data_mut(data, "data"),
            self.state_mut(mv, "mv"),
        ];
        self.launch("mass", args, stream);
    }

    pub fn calc_out(
        &self,
        t: T,
        yy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        out: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        let args = [
            KernelArg::Real(t),
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.out_mut(out, "out"),
        ];
        self.launch("calc_out", args, stream);
    }

    pub fn calc_stop(
        &self,
        t: T,
        yy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        stop: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        let args = [
            KernelArg::Real(t),
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.stop_mut(stop, "stop"),
        ];
        self.launch("calc_stop", args, stream);
    }

    pub fn reset(
        &self,
        t: T,
        yy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        reset: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        if reset.len == 0 {
            return;
        }
        let args = [
            KernelArg::Real(t),
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.state_mut(reset, "reset"),
        ];
        self.launch("reset", args, stream);
    }

    pub fn set_inputs(
        &self,
        inputs: DeviceSlice<T>,
        data: DeviceSlice<T>,
        model_index: u32,
        stream: sys::CUstream,
    ) {
        let args = [
            self.inputs(inputs, "inputs"),
            self.data_mut(data, "data"),
            KernelArg::Int(model_index),
        ];
        self.launch("set_inputs", args, stream);
    }

    pub fn get_inputs(&self, inputs: DeviceSlice<T>, data: DeviceSlice<T>, stream: sys::CUstream) {
        let args = [self.inputs_mut(inputs, "inputs"), self.data(data, "data")];
        self.launch("get_inputs", args, stream);
    }

    pub fn set_inputs_grad(
        &self,
        inputs: DeviceSlice<T>,
        dinputs: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        model_index: u32,
        stream: sys::CUstream,
    ) {
        let args = [
            self.inputs(inputs, "inputs"),
            self.inputs(dinputs, "dinputs"),
            self.data(data, "data"),
            self.data_mut(ddata, "ddata"),
            KernelArg::Int(model_index),
        ];
        self.launch("set_inputs_grad", args, stream);
    }

    pub fn set_inputs_rgrad(
        &self,
        inputs: DeviceSlice<T>,
        dinputs: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        model_index: u32,
        stream: sys::CUstream,
    ) {
        let args = [
            self.inputs(inputs, "inputs"),
            self.inputs_mut(dinputs, "dinputs"),
            self.data(data, "data"),
            self.data_mut(ddata, "ddata"),
            KernelArg::Int(model_index),
        ];
        self.launch("set_inputs_rgrad", args, stream);
    }

    /// `set_u0_grad`, `set_u0_rgrad` and `set_u0_sgrad`: `(yy, dyy, data, ddata)`.
    fn set_u0_derivative(
        &self,
        name: &str,
        yy: DeviceSlice<T>,
        dyy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
        ];
        self.launch(name, args, stream);
    }

    pub fn set_u0_grad(
        &self,
        yy: DeviceSlice<T>,
        dyy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        self.set_u0_derivative("set_u0_grad", yy, dyy, data, ddata, stream);
    }

    pub fn set_u0_rgrad(
        &self,
        yy: DeviceSlice<T>,
        dyy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        self.set_u0_derivative("set_u0_rgrad", yy, dyy, data, ddata, stream);
    }

    pub fn set_u0_sgrad(
        &self,
        yy: DeviceSlice<T>,
        dyy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        self.set_u0_derivative("set_u0_sgrad", yy, dyy, data, ddata, stream);
    }

    /// The forward (`dyy` read) and reverse (`dyy` written) derivatives in the state:
    /// `(t, yy, dyy, data, ddata, res, dres)`.
    #[allow(clippy::too_many_arguments)]
    fn state_derivative(
        &self,
        name: &str,
        reverse: bool,
        res_len: usize,
        t: T,
        yy: DeviceSlice<T>,
        dyy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        res: DeviceSlice<T>,
        dres: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        if dres.len == 0 {
            return;
        }
        let dyy = if reverse {
            self.state_mut(dyy, "dyy")
        } else {
            self.state(dyy, "dyy")
        };
        let args = [
            KernelArg::Real(t),
            self.state(yy, "yy"),
            dyy,
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.slice(res, res_len, "res"),
            self.slice_mut(dres, res_len, "dres"),
        ];
        self.launch(name, args, stream);
    }

    /// The derivatives in the inputs: `(t, yy, data, ddata, res, dres)`.
    #[allow(clippy::too_many_arguments)]
    fn sens_derivative(
        &self,
        name: &str,
        res_len: usize,
        t: T,
        yy: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        res: DeviceSlice<T>,
        dres: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        if dres.len == 0 {
            return;
        }
        let args = [
            KernelArg::Real(t),
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.slice(res, res_len, "res"),
            self.slice_mut(dres, res_len, "dres"),
        ];
        self.launch(name, args, stream);
    }

    pub fn mass_rgrad(
        &self,
        t: T,
        dv: DeviceSlice<T>,
        data: DeviceSlice<T>,
        ddata: DeviceSlice<T>,
        dmv: DeviceSlice<T>,
        stream: sys::CUstream,
    ) {
        if !self.has_mass() {
            panic!("Model does not have a mass function");
        }
        // the tensors that depend on `v` are computed, so it must be valid, but the mass function
        // is linear so its value has no effect. `mv` is not read: the result arg is `DupNoNeed`
        let v = DeviceSlice::new(self.zero_state_ptr, self.number_of_states());
        let args = [
            KernelArg::Real(t),
            self.state(v, "v"),
            self.state_mut(dv, "dv"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            KernelArg::Null,
            self.state_mut(dmv, "dmv"),
        ];
        self.launch("mass_rgrad", args, stream);
    }
}

/// The `*_grad`, `*_rgrad`, `*_sgrad` and `*_srgrad` functions of `rhs`, `calc_out`, `calc_stop`
/// and `reset`, with the args of the [crate::Compiler] functions.
macro_rules! derivatives {
    ($($fn_name:ident, $kernel:literal, $kind:ident, $len:expr;)*) => {
        impl<T: Scalar> CudaCompiler<T> {
            $(derivatives!(@one $fn_name, $kernel, $kind, $len);)*
        }
    };
    (@one $fn_name:ident, $kernel:literal, state, $len:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $fn_name(
            &self,
            t: T,
            yy: DeviceSlice<T>,
            dyy: DeviceSlice<T>,
            data: DeviceSlice<T>,
            ddata: DeviceSlice<T>,
            res: DeviceSlice<T>,
            dres: DeviceSlice<T>,
            stream: sys::CUstream,
        ) {
            let reverse = $kernel.ends_with("_rgrad");
            let len = $len(self);
            self.state_derivative($kernel, reverse, len, t, yy, dyy, data, ddata, res, dres, stream);
        }
    };
    (@one $fn_name:ident, $kernel:literal, sens, $len:expr) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $fn_name(
            &self,
            t: T,
            yy: DeviceSlice<T>,
            data: DeviceSlice<T>,
            ddata: DeviceSlice<T>,
            res: DeviceSlice<T>,
            dres: DeviceSlice<T>,
            stream: sys::CUstream,
        ) {
            let len = $len(self);
            self.sens_derivative($kernel, len, t, yy, data, ddata, res, dres, stream);
        }
    };
}

fn n_states<T: Scalar>(c: &CudaCompiler<T>) -> usize {
    c.dims.0
}
fn n_out<T: Scalar>(c: &CudaCompiler<T>) -> usize {
    c.dims.2
}
fn n_stop<T: Scalar>(c: &CudaCompiler<T>) -> usize {
    c.dims.4
}

derivatives! {
    rhs_grad, "rhs_grad", state, n_states;
    rhs_rgrad, "rhs_rgrad", state, n_states;
    rhs_sgrad, "rhs_sgrad", sens, n_states;
    rhs_srgrad, "rhs_srgrad", sens, n_states;
    calc_out_grad, "calc_out_grad", state, n_out;
    calc_out_rgrad, "calc_out_rgrad", state, n_out;
    calc_out_sgrad, "calc_out_sgrad", sens, n_out;
    calc_out_srgrad, "calc_out_srgrad", sens, n_out;
    calc_stop_grad, "calc_stop_grad", state, n_stop;
    calc_stop_rgrad, "calc_stop_rgrad", state, n_stop;
    calc_stop_sgrad, "calc_stop_sgrad", sens, n_stop;
    calc_stop_srgrad, "calc_stop_srgrad", sens, n_stop;
    reset_grad, "reset_grad", state, n_states;
    reset_rgrad, "reset_rgrad", state, n_states;
    reset_sgrad, "reset_sgrad", sens, n_states;
    reset_srgrad, "reset_srgrad", sens, n_states;
}

/// The bits of `v` in the low bytes of a slot.
fn to_slot<T: Copy>(v: T) -> u64 {
    let mut slot = 0u64;
    assert!(size_of::<T>() <= size_of::<u64>());
    // SAFETY: `T` fits in the slot, which is aligned for any scalar
    unsafe { (&mut slot as *mut u64 as *mut T).write(v) };
    slot
}

/// Threads per lane for a model with `nstates` states. On an A40 (benches/cuda_threads_per_lane.rs)
/// this is within 20% of the fastest choice for 1 to 1024 states and 1e2 to 1e5 lanes.
fn default_threads_per_lane(nstates: usize) -> u32 {
    (nstates.next_power_of_two() as u32).clamp(1, BLOCK_SIZE)
}

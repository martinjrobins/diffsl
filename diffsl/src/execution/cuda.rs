//! Models compiled to PTX and run on a CUDA device, with the same functions as [crate::Compiler].

use std::collections::HashMap;
use std::ffi::c_void;
use std::marker::PhantomData;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use cudarc::driver::{
    result, sys, CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr,
};
use cudarc::nvrtc::Ptx;

#[cfg(feature = "llvm")]
use super::compiler::CompilerOptions;
use super::lanes::{ArgShape, Lanes, Layout};
#[cfg(feature = "llvm")]
use super::llvm::codegen::LlvmModule;
use super::ptx::{is_unthreaded, PtxModule, KERNEL_FUNCTIONS};
use super::scalar::Scalar;
#[cfg(feature = "llvm")]
use crate::discretise::DiscreteModel;
#[cfg(feature = "llvm")]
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

    /// The memory of `s`, used on `stream`.
    pub fn from_cuda(s: &CudaSlice<T>, stream: &Arc<CudaStream>) -> Self {
        Self::new(s.device_ptr(stream).0, s.len())
    }
}

/// An arg of a kernel, after the `(nlanes, threads_per_lane, lane_offset)` args.
enum KernelArg<T> {
    Real(T),
    Int(u32),
    Slice(sys::CUdeviceptr, ArgShape),
    /// A pointer arg that the function does not read.
    Null,
}

impl<T> KernelArg<T> {
    /// Marks a slice arg as written by the call.
    fn mutable(mut self) -> Self {
        if let KernelArg::Slice(_, shape) = &mut self {
            shape.mutable = true;
        }
        self
    }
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
    #[cfg(feature = "llvm")]
    pub fn from_discrete_str(code: &str, options: CompilerOptions, ordinal: usize) -> Result<Self> {
        let model = parse_ds_string(code).map_err(|e| anyhow!(e.to_string()))?;
        let model = DiscreteModel::build("diffsl_cuda", &model)
            .map_err(|e| anyhow!(e.as_error_message(code)))?;
        Self::from_discrete_model(&model, options, ordinal, Some(code))
    }

    /// Compiles `model` for device `ordinal`, at the device's compute capability.
    #[cfg(feature = "llvm")]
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
        Self::load(ptx, ctx)
    }

    /// Loads a compiled model on device `ordinal`, whose compute capability must be at least the
    /// `arch` of `LlvmModule::to_ptx`. Fails if the model does not have the real type `T`. Does not
    /// need the `llvm` feature.
    pub fn from_ptx(ptx: PtxModule, ordinal: usize) -> Result<Self> {
        Self::load(ptx, CudaContext::new(ordinal)?)
    }

    fn load(ptx: PtxModule, ctx: Arc<CudaContext>) -> Result<Self> {
        if ptx.real_type != T::as_real_type() {
            return Err(anyhow!(
                "Expected a model with real type {}, got {}",
                T::as_real_type().as_str(),
                ptx.real_type.as_str()
            ));
        }
        let module = ctx.load_module(Ptx::from_src(ptx.ptx))?;
        let kernels = KERNEL_FUNCTIONS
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

    /// True if the module has the second-order derivative functions (compiled with
    /// [second_order](crate::execution::compiler::CompilerOptions::second_order)).
    pub fn supports_second_order_autodiff(&self) -> bool {
        self.kernels.contains_key("rhs_grad_grad")
    }

    fn slice(&self, s: DeviceSlice<T>, lane_len: usize, name: &'static str) -> KernelArg<T> {
        let shape = ArgShape {
            layout: Layout::Contiguous { len: s.len },
            lane_len,
            mutable: false,
            name,
        };
        KernelArg::Slice(s.ptr, shape)
    }
    fn state(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.0, name)
    }
    fn data(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.3, name)
    }
    fn inputs(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.1, name)
    }
    fn out(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.2, name)
    }
    fn stop(&self, s: DeviceSlice<T>, name: &'static str) -> KernelArg<T> {
        self.slice(s, self.dims.4, name)
    }

    /// Enqueues `<name>_kernel` with `args`, over the lanes of the call.
    fn launch<const N: usize>(&self, name: &str, args: [KernelArg<T>; N], stream: sys::CUstream) {
        let kernel = self
            .kernels
            .get(name)
            .unwrap_or_else(|| panic!("model has no {name} function"));
        // scalar args get an unbatched shape, so shape `i` is that of arg `i`
        let shapes = args.each_ref().map(|a| match a {
            KernelArg::Slice(_, shape) => *shape,
            _ => ArgShape {
                layout: Layout::Contiguous { len: 0 },
                lane_len: 0,
                mutable: false,
                name: "",
            },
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
        let tpl = if is_unthreaded(name) {
            1
        } else {
            self.threads_per_lane()
        };
        let nlanes32 = u32::try_from(nlanes).expect("too many lanes");

        // one 8-byte slot per kernel parameter, holding its value; slot 2 is the lane offset
        let mut slots: Vec<u64> = vec![nlanes as u64, tpl as u64, 0];
        for (i, arg) in args.iter().enumerate() {
            match arg {
                KernelArg::Real(v) => slots.push(to_slot(*v)),
                KernelArg::Int(v) => slots.push(*v as u64),
                KernelArg::Slice(ptr, shape) => {
                    slots.extend([*ptr, lanes.arg_lanes(i) as u64, shape.lane_len as u64]);
                }
                KernelArg::Null => slots.extend([0, 0, 0]),
            }
        }
        self.ctx
            .bind_to_thread()
            .expect("Failed to bind the CUDA context");
        // every thread of a block must run a lane, so the lanes that don't fill a block run in a
        // smaller block of their own
        let lanes_per_block = BLOCK_SIZE / tpl;
        let full_blocks = nlanes32 / lanes_per_block;
        let rest = nlanes32 % lanes_per_block;
        let launches = [
            (full_blocks, lanes_per_block, 0),
            (1, rest, full_blocks * lanes_per_block),
        ];
        for (blocks, lanes, lane_offset) in launches {
            if blocks == 0 || lanes == 0 {
                continue;
            }
            slots[2] = lane_offset as u64;
            let mut params: Vec<*mut c_void> = slots
                .iter_mut()
                .map(|s| s as *mut u64 as *mut c_void)
                .collect();
            // SAFETY: `params` points to `slots`, which follow the kernel's params (see
            // `compile_kernel`), each value at the start of its slot. The launch copies them.
            unsafe {
                result::launch_kernel(
                    kernel.cu_function(),
                    (blocks, 1, 1),
                    (lanes * tpl, 1, 1),
                    0,
                    stream,
                    &mut params,
                )
            }
            .unwrap_or_else(|e| panic!("Failed to launch {name}_kernel: {e}"));
        }
    }

    pub fn set_u0(&self, yy: DeviceSlice<T>, data: DeviceSlice<T>, stream: sys::CUstream) {
        let args = [
            self.state(yy, "yy").mutable(),
            self.data(data, "data").mutable(),
        ];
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
            self.data(data, "data").mutable(),
            self.state(rr, "rr").mutable(),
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
            self.data(data, "data").mutable(),
            self.state(mv, "mv").mutable(),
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
            self.data(data, "data").mutable(),
            self.out(out, "out").mutable(),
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
            self.data(data, "data").mutable(),
            self.stop(stop, "stop").mutable(),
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
            self.data(data, "data").mutable(),
            self.state(reset, "reset").mutable(),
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
            self.data(data, "data").mutable(),
            KernelArg::Int(model_index),
        ];
        self.launch("set_inputs", args, stream);
    }

    pub fn get_inputs(&self, inputs: DeviceSlice<T>, data: DeviceSlice<T>, stream: sys::CUstream) {
        let args = [
            self.inputs(inputs, "inputs").mutable(),
            self.data(data, "data"),
        ];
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
            self.data(ddata, "ddata").mutable(),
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
            self.inputs(dinputs, "dinputs").mutable(),
            self.data(data, "data"),
            self.data(ddata, "ddata").mutable(),
            KernelArg::Int(model_index),
        ];
        self.launch("set_inputs_rgrad", args, stream);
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
            self.state(dyy, "dyy").mutable()
        } else {
            self.state(dyy, "dyy")
        };
        let args = [
            KernelArg::Real(t),
            self.state(yy, "yy"),
            dyy,
            self.data(data, "data").mutable(),
            self.data(ddata, "ddata").mutable(),
            self.slice(res, res_len, "res"),
            self.slice(dres, res_len, "dres").mutable(),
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
            self.data(data, "data").mutable(),
            self.data(ddata, "ddata").mutable(),
            self.slice(res, res_len, "res"),
            self.slice(dres, res_len, "dres").mutable(),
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
            self.state(dv, "dv").mutable(),
            self.data(data, "data").mutable(),
            self.data(ddata, "ddata").mutable(),
            KernelArg::Null,
            self.state(dmv, "dmv").mutable(),
        ];
        self.launch("mass_rgrad", args, stream);
    }
}

/// The `*_grad`, `*_rgrad`, `*_sgrad` and `*_srgrad` functions of `rhs`, `calc_out`, `calc_stop`
/// and `reset`, with the args of the [crate::Compiler] functions.
macro_rules! derivatives {
    ($($fn_name:ident, $kind:ident $(, $dim:tt)?;)*) => {
        impl<T: Scalar> CudaCompiler<T> {
            $(derivatives!(@one $fn_name, $kind $(, $dim)?);)*
        }
    };
    (@one $fn_name:ident, set_u0) => {
        /// `(yy, dyy, data, ddata)`
        pub fn $fn_name(
            &self,
            yy: DeviceSlice<T>,
            dyy: DeviceSlice<T>,
            data: DeviceSlice<T>,
            ddata: DeviceSlice<T>,
            stream: sys::CUstream,
        ) {
            let args = [
                self.state(yy, "yy"),
                self.state(dyy, "dyy").mutable(),
                self.data(data, "data").mutable(),
                self.data(ddata, "ddata").mutable(),
            ];
            self.launch(stringify!($fn_name), args, stream);
        }
    };
    (@one $fn_name:ident, state, $dim:tt) => {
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
            let name = stringify!($fn_name);
            let len = self.dims.$dim;
            self.state_derivative(name, name.ends_with("_rgrad"), len, t, yy, dyy, data, ddata, res, dres, stream);
        }
    };
    (@one $fn_name:ident, sens, $dim:tt) => {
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
            let len = self.dims.$dim;
            self.sens_derivative(stringify!($fn_name), len, t, yy, data, ddata, res, dres, stream);
        }
    };
}

derivatives! {
    set_u0_grad, set_u0;
    set_u0_rgrad, set_u0;
    set_u0_sgrad, set_u0;
    rhs_grad, state, 0;
    rhs_rgrad, state, 0;
    rhs_sgrad, sens, 0;
    rhs_srgrad, sens, 0;
    calc_out_grad, state, 2;
    calc_out_rgrad, state, 2;
    calc_out_sgrad, sens, 2;
    calc_out_srgrad, sens, 2;
    calc_stop_grad, state, 4;
    calc_stop_rgrad, state, 4;
    calc_stop_sgrad, sens, 4;
    calc_stop_srgrad, sens, 4;
    reset_grad, state, 0;
    reset_rgrad, state, 0;
    reset_sgrad, sens, 0;
    reset_srgrad, sens, 0;
}

/// The second-order functions, with the args of the [crate::Compiler] functions.
macro_rules! second_derivatives {
    ($($fn_name:ident, $kind:ident $(, $dim:tt)?;)*) => {
        impl<T: Scalar> CudaCompiler<T> {
            $(second_derivatives!(@one $fn_name, $kind $(, $dim)?);)*
        }
    };
    (@one $fn_name:ident, set_u0) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $fn_name(
            &self,
            yy: DeviceSlice<T>,
            yy_t: DeviceSlice<T>,
            dyy: DeviceSlice<T>,
            dyy_t: DeviceSlice<T>,
            data: DeviceSlice<T>,
            data_t: DeviceSlice<T>,
            ddata: DeviceSlice<T>,
            ddata_t: DeviceSlice<T>,
            stream: sys::CUstream,
        ) {
            let args = [
                self.state(yy, "yy"),
                self.state(yy_t, "yy_t").mutable(),
                self.state(dyy, "dyy").mutable(),
                self.state(dyy_t, "dyy_t").mutable(),
                self.data(data, "data").mutable(),
                self.data(data_t, "data_t").mutable(),
                self.data(ddata, "ddata").mutable(),
                self.data(ddata_t, "ddata_t").mutable(),
            ];
            self.launch(stringify!($fn_name), args, stream);
        }
    };
    // `dyy` and `dyy_t` are read
    (@one $fn_name:ident, forward, $dim:tt) => {
        second_derivatives!(@result $fn_name, $dim, dyy, dyy_t);
    };
    // `dyy` and `dyy_t` are written
    (@one $fn_name:ident, reverse, $dim:tt) => {
        second_derivatives!(@result $fn_name, $dim, dyy mutable, dyy_t mutable);
    };
    (@one $fn_name:ident, sens, $dim:tt) => {
        second_derivatives!(@result $fn_name, $dim,);
    };
    (@result $fn_name:ident, $dim:tt, $($dyy:ident $($mutable:ident)?),*) => {
        #[allow(clippy::too_many_arguments)]
        pub fn $fn_name(
            &self,
            t: T,
            yy: DeviceSlice<T>,
            yy_t: DeviceSlice<T>,
            $($dyy: DeviceSlice<T>,)*
            data: DeviceSlice<T>,
            data_t: DeviceSlice<T>,
            ddata: DeviceSlice<T>,
            ddata_t: DeviceSlice<T>,
            res: DeviceSlice<T>,
            res_t: DeviceSlice<T>,
            dres: DeviceSlice<T>,
            dres_t: DeviceSlice<T>,
            stream: sys::CUstream,
        ) {
            if dres.len == 0 {
                return;
            }
            let len = self.dims.$dim;
            let args = [
                KernelArg::Real(t),
                self.state(yy, "yy"),
                self.state(yy_t, "yy_t"),
                $(self.state($dyy, stringify!($dyy))$(.$mutable())?,)*
                self.data(data, "data").mutable(),
                self.data(data_t, "data_t").mutable(),
                self.data(ddata, "ddata").mutable(),
                self.data(ddata_t, "ddata_t").mutable(),
                self.slice(res, len, "res"),
                self.slice(res_t, len, "res_t").mutable(),
                self.slice(dres, len, "dres").mutable(),
                self.slice(dres_t, len, "dres_t").mutable(),
            ];
            self.launch(stringify!($fn_name), args, stream);
        }
    };
}

second_derivatives! {
    set_u0_grad_grad, set_u0;
    set_u0_rgrad_grad, set_u0;
    rhs_grad_grad, forward, 0;
    rhs_rgrad_grad, reverse, 0;
    rhs_srgrad_grad, sens, 0;
    calc_out_grad_grad, forward, 2;
    calc_out_rgrad_grad, reverse, 2;
    calc_out_srgrad_grad, sens, 2;
    calc_stop_grad_grad, forward, 4;
    calc_stop_rgrad_grad, reverse, 4;
    calc_stop_srgrad_grad, sens, 4;
    reset_grad_grad, forward, 0;
    reset_rgrad_grad, reverse, 0;
    reset_srgrad_grad, sens, 0;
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

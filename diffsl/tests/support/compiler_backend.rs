//! The host-slice API of [Compiler], as a trait over the backends, so that one test runs on
//! Cranelift, LLVM and CUDA.

use anyhow::Result;
use diffsl::{
    discretise::DiscreteModel,
    execution::{
        compiler::CompilerOptions,
        module::{CodegenModuleCompile, CodegenModuleJit},
        scalar::Scalar,
    },
    Compiler,
};

/// Declares the methods of [Backend] and implements them for [Compiler] by delegation.
macro_rules! backend {
    ($( fn $name:ident(&self $(, $arg:ident: $ty:ty)* $(,)?) $(-> $ret:ty)?; )*) => {
        pub trait Backend<T: Scalar>: Sized + Send + Sync + 'static {
            fn from_discrete_model(
                model: &DiscreteModel,
                options: CompilerOptions,
                code: Option<&str>,
            ) -> Result<Self>;
            fn from_discrete_str(code: &str, options: CompilerOptions) -> Result<Self>;
            fn get_tensor_data<'a>(&self, name: &str, data: &'a [T]) -> Option<&'a [T]>;
            fn get_tensor_data_mut<'a>(&self, name: &str, data: &'a mut [T])
                -> Option<&'a mut [T]>;
            fn get_constants_data(&self, name: &str) -> Option<&[T]>;
            fn number_of_stop(&self) -> usize {
                self.get_dims().4
            }
            $(
                #[allow(clippy::too_many_arguments, dead_code)]
                fn $name(&self $(, $arg: $ty)*) $(-> $ret)?;
            )*
        }

        impl<M: CodegenModuleCompile + CodegenModuleJit + 'static, T: Scalar + 'static> Backend<T> for Compiler<M, T>
        where
            Compiler<M, T>: Send + Sync,
        {
            fn from_discrete_model(
                model: &DiscreteModel,
                options: CompilerOptions,
                code: Option<&str>,
            ) -> Result<Self> {
                Compiler::from_discrete_model(model, options, code)
            }
            fn from_discrete_str(code: &str, options: CompilerOptions) -> Result<Self> {
                Compiler::from_discrete_str(code, options)
            }
            fn get_tensor_data<'a>(&self, name: &str, data: &'a [T]) -> Option<&'a [T]> {
                Compiler::get_tensor_data(self, name, data)
            }
            fn get_tensor_data_mut<'a>(
                &self,
                name: &str,
                data: &'a mut [T],
            ) -> Option<&'a mut [T]> {
                Compiler::get_tensor_data_mut(self, name, data)
            }
            fn get_constants_data(&self, name: &str) -> Option<&[T]> {
                Compiler::get_constants_data(self, name)
            }
            $(
                fn $name(&self $(, $arg: $ty)*) $(-> $ret)? {
                    Compiler::$name(self $(, $arg)*)
                }
            )*
        }
    };
}

backend! {
    fn supports_reverse_autodiff(&self) -> bool;
    fn supports_second_order_autodiff(&self) -> bool;
    fn get_tensors(&self) -> Vec<String>;
    fn get_constants(&self) -> Vec<String>;
    fn get_new_data(&self) -> Vec<T>;
    fn get_dims(&self) -> (usize, usize, usize, usize, usize, bool, bool);
    fn number_of_states(&self) -> usize;
    fn number_of_parameters(&self) -> usize;
    fn number_of_outputs(&self) -> usize;
    fn data_len(&self) -> usize;
    fn has_mass(&self) -> bool;
    fn has_reset(&self) -> bool;
    fn set_id(&self, id: &mut [T]);

    fn set_inputs(&self, inputs: &[T], data: &mut [T], model_index: u32);
    fn get_inputs(&self, inputs: &mut [T], data: &[T]);
    fn set_inputs_grad(&self, inputs: &[T], dinputs: &[T], data: &[T], ddata: &mut [T], model_index: u32);
    fn set_inputs_rgrad(&self, inputs: &[T], dinputs: &mut [T], data: &[T], ddata: &mut [T], model_index: u32);
    fn set_u0(&self, yy: &mut [T], data: &mut [T]);
    fn set_u0_grad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]);
    fn set_u0_rgrad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]);
    fn set_u0_sgrad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]);
    fn rhs(&self, t: T, yy: &[T], data: &mut [T], rr: &mut [T]);
    fn mass(&self, t: T, v: &[T], data: &mut [T], mv: &mut [T]);
    fn mass_rgrad(&self, t: T, dv: &mut [T], data: &mut [T], ddata: &mut [T], dmv: &mut [T]);
    fn calc_out(&self, t: T, yy: &[T], data: &mut [T], out: &mut [T]);
    fn calc_stop(&self, t: T, yy: &[T], data: &mut [T], stop: &mut [T]);
    fn reset(&self, t: T, yy: &[T], data: &mut [T], reset: &mut [T]);

    fn rhs_grad(&self, t: T, yy: &[T], dyy: &[T], data: &mut [T], ddata: &mut [T], rr: &[T], drr: &mut [T]);
    fn rhs_rgrad(&self, t: T, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T], rr: &[T], drr: &mut [T]);
    fn rhs_sgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], rr: &[T], drr: &mut [T]);
    fn rhs_srgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], rr: &[T], drr: &mut [T]);
    fn calc_out_grad(&self, t: T, yy: &[T], dyy: &[T], data: &mut [T], ddata: &mut [T], out: &[T], dout: &mut [T]);
    fn calc_out_rgrad(&self, t: T, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T], out: &[T], dout: &mut [T]);
    fn calc_out_sgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], out: &[T], dout: &mut [T]);
    fn calc_out_srgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], out: &[T], dout: &mut [T]);
    fn calc_stop_grad(&self, t: T, yy: &[T], dyy: &[T], data: &mut [T], ddata: &mut [T], stop: &[T], dstop: &mut [T]);
    fn calc_stop_rgrad(&self, t: T, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T], stop: &[T], dstop: &mut [T]);
    fn calc_stop_sgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], stop: &[T], dstop: &mut [T]);
    fn calc_stop_srgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], stop: &[T], dstop: &mut [T]);
    fn reset_grad(&self, t: T, yy: &[T], dyy: &[T], data: &mut [T], ddata: &mut [T], reset: &[T], dreset: &mut [T]);
    fn reset_rgrad(&self, t: T, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T], reset: &[T], dreset: &mut [T]);
    fn reset_sgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], reset: &[T], dreset: &mut [T]);
    fn reset_srgrad(&self, t: T, yy: &[T], data: &mut [T], ddata: &mut [T], reset: &[T], dreset: &mut [T]);

    fn rhs_grad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &[T], dyy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], rr: &[T], rr_t: &mut [T], drr: &mut [T], drr_t: &mut [T]);
    fn rhs_rgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &mut [T], dyy_t: &mut [T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], rr: &[T], rr_t: &mut [T], drr: &mut [T], drr_t: &mut [T]);
    fn rhs_srgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], rr: &[T], rr_t: &mut [T], drr: &mut [T], drr_t: &mut [T]);
    fn calc_out_grad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &[T], dyy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], out: &[T], out_t: &mut [T], dout: &mut [T], dout_t: &mut [T]);
    fn calc_out_rgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &mut [T], dyy_t: &mut [T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], out: &[T], out_t: &mut [T], dout: &mut [T], dout_t: &mut [T]);
    fn calc_out_srgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], out: &[T], out_t: &mut [T], dout: &mut [T], dout_t: &mut [T]);
    fn reset_grad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &[T], dyy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], reset: &[T], reset_t: &mut [T], dreset: &mut [T], dreset_t: &mut [T]);
    fn reset_rgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &mut [T], dyy_t: &mut [T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], reset: &[T], reset_t: &mut [T], dreset: &mut [T], dreset_t: &mut [T]);
    fn reset_srgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], reset: &[T], reset_t: &mut [T], dreset: &mut [T], dreset_t: &mut [T]);
    fn calc_stop_grad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &[T], dyy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], stop: &[T], stop_t: &mut [T], dstop: &mut [T], dstop_t: &mut [T]);
    fn calc_stop_rgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], dyy: &mut [T], dyy_t: &mut [T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], stop: &[T], stop_t: &mut [T], dstop: &mut [T], dstop_t: &mut [T]);
    fn calc_stop_srgrad_grad(&self, t: T, yy: &[T], yy_t: &[T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T], stop: &[T], stop_t: &mut [T], dstop: &mut [T], dstop_t: &mut [T]);
    fn set_u0_grad_grad(&self, yy: &[T], yy_t: &mut [T], dyy: &mut [T], dyy_t: &mut [T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T]);
    fn set_u0_rgrad_grad(&self, yy: &[T], yy_t: &mut [T], dyy: &mut [T], dyy_t: &mut [T], data: &mut [T], data_t: &mut [T], ddata: &mut [T], ddata_t: &mut [T]);
}

#[cfg(feature = "llvm")]
pub type Llvm<T> = Compiler<diffsl::LlvmModule, T>;
#[cfg(feature = "cranelift")]
pub type Cranelift<T> = Compiler<diffsl::CraneliftJitModule, T>;
#[cfg(all(feature = "cuda", feature = "llvm"))]
pub type Cuda<T> = cuda::CudaHost<T>;

#[cfg(all(feature = "cuda", feature = "llvm"))]
mod cuda {
    use std::sync::Arc;

    use super::*;
    use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr, DeviceRepr};
    use diffsl::{execution::compiler::CompilerMode, CudaCompiler, DeviceSlice, LlvmModule};

    /// A [CudaCompiler] with host slices: each call copies its args to the device and the
    /// written args back. The layout queries go to a CPU [Compiler] of the same model.
    pub struct CudaHost<T: Scalar> {
        cpu: Compiler<LlvmModule, T>,
        gpu: CudaCompiler<T>,
        stream: Arc<CudaStream>,
    }

    /// A host slice the function reads (`R`) or writes (`W`).
    enum Arg<'a, T> {
        R(&'a [T]),
        W(&'a mut [T]),
    }
    use Arg::{R, W};

    impl<T: Scalar + DeviceRepr> CudaHost<T> {
        /// Copies `args` to the device, runs `f` on them, and copies the written args back.
        fn run<const N: usize>(
            &self,
            args: [Arg<'_, T>; N],
            f: impl FnOnce(&CudaCompiler<T>, [DeviceSlice<T>; N], cudarc::driver::sys::CUstream),
        ) {
            let device: Vec<Option<CudaSlice<T>>> = args
                .iter()
                .map(|a| {
                    let s: &[T] = match a {
                        R(s) => s,
                        W(s) => s,
                    };
                    (!s.is_empty()).then(|| self.stream.clone_htod(s).unwrap())
                })
                .collect();
            let slices = std::array::from_fn(|i| match &device[i] {
                Some(d) => DeviceSlice::new(d.device_ptr(&self.stream).0, d.len()),
                None => DeviceSlice::new(0, 0),
            });
            f(&self.gpu, slices, self.stream.cu_stream());
            for (a, d) in args.into_iter().zip(&device) {
                if let (W(s), Some(d)) = (a, d) {
                    self.stream.memcpy_dtoh(d, s).unwrap();
                }
            }
            self.stream.synchronize().unwrap();
        }
    }

    fn unsupported() -> ! {
        panic!("module does not support second-order autograd")
    }

    impl<T: Scalar + DeviceRepr + Send + Sync + 'static> Backend<T> for CudaHost<T> {
        fn from_discrete_model(
            model: &DiscreteModel,
            options: CompilerOptions,
            code: Option<&str>,
        ) -> Result<Self> {
            let threads_per_lane = match options.mode {
                CompilerMode::SingleThreaded => Some(1),
                CompilerMode::MultiThreaded(Some(n)) => Some((n as u32).next_power_of_two()),
                CompilerMode::MultiThreaded(None) => None,
            };
            let cpu_options = CompilerOptions {
                mode: CompilerMode::SingleThreaded,
                debug: false,
                constants_use_jit: options.constants_use_jit,
                second_order: false,
            };
            let mut gpu = CudaCompiler::from_discrete_model(model, options, 0, code)?;
            gpu.set_threads_per_lane(threads_per_lane);
            let cpu = Compiler::from_discrete_model(model, cpu_options, code)?;
            let stream = CudaContext::new(0)?.default_stream();
            Ok(Self { cpu, gpu, stream })
        }
        fn from_discrete_str(code: &str, options: CompilerOptions) -> Result<Self> {
            let model = diffsl::parser::parse_ds_string(code)
                .map_err(|e| anyhow::anyhow!(e.to_string()))?;
            let model = DiscreteModel::build("diffsl", &model)
                .map_err(|e| anyhow::anyhow!(e.as_error_message(code)))?;
            Self::from_discrete_model(&model, options, Some(code))
        }
        fn get_tensor_data<'a>(&self, name: &str, data: &'a [T]) -> Option<&'a [T]> {
            self.cpu.get_tensor_data(name, data)
        }
        fn get_tensor_data_mut<'a>(&self, name: &str, data: &'a mut [T]) -> Option<&'a mut [T]> {
            self.cpu.get_tensor_data_mut(name, data)
        }
        fn get_constants_data(&self, name: &str) -> Option<&[T]> {
            self.cpu.get_constants_data(name)
        }
        fn supports_reverse_autodiff(&self) -> bool {
            true
        }
        fn supports_second_order_autodiff(&self) -> bool {
            false
        }
        fn get_tensors(&self) -> Vec<String> {
            self.cpu.get_tensors()
        }
        fn get_constants(&self) -> Vec<String> {
            self.cpu.get_constants()
        }
        fn get_new_data(&self) -> Vec<T> {
            self.cpu.get_new_data()
        }
        fn get_dims(&self) -> (usize, usize, usize, usize, usize, bool, bool) {
            self.gpu.get_dims()
        }
        fn number_of_states(&self) -> usize {
            self.gpu.number_of_states()
        }
        fn number_of_parameters(&self) -> usize {
            self.gpu.number_of_parameters()
        }
        fn number_of_outputs(&self) -> usize {
            self.gpu.number_of_outputs()
        }
        fn data_len(&self) -> usize {
            self.gpu.data_len()
        }
        fn has_mass(&self) -> bool {
            self.gpu.has_mass()
        }
        fn has_reset(&self) -> bool {
            self.gpu.has_reset()
        }
        fn set_id(&self, id: &mut [T]) {
            self.cpu.set_id(id)
        }

        fn set_inputs(&self, inputs: &[T], data: &mut [T], model_index: u32) {
            self.run([R(inputs), W(data)], |g, [a, b], s| {
                g.set_inputs(a, b, model_index, s)
            });
        }
        fn get_inputs(&self, inputs: &mut [T], data: &[T]) {
            self.run([W(inputs), R(data)], |g, [a, b], s| g.get_inputs(a, b, s));
        }
        fn set_inputs_grad(
            &self,
            inputs: &[T],
            dinputs: &[T],
            data: &[T],
            ddata: &mut [T],
            model_index: u32,
        ) {
            self.run(
                [R(inputs), R(dinputs), R(data), W(ddata)],
                |g, [a, b, c, d], s| g.set_inputs_grad(a, b, c, d, model_index, s),
            );
        }
        fn set_inputs_rgrad(
            &self,
            inputs: &[T],
            dinputs: &mut [T],
            data: &[T],
            ddata: &mut [T],
            model_index: u32,
        ) {
            self.run(
                [R(inputs), W(dinputs), R(data), W(ddata)],
                |g, [a, b, c, d], s| g.set_inputs_rgrad(a, b, c, d, model_index, s),
            );
        }
        fn set_u0(&self, yy: &mut [T], data: &mut [T]) {
            self.run([W(yy), W(data)], |g, [a, b], s| g.set_u0(a, b, s));
        }
        fn set_u0_grad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]) {
            self.run([R(yy), W(dyy), W(data), W(ddata)], |g, [a, b, c, d], s| {
                g.set_u0_grad(a, b, c, d, s)
            });
        }
        fn set_u0_rgrad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]) {
            self.run([R(yy), W(dyy), W(data), W(ddata)], |g, [a, b, c, d], s| {
                g.set_u0_rgrad(a, b, c, d, s)
            });
        }
        fn set_u0_sgrad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]) {
            self.run([R(yy), W(dyy), W(data), W(ddata)], |g, [a, b, c, d], s| {
                g.set_u0_sgrad(a, b, c, d, s)
            });
        }
        fn rhs(&self, t: T, yy: &[T], data: &mut [T], rr: &mut [T]) {
            self.run([R(yy), W(data), W(rr)], |g, [a, b, c], s| {
                g.rhs(t, a, b, c, s)
            });
        }
        fn mass(&self, t: T, v: &[T], data: &mut [T], mv: &mut [T]) {
            self.run([R(v), W(data), W(mv)], |g, [a, b, c], s| {
                g.mass(t, a, b, c, s)
            });
        }
        fn mass_rgrad(&self, t: T, dv: &mut [T], data: &mut [T], ddata: &mut [T], dmv: &mut [T]) {
            self.run([W(dv), W(data), W(ddata), W(dmv)], |g, [a, b, c, d], s| {
                g.mass_rgrad(t, a, b, c, d, s)
            });
        }
        fn calc_out(&self, t: T, yy: &[T], data: &mut [T], out: &mut [T]) {
            self.run([R(yy), W(data), W(out)], |g, [a, b, c], s| {
                g.calc_out(t, a, b, c, s)
            });
        }
        fn calc_stop(&self, t: T, yy: &[T], data: &mut [T], stop: &mut [T]) {
            self.run([R(yy), W(data), W(stop)], |g, [a, b, c], s| {
                g.calc_stop(t, a, b, c, s)
            });
        }
        fn reset(&self, t: T, yy: &[T], data: &mut [T], reset: &mut [T]) {
            self.run([R(yy), W(data), W(reset)], |g, [a, b, c], s| {
                g.reset(t, a, b, c, s)
            });
        }

        fn rhs_grad(
            &self,
            t: T,
            yy: &[T],
            dyy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            rr: &[T],
            drr: &mut [T],
        ) {
            self.run(
                [R(yy), R(dyy), W(data), W(ddata), R(rr), W(drr)],
                |g, [a, b, c, d, e, f], s| g.rhs_grad(t, a, b, c, d, e, f, s),
            );
        }
        fn rhs_rgrad(
            &self,
            t: T,
            yy: &[T],
            dyy: &mut [T],
            data: &mut [T],
            ddata: &mut [T],
            rr: &[T],
            drr: &mut [T],
        ) {
            self.run(
                [R(yy), W(dyy), W(data), W(ddata), R(rr), W(drr)],
                |g, [a, b, c, d, e, f], s| g.rhs_rgrad(t, a, b, c, d, e, f, s),
            );
        }
        fn rhs_sgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            rr: &[T],
            drr: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(rr), W(drr)],
                |g, [a, b, c, d, e], s| g.rhs_sgrad(t, a, b, c, d, e, s),
            );
        }
        fn rhs_srgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            rr: &[T],
            drr: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(rr), W(drr)],
                |g, [a, b, c, d, e], s| g.rhs_srgrad(t, a, b, c, d, e, s),
            );
        }
        fn calc_out_grad(
            &self,
            t: T,
            yy: &[T],
            dyy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            out: &[T],
            dout: &mut [T],
        ) {
            self.run(
                [R(yy), R(dyy), W(data), W(ddata), R(out), W(dout)],
                |g, [a, b, c, d, e, f], s| g.calc_out_grad(t, a, b, c, d, e, f, s),
            );
        }
        fn calc_out_rgrad(
            &self,
            t: T,
            yy: &[T],
            dyy: &mut [T],
            data: &mut [T],
            ddata: &mut [T],
            out: &[T],
            dout: &mut [T],
        ) {
            self.run(
                [R(yy), W(dyy), W(data), W(ddata), R(out), W(dout)],
                |g, [a, b, c, d, e, f], s| g.calc_out_rgrad(t, a, b, c, d, e, f, s),
            );
        }
        fn calc_out_sgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            out: &[T],
            dout: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(out), W(dout)],
                |g, [a, b, c, d, e], s| g.calc_out_sgrad(t, a, b, c, d, e, s),
            );
        }
        fn calc_out_srgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            out: &[T],
            dout: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(out), W(dout)],
                |g, [a, b, c, d, e], s| g.calc_out_srgrad(t, a, b, c, d, e, s),
            );
        }
        fn calc_stop_grad(
            &self,
            t: T,
            yy: &[T],
            dyy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            stop: &[T],
            dstop: &mut [T],
        ) {
            self.run(
                [R(yy), R(dyy), W(data), W(ddata), R(stop), W(dstop)],
                |g, [a, b, c, d, e, f], s| g.calc_stop_grad(t, a, b, c, d, e, f, s),
            );
        }
        fn calc_stop_rgrad(
            &self,
            t: T,
            yy: &[T],
            dyy: &mut [T],
            data: &mut [T],
            ddata: &mut [T],
            stop: &[T],
            dstop: &mut [T],
        ) {
            self.run(
                [R(yy), W(dyy), W(data), W(ddata), R(stop), W(dstop)],
                |g, [a, b, c, d, e, f], s| g.calc_stop_rgrad(t, a, b, c, d, e, f, s),
            );
        }
        fn calc_stop_sgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            stop: &[T],
            dstop: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(stop), W(dstop)],
                |g, [a, b, c, d, e], s| g.calc_stop_sgrad(t, a, b, c, d, e, s),
            );
        }
        fn calc_stop_srgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            stop: &[T],
            dstop: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(stop), W(dstop)],
                |g, [a, b, c, d, e], s| g.calc_stop_srgrad(t, a, b, c, d, e, s),
            );
        }
        fn reset_grad(
            &self,
            t: T,
            yy: &[T],
            dyy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            reset: &[T],
            dreset: &mut [T],
        ) {
            self.run(
                [R(yy), R(dyy), W(data), W(ddata), R(reset), W(dreset)],
                |g, [a, b, c, d, e, f], s| g.reset_grad(t, a, b, c, d, e, f, s),
            );
        }
        fn reset_rgrad(
            &self,
            t: T,
            yy: &[T],
            dyy: &mut [T],
            data: &mut [T],
            ddata: &mut [T],
            reset: &[T],
            dreset: &mut [T],
        ) {
            self.run(
                [R(yy), W(dyy), W(data), W(ddata), R(reset), W(dreset)],
                |g, [a, b, c, d, e, f], s| g.reset_rgrad(t, a, b, c, d, e, f, s),
            );
        }
        fn reset_sgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            reset: &[T],
            dreset: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(reset), W(dreset)],
                |g, [a, b, c, d, e], s| g.reset_sgrad(t, a, b, c, d, e, s),
            );
        }
        fn reset_srgrad(
            &self,
            t: T,
            yy: &[T],
            data: &mut [T],
            ddata: &mut [T],
            reset: &[T],
            dreset: &mut [T],
        ) {
            self.run(
                [R(yy), W(data), W(ddata), R(reset), W(dreset)],
                |g, [a, b, c, d, e], s| g.reset_srgrad(t, a, b, c, d, e, s),
            );
        }

        fn rhs_grad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn rhs_rgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn rhs_srgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn calc_out_grad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn calc_out_rgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn calc_out_srgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn reset_grad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn reset_rgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn reset_srgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn calc_stop_grad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn calc_stop_rgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn calc_stop_srgrad_grad(
            &self,
            _: T,
            _: &[T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn set_u0_grad_grad(
            &self,
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
        fn set_u0_rgrad_grad(
            &self,
            _: &[T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
            _: &mut [T],
        ) {
            unsupported()
        }
    }
}

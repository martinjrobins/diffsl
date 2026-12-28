use core::panic;
use std::{cmp::min, collections::HashMap, num::NonZero};

use super::{
    interface::{
        JitFunctions, JitGetTensorFunctions, JitGradFunctions, JitGradGradFunctions,
        JitGradRFunctions, JitRevGradGradFunctions, JitSensGradFunctions, JitSensRevGradFunctions,
    },
    module::{CodegenModule, CodegenModuleCompile, CodegenModuleJit, CodegenModuleLink},
};
use crate::{discretise::DiscreteModel, execution::scalar::Scalar, parser::parse_ds_string};

use anyhow::{anyhow, Result};
#[cfg(feature = "rayon")]
use rayon::{ThreadPool, ThreadPoolBuilder};
use uid::Id;

/// Compiled functions of a model, and their derivatives.
///
/// All functions store the computed tensors of the model in the `data` arg. When the inputs or the
/// model index change, call [Compiler::set_inputs] and then [Compiler::set_u0] on `data`:
/// [Compiler::set_u0] computes the tensors that depend only on the inputs. No other primal call is
/// necessary before a derivative function: it computes the tensors that depend on the time and the
/// state again, and writes them to `data`.
///
/// The `*_grad` and `*_rgrad` functions do not differentiate the tensors that depend only on the
/// inputs. For a derivative in the inputs, use the `*_sgrad` and `*_srgrad` functions, or:
/// - forward: seed `ddata` with [Compiler::set_inputs], and call [Compiler::set_u0_grad] on it
///   before the `*_grad` function
/// - reverse: call [Compiler::set_u0_rgrad] on `ddata` after the `*_rgrad` function
///
/// The second-order functions include these tensors, and need only [Compiler::set_inputs].
pub struct Compiler<M: CodegenModule, T: Scalar> {
    jit_functions: JitFunctions<T>,
    jit_grad_functions: JitGradFunctions<T>,
    jit_grad_r_functions: Option<JitGradRFunctions<T>>,
    jit_sens_grad_functions: Option<JitSensGradFunctions<T>>,
    jit_sens_rev_grad_functions: Option<JitSensRevGradFunctions<T>>,
    jit_grad_grad_functions: Option<JitGradGradFunctions<T>>,
    jit_rev_grad_grad_functions: Option<JitRevGradGradFunctions<T>>,
    jit_get_tensor_functions: JitGetTensorFunctions<T>,

    number_of_states: usize,
    number_of_parameters: usize,
    number_of_outputs: usize,
    number_of_stop: usize,
    data_size: usize,
    has_mass: bool,
    has_reset: bool,
    #[cfg(feature = "rayon")]
    thread_pool: Option<ThreadPool>,
    #[cfg(not(feature = "rayon"))]
    thread_pool: Option<()>,
    thread_lock: Option<std::sync::Mutex<()>>,
    _module: M,
}

#[derive(Default, Clone, Copy)]
pub enum CompilerMode {
    MultiThreaded(Option<usize>),
    #[default]
    SingleThreaded,
}

impl CompilerMode {
    /// number of threads to use
    /// prefer the number of threads specified by the user (RAYON_NUM_THREADS)
    /// if not specified, use the number of available threads
    /// don't use more threads than the number of states
    pub fn thread_dim(&self, number_of_states: usize) -> usize {
        match self {
            CompilerMode::MultiThreaded(Some(n)) => min(*n, number_of_states),
            CompilerMode::MultiThreaded(None) => {
                let num_cpus = std::thread::available_parallelism()
                    .unwrap_or(NonZero::new(1).unwrap())
                    .get();
                let thread_dim = std::env::var("RAYON_NUM_THREADS")
                    .unwrap_or_else(|_| num_cpus.to_string())
                    .parse::<usize>()
                    .unwrap()
                    .max(1);
                let max_threads = (number_of_states / 10).max(1);
                min(thread_dim, max_threads)
            }
            _ => 1,
        }
    }
}

#[derive(Default)]
pub struct CompilerOptions {
    pub mode: CompilerMode,
    pub debug: bool,
    pub constants_use_jit: bool,
    /// Also compile the second-order derivative functions.
    pub second_order: bool,
}

impl<M: CodegenModule, T: Scalar> Compiler<M, T> {
    pub fn new(
        module: M,
        symbol_map: HashMap<String, *const u8>,
        mode: CompilerMode,
        constants_use_jit: bool,
    ) -> Result<Self> {
        let jit_functions = JitFunctions::<T>::new(&symbol_map)?;
        let jit_grad_functions = JitGradFunctions::<T>::new(&symbol_map)?;
        let jit_get_tensor_functions = JitGetTensorFunctions::<T>::new(&symbol_map)?;
        let jit_grad_r_functions = JitGradRFunctions::<T>::new(&symbol_map).ok();
        let jit_sens_grad_functions = JitSensGradFunctions::<T>::new(&symbol_map).ok();
        let jit_sens_rev_grad_functions = JitSensRevGradFunctions::<T>::new(&symbol_map).ok();
        let jit_grad_grad_functions = JitGradGradFunctions::<T>::new(&symbol_map).ok();
        let jit_rev_grad_grad_functions = JitRevGradGradFunctions::<T>::new(&symbol_map).ok();

        let mut ret = Self {
            jit_functions,
            jit_grad_functions,
            jit_grad_r_functions,
            jit_sens_grad_functions,
            jit_sens_rev_grad_functions,
            jit_grad_grad_functions,
            jit_rev_grad_grad_functions,
            jit_get_tensor_functions,
            number_of_states: 0,
            number_of_parameters: 0,
            number_of_outputs: 0,
            number_of_stop: 0,
            data_size: 0,
            has_mass: false,
            has_reset: false,
            thread_pool: None,
            thread_lock: None,
            _module: module,
        };

        let (
            number_of_states,
            number_of_parameters,
            number_of_outputs,
            data_size,
            number_of_stops,
            has_mass,
            has_reset,
        ) = ret.get_dims();
        ret.number_of_states = number_of_states;
        ret.number_of_parameters = number_of_parameters;
        ret.number_of_outputs = number_of_outputs;
        ret.number_of_stop = number_of_stops;
        ret.has_mass = has_mass;
        ret.has_reset = has_reset;
        ret.data_size = data_size;

        let thread_dim = mode.thread_dim(number_of_states);
        #[cfg(feature = "rayon")]
        let (thread_pool, thread_lock) = if thread_dim > 1 {
            (
                Some(ThreadPoolBuilder::new().num_threads(thread_dim).build()?),
                Some(std::sync::Mutex::new(())),
            )
        } else {
            (None, None)
        };
        #[cfg(not(feature = "rayon"))]
        let (thread_pool, thread_lock) = if thread_dim > 1 {
            return Err(anyhow!(
                "Threading is not supported in this build, please enable the 'rayon' feature"
            ));
        } else {
            (None, None)
        };
        ret.thread_pool = thread_pool;
        ret.thread_lock = thread_lock;

        // all done, can set constants now, if requested
        if constants_use_jit {
            ret.set_constants();
        }
        Ok(ret)
    }

    pub fn from_codegen_module(mut module: M, mode: CompilerMode) -> Result<Self>
    where
        M: CodegenModuleJit,
    {
        let symbol_map = module.jit()?;
        Self::new(module, symbol_map, mode, true)
    }

    pub fn from_object_file(buffer: Vec<u8>, mode: CompilerMode) -> Result<Self>
    where
        M: CodegenModuleLink + CodegenModuleJit,
    {
        let mut module = M::from_object(buffer.as_slice())?;
        let symbol_map = module.jit()?;
        Self::new(module, symbol_map, mode, true)
    }

    pub fn from_discrete_str(code: &str, options: CompilerOptions) -> Result<Self>
    where
        M: CodegenModuleCompile + CodegenModuleJit,
    {
        let uid = Id::<u32>::new();
        let name = format!("diffsl_{uid}");
        let model = parse_ds_string(code).map_err(|e| anyhow!(e.to_string()))?;
        let model = DiscreteModel::build(name.as_str(), &model)
            .map_err(|e| anyhow!(e.as_error_message(code)))?;
        Self::from_discrete_model(&model, options, Some(code))
    }

    pub fn from_discrete_model(
        model: &DiscreteModel,
        options: CompilerOptions,
        code: Option<&str>,
    ) -> Result<Self>
    where
        M: CodegenModuleCompile + CodegenModuleJit,
    {
        let mode = options.mode;
        let constants_use_jit = options.constants_use_jit;
        let mut module = M::from_discrete_model(model, options, None, T::as_real_type(), code)?;
        let symbol_map = module.jit()?;
        Self::new(module, symbol_map, mode, constants_use_jit)
    }

    pub fn supports_reverse_autodiff(&self) -> bool {
        self.jit_grad_r_functions.is_some()
    }

    /// True if the module has the second-order derivative functions (compiled with
    /// [CompilerOptions::second_order]).
    pub fn supports_second_order_autodiff(&self) -> bool {
        self.jit_grad_grad_functions.is_some() && self.jit_rev_grad_grad_functions.is_some()
    }

    fn grad_grad_functions(&self) -> &JitGradGradFunctions<T> {
        self.jit_grad_grad_functions
            .as_ref()
            .expect("module does not support second-order autograd")
    }

    fn rev_grad_grad_functions(&self) -> &JitRevGradGradFunctions<T> {
        self.jit_rev_grad_grad_functions
            .as_ref()
            .expect("module does not support second-order autograd")
    }

    pub fn module(&self) -> &M {
        &self._module
    }

    pub fn to_module(self) -> M {
        self._module
    }

    pub fn get_tensors(&self) -> Vec<String> {
        self.jit_get_tensor_functions
            .data_map
            .keys()
            .cloned()
            .collect()
    }

    pub fn get_tensor_data<'a>(&self, name: &str, data: &'a [T]) -> Option<&'a [T]> {
        if let Some(get_func) = self.jit_get_tensor_functions.data_map.get(name) {
            let mut tensor_data: *mut T = std::ptr::null_mut();
            let mut tensor_size: u32 = 0;
            unsafe {
                (get_func)(
                    data.as_ptr(),
                    &mut tensor_data as *mut *mut T,
                    &mut tensor_size as *mut u32,
                )
            };
            Some(unsafe {
                std::slice::from_raw_parts(tensor_data, usize::try_from(tensor_size).unwrap())
            })
        } else {
            None
        }
    }

    pub fn get_constants(&self) -> Vec<String> {
        self.jit_get_tensor_functions
            .constant_map
            .keys()
            .cloned()
            .collect()
    }

    pub fn get_constants_data(&self, name: &str) -> Option<&[T]> {
        if let Some(get_func) = self.jit_get_tensor_functions.constant_map.get(name) {
            let mut tensor_data: *const T = std::ptr::null_mut();
            let mut tensor_size: u32 = 0;
            unsafe {
                (get_func)(
                    &mut tensor_data as *mut *const T,
                    &mut tensor_size as *mut u32,
                )
            };
            Some(unsafe {
                std::slice::from_raw_parts(tensor_data, usize::try_from(tensor_size).unwrap())
            })
        } else {
            None
        }
    }

    pub fn get_tensor_data_mut<'a>(&self, name: &str, data: &'a mut [T]) -> Option<&'a mut [T]> {
        if let Some(get_func) = self.jit_get_tensor_functions.data_map.get(name) {
            let mut tensor_data: *mut T = std::ptr::null_mut();
            let mut tensor_size: u32 = 0;
            unsafe {
                (get_func)(
                    data.as_ptr(),
                    &mut tensor_data as *mut *mut T,
                    &mut tensor_size as *mut u32,
                )
            };
            Some(unsafe {
                std::slice::from_raw_parts_mut(tensor_data, usize::try_from(tensor_size).unwrap())
            })
        } else {
            None
        }
    }

    #[cfg(feature = "rayon")]
    fn with_threading<F>(&self, f: F)
    where
        F: Fn(u32, u32) + Sync + Send,
    {
        #[cfg(feature = "rayon")]
        if let (Some(thread_pool), Some(thread_lock)) = (&self.thread_pool, &self.thread_lock) {
            let _lock = thread_lock.lock().unwrap();
            let dim = thread_pool.current_num_threads();
            unsafe {
                (self.jit_functions.barrier_init.unwrap())();
            }
            thread_pool.broadcast(|ctx| {
                let idx = ctx.index() as u32;
                let dim = dim as u32;
                // internal barriers in f use active spin-locks, so all threads
                // must be available so the spin-locks can be released
                f(idx, dim);
            });
        } else {
            f(0, 1);
        }
    }

    #[cfg(not(feature = "rayon"))]
    fn with_threading<F>(&self, f: F)
    where
        F: Fn(u32, u32),
    {
        f(0, 1);
    }

    fn check_arg_len(&self, arg: &[T], expected_len: usize, name: &str) {
        if arg.len() != expected_len {
            panic!(
                "Expected arg {} has len {}, got {}",
                name,
                expected_len,
                arg.len()
            );
        }
    }

    fn check_state_len(&self, state: &[T], name: &str) {
        self.check_arg_len(state, self.number_of_states, name);
    }

    fn check_stop_len(&self, stop: &[T], name: &str) {
        self.check_arg_len(stop, self.number_of_stop, name);
    }

    fn check_data_len(&self, data: &[T], name: &str) {
        self.check_arg_len(data, self.data_len(), name);
    }

    fn check_out_len(&self, out: &[T], name: &str) {
        self.check_arg_len(out, self.number_of_outputs, name);
    }

    fn check_inputs_len(&self, inputs: &[T], name: &str) {
        if inputs.len() != self.number_of_parameters {
            panic!(
                "Expected arg {} has len {}, got {}",
                name,
                self.number_of_parameters,
                inputs.len()
            );
        }
    }

    fn set_constants(&mut self) {
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.set_constants)(i, dim);
        });
    }

    pub fn set_u0(&self, yy: &mut [T], data: &mut [T]) {
        self.check_state_len(yy, "yy");
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.set_u0)(yy.as_ptr() as *mut T, data.as_ptr() as *mut T, i, dim);
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn set_u0_sgrad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]) {
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .set_u0_sgrad)(
                yy.as_ptr(),
                dyy.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                i,
                dim,
            );
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn set_u0_rgrad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]) {
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_grad_r_functions
                .as_ref()
                .expect("module does not support reverse autograd")
                .set_u0_rgrad)(
                yy.as_ptr(),
                dyy.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                i,
                dim,
            );
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn set_u0_grad(&self, yy: &[T], dyy: &mut [T], data: &mut [T], ddata: &mut [T]) {
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| {
            unsafe {
                (self.jit_grad_functions.set_u0_grad)(
                    yy.as_ptr(),
                    dyy.as_ptr() as *mut T,
                    data.as_ptr() as *mut T,
                    ddata.as_ptr() as *mut T,
                    i,
                    dim,
                )
            };
        })
    }

    pub fn calc_stop(&self, t: T, yy: &[T], data: &mut [T], stop: &mut [T]) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }
        self.check_state_len(yy, "yy");
        self.check_stop_len(stop, "stop");
        self.check_data_len(data, "data");
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.calc_stop)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                stop.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn calc_stop_grad(
        &self,
        t: T,
        yy: &[T],
        dyy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        stop: &[T],
        dstop: &mut [T],
    ) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_stop_len(stop, "stop");
        self.check_stop_len(dstop, "dstop");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self.jit_grad_functions.stop_grad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                stop.as_ptr(),
                dstop.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn calc_stop_rgrad(
        &self,
        t: T,
        yy: &[T],
        dyy: &mut [T],
        data: &mut [T],
        ddata: &mut [T],
        stop: &[T],
        dstop: &mut [T],
    ) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_stop_len(stop, "stop");
        self.check_stop_len(dstop, "dstop");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_grad_r_functions
                .as_ref()
                .expect("module does not support reverse autograd")
                .stop_rgrad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                stop.as_ptr(),
                dstop.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn calc_stop_sgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        stop: &[T],
        dstop: &mut [T],
    ) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }
        self.check_state_len(yy, "yy");
        self.check_stop_len(stop, "stop");
        self.check_stop_len(dstop, "dstop");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .stop_sgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                stop.as_ptr(),
                dstop.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn calc_stop_srgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        stop: &[T],
        dstop: &mut [T],
    ) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }
        self.check_state_len(yy, "yy");
        self.check_stop_len(stop, "stop");
        self.check_stop_len(dstop, "dstop");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_rev_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .stop_rgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                stop.as_ptr(),
                dstop.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    pub fn reset(&self, t: T, yy: &[T], data: &mut [T], reset: &mut [T]) {
        if reset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(reset, "reset");
        self.check_data_len(data, "data");
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.reset)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                reset.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn reset_grad(
        &self,
        t: T,
        yy: &[T],
        dyy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        reset: &[T],
        dreset: &mut [T],
    ) {
        if dreset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(reset, "reset");
        self.check_state_len(dreset, "dreset");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self.jit_grad_functions.reset_grad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                reset.as_ptr(),
                dreset.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn reset_rgrad(
        &self,
        t: T,
        yy: &[T],
        dyy: &mut [T],
        data: &mut [T],
        ddata: &mut [T],
        reset: &[T],
        dreset: &mut [T],
    ) {
        if dreset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(reset, "reset");
        self.check_state_len(dreset, "dreset");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_grad_r_functions
                .as_ref()
                .expect("module does not support reverse autograd")
                .reset_rgrad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                reset.as_ptr(),
                dreset.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn reset_sgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        reset: &[T],
        dreset: &mut [T],
    ) {
        if dreset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(reset, "reset");
        self.check_state_len(dreset, "dreset");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .reset_sgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                reset.as_ptr(),
                dreset.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn reset_srgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        reset: &[T],
        dreset: &mut [T],
    ) {
        if dreset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(reset, "reset");
        self.check_state_len(dreset, "dreset");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_rev_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .reset_rgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                reset.as_ptr(),
                dreset.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    pub fn rhs(&self, t: T, yy: &[T], data: &mut [T], rr: &mut [T]) {
        self.check_state_len(yy, "yy");
        self.check_state_len(rr, "rr");
        self.check_data_len(data, "data");
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.rhs)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                rr.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    pub fn has_mass(&self) -> bool {
        self.has_mass
    }

    pub fn has_reset(&self) -> bool {
        self.has_reset
    }

    pub fn mass(&self, t: T, v: &[T], data: &mut [T], mv: &mut [T]) {
        if !self.has_mass {
            panic!("Model does not have a mass function");
        }
        self.check_state_len(v, "v");
        self.check_state_len(mv, "mv");
        self.check_data_len(data, "data");
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.mass)(
                t,
                v.as_ptr(),
                data.as_ptr() as *mut T,
                mv.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    pub fn data_len(&self) -> usize {
        self.data_size
    }

    pub fn get_new_data(&self) -> Vec<T> {
        vec![T::zero(); self.data_len()]
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn rhs_grad(
        &self,
        t: T,
        yy: &[T],
        dyy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        rr: &[T],
        drr: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(rr, "rr");
        self.check_state_len(drr, "drr");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self.jit_grad_functions.rhs_grad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                rr.as_ptr(),
                drr.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn rhs_rgrad(
        &self,
        t: T,
        yy: &[T],
        dyy: &mut [T],
        data: &mut [T],
        ddata: &mut [T],
        rr: &[T],
        drr: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(rr, "rr");
        self.check_state_len(drr, "drr");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_grad_r_functions
                .as_ref()
                .expect("module does not support reverse autograd")
                .rhs_rgrad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                rr.as_ptr(),
                drr.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn mass_rgrad(&self, t: T, dv: &mut [T], data: &mut [T], ddata: &mut [T], dmv: &mut [T]) {
        self.check_state_len(dv, "dv");
        self.check_state_len(dmv, "dmv");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        // the function computes the tensors that depend on the primal `v`, so the pointer must be
        // valid. The mass function is linear, so the value has no effect on the result.
        let v = vec![T::zero(); self.number_of_states];
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_grad_r_functions
                .as_ref()
                .expect("module does not support reverse autograd")
                .mass_rgrad)(
                t,
                v.as_ptr(),
                dv.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                // not read: the result arg is `DupNoNeed`
                std::ptr::null(),
                dmv.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn rhs_sgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        rr: &[T],
        drr: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(rr, "rr");
        self.check_state_len(drr, "drr");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .rhs_sgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                rr.as_ptr(),
                drr.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn rhs_srgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        rr: &[T],
        drr: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(rr, "rr");
        self.check_state_len(drr, "drr");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_rev_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .rhs_rgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                rr.as_ptr(),
                drr.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    pub fn calc_out(&self, t: T, yy: &[T], data: &mut [T], out: &mut [T]) {
        self.check_state_len(yy, "yy");
        self.check_data_len(data, "data");
        self.check_out_len(out, "out");
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.calc_out)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                out.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn calc_out_grad(
        &self,
        t: T,
        yy: &[T],
        dyy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        out: &[T],
        dout: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.check_out_len(out, "out");
        self.check_out_len(dout, "dout");
        self.with_threading(|i, dim| unsafe {
            (self.jit_grad_functions.calc_out_grad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                out.as_ptr(),
                dout.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    pub fn calc_out_rgrad(
        &self,
        t: T,
        yy: &[T],
        dyy: &mut [T],
        data: &mut [T],
        ddata: &mut [T],
        out: &[T],
        dout: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(dyy, "dyy");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.check_out_len(out, "out");
        self.check_out_len(dout, "dout");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_grad_r_functions
                .as_ref()
                .expect("module does not support reverse autograd")
                .calc_out_rgrad)(
                t,
                yy.as_ptr(),
                dyy.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                out.as_ptr(),
                dout.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn calc_out_sgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        out: &[T],
        dout: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.check_out_len(out, "out");
        self.check_out_len(dout, "dout");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .calc_out_sgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                out.as_ptr(),
                dout.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    pub fn calc_out_srgrad(
        &self,
        t: T,
        yy: &[T],
        data: &mut [T],
        ddata: &mut [T],
        out: &[T],
        dout: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        self.check_out_len(out, "out");
        self.check_out_len(dout, "dout");
        self.with_threading(|i, dim| unsafe {
            (self
                .jit_sens_rev_grad_functions
                .as_ref()
                .expect("module does not support sens autograd")
                .calc_out_rgrad)(
                t,
                yy.as_ptr(),
                data.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                out.as_ptr(),
                dout.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Get various dimensions of the model
    ///
    /// # Returns
    ///
    /// A tuple of the form `(n_states, n_inputs, n_outputs, n_data, n_stop, has_mass, has_reset)`
    pub fn get_dims(&self) -> (usize, usize, usize, usize, usize, bool, bool) {
        let mut n_states = 0u32;
        let mut n_inputs = 0u32;
        let mut n_outputs = 0u32;
        let mut n_data = 0u32;
        let mut n_stop = 0u32;
        let mut has_mass = 0u32;
        let mut has_reset = 0u32;
        unsafe {
            (self.jit_functions.get_dims)(
                &mut n_states,
                &mut n_inputs,
                &mut n_outputs,
                &mut n_data,
                &mut n_stop,
                &mut has_mass,
                &mut has_reset,
            )
        };
        (
            n_states as usize,
            n_inputs as usize,
            n_outputs as usize,
            n_data as usize,
            n_stop as usize,
            has_mass != 0,
            has_reset != 0,
        )
    }

    pub fn set_inputs(&self, inputs: &[T], data: &mut [T], model_index: u32) {
        self.check_inputs_len(inputs, "inputs");
        self.check_data_len(data, "data");
        unsafe { (self.jit_functions.set_inputs)(inputs.as_ptr(), data.as_mut_ptr(), model_index) };
    }

    pub fn get_inputs(&self, inputs: &mut [T], data: &[T]) {
        self.check_inputs_len(inputs, "inputs");
        self.check_data_len(data, "data");
        unsafe { (self.jit_functions.get_inputs)(inputs.as_mut_ptr(), data.as_ptr()) };
    }

    pub fn set_inputs_grad(
        &self,
        inputs: &[T],
        dinputs: &[T],
        data: &[T],
        ddata: &mut [T],
        model_index: u32,
    ) {
        self.check_inputs_len(inputs, "inputs");
        self.check_inputs_len(dinputs, "dinputs");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        unsafe {
            (self.jit_grad_functions.set_inputs_grad)(
                inputs.as_ptr(),
                dinputs.as_ptr(),
                data.as_ptr(),
                ddata.as_mut_ptr(),
                model_index,
            )
        };
    }

    pub fn set_inputs_rgrad(
        &self,
        inputs: &[T],
        dinputs: &mut [T],
        data: &[T],
        ddata: &mut [T],
        model_index: u32,
    ) {
        self.check_inputs_len(inputs, "inputs");
        self.check_inputs_len(dinputs, "dinputs");
        self.check_data_len(data, "data");
        self.check_data_len(ddata, "ddata");
        unsafe {
            (self
                .jit_grad_r_functions
                .as_ref()
                .expect("module does not support reverse autograd")
                .set_inputs_rgrad)(
                inputs.as_ptr(),
                dinputs.as_mut_ptr(),
                data.as_ptr(),
                ddata.as_mut_ptr(),
                model_index,
            )
        };
    }

    /// Forward-over-forward derivative of the right-hand side. All tensors are computed again in
    /// this function and are written to `data` (their tangents to `data_t`), so it is sufficient
    /// to call [Self::set_inputs] on `data` first. Seed direction 1 in `dyy` (state) and `ddata`
    /// (inputs, with [Self::set_inputs]), and direction 2 in `yy_t` and `data_t`. Set `dyy_t` and
    /// `ddata_t` to zero. The first derivative in direction 1 is in `drr` and the second
    /// derivative is in `drr_t`.
    #[allow(clippy::too_many_arguments)]
    pub fn rhs_grad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &[T],
        dyy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        rr: &[T],
        rr_t: &mut [T],
        drr: &mut [T],
        drr_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_state_len(rr, "rr");
        self.check_state_len(rr_t, "rr_t");
        self.check_state_len(drr, "drr");
        self.check_state_len(drr_t, "drr_t");
        let f = self.grad_grad_functions().rhs_grad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr(),
                dyy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                rr.as_ptr(),
                rr_t.as_ptr() as *mut T,
                drr.as_ptr() as *mut T,
                drr_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the right-hand side. All tensors are computed again in
    /// this function and are written to `data` (their tangents to `data_t`), so it is sufficient
    /// to call [Self::set_inputs] on `data` first. Seed the
    /// adjoint in `drr` (set `drr_t` to zero) and the tangent direction in `yy_t` and `data_t`
    /// (inputs, with [Self::set_inputs]). Set `dyy`, `dyy_t`, `ddata` and `ddata_t` to zero.
    /// The first-order adjoint is in `dyy` (state) and `ddata` (read the inputs part with
    /// [Self::get_inputs]). Its tangent is in `dyy_t` and `ddata_t`.
    #[allow(clippy::too_many_arguments)]
    pub fn rhs_rgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &mut [T],
        dyy_t: &mut [T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        rr: &[T],
        rr_t: &mut [T],
        drr: &mut [T],
        drr_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_state_len(rr, "rr");
        self.check_state_len(rr_t, "rr_t");
        self.check_state_len(drr, "drr");
        self.check_state_len(drr_t, "drr_t");
        let f = self.rev_grad_grad_functions().rhs_rgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr() as *mut T,
                dyy_t.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                rr.as_ptr(),
                rr_t.as_ptr() as *mut T,
                drr.as_ptr() as *mut T,
                drr_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::rhs_srgrad]. The same as
    /// [Self::rhs_rgrad_grad], but with no state adjoint.
    #[allow(clippy::too_many_arguments)]
    pub fn rhs_srgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        rr: &[T],
        rr_t: &mut [T],
        drr: &mut [T],
        drr_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_state_len(rr, "rr");
        self.check_state_len(rr_t, "rr_t");
        self.check_state_len(drr, "drr");
        self.check_state_len(drr_t, "drr_t");
        let f = self.rev_grad_grad_functions().rhs_srgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                rr.as_ptr(),
                rr_t.as_ptr() as *mut T,
                drr.as_ptr() as *mut T,
                drr_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-forward derivative of the output. The args are the same as for
    /// [Self::rhs_grad_grad]. The second derivative is in `dout_t`.
    #[allow(clippy::too_many_arguments)]
    pub fn calc_out_grad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &[T],
        dyy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        out: &[T],
        out_t: &mut [T],
        dout: &mut [T],
        dout_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_out_len(out, "out");
        self.check_out_len(out_t, "out_t");
        self.check_out_len(dout, "dout");
        self.check_out_len(dout_t, "dout_t");
        let f = self.grad_grad_functions().calc_out_grad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr(),
                dyy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                out.as_ptr(),
                out_t.as_ptr() as *mut T,
                dout.as_ptr() as *mut T,
                dout_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the output. The args are the same as for
    /// [Self::rhs_rgrad_grad].
    #[allow(clippy::too_many_arguments)]
    pub fn calc_out_rgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &mut [T],
        dyy_t: &mut [T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        out: &[T],
        out_t: &mut [T],
        dout: &mut [T],
        dout_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_out_len(out, "out");
        self.check_out_len(out_t, "out_t");
        self.check_out_len(dout, "dout");
        self.check_out_len(dout_t, "dout_t");
        let f = self.rev_grad_grad_functions().calc_out_rgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr() as *mut T,
                dyy_t.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                out.as_ptr(),
                out_t.as_ptr() as *mut T,
                dout.as_ptr() as *mut T,
                dout_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::calc_out_srgrad]. The args are the same as
    /// for [Self::rhs_srgrad_grad].
    #[allow(clippy::too_many_arguments)]
    pub fn calc_out_srgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        out: &[T],
        out_t: &mut [T],
        dout: &mut [T],
        dout_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_out_len(out, "out");
        self.check_out_len(out_t, "out_t");
        self.check_out_len(dout, "dout");
        self.check_out_len(dout_t, "dout_t");
        let f = self.rev_grad_grad_functions().calc_out_srgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                out.as_ptr(),
                out_t.as_ptr() as *mut T,
                dout.as_ptr() as *mut T,
                dout_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-forward derivative of the reset function. The args are the same as for
    /// [Self::rhs_grad_grad]. The first derivative in direction 1 is in `dreset` and the second
    /// derivative is in `dreset_t`.
    /// Returns at once if the reset output is empty.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_grad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &[T],
        dyy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        reset: &[T],
        reset_t: &mut [T],
        dreset: &mut [T],
        dreset_t: &mut [T],
    ) {
        if dreset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_state_len(reset, "reset");
        self.check_state_len(reset_t, "reset_t");
        self.check_state_len(dreset, "dreset");
        self.check_state_len(dreset_t, "dreset_t");
        let f = self.grad_grad_functions().reset_grad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr(),
                dyy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                reset.as_ptr(),
                reset_t.as_ptr() as *mut T,
                dreset.as_ptr() as *mut T,
                dreset_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the reset function. The args are the same as for
    /// [Self::rhs_rgrad_grad].
    /// Returns at once if the reset output is empty.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_rgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &mut [T],
        dyy_t: &mut [T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        reset: &[T],
        reset_t: &mut [T],
        dreset: &mut [T],
        dreset_t: &mut [T],
    ) {
        if dreset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_state_len(reset, "reset");
        self.check_state_len(reset_t, "reset_t");
        self.check_state_len(dreset, "dreset");
        self.check_state_len(dreset_t, "dreset_t");
        let f = self.rev_grad_grad_functions().reset_rgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr() as *mut T,
                dyy_t.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                reset.as_ptr(),
                reset_t.as_ptr() as *mut T,
                dreset.as_ptr() as *mut T,
                dreset_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::reset_srgrad]. The args are the same as for
    /// [Self::rhs_srgrad_grad].
    /// Returns at once if the reset output is empty.
    #[allow(clippy::too_many_arguments)]
    pub fn reset_srgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        reset: &[T],
        reset_t: &mut [T],
        dreset: &mut [T],
        dreset_t: &mut [T],
    ) {
        if dreset.is_empty() {
            return;
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_state_len(reset, "reset");
        self.check_state_len(reset_t, "reset_t");
        self.check_state_len(dreset, "dreset");
        self.check_state_len(dreset_t, "dreset_t");
        let f = self.rev_grad_grad_functions().reset_srgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                reset.as_ptr(),
                reset_t.as_ptr() as *mut T,
                dreset.as_ptr() as *mut T,
                dreset_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-forward derivative of the stop function. The args are the same as for
    /// [Self::rhs_grad_grad]. The first derivative in direction 1 is in `dstop` and the second
    /// derivative is in `dstop_t`.
    /// Panics if the model has no stop function.
    #[allow(clippy::too_many_arguments)]
    pub fn calc_stop_grad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &[T],
        dyy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        stop: &[T],
        stop_t: &mut [T],
        dstop: &mut [T],
        dstop_t: &mut [T],
    ) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_stop_len(stop, "stop");
        self.check_stop_len(stop_t, "stop_t");
        self.check_stop_len(dstop, "dstop");
        self.check_stop_len(dstop_t, "dstop_t");
        let f = self.grad_grad_functions().calc_stop_grad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr(),
                dyy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                stop.as_ptr(),
                stop_t.as_ptr() as *mut T,
                dstop.as_ptr() as *mut T,
                dstop_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the stop function. The args are the same as for
    /// [Self::rhs_rgrad_grad].
    /// Panics if the model has no stop function.
    #[allow(clippy::too_many_arguments)]
    pub fn calc_stop_rgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        dyy: &mut [T],
        dyy_t: &mut [T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        stop: &[T],
        stop_t: &mut [T],
        dstop: &mut [T],
        dstop_t: &mut [T],
    ) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_stop_len(stop, "stop");
        self.check_stop_len(stop_t, "stop_t");
        self.check_stop_len(dstop, "dstop");
        self.check_stop_len(dstop_t, "dstop_t");
        let f = self.rev_grad_grad_functions().calc_stop_rgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                dyy.as_ptr() as *mut T,
                dyy_t.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                stop.as_ptr(),
                stop_t.as_ptr() as *mut T,
                dstop.as_ptr() as *mut T,
                dstop_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::calc_stop_srgrad]. The args are the same as for
    /// [Self::rhs_srgrad_grad].
    /// Panics if the model has no stop function.
    #[allow(clippy::too_many_arguments)]
    pub fn calc_stop_srgrad_grad(
        &self,
        t: T,
        yy: &[T],
        yy_t: &[T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
        stop: &[T],
        stop_t: &mut [T],
        dstop: &mut [T],
        dstop_t: &mut [T],
    ) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }

        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        self.check_stop_len(stop, "stop");
        self.check_stop_len(stop_t, "stop_t");
        self.check_stop_len(dstop, "dstop");
        self.check_stop_len(dstop_t, "dstop_t");
        let f = self.rev_grad_grad_functions().calc_stop_srgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                t,
                yy.as_ptr(),
                yy_t.as_ptr(),
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                stop.as_ptr(),
                stop_t.as_ptr() as *mut T,
                dstop.as_ptr() as *mut T,
                dstop_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-forward derivative of the initial state. Call [Self::set_inputs] on `data`
    /// first. Seed direction 1 in `ddata` and direction 2 in `data_t` (with
    /// [Self::set_inputs]), and set `ddata_t` to zero. The first derivative is in `dyy` and
    /// the second derivative is in `dyy_t`.
    #[allow(clippy::too_many_arguments)]
    pub fn set_u0_grad_grad(
        &self,
        yy: &[T],
        yy_t: &mut [T],
        dyy: &mut [T],
        dyy_t: &mut [T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        let f = self.grad_grad_functions().set_u0_grad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                yy.as_ptr(),
                yy_t.as_ptr() as *mut T,
                dyy.as_ptr() as *mut T,
                dyy_t.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the initial state. Call [Self::set_inputs] on `data`
    /// first. Seed the adjoint in `dyy` (set `dyy_t` to zero) and the tangent direction in
    /// `data_t` (with [Self::set_inputs]). Set `ddata` and `ddata_t` to zero. The first-order
    /// adjoint is in `ddata` and its tangent is in `ddata_t` (read the inputs part with
    /// [Self::get_inputs]).
    #[allow(clippy::too_many_arguments)]
    pub fn set_u0_rgrad_grad(
        &self,
        yy: &[T],
        yy_t: &mut [T],
        dyy: &mut [T],
        dyy_t: &mut [T],
        data: &mut [T],
        data_t: &mut [T],
        ddata: &mut [T],
        ddata_t: &mut [T],
    ) {
        self.check_state_len(yy, "yy");
        self.check_state_len(yy_t, "yy_t");
        self.check_state_len(dyy, "dyy");
        self.check_state_len(dyy_t, "dyy_t");
        self.check_data_len(data, "data");
        self.check_data_len(data_t, "data_t");
        self.check_data_len(ddata, "ddata");
        self.check_data_len(ddata_t, "ddata_t");
        let f = self.rev_grad_grad_functions().set_u0_rgrad_grad;
        self.with_threading(|i, dim| unsafe {
            f(
                yy.as_ptr(),
                yy_t.as_ptr() as *mut T,
                dyy.as_ptr() as *mut T,
                dyy_t.as_ptr() as *mut T,
                data.as_ptr() as *mut T,
                data_t.as_ptr() as *mut T,
                ddata.as_ptr() as *mut T,
                ddata_t.as_ptr() as *mut T,
                i,
                dim,
            )
        });
    }

    pub fn set_id(&self, id: &mut [T]) {
        let (n_states, _, _, _, _, _, _) = self.get_dims();
        if n_states != id.len() {
            panic!("Expected {} states, got {}", n_states, id.len());
        }
        unsafe { (self.jit_functions.set_id)(id.as_mut_ptr()) };
    }

    pub fn number_of_states(&self) -> usize {
        self.number_of_states
    }
    pub fn number_of_parameters(&self) -> usize {
        self.number_of_parameters
    }

    pub fn number_of_outputs(&self) -> usize {
        self.number_of_outputs
    }
}

#[cfg(test)]
mod tests {
    use std::{
        sync::Arc,
        thread,
        time::{SystemTime, UNIX_EPOCH},
    };

    use super::CompilerMode;
    use crate::{
        discretise::DiscreteModel,
        execution::{
            compiler::CompilerOptions,
            module::{CodegenModule, CodegenModuleCompile, CodegenModuleJit},
            scalar::Scalar,
        },
        parser::parse_ds_string,
        Compiler,
    };
    use approx::{assert_relative_eq, RelativeEq};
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

    /// Macro to generate test functions for all combinations of backend (cranelift/llvm) and scalar type (f32/f64)
    ///
    /// Usage: `generate_tests!(test_name, generic_test_function);`
    ///
    /// This will generate 4 test functions:
    /// - {test_name}_cranelift_f64
    /// - {test_name}_cranelift_f32
    /// - {test_name}_llvm_f64
    /// - {test_name}_llvm_f32
    ///
    /// Example:
    /// ```
    /// fn my_test<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar>() { ... }
    /// generate_tests!(my_test);
    /// ```
    macro_rules! generate_tests {
        ($test_fn:ident) => {
            generate_tests!(@impl $test_fn, cranelift_f64, crate::CraneliftJitModule, f64, "cranelift");
            generate_tests!(@impl $test_fn, cranelift_f32, crate::CraneliftJitModule, f32, "cranelift");
            generate_tests!(@impl $test_fn, llvm_f64, crate::LlvmModule, f64, "llvm");
            generate_tests!(@impl $test_fn, llvm_f32, crate::LlvmModule, f32, "llvm");
        };
        (@impl $test_fn:ident, $variant:ident, $module:ty, $scalar:ty, $feature:literal) => {
            paste! {
                #[cfg(feature = $feature)]
                #[test]
                fn [<$test_fn _ $variant>]() {
                    $test_fn::<$module, $scalar>();
                }
            }
        };
    }

    generate_tests!(test_constants);

    #[allow(dead_code)]
    fn test_constants<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();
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
    fn test_frostt_sparse_import_constants<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(&full_text),
        )
        .unwrap();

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
    fn test_from_discrete_str_common<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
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
            let compiler = Compiler::<M, T>::from_discrete_str(text, Default::default()).unwrap();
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

    #[allow(clippy::too_many_arguments)]
    fn run_interp1d_autodiff<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>(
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
        let compiler = Compiler::<M, T>::from_discrete_model(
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

        if compiler.supports_reverse_autodiff() && check_forward_grad {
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
    fn test_interp1d_autodiff_input_uniform<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
        run_interp1d_autodiff::<M, T>(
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
    fn test_interp1d_autodiff_input_nonuniform<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
        run_interp1d_autodiff::<M, T>(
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

    #[allow(dead_code)]
    fn test_interp1d_autodiff_state<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
        run_interp1d_autodiff::<M, T>(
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

    #[allow(dead_code)]
    fn test_stop<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();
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
    fn test_stop_gradients<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
    fn test_reset<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
    fn test_reset_gradients<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
    fn test_reset_without_reset_tensor_is_noop<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
    fn test_model_index_n_depends_on_model_index<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
    fn test_model_index_n_dynamic_index_grad<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
        let full_text = "
        u_i { y = 3, z = 5 }
        F_i { u_i[N % 2], 0 }
        out_i { y, z }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let discrete_model = DiscreteModel::build("$name", &model).unwrap();
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
    fn test_model_index_n_dynamic_range_width_const<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
        let full_text = "
        amp_i { 0, 10, 20 }
        u_i { x = 1, y = 1 }
        F_i { amp_i[N:N+2] - u_i }
        out_i { x, y }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let discrete_model = DiscreteModel::build("$name", &model).unwrap();
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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

    #[cfg(feature = "llvm")]
    #[test]
    fn test_model_indexed_scalar_tensor_does_not_panic_llvm() {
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

        let discrete_model =
            DiscreteModel::build("test_model_indexed_scalar_tensor", &model).unwrap();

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

        let compiler = Compiler::<crate::LlvmModule, f64>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
    fn test_out_depends_on_internal_tensor<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
        let full_text = "
        u_i { y = 1 }
        twoy_i { 2 * y }
        F_i { y * (1 - y), }
        out_i { twoy_i }
        stop_i { twoy_i - 0.5 }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let discrete_model = DiscreteModel::build("$name", &model).unwrap();
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();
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

    #[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
    #[test]
    fn test_vector_add_scalar_cranelift() {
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
        env_logger::builder().is_test(true).try_init().unwrap();
        let _compiler = Compiler::<crate::CraneliftJitModule, f64>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(&full_text),
        )
        .unwrap();
    }

    #[allow(dead_code)]
    fn tensor_test_common<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq + ToPrimitive,
    >(
        discrete_model: &DiscreteModel,
        tensor_name: &str,
        mode: CompilerMode,
    ) -> Vec<Vec<f64>> {
        let jit_results = tensor_test_common_impl::<M, T>(discrete_model, tensor_name, mode, true);
        let precomputed_results =
            tensor_test_common_impl::<M, T>(discrete_model, tensor_name, mode, false);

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
    fn tensor_test_common_impl<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq + ToPrimitive,
    >(
        discrete_model: &DiscreteModel,
        tensor_name: &str,
        mode: CompilerMode,
        constants_use_jit: bool,
    ) -> Vec<Vec<f64>> {
        let compiler = Compiler::<M, T>::from_discrete_model(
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
    fn tensor_test_common_with_compiler<M: CodegenModule, T: Scalar + RelativeEq>(
        compiler: Compiler<M, T>,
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
                    use crate::execution::llvm::codegen::LlvmModule;
                    let results = tensor_test_common::<LlvmModule, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                }

                #[cfg(feature = "cranelift")]
                {
                    let results = tensor_test_common::<crate::CraneliftJitModule, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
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
                        let results = tensor_test_common::<crate::CraneliftJitModule, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    }

                    #[cfg(feature = "llvm")]
                    {
                        use crate::execution::llvm::codegen::LlvmModule;
                        let results = tensor_test_common::<LlvmModule, $scalar_type>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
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
                        use crate::execution::llvm::codegen::LlvmModule;
                        let results = tensor_test_common::<LlvmModule, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                        assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                        assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                        assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                        assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                        assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                        let results = tensor_test_common::<LlvmModule, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                        assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                        assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                        assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                        assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                        assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
                    }

                    #[cfg(feature = "cranelift")]
                    {
                        let results = tensor_test_common::<crate::CraneliftJitModule, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                        let results = tensor_test_common::<crate::CraneliftJitModule, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    }
                }

                #[cfg(feature = "llvm")]
                {
                    use crate::execution::llvm::codegen::LlvmModule;
                    let results = tensor_test_common::<LlvmModule, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                    assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                    assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                    let results = tensor_test_common::<LlvmModule, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                    assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                    assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());
                }

                #[cfg(feature = "cranelift")]
                {
                    let results = tensor_test_common::<crate::CraneliftJitModule, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    let results = tensor_test_common::<crate::CraneliftJitModule, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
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
                    use crate::execution::llvm::codegen::LlvmModule;
                    let results = tensor_test_common::<LlvmModule, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                    assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                    //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                    assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                    //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                    let results = tensor_test_common::<LlvmModule, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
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
                    let results = tensor_test_common::<crate::CraneliftJitModule, f32>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());


                    let results = tensor_test_common::<crate::CraneliftJitModule, f64>(&discrete_model, $tensor_name, CompilerMode::SingleThreaded);
                    assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                    assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                }

                #[cfg(feature = "rayon")]
                {
                    #[cfg(feature = "cranelift")]
                    {
                        let results = tensor_test_common::<crate::CraneliftJitModule, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                        assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                        let results = tensor_test_common::<crate::CraneliftJitModule, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                        assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                    }

                    // todo: multi-threaded llvm not working on macos
                    #[cfg(not(target_os = "macos"))]
                    #[cfg(feature = "llvm")]
                    {
                        use crate::execution::llvm::codegen::LlvmModule;
                        let results = tensor_test_common::<LlvmModule, f32>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
                        assert_relative_eq!(results[0].as_slice(), $expected_value.as_slice());
                        assert_relative_eq!(results[1].as_slice(), $expected_grad.as_slice());
                        assert_relative_eq!(results[2].as_slice(), $expected_rgrad.as_slice());
                        assert_relative_eq!(results[3].as_slice(), $expected_sgrad.as_slice());
                        //assert_relative_eq!(results[4].as_slice(), $expected_sgrad.as_slice());
                        assert_relative_eq!(results[5].as_slice(), $expected_srgrad.as_slice());
                        //assert_relative_eq!(results[6].as_slice(), $expected_srgrad.as_slice());

                        let results = tensor_test_common::<LlvmModule, f64>(&discrete_model, $tensor_name, CompilerMode::MultiThreaded(None));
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
    fn test_repeated_grad_common<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();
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

    #[cfg(feature = "cranelift")]
    #[test]
    fn test_repeated_rhs_sparse_contraction_cranelift() {
        test_repeated_rhs_sparse_contraction::<crate::CraneliftJitModule>();
    }
    #[cfg(feature = "llvm")]
    #[test]
    fn test_repeated_rhs_sparse_contraction_llvm() {
        test_repeated_rhs_sparse_contraction::<crate::execution::llvm::codegen::LlvmModule>();
    }

    #[allow(dead_code)]
    fn test_repeated_rhs_sparse_contraction<M: CodegenModuleCompile + CodegenModuleJit>() {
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
        let compiler = Compiler::<M, f64>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(code),
        )
        .unwrap();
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

    #[test]
    fn test_additional_functions() {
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

        #[cfg(feature = "cranelift")]
        {
            let compiler = Compiler::<crate::CraneliftJitModule, f64>::from_discrete_model(
                &discrete_model,
                Default::default(),
                Some(full_text),
            )
            .unwrap();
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

    #[test]
    fn test_inputs() {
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

        #[cfg(feature = "cranelift")]
        {
            let compiler = Compiler::<crate::CraneliftJitModule, f64>::from_discrete_model(
                &discrete_model,
                Default::default(),
                Some(full_text),
            )
            .unwrap();
            let mut data = compiler.get_new_data();
            let inputs = vec![1.0, 2.0, 3.0, 4.0];
            compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);

            let inputs = compiler.get_tensor_data("in", data.as_slice()).unwrap();
            assert_relative_eq!(inputs, vec![1.0, 2.0, 3.0, 4.0].as_slice());
        }

        #[cfg(feature = "llvm")]
        {
            let compiler = Compiler::<crate::LlvmModule, f64>::from_discrete_model(
                &discrete_model,
                Default::default(),
                Some(full_text),
            )
            .unwrap();
            let mut data = compiler.get_new_data();
            let inputs = vec![1.0, 2.0, 3.0, 4.0];
            compiler.set_inputs(inputs.as_slice(), data.as_mut_slice(), 0);

            let inputs = compiler.get_tensor_data("in", data.as_slice()).unwrap();
            assert_relative_eq!(inputs, vec![1.0, 2.0, 3.0, 4.0].as_slice());
        }
    }

    #[cfg(feature = "llvm")]
    #[test]
    fn test_mass_llvm() {
        let full_text = "
            dudt_i { dxdt = 1, dydt = 1, dzdt = 1 }
            u_i { x = 1, y = 2, z = 3 }
            F_i { x, y, z }
            M_i { dxdt + dydt, dydt, dzdt }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let discrete_model = DiscreteModel::build("test_mass", &model).unwrap();

        let compiler = Compiler::<crate::LlvmModule, f64>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();
        let mut data = compiler.get_new_data();
        let mut u0 = vec![0.0, 0.0, 0.0];
        compiler.set_u0(u0.as_mut_slice(), data.as_mut_slice());
        let mut mv = vec![0.0, 0.0, 0.0];
        let mut v = vec![1.0, 1.0, 1.0];
        compiler.mass(0.0, v.as_slice(), data.as_mut_slice(), mv.as_mut_slice());
        assert_relative_eq!(mv.as_slice(), vec![2.0, 1.0, 1.0].as_slice());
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
    fn test_send_sync<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>() {
        let full_text = "
            u { y = 1 }
            F { -y }
        ";
        let model = parse_ds_string(full_text).unwrap();
        let discrete_model = DiscreteModel::build("test_sens_sync", &model).unwrap();

        let compiler = Arc::new(
            Compiler::<M, T>::from_discrete_model(
                &discrete_model,
                Default::default(),
                Some(full_text),
            )
            .unwrap(),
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

    #[cfg(feature = "llvm")]
    #[test]
    fn test_u0_sgrad_llvm() {
        test_u0_sgrad::<crate::LlvmModule, f32>();
        test_u0_sgrad::<crate::LlvmModule, f64>();
    }

    #[allow(dead_code)]
    fn test_u0_sgrad<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar + RelativeEq>() {
        let full_text = "
            in  { a = 1, }
            u { 2 * a * a }
            F { -u }
            ";
        let model = parse_ds_string(full_text).unwrap();
        let discrete_model = DiscreteModel::build("test_u0_sgrad", &model).unwrap();
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();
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

    #[cfg(feature = "llvm")]
    #[test]
    fn test_blah() {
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
        Compiler::<crate::LlvmModule, f64>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(&full_text),
        )
        .unwrap();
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
    fn test_input_times_constant_tensor<
        M: CodegenModuleCompile + CodegenModuleJit,
        T: Scalar + RelativeEq,
    >() {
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
        let compiler = Compiler::<M, T>::from_discrete_model(
            &discrete_model,
            Default::default(),
            Some(full_text),
        )
        .unwrap();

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
                F_i {{ (p + q + r) * y_i }}
                reset_i {{ (p + r) * y_i }}
                stop_i {{ (q + r) * y_i - 2 }}
                out_i {{ p, q, r }}
                "
            )
        }

        /// The tensors of each group are in more than one stage, and are not in the order of the
        /// stages. The state-dependent stages are `[c, e, h]`, `[d, f]` and `[g]`.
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

        pub fn compile<M: CodegenModuleCompile + CodegenModuleJit>(
            text: &str,
            second_order: bool,
            mode: CompilerMode,
        ) -> anyhow::Result<Compiler<M, f64>> {
            let model = parse_ds_string(text).unwrap();
            let discrete_model = DiscreteModel::build("gradient_check", &model).unwrap();
            Compiler::from_discrete_model(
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
        pub struct Case<M: CodegenModule> {
            pub c: Compiler<M, f64>,
            pub n: u32,
        }

        impl<M: CodegenModule> std::ops::Deref for Case<M> {
            type Target = Compiler<M, f64>;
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

        pub fn out_len<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
            target: Target,
        ) -> usize {
            match target {
                Target::Rhs => c.number_of_states(),
                Target::Out => c.number_of_outputs(),
                Target::Reset => c.number_of_states(),
                Target::Stop => c.number_of_stop,
            }
        }

        // data after set_params in diffsol: inputs, then the input-dependent tensors
        pub fn data_at<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
            p: &[f64],
        ) -> Vec<f64> {
            let mut data = c.get_new_data();
            c.set_inputs(p, &mut data, c.n);
            let mut u0 = vec![0.0; c.number_of_states()];
            c.set_u0(&mut u0, &mut data);
            data
        }

        // seed for an input direction (set_inputs is a linear copy)
        pub fn input_seed<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
            v: &[f64],
        ) -> Vec<f64> {
            let mut ddata = c.get_new_data();
            c.set_inputs(v, &mut ddata, c.n);
            ddata
        }

        // adjoint of the inputs (the transpose of set_inputs)
        pub fn input_adjoint<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
            ddata: &[f64],
        ) -> Vec<f64> {
            let mut dp = vec![0.0; c.number_of_parameters()];
            c.get_inputs(&mut dp, ddata);
            dp
        }

        // forward, in the state direction `a_u` and the data direction `ddata`
        pub fn grad<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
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
        pub fn sgrad<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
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
        pub fn srgrad<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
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
        pub fn rgrad<M: CodegenModuleCompile + CodegenModuleJit>(
            c: &Case<M>,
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
                Target::Out => {
                    c.calc_out_rgrad(T0, u, &mut du, &mut data, &mut ddata, &rr, &mut drr)
                }
                Target::Reset => {
                    c.reset_rgrad(T0, u, &mut du, &mut data, &mut ddata, &rr, &mut drr)
                }
                Target::Stop => {
                    c.calc_stop_rgrad(T0, u, &mut du, &mut data, &mut ddata, &rr, &mut drr)
                }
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
        fn first_order_check<M: CodegenModuleCompile + CodegenModuleJit>(
            text: &str,
            u: &[f64],
            ns: &[u32],
            mode: CompilerMode,
        ) {
            let c = compile::<M>(text, false, mode).unwrap();
            let mut c = Case { c, n: 0 };
            let p = [0.8, 1.3];
            let (nu, np) = (u.len(), p.len());
            let (a_u, a_p) = (direction(nu, 1.3), direction(np, 0.7));
            let (z_u, z_p) = (vec![0.0; nu], vec![0.0; np]);

            for &n in ns {
                c.n = n;
                for target in [Target::Rhs, Target::Out, Target::Reset, Target::Stop] {
                    let len = out_len(&c, target);
                    let primal = |u: &[f64], p: &[f64]| {
                        let mut data = data_at(&c, p);
                        let mut rr = vec![0.0; len];
                        match target {
                            Target::Rhs => c.rhs(T0, u, &mut data, &mut rr),
                            Target::Out => c.calc_out(T0, u, &mut data, &mut rr),
                            Target::Reset => c.reset(T0, u, &mut data, &mut rr),
                            Target::Stop => c.calc_stop(T0, u, &mut data, &mut rr),
                        }
                        rr
                    };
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
        fn threaded_primal_check<M: CodegenModuleCompile + CodegenModuleJit>(
            text: &str,
            u: &[f64],
        ) {
            let case = |mode| Case {
                c: compile::<M>(text, false, mode).unwrap(),
                n: 0,
            };
            let serial = case(CompilerMode::SingleThreaded);
            let threaded = case(CompilerMode::MultiThreaded(Some(4)));
            for target in [Target::Rhs, Target::Out, Target::Reset, Target::Stop] {
                let eval = |c: &Case<M>| {
                    let mut data = data_at(c, &[0.8, 1.3]);
                    let mut rr = vec![0.0; out_len(c, target)];
                    match target {
                        Target::Rhs => c.rhs(T0, u, &mut data, &mut rr),
                        Target::Out => c.calc_out(T0, u, &mut data, &mut rr),
                        Target::Reset => c.reset(T0, u, &mut data, &mut rr),
                        Target::Stop => c.calc_stop(T0, u, &mut data, &mut rr),
                    }
                    rr
                };
                assert_close(&eval(&threaded), &eval(&serial), &format!("{target:?}"));
            }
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
                    fn first_order_time_tensor() {
                        let mode = CompilerMode::SingleThreaded;
                        first_order_check::<$module>(TIME_TENSOR, &[0.7], &[0, 1], mode);
                    }

                    #[test]
                    fn first_order_tensor_in_other_loop() {
                        let mode = CompilerMode::SingleThreaded;
                        first_order_check::<$module>(
                            &loop_text(20),
                            &direction(20, 0.4),
                            &[0],
                            mode,
                        );
                    }

                    #[cfg(feature = "rayon")]
                    #[test]
                    fn first_order_tensor_in_other_loop_threaded() {
                        let mode = CompilerMode::MultiThreaded(Some(2));
                        first_order_check::<$module>(
                            &loop_text(40),
                            &direction(40, 0.4),
                            &[0],
                            mode,
                        );
                    }

                    #[cfg(feature = "rayon")]
                    #[test]
                    fn stages_threaded_primal() {
                        threaded_primal_check::<$module>(&stages_text(40), &direction(40, 0.4));
                    }

                    #[cfg(feature = "rayon")]
                    #[test]
                    fn first_order_stages_threaded() {
                        let mode = CompilerMode::MultiThreaded(Some(4));
                        first_order_check::<$module>(
                            &stages_text(40),
                            &direction(40, 0.4),
                            &[0],
                            mode,
                        );
                    }

                    #[cfg(feature = "rayon")]
                    #[test]
                    fn merged_stages_threaded_primal() {
                        // with 4 states, some blocks have fewer elements than there are threads
                        for n in [4, 40] {
                            threaded_primal_check::<$module>(
                                &merged_stages_text(n),
                                &direction(n, 0.4),
                            );
                        }
                    }

                    #[cfg(feature = "rayon")]
                    #[test]
                    fn first_order_merged_stages_threaded() {
                        let mode = CompilerMode::MultiThreaded(Some(4));
                        first_order_check::<$module>(
                            &merged_stages_text(40),
                            &direction(40, 0.4),
                            &[0],
                            mode,
                        );
                    }

                    #[cfg(feature = "rayon")]
                    #[test]
                    fn scalar_contraction_threaded_primal() {
                        threaded_primal_check::<$module>(
                            &scalar_contraction_text(40),
                            &direction(40, 0.4),
                        );
                    }

                    #[cfg(feature = "rayon")]
                    #[test]
                    fn first_order_scalar_contraction_threaded() {
                        let mode = CompilerMode::MultiThreaded(Some(4));
                        first_order_check::<$module>(
                            &scalar_contraction_text(40),
                            &direction(40, 0.4),
                            &[0],
                            mode,
                        );
                    }
                }
            };
        }

        #[cfg(feature = "llvm")]
        first_order_tests!(llvm, crate::LlvmModule);
        #[cfg(feature = "cranelift")]
        first_order_tests!(cranelift, crate::CraneliftJitModule);

        #[cfg(feature = "llvm")]
        #[test]
        fn first_order_mass_rgrad() {
            let text = "
                in_i { a = 2, b = 3 }
                u_i { x = 1, y = 1 }
                dudt_i { dxdt = 0, dydt = 0 }
                q_i { t * a, t * t }
                M_i { q_i[N] * (dxdt + 2 * dydt), q_i[N] * dydt }
                F_i { x, y }
                out_i { x }
            ";
            let c =
                compile::<crate::LlvmModule>(text, false, CompilerMode::SingleThreaded).unwrap();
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

        type C = Compiler<crate::LlvmModule, f64>;
        type Case = super::gradient_check::Case<crate::LlvmModule>;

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
        fn fwd(
            c: &Case,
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
        fn rev(
            c: &Case,
            target: Target,
            u: &[f64],
            p: &[f64],
            lam: &[f64],
        ) -> (Vec<f64>, Vec<f64>) {
            (rgrad(c, target, u, p, lam), srgrad(c, target, u, p, lam))
        }

        // forward-over-forward: returns (first-order result, second-order result)
        #[allow(clippy::too_many_arguments)]
        fn fwd_fwd(
            c: &Case,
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
        fn fwd_rev(
            c: &Case,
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
        fn fwd_srev(
            c: &Case,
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

        fn fwd_u0(c: &Case, p: &[f64], a_p: &[f64]) -> Vec<f64> {
            let mut data = data_at(c, p);
            let mut ddata = input_seed(c, a_p);
            let n = c.number_of_states();
            let yy = vec![0.0; n];
            let mut dyy = vec![0.0; n];
            c.set_u0_grad(&yy, &mut dyy, &mut data, &mut ddata);
            dyy
        }

        fn rev_u0(c: &Case, p: &[f64], lam: &[f64]) -> Vec<f64> {
            let mut data = data_at(c, p);
            let mut ddata = c.get_new_data();
            let yy = vec![0.0; lam.len()];
            let mut dyy = lam.to_vec();
            c.set_u0_rgrad(&yy, &mut dyy, &mut data, &mut ddata);
            input_adjoint(c, &ddata)
        }

        fn fwd_fwd_u0(c: &Case, p: &[f64], a_p: &[f64], b_p: &[f64]) -> (Vec<f64>, Vec<f64>) {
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

        fn fwd_rev_u0(c: &Case, p: &[f64], lam: &[f64], b_p: &[f64]) -> (Vec<f64>, Vec<f64>) {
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
        fn second_order_check(text: &str, u: &[f64], p: &[f64], ns: &[u32]) {
            let c = compile::<crate::LlvmModule>(text, true, CompilerMode::SingleThreaded).unwrap();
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
            if c.number_of_stop > 0 {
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

        #[test]
        fn second_order_logistic() {
            second_order_check(LOGISTIC, &[0.4], &[1.2, 2.5], &[0]);
        }

        #[test]
        fn second_order_robertson() {
            second_order_check(ROBERTSON, &[0.9, 1e-3, 0.1], &[0.04, 1e4, 3e7], &[0]);
        }

        #[test]
        fn second_order_nonlinear_data() {
            second_order_check(NONLINEAR_DATA, &[0.7, -0.4], &[0.8, 1.3], &[0]);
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

        #[test]
        fn second_order_reset_stop() {
            let c = compile::<crate::LlvmModule>(RESET_STOP, true, CompilerMode::SingleThreaded)
                .unwrap();
            assert!(c.has_reset());
            assert_eq!(c.number_of_stop, 2);
            second_order_check(RESET_STOP, &[0.7, -0.4], &[0.8, 1.3], &[0]);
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
            second_order_check(text, &[0.7], &[0.8, 1.3], &[0, 1]);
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
            second_order_check(text, &[0.7], &[0.8, 1.3], &[0, 1]);
        }

        #[test]
        fn second_order_model_index_state_tensor() {
            second_order_check(STATE_TENSOR, &[0.7], &[0.8, 1.3], &[0, 1]);
        }

        #[test]
        fn second_order_tensor_in_other_loop() {
            second_order_check(&loop_text(20), &direction(20, 0.4), &[0.8, 1.3], &[0]);
        }

        #[test]
        fn second_order_not_compiled_by_default() {
            let c = compile::<crate::LlvmModule>(LOGISTIC, false, CompilerMode::SingleThreaded)
                .unwrap();
            assert!(!c.supports_second_order_autodiff());
        }

        #[test]
        #[should_panic(expected = "module does not support second-order autograd")]
        fn second_order_not_compiled_panics() {
            let c = compile::<crate::LlvmModule>(LOGISTIC, false, CompilerMode::SingleThreaded)
                .unwrap();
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

        #[test]
        fn second_order_threaded_is_error() {
            let err =
                compile::<crate::LlvmModule>(ROBERTSON, true, CompilerMode::MultiThreaded(Some(2)))
                    .err()
                    .expect("threaded second-order compile must fail");
            assert!(err
                .to_string()
                .contains("second-order autodiff is not supported for multi-threaded models"));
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
        let c = Compiler::<crate::CraneliftJitModule, f64>::from_discrete_model(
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
}

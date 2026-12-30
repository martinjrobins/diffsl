use core::panic;
use std::{cmp::min, collections::HashMap, num::NonZero};

use super::{
    interface::{
        JitFunctions, JitGetTensorFunctions, JitGradFunctions, JitGradGradFunctions,
        JitGradRFunctions, JitRevGradGradFunctions, JitSensGradFunctions, JitSensRevGradFunctions,
    },
    lanes::{LaneArg, LaneSlice, LaneSliceMut, Lanes, SendPtrs},
    module::{CodegenModule, CodegenModuleCompile, CodegenModuleJit, CodegenModuleLink},
};
use crate::{discretise::DiscreteModel, execution::scalar::Scalar, parser::parse_ds_string};

use anyhow::{anyhow, Result};
#[cfg(feature = "rayon")]
use rayon::{ThreadPool, ThreadPoolBuilder};
use uid::Id;

/// Compiled functions of a model, and their derivatives.
///
/// The functions that take [LaneSlice] and [LaneSliceMut] args run over batch lanes, see
/// [crate::execution::lanes]. Pass slices, or strided lanes if there is padding between them.
/// A call moves a `&mut [T]` variable: pass `&mut *data` to use it again after the call, and
/// [LaneSliceMut::reborrow] for a [LaneSliceMut].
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
    /// `thread_dim` threads, that split one lane
    #[cfg(feature = "rayon")]
    thread_pool: Option<ThreadPool>,
    #[cfg(not(feature = "rayon"))]
    thread_pool: Option<()>,
    thread_lock: Option<std::sync::Mutex<()>>,
    /// The thread budget, that runs lanes in parallel: `thread_pool` if it has the whole budget,
    /// else this pool, built at the first call that needs it, so that a broadcast to
    /// `thread_pool` wakes no idle threads
    #[cfg(feature = "rayon")]
    lane_pool: std::sync::OnceLock<ThreadPool>,
    #[cfg(feature = "rayon")]
    num_threads: usize,
    lanes_per_task: usize,
    _module: M,
}

/// The lane length of an arg: one of the model's dimensions.
#[derive(Clone, Copy)]
enum ArgKind {
    State,
    Stop,
    Out,
    Data,
    Inputs,
}

#[derive(Default, Clone, Copy)]
pub enum CompilerMode {
    MultiThreaded(Option<usize>),
    #[default]
    SingleThreaded,
}

impl CompilerMode {
    /// The thread budget: `n`, else RAYON_NUM_THREADS, else the number of available threads.
    fn num_threads(&self) -> usize {
        match self {
            CompilerMode::MultiThreaded(Some(n)) => (*n).max(1),
            CompilerMode::MultiThreaded(None) => {
                let num_cpus = std::thread::available_parallelism()
                    .unwrap_or(NonZero::new(1).unwrap())
                    .get();
                std::env::var("RAYON_NUM_THREADS")
                    .unwrap_or_else(|_| num_cpus.to_string())
                    .parse::<usize>()
                    .unwrap()
                    .max(1)
            }
            CompilerMode::SingleThreaded => 1,
        }
    }

    /// The most threads that split one lane of `lane_work` ([DiscreteModel::rhs_work]): `n`, or
    /// with `None`, threads of 25000 work each. Codegen emits barriers only if this is above 1.
    pub fn thread_dim(&self, lane_work: usize) -> usize {
        match self {
            CompilerMode::MultiThreaded(Some(_)) => min(self.num_threads(), lane_work).max(1),
            CompilerMode::MultiThreaded(None) => {
                min(self.num_threads(), (lane_work / SPLIT_GRAIN).max(1))
            }
            CompilerMode::SingleThreaded => 1,
        }
    }

    /// The fewest lanes that a thread runs in parallel with the others.
    fn lanes_per_task(&self, lane_work: usize) -> usize {
        match self {
            CompilerMode::MultiThreaded(None) => LANE_GRAIN.div_ceil(lane_work.max(1)),
            _ => 1,
        }
    }
}

/// Work ([DiscreteModel::rhs_work]) per thread that splits a lane, to pay for its barriers.
const SPLIT_GRAIN: usize = 25_000;
/// Work per thread that runs lanes in parallel, to pay for waking it.
const LANE_GRAIN: usize = 20_000;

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
            #[cfg(feature = "rayon")]
            lane_pool: std::sync::OnceLock::new(),
            #[cfg(feature = "rayon")]
            num_threads: mode.num_threads(),
            lanes_per_task: 1,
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

        let mut lane_work = 0;
        unsafe { (ret.jit_functions.get_rhs_work)(&mut lane_work) };
        let lane_work = lane_work as usize;
        // only a module with barriers can split a lane
        let thread_dim = if ret.jit_functions.barrier_init.is_some() {
            mode.thread_dim(lane_work)
        } else {
            1
        };
        ret.lanes_per_task = mode.lanes_per_task(lane_work);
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

    #[inline(always)]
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

    #[inline(always)]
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
    #[inline(always)]
    fn with_threading<F>(&self, f: F)
    where
        F: Fn(u32, u32) + Sync + Send,
    {
        #[cfg(feature = "rayon")]
        if let (Some(thread_pool), Some(thread_lock)) = (&self.thread_pool, &self.thread_lock) {
            self.broadcast(thread_pool, thread_lock, f);
        } else {
            f(0, 1);
        }
    }

    /// Not inline, to keep a call without threads small.
    #[cfg(feature = "rayon")]
    #[inline(never)]
    fn broadcast(
        &self,
        thread_pool: &ThreadPool,
        thread_lock: &std::sync::Mutex<()>,
        f: impl Fn(u32, u32) + Sync + Send,
    ) {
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
    }

    #[cfg(not(feature = "rayon"))]
    #[inline(always)]
    fn with_threading<F>(&self, f: F)
    where
        F: Fn(u32, u32),
    {
        f(0, 1);
    }

    #[inline(always)]
    fn lane_len(&self, kind: ArgKind) -> usize {
        match kind {
            ArgKind::State => self.number_of_states,
            ArgKind::Stop => self.number_of_stop,
            ArgKind::Out => self.number_of_outputs,
            ArgKind::Data => self.data_size,
            ArgKind::Inputs => self.number_of_parameters,
        }
    }

    #[inline(always)]
    fn arg<'a>(
        &self,
        arg: impl Into<LaneSlice<'a, T>>,
        kind: ArgKind,
        name: &'static str,
    ) -> LaneArg<'a, T> {
        LaneArg::new(arg.into(), self.lane_len(kind), name)
    }

    #[inline(always)]
    fn arg_mut<'a>(
        &self,
        arg: impl Into<LaneSliceMut<'a, T>>,
        kind: ArgKind,
        name: &'static str,
    ) -> LaneArg<'a, T> {
        LaneArg::new_mut(arg.into(), self.lane_len(kind), name)
    }

    #[inline(always)]
    fn state<'a>(&self, arg: impl Into<LaneSlice<'a, T>>, name: &'static str) -> LaneArg<'a, T> {
        self.arg(arg, ArgKind::State, name)
    }

    #[inline(always)]
    fn state_mut<'a>(
        &self,
        arg: impl Into<LaneSliceMut<'a, T>>,
        name: &'static str,
    ) -> LaneArg<'a, T> {
        self.arg_mut(arg, ArgKind::State, name)
    }

    #[inline(always)]
    fn stop<'a>(&self, arg: impl Into<LaneSlice<'a, T>>, name: &'static str) -> LaneArg<'a, T> {
        self.arg(arg, ArgKind::Stop, name)
    }

    #[inline(always)]
    fn stop_mut<'a>(
        &self,
        arg: impl Into<LaneSliceMut<'a, T>>,
        name: &'static str,
    ) -> LaneArg<'a, T> {
        self.arg_mut(arg, ArgKind::Stop, name)
    }

    #[inline(always)]
    fn out<'a>(&self, arg: impl Into<LaneSlice<'a, T>>, name: &'static str) -> LaneArg<'a, T> {
        self.arg(arg, ArgKind::Out, name)
    }

    #[inline(always)]
    fn out_mut<'a>(
        &self,
        arg: impl Into<LaneSliceMut<'a, T>>,
        name: &'static str,
    ) -> LaneArg<'a, T> {
        self.arg_mut(arg, ArgKind::Out, name)
    }

    #[inline(always)]
    fn data<'a>(&self, arg: impl Into<LaneSlice<'a, T>>, name: &'static str) -> LaneArg<'a, T> {
        self.arg(arg, ArgKind::Data, name)
    }

    #[inline(always)]
    fn data_mut<'a>(
        &self,
        arg: impl Into<LaneSliceMut<'a, T>>,
        name: &'static str,
    ) -> LaneArg<'a, T> {
        self.arg_mut(arg, ArgKind::Data, name)
    }

    #[inline(always)]
    fn inputs<'a>(&self, arg: impl Into<LaneSlice<'a, T>>, name: &'static str) -> LaneArg<'a, T> {
        self.arg(arg, ArgKind::Inputs, name)
    }

    #[inline(always)]
    fn inputs_mut<'a>(
        &self,
        arg: impl Into<LaneSliceMut<'a, T>>,
        name: &'static str,
    ) -> LaneArg<'a, T> {
        self.arg_mut(arg, ArgKind::Inputs, name)
    }

    /// Calls `f` once per batch lane with each arg's pointer at the lane that feeds it (see
    /// [crate::execution::lanes]). Lanes run in parallel, each on one thread, if that uses at least
    /// as many threads as splitting a lane; otherwise serially, each split unless
    /// `threaded == false`.
    ///
    /// This, its callers and the arg functions are always inline, so that a call with one lane keeps
    /// its args in registers. Otherwise a call of a small model is about twice as slow.
    #[inline(always)]
    fn for_each_lane<const N: usize>(
        &self,
        args: [LaneArg<'_, T>; N],
        threaded: bool,
        f: impl Fn([*mut T; N], u32, u32) + Sync + Send,
    ) {
        // the lane arithmetic of a batched call costs more than a call of a small model
        if args.iter().all(|a| a.shape().is_one_lane()) {
            self.run_lane(SendPtrs(args.map(|a| a.ptr)), threaded, &f);
        } else {
            self.for_each_batch_lane(args, threaded, f);
        }
    }

    #[inline(always)]
    fn run_lane<const N: usize>(
        &self,
        ptrs: SendPtrs<T, N>,
        threaded: bool,
        f: &(impl Fn([*mut T; N], u32, u32) + Sync + Send),
    ) {
        if threaded {
            self.with_threading(|i, dim| f(ptrs.get(), i, dim));
        } else {
            f(ptrs.get(), 0, 1);
        }
    }

    /// Not inline, to keep the stack frame of a call with one lane small.
    #[inline(never)]
    fn for_each_batch_lane<const N: usize>(
        &self,
        args: [LaneArg<'_, T>; N],
        threaded: bool,
        f: impl Fn([*mut T; N], u32, u32) + Sync + Send,
    ) {
        let base = SendPtrs(args.map(|a| a.ptr));
        let lanes = Lanes::new(&args.map(|a| a.shape()));
        let run_lane = |l: usize, threaded: bool| {
            let base = base.get();
            let ptrs = SendPtrs(std::array::from_fn(|i| unsafe {
                base[i].add(lanes.offset(i, l))
            }));
            self.run_lane(ptrs, threaded, &f);
        };
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            let nchunks = lanes.nchunks();
            let across = self
                .num_threads
                .min(nchunks)
                .min(lanes.nlanes().div_ceil(self.lanes_per_task));
            let split = self
                .thread_pool
                .as_ref()
                .map_or(1, |p| p.current_num_threads());
            // unthreaded functions (inputs) are too cheap to run lanes in parallel
            if threaded && across > 1 && across >= split {
                // with one thread a lane's barriers skip the module's barrier counter, so these
                // can run beside a threaded call
                let run_chunk = |c: usize| lanes.chunk(c).for_each(|l| run_lane(l, false));
                self.lane_pool().install(|| {
                    (0..nchunks)
                        .into_par_iter()
                        .with_min_len(nchunks.div_ceil(across))
                        .for_each(run_chunk)
                });
                return;
            }
        }
        for l in 0..lanes.nlanes() {
            run_lane(l, threaded);
        }
    }

    #[cfg(feature = "rayon")]
    fn lane_pool(&self) -> &ThreadPool {
        match &self.thread_pool {
            Some(pool) if pool.current_num_threads() == self.num_threads => pool,
            _ => self.lane_pool.get_or_init(|| {
                ThreadPoolBuilder::new()
                    .num_threads(self.num_threads)
                    .build()
                    .expect("Failed to build the lane thread pool")
            }),
        }
    }

    fn set_constants(&mut self) {
        self.with_threading(|i, dim| unsafe {
            (self.jit_functions.set_constants)(i, dim);
        });
    }

    fn sens_grad(&self) -> &JitSensGradFunctions<T> {
        self.jit_sens_grad_functions
            .as_ref()
            .expect("module does not support sens autograd")
    }

    fn sens_rev_grad(&self) -> &JitSensRevGradFunctions<T> {
        self.jit_sens_rev_grad_functions
            .as_ref()
            .expect("module does not support sens autograd")
    }

    fn grad_r(&self) -> &JitGradRFunctions<T> {
        self.jit_grad_r_functions
            .as_ref()
            .expect("module does not support reverse autograd")
    }

    fn assert_has_stop(&self) {
        if self.number_of_stop == 0 {
            panic!("Model does not have a stop function");
        }
    }

    #[inline(always)]
    pub fn set_u0<'a>(
        &self,
        yy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.jit_functions.set_u0;
        let args = [self.state_mut(yy, "yy"), self.data_mut(data, "data")];
        self.for_each_lane(args, true, |p, i, dim| unsafe { f(p[0], p[1], i, dim) });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn set_u0_sgrad<'a>(
        &self,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.sens_grad().set_u0_sgrad;
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(p[0], p[1], p[2], p[3], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn set_u0_rgrad<'a>(
        &self,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.grad_r().set_u0_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(p[0], p[1], p[2], p[3], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn set_u0_grad<'a>(
        &self,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.jit_grad_functions.set_u0_grad;
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(p[0], p[1], p[2], p[3], i, dim)
        });
    }

    #[inline(always)]
    pub fn calc_stop<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.jit_functions.calc_stop;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.stop_mut(stop, "stop"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_stop_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSlice<'a, T>>,
        dstop: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.jit_grad_functions.stop_grad;
        let args = [
            self.state(yy, "yy"),
            self.state(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.stop(stop, "stop"),
            self.stop_mut(dstop, "dstop"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_stop_rgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSlice<'a, T>>,
        dstop: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.grad_r().stop_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.stop(stop, "stop"),
            self.stop_mut(dstop, "dstop"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn calc_stop_sgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSlice<'a, T>>,
        dstop: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.sens_grad().stop_sgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.stop(stop, "stop"),
            self.stop_mut(dstop, "dstop"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn calc_stop_srgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSlice<'a, T>>,
        dstop: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.sens_rev_grad().stop_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.stop(stop, "stop"),
            self.stop_mut(dstop, "dstop"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
        });
    }

    #[inline(always)]
    pub fn reset<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let reset = reset.into();
        if reset.is_empty() {
            return;
        }
        let f = self.jit_functions.reset;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.state_mut(reset, "reset"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn reset_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSlice<'a, T>>,
        dreset: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let dreset = dreset.into();
        if dreset.is_empty() {
            return;
        }
        let f = self.jit_grad_functions.reset_grad;
        let args = [
            self.state(yy, "yy"),
            self.state(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(reset, "reset"),
            self.state_mut(dreset, "dreset"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn reset_rgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSlice<'a, T>>,
        dreset: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let dreset = dreset.into();
        if dreset.is_empty() {
            return;
        }
        let f = self.grad_r().reset_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(reset, "reset"),
            self.state_mut(dreset, "dreset"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn reset_sgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSlice<'a, T>>,
        dreset: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let dreset = dreset.into();
        if dreset.is_empty() {
            return;
        }
        let f = self.sens_grad().reset_sgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(reset, "reset"),
            self.state_mut(dreset, "dreset"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn reset_srgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSlice<'a, T>>,
        dreset: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let dreset = dreset.into();
        if dreset.is_empty() {
            return;
        }
        let f = self.sens_rev_grad().reset_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(reset, "reset"),
            self.state_mut(dreset, "dreset"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
        });
    }

    #[inline(always)]
    pub fn rhs<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.jit_functions.rhs;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.state_mut(rr, "rr"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], i, dim)
        });
    }

    pub fn has_mass(&self) -> bool {
        self.has_mass
    }

    pub fn has_reset(&self) -> bool {
        self.has_reset
    }

    #[inline(always)]
    pub fn mass<'a>(
        &self,
        t: T,
        v: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        mv: impl Into<LaneSliceMut<'a, T>>,
    ) {
        if !self.has_mass {
            panic!("Model does not have a mass function");
        }
        let f = self.jit_functions.mass;
        let args = [
            self.state(v, "v"),
            self.data_mut(data, "data"),
            self.state_mut(mv, "mv"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], i, dim)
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
    #[inline(always)]
    pub fn rhs_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSlice<'a, T>>,
        drr: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.jit_grad_functions.rhs_grad;
        let args = [
            self.state(yy, "yy"),
            self.state(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(rr, "rr"),
            self.state_mut(drr, "drr"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn rhs_rgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSlice<'a, T>>,
        drr: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.grad_r().rhs_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(rr, "rr"),
            self.state_mut(drr, "drr"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn mass_rgrad<'a>(
        &self,
        t: T,
        dv: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        dmv: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.grad_r().mass_rgrad;
        // the function computes the tensors that depend on the primal `v`, so the pointer must be
        // valid. The mass function is linear, so the value has no effect on the result.
        let v = vec![T::zero(); self.number_of_states];
        let args = [
            self.state(&v, "v"),
            self.state_mut(dv, "dv"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state_mut(dmv, "dmv"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            // `mv` is not read: the result arg is `DupNoNeed`
            f(t, p[0], p[1], p[2], p[3], std::ptr::null(), p[4], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn rhs_sgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSlice<'a, T>>,
        drr: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.sens_grad().rhs_sgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(rr, "rr"),
            self.state_mut(drr, "drr"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn rhs_srgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSlice<'a, T>>,
        drr: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.sens_rev_grad().rhs_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.state(rr, "rr"),
            self.state_mut(drr, "drr"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
        });
    }

    #[inline(always)]
    pub fn calc_out<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.jit_functions.calc_out;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.out_mut(out, "out"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_out_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSlice<'a, T>>,
        dout: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.jit_grad_functions.calc_out_grad;
        let args = [
            self.state(yy, "yy"),
            self.state(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.out(out, "out"),
            self.out_mut(dout, "dout"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_out_rgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSlice<'a, T>>,
        dout: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.grad_r().calc_out_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.state_mut(dyy, "dyy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.out(out, "out"),
            self.out_mut(dout, "dout"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], p[5], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn calc_out_sgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSlice<'a, T>>,
        dout: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.sens_grad().calc_out_sgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.out(out, "out"),
            self.out_mut(dout, "dout"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
        });
    }

    /// Writes the computed tensors to `data`, see [Compiler].
    #[inline(always)]
    pub fn calc_out_srgrad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSlice<'a, T>>,
        dout: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.sens_rev_grad().calc_out_rgrad;
        let args = [
            self.state(yy, "yy"),
            self.data_mut(data, "data"),
            self.data_mut(ddata, "ddata"),
            self.out(out, "out"),
            self.out_mut(dout, "dout"),
        ];
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(t, p[0], p[1], p[2], p[3], p[4], i, dim)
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

    /// `data` holds one lane per batch member, and `inputs` one lane per batch member or a single
    /// lane for all of them.
    #[inline(always)]
    pub fn set_inputs<'a>(
        &self,
        inputs: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        model_index: u32,
    ) {
        let f = self.jit_functions.set_inputs;
        let args = [self.inputs(inputs, "inputs"), self.data_mut(data, "data")];
        self.for_each_lane(args, false, |p, _, _| unsafe { f(p[0], p[1], model_index) });
    }

    #[inline(always)]
    pub fn get_inputs<'a>(
        &self,
        inputs: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSlice<'a, T>>,
    ) {
        let f = self.jit_functions.get_inputs;
        let args = [self.inputs_mut(inputs, "inputs"), self.data(data, "data")];
        self.for_each_lane(args, false, |p, _, _| unsafe { f(p[0], p[1]) });
    }

    #[inline(always)]
    pub fn set_inputs_grad<'a>(
        &self,
        inputs: impl Into<LaneSlice<'a, T>>,
        dinputs: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSlice<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        model_index: u32,
    ) {
        let f = self.jit_grad_functions.set_inputs_grad;
        let args = [
            self.inputs(inputs, "inputs"),
            self.inputs(dinputs, "dinputs"),
            self.data(data, "data"),
            self.data_mut(ddata, "ddata"),
        ];
        self.for_each_lane(args, false, |p, _, _| unsafe {
            f(p[0], p[1], p[2], p[3], model_index)
        });
    }

    #[inline(always)]
    pub fn set_inputs_rgrad<'a>(
        &self,
        inputs: impl Into<LaneSlice<'a, T>>,
        dinputs: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSlice<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        model_index: u32,
    ) {
        let f = self.grad_r().set_inputs_rgrad;
        let args = [
            self.inputs(inputs, "inputs"),
            self.inputs_mut(dinputs, "dinputs"),
            self.data(data, "data"),
            self.data_mut(ddata, "ddata"),
        ];
        self.for_each_lane(args, false, |p, _, _| unsafe {
            f(p[0], p[1], p[2], p[3], model_index)
        });
    }

    /// The args of a second-order function, with the `dyy` and `dyy_t` args if they are given and
    /// the result args of kind `kind`.
    #[allow(clippy::too_many_arguments)]
    fn grad_grad_args<'a, const N: usize>(
        &self,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: Option<[LaneArg<'a, T>; 2]>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        kind: ArgKind,
        res: impl Into<LaneSlice<'a, T>>,
        res_t: impl Into<LaneSliceMut<'a, T>>,
        dres: impl Into<LaneSliceMut<'a, T>>,
        dres_t: impl Into<LaneSliceMut<'a, T>>,
    ) -> [LaneArg<'a, T>; N] {
        let mut args = vec![self.state(yy, "yy"), self.state(yy_t, "yy_t")];
        args.extend(dyy.into_iter().flatten());
        args.extend([
            self.data_mut(data, "data"),
            self.data_mut(data_t, "data_t"),
            self.data_mut(ddata, "ddata"),
            self.data_mut(ddata_t, "ddata_t"),
            self.arg(res, kind, "res"),
            self.arg_mut(res_t, kind, "res_t"),
            self.arg_mut(dres, kind, "dres"),
            self.arg_mut(dres_t, kind, "dres_t"),
        ]);
        args.try_into().unwrap_or_else(|_| unreachable!())
    }

    /// Forward-over-forward derivative of the right-hand side. All tensors are computed again in
    /// this function and are written to `data` (their tangents to `data_t`), so it is sufficient
    /// to call [Self::set_inputs] on `data` first. Seed direction 1 in `dyy` (state) and `ddata`
    /// (inputs, with [Self::set_inputs]), and direction 2 in `yy_t` and `data_t`. Set `dyy_t` and
    /// `ddata_t` to zero. The first derivative in direction 1 is in `drr` and the second
    /// derivative is in `drr_t`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn rhs_grad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        dyy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSlice<'a, T>>,
        rr_t: impl Into<LaneSliceMut<'a, T>>,
        drr: impl Into<LaneSliceMut<'a, T>>,
        drr_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.grad_grad_functions().rhs_grad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state(dyy, "dyy"), self.state(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::State,
            rr,
            rr_t,
            drr,
            drr_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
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
    #[inline(always)]
    pub fn rhs_rgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        dyy_t: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSlice<'a, T>>,
        rr_t: impl Into<LaneSliceMut<'a, T>>,
        drr: impl Into<LaneSliceMut<'a, T>>,
        drr_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.rev_grad_grad_functions().rhs_rgrad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state_mut(dyy, "dyy"), self.state_mut(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::State,
            rr,
            rr_t,
            drr,
            drr_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::rhs_srgrad]. The same as
    /// [Self::rhs_rgrad_grad], but with no state adjoint.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn rhs_srgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        rr: impl Into<LaneSlice<'a, T>>,
        rr_t: impl Into<LaneSliceMut<'a, T>>,
        drr: impl Into<LaneSliceMut<'a, T>>,
        drr_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.rev_grad_grad_functions().rhs_srgrad_grad;
        let args = self.grad_grad_args::<10>(
            yy,
            yy_t,
            None,
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::State,
            rr,
            rr_t,
            drr,
            drr_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], i, dim,
            )
        });
    }

    /// Forward-over-forward derivative of the output. The args are the same as for
    /// [Self::rhs_grad_grad]. The second derivative is in `dout_t`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_out_grad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        dyy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSlice<'a, T>>,
        out_t: impl Into<LaneSliceMut<'a, T>>,
        dout: impl Into<LaneSliceMut<'a, T>>,
        dout_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.grad_grad_functions().calc_out_grad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state(dyy, "dyy"), self.state(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::Out,
            out,
            out_t,
            dout,
            dout_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the output. The args are the same as for
    /// [Self::rhs_rgrad_grad].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_out_rgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        dyy_t: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSlice<'a, T>>,
        out_t: impl Into<LaneSliceMut<'a, T>>,
        dout: impl Into<LaneSliceMut<'a, T>>,
        dout_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.rev_grad_grad_functions().calc_out_rgrad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state_mut(dyy, "dyy"), self.state_mut(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::Out,
            out,
            out_t,
            dout,
            dout_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::calc_out_srgrad]. The args are the same as
    /// for [Self::rhs_srgrad_grad].
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_out_srgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        out: impl Into<LaneSlice<'a, T>>,
        out_t: impl Into<LaneSliceMut<'a, T>>,
        dout: impl Into<LaneSliceMut<'a, T>>,
        dout_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.rev_grad_grad_functions().calc_out_srgrad_grad;
        let args = self.grad_grad_args::<10>(
            yy,
            yy_t,
            None,
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::Out,
            out,
            out_t,
            dout,
            dout_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], i, dim,
            )
        });
    }

    /// Forward-over-forward derivative of the reset function. The args are the same as for
    /// [Self::rhs_grad_grad]. The first derivative in direction 1 is in `dreset` and the second
    /// derivative is in `dreset_t`.
    /// Returns at once if the reset output is empty.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn reset_grad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        dyy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSlice<'a, T>>,
        reset_t: impl Into<LaneSliceMut<'a, T>>,
        dreset: impl Into<LaneSliceMut<'a, T>>,
        dreset_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let dreset = dreset.into();
        if dreset.is_empty() {
            return;
        }
        let f = self.grad_grad_functions().reset_grad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state(dyy, "dyy"), self.state(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::State,
            reset,
            reset_t,
            dreset,
            dreset_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the reset function. The args are the same as for
    /// [Self::rhs_rgrad_grad].
    /// Returns at once if the reset output is empty.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn reset_rgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        dyy_t: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSlice<'a, T>>,
        reset_t: impl Into<LaneSliceMut<'a, T>>,
        dreset: impl Into<LaneSliceMut<'a, T>>,
        dreset_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let dreset = dreset.into();
        if dreset.is_empty() {
            return;
        }
        let f = self.rev_grad_grad_functions().reset_rgrad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state_mut(dyy, "dyy"), self.state_mut(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::State,
            reset,
            reset_t,
            dreset,
            dreset_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::reset_srgrad]. The args are the same as for
    /// [Self::rhs_srgrad_grad].
    /// Returns at once if the reset output is empty.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn reset_srgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        reset: impl Into<LaneSlice<'a, T>>,
        reset_t: impl Into<LaneSliceMut<'a, T>>,
        dreset: impl Into<LaneSliceMut<'a, T>>,
        dreset_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let dreset = dreset.into();
        if dreset.is_empty() {
            return;
        }
        let f = self.rev_grad_grad_functions().reset_srgrad_grad;
        let args = self.grad_grad_args::<10>(
            yy,
            yy_t,
            None,
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::State,
            reset,
            reset_t,
            dreset,
            dreset_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], i, dim,
            )
        });
    }

    /// Forward-over-forward derivative of the stop function. The args are the same as for
    /// [Self::rhs_grad_grad]. The first derivative in direction 1 is in `dstop` and the second
    /// derivative is in `dstop_t`.
    /// Panics if the model has no stop function.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_stop_grad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSlice<'a, T>>,
        dyy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSlice<'a, T>>,
        stop_t: impl Into<LaneSliceMut<'a, T>>,
        dstop: impl Into<LaneSliceMut<'a, T>>,
        dstop_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.grad_grad_functions().calc_stop_grad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state(dyy, "dyy"), self.state(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::Stop,
            stop,
            stop_t,
            dstop,
            dstop_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
            )
        });
    }

    /// Forward-over-reverse derivative of the stop function. The args are the same as for
    /// [Self::rhs_rgrad_grad].
    /// Panics if the model has no stop function.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_stop_rgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        dyy_t: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSlice<'a, T>>,
        stop_t: impl Into<LaneSliceMut<'a, T>>,
        dstop: impl Into<LaneSliceMut<'a, T>>,
        dstop_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.rev_grad_grad_functions().calc_stop_rgrad_grad;
        let args = self.grad_grad_args::<12>(
            yy,
            yy_t,
            Some([self.state_mut(dyy, "dyy"), self.state_mut(dyy_t, "dyy_t")]),
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::Stop,
            stop,
            stop_t,
            dstop,
            dstop_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], p[10], p[11], i, dim,
            )
        });
    }

    /// Forward-over-reverse derivative of [Self::calc_stop_srgrad]. The args are the same as for
    /// [Self::rhs_srgrad_grad].
    /// Panics if the model has no stop function.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn calc_stop_srgrad_grad<'a>(
        &self,
        t: T,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSlice<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
        stop: impl Into<LaneSlice<'a, T>>,
        stop_t: impl Into<LaneSliceMut<'a, T>>,
        dstop: impl Into<LaneSliceMut<'a, T>>,
        dstop_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        self.assert_has_stop();
        let f = self.rev_grad_grad_functions().calc_stop_srgrad_grad;
        let args = self.grad_grad_args::<10>(
            yy,
            yy_t,
            None,
            data,
            data_t,
            ddata,
            ddata_t,
            ArgKind::Stop,
            stop,
            stop_t,
            dstop,
            dstop_t,
        );
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(
                t, p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], p[8], p[9], i, dim,
            )
        });
    }

    /// Forward-over-forward derivative of the initial state. Call [Self::set_inputs] on `data`
    /// first. Seed direction 1 in `ddata` and direction 2 in `data_t` (with
    /// [Self::set_inputs]), and set `ddata_t` to zero. The first derivative is in `dyy` and
    /// the second derivative is in `dyy_t`.
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn set_u0_grad_grad<'a>(
        &self,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSliceMut<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        dyy_t: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.grad_grad_functions().set_u0_grad_grad;
        let args = self.set_u0_grad_grad_args(yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t);
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], i, dim)
        });
    }

    /// Forward-over-reverse derivative of the initial state. Call [Self::set_inputs] on `data`
    /// first. Seed the adjoint in `dyy` (set `dyy_t` to zero) and the tangent direction in
    /// `data_t` (with [Self::set_inputs]). Set `ddata` and `ddata_t` to zero. The first-order
    /// adjoint is in `ddata` and its tangent is in `ddata_t` (read the inputs part with
    /// [Self::get_inputs]).
    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    pub fn set_u0_rgrad_grad<'a>(
        &self,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSliceMut<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        dyy_t: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
    ) {
        let f = self.rev_grad_grad_functions().set_u0_rgrad_grad;
        let args = self.set_u0_grad_grad_args(yy, yy_t, dyy, dyy_t, data, data_t, ddata, ddata_t);
        self.for_each_lane(args, true, |p, i, dim| unsafe {
            f(p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7], i, dim)
        });
    }

    #[allow(clippy::too_many_arguments)]
    fn set_u0_grad_grad_args<'a>(
        &self,
        yy: impl Into<LaneSlice<'a, T>>,
        yy_t: impl Into<LaneSliceMut<'a, T>>,
        dyy: impl Into<LaneSliceMut<'a, T>>,
        dyy_t: impl Into<LaneSliceMut<'a, T>>,
        data: impl Into<LaneSliceMut<'a, T>>,
        data_t: impl Into<LaneSliceMut<'a, T>>,
        ddata: impl Into<LaneSliceMut<'a, T>>,
        ddata_t: impl Into<LaneSliceMut<'a, T>>,
    ) -> [LaneArg<'a, T>; 8] {
        [
            self.state(yy, "yy"),
            self.state_mut(yy_t, "yy_t"),
            self.state_mut(dyy, "dyy"),
            self.state_mut(dyy_t, "dyy_t"),
            self.data_mut(data, "data"),
            self.data_mut(data_t, "data_t"),
            self.data_mut(ddata, "ddata"),
            self.data_mut(ddata_t, "ddata_t"),
        ]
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
    use super::{CompilerMode, CompilerOptions};
    use crate::{
        discretise::DiscreteModel,
        execution::{
            module::{CodegenModuleCompile, CodegenModuleJit},
            scalar::Scalar,
        },
        parser::parse_ds_string,
        Compiler,
    };

    /// The module carries the work estimate, so a compiler without the model (from an object
    /// file, say) chooses the same threads.
    #[allow(dead_code)]
    fn test_rhs_work_from_module<M: CodegenModuleCompile + CodegenModuleJit, T: Scalar>() {
        let text = "A_ij { (0:3,0:3): 1 } u_i { (0:3): 1 } F_i { A_ij * sin(u_j) - u_i }";
        let model = parse_ds_string(text).unwrap();
        let discrete_model = DiscreteModel::build("work", &model).unwrap();
        let mode = CompilerMode::MultiThreaded(None);
        let options = CompilerOptions {
            mode,
            ..Default::default()
        };
        let compiler =
            Compiler::<M, T>::from_discrete_model(&discrete_model, options, Some(text)).unwrap();
        let mut work = 0;
        unsafe { (compiler.jit_functions.get_rhs_work)(&mut work) };
        assert_eq!(work as usize, discrete_model.rhs_work());
        assert_eq!(
            compiler.lanes_per_task,
            mode.lanes_per_task(discrete_model.rhs_work())
        );
    }

    #[cfg(feature = "cranelift")]
    #[test]
    fn test_rhs_work_from_module_cranelift_f64() {
        test_rhs_work_from_module::<crate::CraneliftJitModule, f64>();
    }

    #[cfg(feature = "llvm")]
    #[test]
    fn test_rhs_work_from_module_llvm_f64() {
        test_rhs_work_from_module::<crate::LlvmModule, f64>();
    }
}

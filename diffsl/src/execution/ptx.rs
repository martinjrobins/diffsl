//! Models compiled to PTX: written with LLVM, and loaded without it.

use serde::{Deserialize, Serialize};

use super::scalar::RealType;

/// A model compiled to PTX for a CUDA device, see `LlvmModule::to_ptx`. Serialise it to load the
/// model later without compiling it again, with `CudaCompiler::from_ptx`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PtxModule {
    pub ptx: String,
    pub real_type: RealType,
    /// `(n_states, n_inputs, n_outputs, n_data, n_stop, has_mass, has_reset)`, as
    /// [crate::Compiler::get_dims].
    pub dims: (usize, usize, usize, usize, usize, bool, bool),
}

/// The functions with a kernel, named `<function>_kernel`.
pub(crate) const KERNEL_FUNCTIONS: &[&str] = &[
    "set_u0",
    "rhs",
    "mass",
    "calc_out",
    "calc_stop",
    "reset",
    "set_inputs",
    "get_inputs",
    "set_u0_grad",
    "rhs_grad",
    "calc_out_grad",
    "calc_stop_grad",
    "reset_grad",
    "set_inputs_grad",
    "set_u0_rgrad",
    "mass_rgrad",
    "rhs_rgrad",
    "calc_out_rgrad",
    "calc_stop_rgrad",
    "reset_rgrad",
    "set_inputs_rgrad",
    "set_u0_sgrad",
    "rhs_sgrad",
    "calc_out_sgrad",
    "calc_stop_sgrad",
    "reset_sgrad",
    "rhs_srgrad",
    "calc_out_srgrad",
    "calc_stop_srgrad",
    "reset_srgrad",
    "set_u0_grad_grad",
    "rhs_grad_grad",
    "calc_out_grad_grad",
    "calc_stop_grad_grad",
    "reset_grad_grad",
    "set_u0_rgrad_grad",
    "rhs_rgrad_grad",
    "calc_out_rgrad_grad",
    "calc_stop_rgrad_grad",
    "reset_rgrad_grad",
    "rhs_srgrad_grad",
    "calc_out_srgrad_grad",
    "calc_stop_srgrad_grad",
    "reset_srgrad_grad",
];

/// Functions with no `(thread_id, thread_dim)` args, run by one thread per lane.
pub(crate) fn is_unthreaded(name: &str) -> bool {
    name.starts_with("set_inputs") || name == "get_inputs"
}

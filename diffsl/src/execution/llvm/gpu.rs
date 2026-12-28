//! CUDA device code: block barriers, libdevice math and the batched kernel entry points.

use anyhow::{anyhow, Result};
use inkwell::intrinsics::Intrinsic;
use inkwell::module::{Linkage, Module};
use inkwell::types::BasicMetadataTypeEnum;
use inkwell::values::{BasicMetadataValueEnum, FunctionValue, IntValue};
use inkwell::IntPredicate;
use std::path::PathBuf;

use super::CodeGen;

pub(crate) const NVPTX_TRIPLE: &str = "nvptx64-nvidia-cuda";

/// The `PTX_Kernel` calling convention, which marks a kernel entry point.
const PTX_KERNEL_CC: u32 = 71;

/// The functions with a kernel, see [CodeGen::compile_kernel].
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
];

/// Functions with no `(thread_id, thread_dim)` args, run by one thread per lane.
pub(crate) fn is_unthreaded(name: &str) -> bool {
    name.starts_with("set_inputs") || name == "get_inputs"
}

/// Math functions that the NVPTX backend does not lower itself, which libdevice provides.
const LIBDEVICE_FUNCTIONS: &[&str] = &[
    "sin", "cos", "tan", "exp", "exp2", "exp10", "log", "log2", "log10", "pow", "sinh", "cosh",
    "tanh", "asin", "acos", "atan", "atan2", "erf",
];

/// libdevice from `$CUDA_HOME`, or from the usual install locations.
fn libdevice_path() -> Result<PathBuf> {
    let mut candidates = Vec::new();
    for var in ["CUDA_HOME", "CUDA_PATH"] {
        if let Some(home) = std::env::var_os(var) {
            candidates.push(PathBuf::from(home).join("nvvm/libdevice/libdevice.10.bc"));
        }
    }
    candidates.push(PathBuf::from(
        "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc",
    ));
    candidates.push(PathBuf::from(
        "/usr/lib/nvidia-cuda-toolkit/libdevice/libdevice.10.bc",
    ));
    candidates
        .iter()
        .find(|p| p.exists())
        .cloned()
        .ok_or_else(|| {
            anyhow!(
                "libdevice.10.bc not found, set CUDA_HOME (looked in {:?})",
                candidates
            )
        })
}

impl<'ctx> CodeGen<'ctx> {
    pub(crate) fn build_umin(
        &self,
        a: IntValue<'ctx>,
        b: IntValue<'ctx>,
        name: &str,
    ) -> Result<IntValue<'ctx>> {
        let lt = self
            .builder
            .build_int_compare(IntPredicate::ULT, a, b, name)?;
        Ok(self.builder.build_select(lt, a, b, name)?.into_int_value())
    }

    /// Waits for all threads of the block.
    /// A non-aligned block barrier (sm_70+): the threads of a warp may reach it at different
    /// instructions, as in the reverse pass of a function with empty thread ranges.
    pub(crate) fn jit_block_barrier(&mut self) -> Result<()> {
        let intrinsic = ["llvm.nvvm.barrier.cta.sync.all", "llvm.nvvm.barrier.sync"]
            .iter()
            .find_map(|name| Intrinsic::find(name))
            .ok_or_else(|| anyhow!("no NVPTX barrier intrinsic in this LLVM"))?;
        let function = intrinsic
            .get_declaration(&self.module, &[])
            .ok_or_else(|| anyhow!("cannot declare the NVPTX barrier intrinsic"))?;
        let args: Vec<BasicMetadataValueEnum> = function
            .get_type()
            .get_param_types()
            .iter()
            .map(|_| self.context.i32_type().const_zero().into())
            .collect();
        self.builder.build_call(function, &args, "")?;
        Ok(())
    }

    fn read_sreg(&self, name: &str) -> Result<IntValue<'ctx>> {
        let intrinsic = Intrinsic::find(&format!("llvm.nvvm.read.ptx.sreg.{name}"))
            .ok_or_else(|| anyhow!("no NVPTX intrinsic for {name}"))?;
        let function = intrinsic.get_declaration(&self.module, &[]).unwrap();
        Ok(self
            .builder
            .build_call(function, &[], name)?
            .try_as_basic_value()
            .unwrap_basic()
            .into_int_value())
    }

    /// Turns the module into device code, after autodiff: math through libdevice, a kernel for
    /// each function of [KERNEL_FUNCTIONS], and every other function internal.
    pub(crate) fn finalise_gpu(&mut self) -> Result<()> {
        let used_libdevice = self.replace_math_with_libdevice();
        for name in KERNEL_FUNCTIONS {
            if let Some(function) = self.module.get_function(name) {
                self.compile_kernel(function, name)?;
            }
        }
        if used_libdevice {
            let path = libdevice_path()?;
            let libdevice = Module::parse_bitcode_from_path(&path, self.context)
                .map_err(|e| anyhow!("Failed to read {}: {}", path.display(), e))?;
            libdevice.set_triple(&self.module.get_triple());
            libdevice.set_data_layout(&self.module.get_data_layout());
            self.module
                .link_in_module(libdevice)
                .map_err(|e| anyhow!("Failed to link libdevice: {}", e))?;
        }
        for function in self.module.get_functions() {
            if function.count_basic_blocks() > 0 && function.get_call_conventions() != PTX_KERNEL_CC
            {
                function.set_linkage(Linkage::Internal);
            }
        }
        Ok(())
    }

    /// Replaces the declarations of math functions (intrinsics, or libm) by their libdevice
    /// versions. Returns true if any was replaced.
    fn replace_math_with_libdevice(&mut self) -> bool {
        let mut replaced = false;
        let declarations: Vec<_> = self
            .module
            .get_functions()
            .filter(|f| f.count_basic_blocks() == 0)
            .collect();
        for function in declarations {
            let name = function.get_name().to_str().unwrap().to_string();
            // `llvm.sin.f64` or libm `sin`
            let base = name
                .strip_prefix("llvm.")
                .map_or(name.as_str(), |rest| rest.split('.').next().unwrap());
            if base != "powi" && !LIBDEVICE_FUNCTIONS.contains(&base) {
                continue;
            }
            let is_f32 =
                function.get_type().get_return_type() == Some(self.context.f32_type().into());
            let libdevice_name = format!("__nv_{base}{}", if is_f32 { "f" } else { "" });
            let target = self
                .module
                .get_function(&libdevice_name)
                .unwrap_or_else(|| {
                    self.module.add_function(
                        &libdevice_name,
                        function.get_type(),
                        Some(Linkage::External),
                    )
                });
            function.replace_all_uses_with(target);
            unsafe { function.delete() };
            replaced = true;
        }
        replaced
    }

    /// Adds `<name>_kernel`, which runs `function` for lanes of the call. Its args are
    /// `(nlanes, threads_per_lane, ...)` then each arg of `function` (without `thread_id` and
    /// `thread_dim`), a pointer followed by its `(lanes, lane_len)`. Lane `l` of the call reads
    /// lane `l * lanes / nlanes` of a pointer arg (see [crate::execution::lanes]). Lane `l` is
    /// run by threads `l * threads_per_lane..(l + 1) * threads_per_lane` of the grid; the threads
    /// past the last lane run with `thread_id == thread_dim`, which computes nothing but takes
    /// part in the block barriers.
    fn compile_kernel(&mut self, function: FunctionValue<'ctx>, name: &str) -> Result<()> {
        let i32_type = self.context.i32_type();
        let i64_type = self.context.i64_type();
        let unthreaded = is_unthreaded(name);
        let fn_params = function.get_type().get_param_types();
        let nargs = if unthreaded {
            fn_params.len()
        } else {
            fn_params.len() - 2
        };
        let mut kernel_params: Vec<BasicMetadataTypeEnum> = vec![i32_type.into(), i32_type.into()];
        for p in &fn_params[..nargs] {
            kernel_params.push(*p);
            if p.is_pointer_type() {
                kernel_params.extend([BasicMetadataTypeEnum::from(i32_type); 2]);
            }
        }
        let kernel_type = self.context.void_type().fn_type(&kernel_params, false);
        let kernel = self.module.add_function(
            &format!("{name}_kernel"),
            kernel_type,
            Some(Linkage::External),
        );
        kernel.set_call_conventions(PTX_KERNEL_CC);
        let entry = self.context.append_basic_block(kernel, "entry");
        self.builder.position_at_end(entry);
        self.builder.unset_current_debug_location();

        let nlanes = kernel.get_nth_param(0).unwrap().into_int_value();
        let tpl = kernel.get_nth_param(1).unwrap().into_int_value();
        let ctaid = self.read_sreg("ctaid.x")?;
        let ntid = self.read_sreg("ntid.x")?;
        let tid = self.read_sreg("tid.x")?;
        let block_start = self.builder.build_int_mul(ctaid, ntid, "block_start")?;
        let gid = self.builder.build_int_add(block_start, tid, "gid")?;
        let lane = self.builder.build_int_unsigned_div(gid, tpl, "lane")?;
        let lane_tid = self.builder.build_int_unsigned_rem(gid, tpl, "lane_tid")?;
        let valid = self
            .builder
            .build_int_compare(IntPredicate::ULT, lane, nlanes, "valid")?;
        let lane = self
            .builder
            .build_select(valid, lane, i32_type.const_zero(), "lane")?
            .into_int_value();
        let lane_tid = self
            .builder
            .build_select(valid, lane_tid, tpl, "lane_tid")?
            .into_int_value();

        let lane64 = self.builder.build_int_z_extend(lane, i64_type, "lane64")?;
        let nlanes64 = self
            .builder
            .build_int_z_extend(nlanes, i64_type, "nlanes64")?;
        let mut args: Vec<BasicMetadataValueEnum> = Vec::new();
        let mut k = 2;
        for p in &fn_params[..nargs] {
            let value = kernel.get_nth_param(k).unwrap();
            k += 1;
            if !p.is_pointer_type() {
                args.push(value.into());
                continue;
            }
            let arg_lanes = kernel.get_nth_param(k).unwrap().into_int_value();
            let lane_len = kernel.get_nth_param(k + 1).unwrap().into_int_value();
            k += 2;
            let arg_lanes = self.builder.build_int_z_extend(arg_lanes, i64_type, "")?;
            let lane_len = self.builder.build_int_z_extend(lane_len, i64_type, "")?;
            let src = self.builder.build_int_mul(lane64, arg_lanes, "")?;
            let src = self
                .builder
                .build_int_unsigned_div(src, nlanes64, "src_lane")?;
            let offset = self.builder.build_int_mul(src, lane_len, "offset")?;
            let ptr = unsafe {
                self.builder.build_gep(
                    self.real_type,
                    value.into_pointer_value(),
                    &[offset],
                    "lane_ptr",
                )?
            };
            args.push(ptr.into());
        }

        if unthreaded {
            let call_block = self.context.append_basic_block(kernel, "call");
            let exit_block = self.context.append_basic_block(kernel, "exit");
            let first = self.builder.build_int_compare(
                IntPredicate::EQ,
                lane_tid,
                i32_type.const_zero(),
                "first",
            )?;
            let run = self.builder.build_and(valid, first, "run")?;
            self.builder
                .build_conditional_branch(run, call_block, exit_block)?;
            self.builder.position_at_end(call_block);
            self.builder.build_call(function, &args, "")?;
            self.builder.build_unconditional_branch(exit_block)?;
            self.builder.position_at_end(exit_block);
        } else {
            args.extend([BasicMetadataValueEnum::from(lane_tid), tpl.into()]);
            self.builder.build_call(function, &args, "")?;
        }
        self.builder.build_return(None)?;
        if kernel.verify(true) {
            Ok(())
        } else {
            Err(anyhow!("Invalid generated kernel {name}_kernel"))
        }
    }
}

// needs libdevice from a CUDA toolkit
#[cfg(all(test, feature = "cuda"))]
mod tests {
    use crate::discretise::DiscreteModel;
    use crate::execution::llvm::codegen::LlvmModule;
    use crate::execution::scalar::RealType;
    use crate::parser::parse_ds_string;

    #[test]
    fn ptx_has_a_kernel_per_function() {
        let text = "
        in_i { a = 1 }
        u_i { x = 1, y = 2 }
        s_i { a * sin(u_i) }
        F_i { -s_i + exp(u_i) }
        out_i { x + y }
        ";
        let model = parse_ds_string(text).unwrap();
        let model = DiscreteModel::build("ptx", &model).unwrap();
        for real_type in [RealType::F64, RealType::F32] {
            let ptx =
                LlvmModule::to_ptx(&model, Default::default(), real_type, "sm_70", Some(text))
                    .unwrap();
            for kernel in [
                "rhs_kernel",
                "rhs_grad_kernel",
                "rhs_rgrad_kernel",
                "set_inputs_kernel",
            ] {
                assert!(
                    ptx.ptx.contains(&format!(".entry {kernel}(")),
                    "{kernel} missing"
                );
            }
            assert!(ptx.ptx.contains("barrier.sync \t0;"), "no block barrier");
            assert!(!ptx.ptx.contains("__nv_"), "libdevice not linked");
            assert_eq!(ptx.dims.0, 2);
        }
    }
}

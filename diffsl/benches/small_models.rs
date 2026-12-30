//! One-lane calls of small models, where the overhead of a call is a large part of its time.

use diffsl::{
    execution::{
        lanes::{LaneSlice, LaneSliceMut},
        module::{CodegenModuleCompile, CodegenModuleJit},
    },
    Compiler,
};
use divan::{black_box, Bencher};

fn main() {
    divan::main();
}

const ROBERTSON: &str = "
in_i { k1 = 0.04, k2 = 10000, k3 = 30000000 }
u_i { x = 1, y = 0, z = 0 }
dudt_i { dxdt = 1, dydt = 0, dzdt = 0 }
M_i { dxdt, dydt, 0 }
F_i {
    -k1 * x + k2 * y * z,
    k1 * x - k2 * y * z - k3 * y * y,
    1 - x - y - z,
}
out_i { x, y, z }
";

const HEAT1D_10: &str = "
D { 1.0 }
h { 0.0833 }
A_ij { (0..10, 1..11): 1.0, (0..11, 0..11): -2.0, (1..11, 0..10): 1.0 }
u_i { (0:11): 0.5 }
heat_i { A_ij * u_j }
F_i { D * heat_i / (h * h) }
out_i { u_i }
";

/// A compiled model and an arg of each kind.
struct Model<M: CodegenModuleCompile + CodegenModuleJit> {
    compiler: Compiler<M, f64>,
    inputs: Vec<f64>,
    data: Vec<f64>,
    ddata: Vec<f64>,
    y: Vec<f64>,
    dy: Vec<f64>,
    r: Vec<f64>,
    dr: Vec<f64>,
    out: Vec<f64>,
}

impl<M: CodegenModuleCompile + CodegenModuleJit> Model<M> {
    fn new(code: &str) -> Self {
        let compiler = Compiler::<M, f64>::from_discrete_str(code, Default::default()).unwrap();
        let (n, np, nout, nd, ..) = compiler.get_dims();
        let inputs = [0.04, 1e4, 3e7][..np].to_vec();
        let (mut data, mut y) = (vec![0.0; nd], vec![0.0; n]);
        compiler.set_inputs(&inputs, &mut data, 0);
        compiler.set_u0(&mut y, &mut data);
        Self {
            compiler,
            inputs,
            data,
            ddata: vec![0.0; nd],
            y,
            dy: vec![0.5; n],
            r: vec![0.0; n],
            dr: vec![0.0; n],
            out: vec![0.0; nout],
        }
    }
}

fn lane(v: &[f64]) -> LaneSlice<'_, f64> {
    // SAFETY: one lane, the whole slice
    unsafe { LaneSlice::from_raw_parts(v.as_ptr(), v.len(), v.len(), 1) }
}

fn lane_mut(v: &mut [f64]) -> LaneSliceMut<'_, f64> {
    // SAFETY: one lane, the whole slice
    unsafe { LaneSliceMut::from_raw_parts(v.as_mut_ptr(), v.len(), v.len(), 1) }
}

macro_rules! benches {
    ($name:ident, $module:ty, $code:expr $(, $mass:ident)?) => {
        #[divan::bench_group]
        mod $name {
            use super::*;

            #[divan::bench]
            fn set_inputs(bencher: Bencher) {
                let mut m = Model::<$module>::new($code);
                bencher.bench_local(|| {
                    m.compiler.set_inputs(black_box(&m.inputs), &mut m.data, 0)
                });
            }

            #[divan::bench]
            fn rhs(bencher: Bencher) {
                let mut m = Model::<$module>::new($code);
                bencher.bench_local(|| {
                    m.compiler.rhs(0.1, black_box(&m.y), &mut m.data, &mut m.r)
                });
            }

            #[divan::bench]
            fn rhs_strided(bencher: Bencher) {
                let mut m = Model::<$module>::new($code);
                bencher.bench_local(|| {
                    let y = lane(black_box(&m.y));
                    m.compiler.rhs(0.1, y, lane_mut(&mut m.data), lane_mut(&mut m.r))
                });
            }

            #[divan::bench]
            fn rhs_grad(bencher: Bencher) {
                let mut m = Model::<$module>::new($code);
                bencher.bench_local(|| {
                    m.compiler.rhs_grad(
                        0.1,
                        black_box(&m.y),
                        &m.dy,
                        &mut m.data,
                        &mut m.ddata,
                        &m.r,
                        &mut m.dr,
                    )
                });
            }

            #[divan::bench]
            fn calc_out(bencher: Bencher) {
                let mut m = Model::<$module>::new($code);
                bencher.bench_local(|| {
                    m.compiler.calc_out(0.1, black_box(&m.y), &mut m.data, &mut m.out)
                });
            }

            $(
                #[divan::bench]
                fn $mass(bencher: Bencher) {
                    let mut m = Model::<$module>::new($code);
                    bencher.bench_local(|| {
                        m.compiler.mass(0.1, black_box(&m.dy), &mut m.data, &mut m.r)
                    });
                }
            )?
        }
    };
}

#[cfg(feature = "llvm")]
benches!(robertson_llvm, diffsl::LlvmModule, ROBERTSON, mass);
#[cfg(feature = "llvm")]
benches!(heat1d_10_llvm, diffsl::LlvmModule, HEAT1D_10);
#[cfg(feature = "cranelift")]
benches!(
    robertson_cranelift,
    diffsl::CraneliftJitModule,
    ROBERTSON,
    mass
);
#[cfg(feature = "cranelift")]
benches!(heat1d_10_cranelift, diffsl::CraneliftJitModule, HEAT1D_10);

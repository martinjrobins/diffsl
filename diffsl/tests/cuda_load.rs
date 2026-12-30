//! Loads a saved `PtxModule` on device 0, which does not need the `llvm` feature.
#![cfg(feature = "cuda")]

use cudarc::driver::CudaContext;
use diffsl::{CudaCompiler, DeviceSlice, PtxModule};

const FIXTURE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ptx_f64.json");

#[test]
fn saved_ptx_runs() {
    let ptx: PtxModule = serde_json::from_str(&std::fs::read_to_string(FIXTURE).unwrap()).unwrap();
    let gpu = CudaCompiler::<f64>::from_ptx(ptx, 0).unwrap();
    let (n, np, _, nd, _, _, _) = gpu.get_dims();
    assert_eq!((n, np), (2, 1));
    let stream = CudaContext::new(0).unwrap().default_stream();
    let inputs = stream.clone_htod(&[3.0]).unwrap();
    let data = stream.clone_htod(&vec![0.0; nd]).unwrap();
    let yy = stream.clone_htod(&[0.0; 2]).unwrap();
    let rr = stream.clone_htod(&[0.0; 2]).unwrap();
    let slice = |s| DeviceSlice::from_cuda(s, &stream);
    let s = stream.cu_stream();
    gpu.set_inputs(slice(&inputs), slice(&data), 0, s);
    gpu.set_u0(slice(&yy), slice(&data), s);
    gpu.rhs(0.0, slice(&yy), slice(&data), slice(&rr), s);
    assert_eq!(stream.clone_dtoh(&yy).unwrap(), [1.0, 2.0]);
    assert_eq!(stream.clone_dtoh(&rr).unwrap(), [-3.0, -6.0]);
}

/// Writes the fixture again. Run it when the args of the kernels change:
/// `cargo test --features "cuda llvm21-1" --test cuda_load -- --ignored`
#[cfg(feature = "llvm")]
#[test]
#[ignore]
fn write_fixture() {
    use diffsl::{discretise::DiscreteModel, execution::scalar::RealType, parser::parse_ds_string};
    let text = "in_i { a = 1 } u_i { x = 1, y = 2 } F_i { -a * u_i }";
    let model = parse_ds_string(text).unwrap();
    let model = DiscreteModel::build("fixture", &model).unwrap();
    let options = Default::default();
    let ptx =
        diffsl::LlvmModule::to_ptx(&model, options, RealType::F64, "sm_70", Some(text)).unwrap();
    std::fs::write(FIXTURE, serde_json::to_string_pretty(&ptx).unwrap()).unwrap();
}

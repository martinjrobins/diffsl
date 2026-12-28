#[cfg(not(target_arch = "wasm32"))]
use diffsl::{
    discretise::DiscreteModel, parser::parse_ds_string, CodegenModuleCompile, CodegenModuleJit,
    Compiler,
};
#[cfg(not(target_arch = "wasm32"))]
use std::io::Write;

#[cfg(all(feature = "llvm", not(target_arch = "wasm32")))]
#[test]
fn test_dfn_model_initialization_llvm() {
    test_dfn_model_initialization::<diffsl::LlvmModule>();
}

#[cfg(all(feature = "cranelift", not(target_arch = "wasm32")))]
#[test]
fn test_dfn_model_initialization_cranelift() {
    test_dfn_model_initialization::<diffsl::CraneliftJitModule>();
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(dead_code)]
fn test_dfn_model_initialization<M: CodegenModuleJit + CodegenModuleCompile>() {
    let _ = env_logger::builder().is_test(true).try_init();
    let full_text = std::fs::read_to_string("benches/pybamm_dfn.diffsl").unwrap();
    let model = parse_ds_string(&full_text).unwrap();
    let discrete_model = DiscreteModel::build("pybamm_dfn", &model).unwrap();
    let compiler = Compiler::<M, f64>::from_discrete_model(
        &discrete_model,
        Default::default(),
        Some(full_text.as_str()),
    )
    .unwrap();
    let mut data = compiler.get_new_data();
    let (n_states, n_inputs, _, _, _, _, _) = compiler.get_dims();
    let inputs = vec![1.0; n_inputs];
    compiler.set_inputs(&inputs, &mut data, 0);
    let mut u = vec![0.0; n_states];
    compiler.set_u0(&mut u, &mut data);
    let mut rr = vec![0.0; n_states];
    let t = 0.0;
    compiler.rhs(t, &u, &mut data, &mut rr);
    let v = vec![1.; n_states];
    let mut drr = vec![0.0; n_states];
    let mut ddata = compiler.get_new_data();
    println!("Computing rhs grad...");
    // flush stdout to ensure the print appears before any potential panic
    std::io::stdout().flush().unwrap();
    compiler.rhs_grad(t, &u, &v, &mut data, &mut ddata, &rr, &mut drr);
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn test_dfn_model_dep_graph() {
    use diffsl::discretise::{ReadAccess, TensorDepGraph, TensorGroup};

    let full_text = std::fs::read_to_string("benches/pybamm_dfn.diffsl").unwrap();
    let model = parse_ds_string(&full_text).unwrap();
    let discrete_model = DiscreteModel::build("pybamm_dfn", &model).unwrap();
    let graph = TensorDepGraph::new(&discrete_model);
    println!("{graph}");

    for group in TensorGroup::DEFINITIONS {
        let stages = graph.stages(group);
        // each tensor of the group is in exactly one stage
        let mut scheduled = stages.concat();
        scheduled.sort_unstable();
        let expected: Vec<usize> = (0..graph.nodes().len())
            .filter(|&i| graph.nodes()[i].group() == group)
            .collect();
        assert_eq!(scheduled, expected);
        // reads in the same group are always from an earlier stage
        let stage_of = |i: usize| stages.iter().position(|s| s.contains(&i));
        for &i in &scheduled {
            for read in graph.nodes()[i].reads() {
                if graph.nodes()[read.node].group() == group {
                    assert!(stage_of(read.node) < stage_of(i));
                }
            }
        }

        let merged = graph.merged_stages(&expected);
        assert!(merged.len() <= stages.len());
        let mut scheduled = merged.concat();
        scheduled.sort_unstable();
        assert_eq!(scheduled, expected);
        // reads in the same merged stage are always of the same iteration of an earlier tensor
        let stage_of = |i: usize| merged.iter().position(|s| s.contains(&i));
        for &i in &expected {
            for read in graph.nodes()[i].reads() {
                if stage_of(read.node) == stage_of(i) {
                    assert_eq!(read.access, ReadAccess::SameIteration);
                    assert!(read.node < i);
                } else if expected.contains(&read.node) {
                    assert!(stage_of(read.node) < stage_of(i));
                }
            }
        }
    }
}

/// The results with 4 threads are the same as with 1 thread
#[cfg(all(feature = "rayon", not(target_arch = "wasm32")))]
#[allow(dead_code)]
fn check_dfn_model_threaded<M: CodegenModuleJit + CodegenModuleCompile>(reverse: bool) {
    use diffsl::execution::compiler::{CompilerMode, CompilerOptions};

    let full_text = std::fs::read_to_string("benches/pybamm_dfn.diffsl").unwrap();
    let model = parse_ds_string(&full_text).unwrap();
    let discrete_model = DiscreteModel::build("pybamm_dfn", &model).unwrap();
    let eval = |mode| {
        let options = CompilerOptions {
            mode,
            ..Default::default()
        };
        let compiler =
            Compiler::<M, f64>::from_discrete_model(&discrete_model, options, None).unwrap();
        let n = compiler.number_of_states();
        let mut data = compiler.get_new_data();
        let inputs = vec![1.0; compiler.number_of_parameters()];
        compiler.set_inputs(&inputs, &mut data, 0);
        let mut u = vec![0.0; n];
        compiler.set_u0(&mut u, &mut data);

        let mut rr = vec![0.0; n];
        compiler.rhs(0.0, &u, &mut data, &mut rr);

        let mut ddata = compiler.get_new_data();
        let mut drr = vec![0.0; n];
        compiler.rhs_grad(0.0, &u, &vec![0.1; n], &mut data, &mut ddata, &rr, &mut drr);

        let mut du = vec![0.0; n];
        if reverse {
            ddata.fill(0.0);
            let mut seed = vec![1.0; n];
            compiler.rhs_rgrad(0.0, &u, &mut du, &mut data, &mut ddata, &rr, &mut seed);
        }
        [("rhs", rr), ("rhs_grad", drr), ("rhs_rgrad", du)]
    };
    let serial = eval(CompilerMode::SingleThreaded);
    let threaded = eval(CompilerMode::MultiThreaded(Some(4)));
    for ((name, expected), (_, actual)) in serial.iter().zip(&threaded) {
        let scale = expected.iter().fold(1.0, |max: f64, x| max.max(x.abs()));
        for (i, (a, b)) in expected.iter().zip(actual).enumerate() {
            assert!(
                (a - b).abs() <= 1e-10 * scale,
                "{name}[{i}]: 1 thread {a}, 4 threads {b}"
            );
        }
    }
}

#[cfg(all(feature = "llvm", feature = "rayon", not(target_arch = "wasm32")))]
#[test]
fn test_dfn_model_threaded_llvm() {
    check_dfn_model_threaded::<diffsl::LlvmModule>(true);
}

/// Cranelift has no reverse mode
#[cfg(all(feature = "cranelift", feature = "rayon", not(target_arch = "wasm32")))]
#[test]
fn test_dfn_model_threaded_cranelift() {
    check_dfn_model_threaded::<diffsl::CraneliftJitModule>(false);
}

//! Times `rhs` and `rhs_grad` on device 0 for each threads-per-lane, to choose
//! `CudaCompiler::threads_per_lane`. Prints one CSV row per (model, n, nb, tpl).

use std::sync::Arc;

use cudarc::driver::{sys::CUevent_flags, CudaContext, CudaSlice, CudaStream, DevicePtr};
use diffsl::{CudaCompiler, DeviceSlice};

const REPS: usize = 20;
/// Largest `n * nb` run, to bound device memory.
const MAX_ELEMENTS: usize = 1 << 25;

fn logistic(_n: usize) -> String {
    "in_i { r = 1, k = 2 } u_i { y = 0.1 } F_i { r * y * (1 - y / k) }".to_string()
}

fn heat(n: usize) -> String {
    format!(
        "D_ij {{ (0..{m},1..{n}): 1.0, (0..{n},0..{n}): -2.0, (1..{n},0..{m}): 1.0 }}
        u_i {{ (0:{n}): 1 }}
        F_i {{ D_ij * u_j }}",
        m = n - 1
    )
}

/// Dense, sin-coupled, like a swing equation network.
fn swing(n: usize) -> String {
    format!(
        "A_ij {{ (0:{n},0:{n}): 0.1 }}
        u_i {{ (0:{n}): 1 }}
        F_i {{ A_ij * sin(u_j) - u_i }}"
    )
}

struct Bench {
    stream: Arc<CudaStream>,
}

impl Bench {
    fn zeros(&self, n: usize) -> CudaSlice<f64> {
        self.stream.alloc_zeros(n).unwrap()
    }
    fn slice(&self, s: &CudaSlice<f64>) -> DeviceSlice<f64> {
        let (ptr, _sync) = s.device_ptr(&self.stream);
        DeviceSlice::new(ptr, s.len())
    }
    /// Median microseconds of `f`, over `REPS` runs of 5 launches each.
    fn time(&self, f: impl Fn()) -> f64 {
        f();
        let mut times: Vec<f64> = (0..REPS)
            .map(|_| {
                let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
                let start = self.stream.record_event(flags).unwrap();
                for _ in 0..5 {
                    f();
                }
                let end = self.stream.record_event(flags).unwrap();
                end.synchronize().unwrap();
                start.elapsed_ms(&end).unwrap() as f64
            })
            .collect();
        times.sort_by(f64::total_cmp);
        times[REPS / 2] * 1e3 / 5.0
    }
}

fn main() {
    let ctx = CudaContext::new(0).unwrap();
    let bench = Bench {
        stream: ctx.default_stream(),
    };
    let stream = bench.stream.cu_stream();
    type Model = fn(usize) -> String;
    let models: [(&str, Model, &[usize]); 3] = [
        ("logistic", logistic, &[1]),
        ("heat", heat, &[4, 16, 64, 256, 1024]),
        ("swing", swing, &[4, 16, 64]),
    ];
    println!("model,n,nb,tpl,rhs_us,rhs_grad_us");
    for (name, model, sizes) in models {
        for &n in sizes {
            let mut gpu =
                CudaCompiler::<f64>::from_discrete_str(&model(n), Default::default(), 0).unwrap();
            let nd = gpu.data_len();
            for nb in [100, 1_000, 10_000, 100_000] {
                if n.max(nd) * nb > MAX_ELEMENTS {
                    continue;
                }
                let [yy, rr, dyy, drr] = [(); 4].map(|_| bench.zeros(n * nb));
                let [data, ddata] = [(); 2].map(|_| bench.zeros(nd * nb));
                let [yy, rr, dyy, drr, data, ddata] =
                    [&yy, &rr, &dyy, &drr, &data, &ddata].map(|s| bench.slice(s));
                gpu.set_u0(yy, data, stream);
                for tpl in (0..=8).map(|i| 1u32 << i) {
                    if tpl as usize > 4 * n.next_power_of_two() {
                        break;
                    }
                    gpu.set_threads_per_lane(Some(tpl));
                    let rhs = bench.time(|| gpu.rhs(0.0, yy, data, rr, stream));
                    let grad =
                        bench.time(|| gpu.rhs_grad(0.0, yy, dyy, data, ddata, rr, drr, stream));
                    println!("{name},{n},{nb},{tpl},{rhs:.2},{grad:.2}");
                }
            }
        }
    }
}

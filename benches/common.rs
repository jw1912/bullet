//! Shared code for benchmarking a single training step (the gradient calculation
//! followed by the optimiser update) on a fixed batch of pre-prepared inputs.
//!
//! The batch is prepared once from real data and cached on disk, so that the
//! benchmark measures only the work done on the device, independently of the
//! data loader, and every run sees exactly the same inputs.

use std::{
    collections::BTreeMap,
    fs::File,
    io::{self, BufReader, BufWriter, Read, Write},
    path::Path,
    time::Instant,
};

use bullet_compiler::{
    model::Layout,
    tensor::{DType, TValue},
};
use bullet_gpu::{
    buffer::{Buffer, DeviceScalar},
    function::Function,
    graph::Graph,
    runtime::{Device, Gpu, mock::MockGpu},
};
use bullet_trainer::{
    optimiser::{Optimiser, OptimiserState},
    run::{DataLoader, HostPool, Step},
};

/// Inputs of a single batch, by name
pub type HostBatch = BTreeMap<String, TValue>;

pub struct BenchSettings {
    pub batch_size: usize,
    pub warmup_steps: usize,
    pub steps_per_trial: usize,
    pub trials: usize,
    pub learning_rate: f32,
}

/// Load the batch cached at `path`, first preparing (and caching) it if it
/// doesn't exist yet or the `--prepare` flag was passed to the benchmark.
pub fn load_or_prepare_batch(path: &str, prepare: impl FnOnce() -> HostBatch) -> HostBatch {
    let path = Path::new(path);

    if !path.exists() || std::env::args().any(|arg| arg == "--prepare") {
        println!("Preparing batch [{}]", path.display());
        let batch = prepare();

        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).unwrap();
        }

        write_batch(path, &batch).unwrap();
        batch
    } else {
        println!("Loading batch [{}]", path.display());
        read_batch(path).unwrap()
    }
}

/// Take the first batch that `loader` produces
pub fn first_batch(loader: impl DataLoader, batch_size: usize) -> HostBatch {
    // The batch is never sent to a device, so there is no need for real pinned memory
    let pool = HostPool::new(Device::<MockGpu>::new(0).unwrap());

    let mut batch = None;
    loader
        .map_batches(&pool, Step::default(), batch_size, |prepared| {
            batch = Some(prepared.inputs.iter().map(|(name, buf)| (name.clone(), buf.to_host())).collect());
            true
        })
        .unwrap();

    batch.expect("Data loader produced no batches!")
}

/// Benchmark the gradient calculation and optimiser update on `batch`, queued in the same way
/// as in `bullet_trainer::run::train`. Set `BULLET_CUDA_GRAPH=0` to disable CUDA graphs.
pub fn bench_training_step<G: Gpu, O: OptimiserState<G>>(
    name: &str,
    optimiser: &mut Optimiser<G, O>,
    batch: &HostBatch,
    settings: &BenchSettings,
) {
    let device = optimiser.device();
    let batch_size = settings.batch_size;

    let defn = optimiser.definition();
    let (func, gmap, _) = defn.lower_backward(&Default::default(), batch_size, false, false).unwrap();
    let map = func.map();
    let mut backwards = Function::new(device.clone(), func.ir().clone()).unwrap();
    backwards.prealloc().unwrap();

    let mut tensors = BTreeMap::new();
    let mut gradients = BTreeMap::new();

    for (mid, (name, _)) in defn.ir().weights() {
        let ty = defn.ir().node(*mid).ty();
        let Layout::Dense(dtype) = ty.layout() else { unreachable!() };
        let grad = Buffer::zeroed(&device, dtype, ty.shape().size()).unwrap();

        tensors.insert(map[mid], optimiser.weights()[name].clone());
        tensors.insert(gmap[mid], grad.clone());
        gradients.insert(name.clone(), grad);
    }

    for (mid, name) in defn.ir().inputs() {
        let value = batch.get(name).unwrap_or_else(|| panic!("Batch is missing input [{name}]!"));
        tensors.insert(map[mid], Buffer::from_host(&device, value).unwrap());
    }

    let loss = Buffer::from_host(&device, &TValue::F32(vec![0.0])).unwrap();
    tensors.insert(map[&defn.loss().unwrap()], loss.clone());

    let gradient_factor = Buffer::from_host(&device, &TValue::F32(vec![1.0 / batch_size as f32])).unwrap();
    let mut learning_rate = DeviceScalar::<G, f32>::zeroed(&device).unwrap();

    let stream = device.new_stream().unwrap();

    let use_graphs = device.props().supports_graphs() && std::env::var("BULLET_CUDA_GRAPH").map_or(true, |x| x != "0");

    let graph = use_graphs.then(|| {
        // Anything lazily initialised should not end up in the graph
        backwards.execute(stream.clone(), &tensors).unwrap().value().unwrap();
        Graph::capture(&stream, || backwards.execute(stream.clone(), &tensors)).unwrap()
    });

    let mut run_steps = |optimiser: &mut Optimiser<G, O>, steps: usize| {
        // As in training, the next step is queued before waiting on the previous one
        let mut previous = None;

        for _ in 0..steps {
            let lr_copy = learning_rate.write_async(&stream, settings.learning_rate).unwrap();

            let mut backward = match &graph {
                Some(graph) => graph.launch(),
                None => backwards.execute(stream.clone(), &tensors),
            }
            .unwrap();

            let mut update =
                optimiser.update(&stream, gradient_factor.clone(), learning_rate.buffer().clone(), &gradients).unwrap();
            update.push(lr_copy).unwrap();

            backward.checkpoint().unwrap();
            update.checkpoint().unwrap();

            if let Some((backward, update)) = previous.replace((backward, update)) {
                backward.value().unwrap();
                update.sync().unwrap();
            }
        }

        if let Some((backward, update)) = previous {
            backward.value().unwrap();
            update.sync().unwrap();
        }
    };

    println!("Benchmark    : {name}");
    println!("Device       : {}", device.props().name());
    println!("Batch Size   : {batch_size}");
    println!("CUDA Graphs  : {}", graph.is_some());

    run_steps(optimiser, settings.warmup_steps);

    let mut times = Vec::with_capacity(settings.trials);
    for trial in 1..=settings.trials {
        let timer = Instant::now();
        run_steps(optimiser, settings.steps_per_trial);
        let ms_per_step = 1000.0 * timer.elapsed().as_secs_f64() / settings.steps_per_trial as f64;
        println!("Trial {trial:<6} : {ms_per_step:.4} ms/step");
        times.push(ms_per_step);
    }

    times.sort_by(f64::total_cmp);
    let median = times[times.len() / 2];
    let pos_per_sec = batch_size as f64 / (median / 1000.0);

    let TValue::F32(loss) = loss.to_host().unwrap() else { unreachable!() };
    let loss = loss[0] / batch_size as f32;
    assert!(loss.is_finite(), "Loss is not finite!");

    println!("Min          : {:.4} ms/step", times[0]);
    println!("Median       : {median:.4} ms/step");
    println!("Throughput   : {pos_per_sec:.0} pos/sec");
    println!("Final Loss   : {loss:.6}");
}

fn dtype_to_u8(dtype: DType) -> u8 {
    match dtype {
        DType::F32 => 0,
        DType::F16 => 1,
        DType::I32 => 2,
        DType::Bf16 => 3,
    }
}

fn u8_to_dtype(x: u8) -> io::Result<DType> {
    Ok(match x {
        0 => DType::F32,
        1 => DType::F16,
        2 => DType::I32,
        3 => DType::Bf16,
        _ => return Err(io::Error::other(format!("Invalid dtype: {x}"))),
    })
}

fn write_batch(path: &Path, batch: &HostBatch) -> io::Result<()> {
    let mut file = BufWriter::new(File::create(path)?);

    file.write_all(&(batch.len() as u64).to_le_bytes())?;

    for (name, value) in batch {
        file.write_all(&(name.len() as u64).to_le_bytes())?;
        file.write_all(name.as_bytes())?;
        file.write_all(&[dtype_to_u8(value.dtype())])?;
        file.write_all(&(value.size() as u64).to_le_bytes())?;

        let bytes = value.dtype().bytes() * value.size();
        file.write_all(unsafe { std::slice::from_raw_parts(value.ptr().cast(), bytes) })?;
    }

    file.flush()
}

fn read_u64(file: &mut impl Read) -> io::Result<usize> {
    let mut buf = [0; 8];
    file.read_exact(&mut buf)?;
    Ok(u64::from_le_bytes(buf) as usize)
}

fn read_batch(path: &Path) -> io::Result<HostBatch> {
    let mut file = BufReader::new(File::open(path)?);

    let mut batch = HostBatch::new();

    for _ in 0..read_u64(&mut file)? {
        let mut name = vec![0; read_u64(&mut file)?];
        file.read_exact(&mut name)?;
        let name = String::from_utf8(name).map_err(io::Error::other)?;

        let mut dtype = [0];
        file.read_exact(&mut dtype)?;
        let dtype = u8_to_dtype(dtype[0])?;

        let size = read_u64(&mut file)?;
        let mut value = TValue::zeros(dtype, size);
        file.read_exact(unsafe { std::slice::from_raw_parts_mut(value.mut_ptr().cast(), dtype.bytes() * size) })?;

        batch.insert(name, value);
    }

    Ok(batch)
}

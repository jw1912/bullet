mod dataloader;
pub mod events;
pub mod logger;
mod schedule;

pub use dataloader::{DataLoader, DataLoadingError, HostPool, PreparedBatchHost};
pub use events::TrainingEvent;
pub use schedule::{Step, TrainingSchedule, TrainingSteps};

use std::{
    collections::BTreeMap,
    sync::{Arc, mpsc},
    thread,
    time::Instant,
};

use bullet_compiler::{
    ir::NodeId,
    model::Layout,
    tensor::{DType, IRTrace, TValue},
};
use bullet_gpu::{
    buffer::{Buffer, DeviceScalar, PinnedBuffer, SyncOnValue},
    function::Function,
    graph::Graph,
    runtime::{self, Device, Gpu},
};

use crate::{
    model::TensorMap,
    optimiser::{Optimiser, OptimiserState, OptimiserUpdateSync},
};

#[cfg(not(any(feature = "cuda", feature = "rocm", feature = "metal")))]
pub type DefaultDevice = Device<runtime::mock::MockGpu>;

#[cfg(feature = "cuda")]
pub type DefaultDevice = Device<runtime::cuda::Cuda>;

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub type DefaultDevice = Device<runtime::rocm::ROCm>;

#[cfg(feature = "metal")]
pub type DefaultDevice = Device<runtime::metal::Metal>;

#[derive(Debug)]
pub enum TrainingError<G: Gpu> {
    DataLoadingError(DataLoadingError),
    GradientCalculationError(G::Error),
    OptimiserUpdateError(G::Error),
    Unexpected(G::Error),
    CompilingBackwards(IRTrace),
    IoError,
    InvalidSchedule,
}

impl<G: Gpu> From<DataLoadingError> for TrainingError<G> {
    fn from(value: DataLoadingError) -> Self {
        Self::DataLoadingError(value)
    }
}

/// One of the two sets of device buffers that batches are alternately copied to
struct BatchSlot<'a, G: Gpu> {
    batch: TensorMap<G>,
    /// Everything the backward pass uses, including `batch`
    tensors: BTreeMap<NodeId, Arc<Buffer<G>>>,
    /// Backward pass on this batch, if the device supports capturing it
    graph: Option<Graph<G, &'a Function<G>>>,
}

/// A step that has been queued on the device, and may still be running.
/// Dropping this also waits for the step to finish.
struct QueuedStep<'a, G: Gpu> {
    step: Step,
    learning_rate: f32,
    backward: SyncOnValue<G, &'a Function<G>>,
    update: OptimiserUpdateSync<G>,
    loss: SyncOnValue<G, PinnedBuffer<G>>,
    sq_norms: Option<SyncOnValue<G, PinnedBuffer<G>>>,
}

struct FinishedStep {
    step: Step,
    learning_rate: f32,
    loss: f32,
    sq_norms: Option<Vec<f32>>,
}

impl<G: Gpu> QueuedStep<'_, G> {
    /// Wait for this step (but not any that were queued after it) to finish
    fn finish(self, pool: &HostPool<G>) -> Result<FinishedStep, G::Error> {
        self.backward.value()?;
        self.update.sync()?;

        let read = |buf: SyncOnValue<G, PinnedBuffer<G>>| -> Result<Vec<f32>, G::Error> {
            let buf = buf.value()?;
            let values = buf.as_slice::<f32>().unwrap().to_vec();
            pool.give(buf);
            Ok(values)
        };

        Ok(FinishedStep {
            step: self.step,
            learning_rate: self.learning_rate,
            loss: read(self.loss)?[0],
            sq_norms: self.sq_norms.map(read).transpose()?,
        })
    }
}

pub fn measure_max_cpu_throughput(dataloader: impl DataLoader, steps: TrainingSteps) -> Result<(), DataLoadingError> {
    let timer = Instant::now();
    logger::clear_colours();
    println!("{}", logger::ansi("Measuring CPU Throughput", "34;1"));

    let sb_cnt = steps.batches_per_superbatch * steps.batch_size;

    let mut sb_timer = Instant::now();
    let mut step = Step::from(steps);

    // Batches are never sent to a device, so there is no need for real pinned memory
    let device = Device::<runtime::mock::MockGpu>::new(0).map_err(DataLoadingError::Message)?;
    let pool = HostPool::new(device);

    dataloader.map_batches(&pool, step, steps.batch_size, |_| {
        if step.batch() == steps.batches_per_superbatch - 1 {
            let sb = step.superbatch();
            let total_time = timer.elapsed().as_secs_f32();
            let sb_time = sb_timer.elapsed().as_secs_f32();
            logger::report_superbatch_throughput(sb, sb_time, total_time, sb_cnt);
            logger::report_time_left(steps, sb, total_time);

            sb_timer = Instant::now();
        }

        step.step();
        step.finished()
    })?;

    Ok(())
}

/// Train the network, queueing each step on the device before the previous one has
/// been reported so that the device is not left idle in between.
///
/// `batch_callback` is therefore called when the following step may already be queued,
/// with its learning rate decided, so it isn't given access to the optimiser. The last
/// step of a superbatch is always reported before any more are queued, so
/// `superbatch_callback` sees the optimiser exactly as it was after that step.
pub fn train<G: Gpu, O: OptimiserState<G>>(
    optimiser: &mut Optimiser<G, O>,
    schedule: TrainingSchedule,
    dataloader: impl DataLoader,
    batch_callback: impl FnMut(Step, f32),
    superbatch_callback: impl FnMut(&mut Optimiser<G, O>, Step),
) -> Result<(), TrainingError<G>> {
    let mut console = logger::ConsoleObserver::new(schedule.steps, schedule.log_rate);

    train_with_observer(optimiser, schedule, dataloader, batch_callback, superbatch_callback, &mut |event| {
        console.on_event(event);
    })
}

/// See `train`
pub fn train_with_observer<G: Gpu, O: OptimiserState<G>>(
    optimiser: &mut Optimiser<G, O>,
    schedule: TrainingSchedule,
    dataloader: impl DataLoader,
    mut batch_callback: impl FnMut(Step, f32),
    mut superbatch_callback: impl FnMut(&mut Optimiser<G, O>, Step),
    observer: &mut (impl FnMut(&TrainingEvent) + ?Sized),
) -> Result<(), TrainingError<G>> {
    let timer = Instant::now();
    let device = optimiser.device();
    let props = device.props();

    let steps = schedule.steps;

    if steps.batch_size == 0
        || steps.batches_per_superbatch == 0
        || steps.start_superbatch == 0
        || steps.start_superbatch > steps.end_superbatch
        || steps.end_superbatch == usize::MAX
        || steps
            .end_superbatch
            .checked_mul(steps.batches_per_superbatch)
            .and_then(|batches| batches.checked_mul(steps.batch_size))
            .is_none()
    {
        return Err(TrainingError::InvalidSchedule);
    }

    observer(&TrainingEvent::RunStarted {
        steps,
        device_name: props.name().to_owned(),
        device_arch: props.arch().map(str::to_owned),
    });

    let (sender, receiver) = mpsc::sync_channel::<PreparedBatchHost<G>>(32);

    let pool = HostPool::new(device.clone());
    let loader_pool = pool.clone();
    let dataloader = thread::spawn(move || {
        let mut step = Step::from(steps);

        dataloader.map_batches(&loader_pool, step, steps.batch_size, |batch| {
            if sender.send(batch).is_err() {
                return true;
            }

            step.step();
            step.finished()
        })
    });

    let defn = optimiser.definition();
    let (func, gmap, norms) = defn
        .lower_backward(&Default::default(), steps.batch_size, schedule.track_grad_norms, false)
        .map_err(TrainingError::CompilingBackwards)?;
    let map = func.map();
    let mut backwards = Function::new(device.clone(), func.ir().clone()).map_err(TrainingError::CompilingBackwards)?;
    backwards.prealloc().map_err(TrainingError::Unexpected)?;

    let mut tensor_map = BTreeMap::new();

    let mut gradients = BTreeMap::new();
    for (mid, (name, _)) in defn.ir().weights() {
        let tid = *map.get(mid).unwrap();
        let gid = *gmap.get(mid).unwrap();

        let ty = defn.ir().node(*mid).ty();
        let Layout::Dense(dtype) = ty.layout() else { unreachable!() };
        let size = ty.shape().size();
        let grad = Buffer::zeroed(&device, dtype, size).map_err(TrainingError::Unexpected)?;

        tensor_map.insert(tid, optimiser.weights().get(name).unwrap().clone());
        tensor_map.insert(gid, grad.clone());

        gradients.insert(name.clone(), grad);
    }

    // squared gradient norms
    let norms = if let Some(norms) = norms {
        let buf = Buffer::zeroed(&device, DType::F32, norms.names.len()).map_err(TrainingError::Unexpected)?;
        tensor_map.insert(norms.acc, buf.clone());
        Some((norms.names, buf))
    } else {
        None
    };

    let tgf = TValue::F32(vec![1.0 / steps.batch_size as f32]);
    let tgf = Buffer::from_host(&device, &tgf).map_err(TrainingError::Unexpected)?;
    let mut tlr = DeviceScalar::<G, f32>::zeroed(&device).map_err(TrainingError::Unexpected)?;
    let loss = Buffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(TrainingError::Unexpected)?;

    tensor_map.insert(*map.get(&defn.loss().unwrap()).unwrap(), loss.clone());

    let first_batch = match receiver.recv() {
        Ok(batch) => batch,
        Err(_) => {
            dataloader.join().map_err(|_| DataLoadingError::Message("Data loader panicked".into()))??;

            return Err(DataLoadingError::NoBatchesReceived.into());
        }
    };

    let batch = first_batch.to_device(&device).map_err(TrainingError::Unexpected)?;
    let next_batch = batch
        .iter()
        .map(|(id, tensor)| Ok((id.clone(), Buffer::zeroed(&device, tensor.dtype(), tensor.size())?)))
        .collect::<Result<_, _>>()
        .map_err(TrainingError::Unexpected)?;

    let copy_stream = device.new_stream().map_err(TrainingError::Unexpected)?;
    let compute_stream = device.new_stream().map_err(TrainingError::Unexpected)?;

    let new_slot = |batch: TensorMap<G>| {
        let inputs = defn.ir().inputs().iter();
        let inputs = inputs.map(|(mid, name)| (*map.get(mid).unwrap(), batch.get(name).unwrap().clone()));
        let tensors = tensor_map.clone().into_iter().chain(inputs).collect();
        BatchSlot { batch, tensors, graph: None }
    };

    let mut current = new_slot(batch);
    let mut next = new_slot(next_batch);

    // Launching a whole graph at once avoids the gaps between launching each kernel individually
    let use_graphs = props.supports_graphs() && std::env::var("BULLET_CUDA_GRAPH").map_or(true, |x| x != "0");

    if use_graphs {
        // Anything that gets lazily initialised should not end up in the graphs. This
        // only writes to the gradients and loss, which each step overwrites.
        backwards
            .execute(compute_stream.clone(), &current.tensors)
            .and_then(SyncOnValue::value)
            .map_err(TrainingError::GradientCalculationError)?;

        for slot in [&mut current, &mut next] {
            let graph = Graph::capture(&compute_stream, || backwards.execute(compute_stream.clone(), &slot.tensors));
            slot.graph = Some(graph.map_err(TrainingError::GradientCalculationError)?);
        }
    }

    let lr = schedule.lr_schedule;
    let mut batch_queued = true;
    let mut step = Step::from(steps);
    let mut superbatch_timer = Instant::now();
    let mut running_loss = 0.0;

    observer(&TrainingEvent::TrainingReady { setup_time: timer.elapsed() });

    let mut report = |optimiser: &mut Optimiser<G, O>, finished: FinishedStep| {
        let FinishedStep { step, learning_rate, loss, sq_norms } = finished;
        let error = loss / steps.batch_size as f32;

        running_loss += error;

        let grad_norm = norms.as_ref().zip(sq_norms).map(|((names, _), sq_norms)| {
            let norms = sq_norms.iter().map(|sq| sq.sqrt() / steps.batch_size as f32);
            names.iter().cloned().zip(norms).collect()
        });

        observer(&TrainingEvent::BatchCompleted {
            step,
            loss: error,
            learning_rate,
            elapsed: timer.elapsed(),
            superbatch_elapsed: superbatch_timer.elapsed(),
            grad_norm,
        });

        batch_callback(step, error);

        if step.batch() == step.batches_per_superbatch() - 1 {
            let error = running_loss / steps.batches_per_superbatch as f32;
            running_loss = 0.0;

            observer(&TrainingEvent::SuperbatchCompleted {
                step,
                loss: error,
                elapsed: timer.elapsed(),
                superbatch_elapsed: superbatch_timer.elapsed(),
            });

            superbatch_callback(optimiser, step);

            superbatch_timer = Instant::now();
        }
    };

    // At most two steps are ever queued. Everything a step does goes through `compute_stream`,
    // so steps run in order and can share all of their buffers on the device, other than the
    // batch: that is copied over whilst the step before it is running, and so must go into the
    // buffers of the step before that, which will have finished.
    let mut previous: Option<QueuedStep<G>> = None;

    while batch_queued {
        if step.finished() {
            return Err(TrainingError::DataLoadingError(DataLoadingError::TooManyBatchesReceived));
        }

        let learning_rate = lr(step);
        let lr_copy = tlr.write_async(&compute_stream, learning_rate).map_err(TrainingError::Unexpected)?;

        let mut backward = match &current.graph {
            Some(graph) => graph.launch(),
            None => backwards.execute(compute_stream.clone(), &current.tensors),
        }
        .map_err(TrainingError::GradientCalculationError)?;

        let mut update = optimiser
            .update(&compute_stream, tgf.clone(), tlr.buffer().clone(), &gradients)
            .map_err(TrainingError::OptimiserUpdateError)?;
        update.push(lr_copy).map_err(TrainingError::Unexpected)?;

        let read_back = |buf: &Arc<Buffer<G>>| -> Result<_, G::Error> {
            let mut sync = buf.to_pinned_async(&compute_stream, pool.take(buf.dtype(), buf.size())?)?;
            sync.checkpoint()?;
            Ok(sync)
        };

        let loss = read_back(&loss).map_err(TrainingError::Unexpected)?;
        let sq_norms = norms.as_ref().map(|(_, buf)| read_back(buf)).transpose().map_err(TrainingError::Unexpected)?;

        backward.checkpoint().map_err(TrainingError::Unexpected)?;
        update.checkpoint().map_err(TrainingError::Unexpected)?;

        let queued = QueuedStep { step, learning_rate, backward, update, loss, sq_norms };

        // The device now has this step to be getting on with, so there is time to finish off the
        // previous one (which releases `next`) and prepare the next
        let finished = previous.take().map(|step| step.finish(&pool)).transpose().map_err(TrainingError::Unexpected)?;

        let next_batch_host = receiver.recv().ok();
        let batch_copy = next_batch_host
            .as_ref()
            .map(|batch| batch.copy_to_device_async(&copy_stream, &next.batch))
            .transpose()
            .map_err(TrainingError::Unexpected)?;

        if let Some(finished) = finished {
            report(optimiser, finished);
        }

        if let Some(batch_copy) = batch_copy {
            for copy in batch_copy {
                copy.value().map_err(TrainingError::Unexpected)?;
            }

            std::mem::swap(&mut current, &mut next);
        } else {
            batch_queued = false;
        }

        if batch_queued && step.batch() != step.batches_per_superbatch() - 1 {
            previous = Some(queued);
        } else {
            report(optimiser, queued.finish(&pool).map_err(TrainingError::Unexpected)?);
        }

        step.step();
    }

    dataloader.join().map_err(|_| DataLoadingError::Message("Data loader panicked".into()))??;

    if !step.finished() {
        return Err(DataLoadingError::Message("Data loader ended before all scheduled batches completed".into()).into());
    }

    observer(&TrainingEvent::RunCompleted { elapsed: timer.elapsed() });

    Ok(())
}

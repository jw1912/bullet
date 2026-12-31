mod dataloader;
pub mod events;
pub mod logger;
mod schedule;
mod step_runner;

pub use dataloader::{DataLoader, DataLoadingError, HostPool, PreparedBatchHost};
pub use events::TrainingEvent;
pub use schedule::{Step, TrainingSchedule, TrainingSteps};
pub use step_runner::{BatchSlot, StepRunner, StepSync};

use std::{
    sync::{Arc, mpsc},
    thread,
    time::Instant,
};

use bullet_compiler::tensor::IRTrace;
use bullet_gpu::{
    buffer::{Buffer, PinnedBuffer, SyncOnValue},
    runtime::{self, Device, Gpu},
};

use crate::optimiser::{Optimiser, OptimiserState};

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

/// A step that has been queued on the device, and may still be running.
/// Dropping this also waits for the step to finish.
struct QueuedStep<'a, G: Gpu> {
    step: Step,
    learning_rate: f32,
    sync: StepSync<'a, G>,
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
        self.sync.finish()?;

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

    let runner = StepRunner::new(optimiser, steps.batch_size, schedule.track_grad_norms)?;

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
    let compute_stream = runner.stream();

    let mut current = runner.slot(batch).map_err(TrainingError::GradientCalculationError)?;
    let mut next = runner.slot(next_batch).map_err(TrainingError::GradientCalculationError)?;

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

        let grad_norm = runner.norms().zip(sq_norms).map(|((names, _), sq_norms)| {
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
        let sync = runner.queue(optimiser, &current, learning_rate)?;

        let read_back = |buf: &Arc<Buffer<G>>| -> Result<_, G::Error> {
            let mut sync = buf.to_pinned_async(compute_stream, pool.take(buf.dtype(), buf.size())?)?;
            sync.checkpoint()?;
            Ok(sync)
        };

        let loss = read_back(runner.loss()).map_err(TrainingError::Unexpected)?;
        let sq_norms = runner.norms().map(|(_, buf)| read_back(buf)).transpose().map_err(TrainingError::Unexpected)?;

        let queued = QueuedStep { step, learning_rate, sync, loss, sq_norms };

        // The device now has this step to be getting on with, so there is time to finish off the
        // previous one (which releases `next`) and prepare the next
        let finished = previous.take().map(|step| step.finish(&pool)).transpose().map_err(TrainingError::Unexpected)?;

        let next_batch_host = receiver.recv().ok();
        let batch_copy = next_batch_host
            .as_ref()
            .map(|batch| batch.copy_to_device_async(&copy_stream, next.batch()))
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

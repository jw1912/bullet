use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
    sync::Arc,
};

use bullet_compiler::{
    ir::NodeId,
    model::Layout,
    tensor::{DType, TValue},
};
use bullet_gpu::{
    buffer::{Buffer, DeviceScalar, SyncOnValue},
    function::Function,
    graph::Graph,
    runtime::{Gpu, Stream},
};

use crate::{
    model::TensorMap,
    optimiser::{Optimiser, OptimiserState, OptimiserUpdateSync},
};

use super::TrainingError;

/// The compiled gradient calculation of a model, along with everything
/// needed to queue training steps (the gradient calculation followed
/// by the optimiser update) on it.
///
/// All work is queued on a single stream, so steps run in order and share
/// all of their buffers on the device other than their batch inputs.
pub struct StepRunner<G: Gpu> {
    backwards: Function<G>,
    /// Everything the backward pass uses other than the batch inputs
    tensors: BTreeMap<NodeId, Arc<Buffer<G>>>,
    /// Model inputs, by their node in the backward pass
    inputs: BTreeMap<NodeId, String>,
    gradients: TensorMap<G>,
    gradient_factor: Arc<Buffer<G>>,
    learning_rate: RefCell<DeviceScalar<G, f32>>,
    loss: Arc<Buffer<G>>,
    norms: Option<(Vec<String>, Arc<Buffer<G>>)>,
    stream: Arc<Stream<G>>,
    use_graphs: bool,
    warmed_up: Cell<bool>,
}

/// Everything a step uses that is specific to the batch it is run on
pub struct BatchSlot<'a, G: Gpu> {
    batch: TensorMap<G>,
    /// Everything the backward pass uses, including `batch`
    tensors: BTreeMap<NodeId, Arc<Buffer<G>>>,
    /// Backward pass on this batch, if the device supports capturing it
    graph: Option<Graph<G, &'a Function<G>>>,
}

impl<G: Gpu> BatchSlot<'_, G> {
    pub fn batch(&self) -> &TensorMap<G> {
        &self.batch
    }
}

/// A step that has been queued on the device, and may still be running.
/// Dropping this also waits for the step to finish.
pub struct StepSync<'a, G: Gpu> {
    backward: SyncOnValue<G, &'a Function<G>>,
    update: OptimiserUpdateSync<G>,
}

impl<G: Gpu> StepSync<'_, G> {
    /// Wait for this step (but not any that were queued after it) to finish
    pub fn finish(self) -> Result<(), G::Error> {
        self.backward.value()?;
        self.update.sync()
    }
}

impl<G: Gpu> StepRunner<G> {
    /// Compile the gradient calculation of the optimiser's model for the given batch size.
    ///
    /// CUDA graphs are used if the device supports them, unless `BULLET_CUDA_GRAPH=0`.
    pub fn new<O: OptimiserState<G>>(
        optimiser: &Optimiser<G, O>,
        batch_size: usize,
        track_grad_norms: bool,
    ) -> Result<Self, TrainingError<G>> {
        let device = optimiser.device();
        let defn = optimiser.definition();

        let (func, gmap, norms) = defn
            .lower_backward(&Default::default(), batch_size, track_grad_norms, false)
            .map_err(TrainingError::CompilingBackwards)?;
        let map = func.map();
        let mut backwards =
            Function::new(device.clone(), func.ir().clone()).map_err(TrainingError::CompilingBackwards)?;
        backwards.prealloc().map_err(TrainingError::Unexpected)?;

        let mut tensors = BTreeMap::new();
        let mut gradients = BTreeMap::new();

        for (mid, (name, _)) in defn.ir().weights() {
            let tid = *map.get(mid).unwrap();
            let gid = *gmap.get(mid).unwrap();

            let ty = defn.ir().node(*mid).ty();
            let Layout::Dense(dtype) = ty.layout() else { unreachable!() };
            let size = ty.shape().size();
            let grad = Buffer::zeroed(&device, dtype, size).map_err(TrainingError::Unexpected)?;

            tensors.insert(tid, optimiser.weights().get(name).unwrap().clone());
            tensors.insert(gid, grad.clone());

            gradients.insert(name.clone(), grad);
        }

        // squared gradient norms
        let norms = if let Some(norms) = norms {
            let buf = Buffer::zeroed(&device, DType::F32, norms.names.len()).map_err(TrainingError::Unexpected)?;
            tensors.insert(norms.acc, buf.clone());
            Some((norms.names, buf))
        } else {
            None
        };

        let gradient_factor = TValue::F32(vec![1.0 / batch_size as f32]);
        let gradient_factor = Buffer::from_host(&device, &gradient_factor).map_err(TrainingError::Unexpected)?;
        let learning_rate = RefCell::new(DeviceScalar::zeroed(&device).map_err(TrainingError::Unexpected)?);
        let loss = Buffer::from_host(&device, &TValue::F32(vec![0.0])).map_err(TrainingError::Unexpected)?;

        tensors.insert(*map.get(&defn.loss().unwrap()).unwrap(), loss.clone());

        let inputs = defn.ir().inputs().iter().map(|(mid, name)| (*map.get(mid).unwrap(), name.clone())).collect();

        let stream = device.new_stream().map_err(TrainingError::Unexpected)?;

        // Launching a whole graph at once avoids the gaps between launching each kernel individually
        let use_graphs =
            device.props().supports_graphs() && std::env::var("BULLET_CUDA_GRAPH").map_or(true, |x| x != "0");

        Ok(Self {
            backwards,
            tensors,
            inputs,
            gradients,
            gradient_factor,
            learning_rate,
            loss,
            norms,
            stream,
            use_graphs,
            warmed_up: Cell::new(false),
        })
    }

    /// The stream that all steps are queued on
    pub fn stream(&self) -> &Arc<Stream<G>> {
        &self.stream
    }

    /// Sum of the loss over the batch, as of the last step that finished
    pub fn loss(&self) -> &Arc<Buffer<G>> {
        &self.loss
    }

    /// Names of the weights and their squared gradient norms, if tracked
    pub fn norms(&self) -> Option<(&[String], &Arc<Buffer<G>>)> {
        self.norms.as_ref().map(|(names, buf)| (names.as_slice(), buf))
    }

    pub fn uses_graphs(&self) -> bool {
        self.use_graphs
    }

    /// Prepare to run steps on the given batch inputs, which can be overwritten between steps.
    ///
    /// If using graphs, the first call runs the backward pass on `batch`.
    pub fn slot(&self, batch: TensorMap<G>) -> Result<BatchSlot<'_, G>, G::Error> {
        let mut tensors = self.tensors.clone();

        for (id, name) in &self.inputs {
            let input = batch.get(name).ok_or_else(|| format!("Batch is missing input: {name}!"))?;
            tensors.insert(*id, input.clone());
        }

        let graph = if self.use_graphs {
            // Anything that gets lazily initialised should not end up in the graphs. This
            // only writes to the gradients and loss, which each step overwrites.
            if !self.warmed_up.replace(true) {
                self.backwards.execute(self.stream.clone(), &tensors).and_then(SyncOnValue::value)?;
            }

            Some(Graph::capture(&self.stream, || self.backwards.execute(self.stream.clone(), &tensors))?)
        } else {
            None
        };

        Ok(BatchSlot { batch, tensors, graph })
    }

    /// Queue the gradient calculation on `slot`, followed by the optimiser update
    pub fn queue<'a, O: OptimiserState<G>>(
        &'a self,
        optimiser: &mut Optimiser<G, O>,
        slot: &BatchSlot<'a, G>,
        learning_rate: f32,
    ) -> Result<StepSync<'a, G>, TrainingError<G>> {
        let lr = self.learning_rate.borrow_mut().write_async(&self.stream, learning_rate);
        let lr = lr.map_err(TrainingError::Unexpected)?;

        let mut backward = match &slot.graph {
            Some(graph) => graph.launch(),
            None => self.backwards.execute(self.stream.clone(), &slot.tensors),
        }
        .map_err(TrainingError::GradientCalculationError)?;

        let lr_buf = self.learning_rate.borrow().buffer().clone();
        let mut update = optimiser
            .update(&self.stream, self.gradient_factor.clone(), lr_buf, &self.gradients)
            .map_err(TrainingError::OptimiserUpdateError)?;
        update.push(lr).map_err(TrainingError::Unexpected)?;

        backward.checkpoint().map_err(TrainingError::Unexpected)?;
        update.checkpoint().map_err(TrainingError::Unexpected)?;

        Ok(StepSync { backward, update })
    }
}

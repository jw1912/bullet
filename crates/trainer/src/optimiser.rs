pub mod adam;
pub mod clip;
pub mod decay;
pub mod radam;
pub mod ranger;
pub mod utils;
pub mod wrap;

use std::{
    collections::BTreeMap,
    fmt::Debug,
    fs::File,
    sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

use bullet_gpu::{
    buffer::{Buffer, SyncOnDrop, SyncOnValue},
    runtime::{Device, Gpu, Stream},
};

use crate::model::{ModelDefinition, ModelWeights, TensorMap};

/// Keeps everything used by an optimiser update alive until synced
///
/// This doesn't borrow from the optimiser, so further
/// updates can be queued before this one has finished
pub struct OptimiserUpdateSync<G: Gpu> {
    // one per stream
    syncs: Vec<SyncOnDrop<G>>,
}

impl<G: Gpu> Default for OptimiserUpdateSync<G> {
    fn default() -> Self {
        Self { syncs: Vec::new() }
    }
}

impl<G: Gpu> OptimiserUpdateSync<G> {
    pub fn push<T: 'static>(&mut self, val: SyncOnValue<G, T>) -> Result<(), G::Error> {
        let stream = val.stream();

        match self.syncs.iter_mut().find(|sync| sync.stream() == stream) {
            Some(sync) => sync.absorb(val),
            None => {
                let mut sync = SyncOnDrop::new(stream);
                sync.absorb(val)?;
                self.syncs.push(sync);
                Ok(())
            }
        }
    }

    pub fn extend_by(&mut self, other: Self) -> Result<(), G::Error> {
        for sync in other.syncs {
            self.push(SyncOnValue::new(sync, ()))?;
        }

        Ok(())
    }

    /// Only wait for work queued up until now when syncing,
    /// see `SyncOnDrop::checkpoint`
    pub fn checkpoint(&mut self) -> Result<(), G::Error> {
        self.syncs.iter_mut().try_for_each(SyncOnDrop::checkpoint)
    }

    pub fn sync(self) -> Result<(), G::Error> {
        self.syncs.into_iter().try_for_each(SyncOnDrop::sync)
    }
}

type OptimiserUpdateResult<G> = Result<OptimiserUpdateSync<G>, <G as Gpu>::Error>;

pub trait OptimiserState<G: Gpu>: Sized {
    type Params: Clone + Debug + Default;

    fn new(device: &Arc<Device<G>>, size: usize, params: Self::Params) -> Result<Self, G::Error>;

    fn update(
        &mut self,
        stream: &Arc<Stream<G>>,
        weights: Arc<Buffer<G>>,
        grads: Arc<Buffer<G>>,
        gradient_factor: Arc<Buffer<G>>,
        learning_rate: Arc<Buffer<G>>,
    ) -> OptimiserUpdateResult<G>;

    fn reset(&mut self) -> Result<(), G::Error>;

    fn load_from_checkpoint(map: &mut BTreeMap<String, &mut Self>, path: &str) -> Result<(), G::Error>;

    fn write_to_checkpoint(map: &BTreeMap<String, &Self>, path: &str) -> Result<(), G::Error>;

    fn set_params(&mut self, params: Self::Params) -> Result<(), G::Error>;
}

pub struct Optimiser<G: Gpu, S: OptimiserState<G>> {
    device: Arc<Device<G>>,
    weights: TensorMap<G>,
    state: BTreeMap<String, S>,
    pre_update: Vec<Box<dyn AdditionalUpdate<G>>>,
    post_update: Vec<Box<dyn AdditionalUpdate<G>>>,
    cpu_weights: RwLock<ModelWeights>,
    definition: ModelDefinition,
}

pub trait AdditionalUpdate<G: Gpu>: 'static {
    fn apply_update(&mut self, weights: &TensorMap<G>) -> OptimiserUpdateResult<G>;
}

impl<G: Gpu, S: OptimiserState<G>> Optimiser<G, S> {
    pub fn new(
        definition: ModelDefinition,
        weights: ModelWeights,
        device: Arc<Device<G>>,
        params: S::Params,
    ) -> Result<Self, G::Error> {
        let mut state = BTreeMap::new();

        for (id, value) in weights.iter() {
            let size = value.values.size();
            let single = S::new(&device, size, params.clone())?;
            let old = state.insert(id.clone(), single);
            assert!(old.is_none());
        }

        Ok(Self {
            weights: weights.to_device(&device)?,
            state,
            pre_update: Vec::new(),
            post_update: Vec::new(),
            cpu_weights: RwLock::new(weights),
            definition,
            device,
        })
    }

    pub fn device(&self) -> Arc<Device<G>> {
        self.device.clone()
    }

    pub fn weights(&self) -> &TensorMap<G> {
        &self.weights
    }

    fn read_weights(&'_ self) -> RwLockReadGuard<'_, ModelWeights> {
        self.cpu_weights.read().unwrap()
    }

    fn write_weights(&'_ self) -> RwLockWriteGuard<'_, ModelWeights> {
        self.cpu_weights.write().unwrap()
    }

    pub fn cpu_weights(&'_ self) -> Result<RwLockReadGuard<'_, ModelWeights>, G::Error> {
        self.sync_cpu()?;
        Ok(self.read_weights())
    }

    pub fn definition(&self) -> &ModelDefinition {
        &self.definition
    }

    pub fn add_pre_update(&mut self, additional: impl AdditionalUpdate<G>) {
        self.pre_update.push(Box::new(additional));
    }

    pub fn add_post_update(&mut self, additional: impl AdditionalUpdate<G>) {
        self.post_update.push(Box::new(additional));
    }

    pub fn update(
        &mut self,
        stream: &Arc<Stream<G>>,
        gradient_factor: Arc<Buffer<G>>,
        learning_rate: Arc<Buffer<G>>,
        gradients: &TensorMap<G>,
    ) -> OptimiserUpdateResult<G> {
        let mut sync = OptimiserUpdateSync::default();

        for additional in &mut self.pre_update {
            sync.extend_by(additional.apply_update(&self.weights)?)?;
        }

        for (id, single) in &mut self.state {
            let weight = self.weights.get(id).unwrap();

            if let Some(grads) = gradients.get(id) {
                sync.extend_by(single.update(
                    stream,
                    weight.clone(),
                    grads.clone(),
                    gradient_factor.clone(),
                    learning_rate.clone(),
                )?)?;
            }
        }

        for additional in &mut self.post_update {
            sync.extend_by(additional.apply_update(&self.weights)?)?;
        }

        Ok(sync)
    }

    pub fn reset_state(&mut self) -> Result<(), G::Error> {
        for single in self.state.values_mut() {
            single.reset()?;
        }

        Ok(())
    }

    pub fn set_params_for_weight(&mut self, id: &str, params: S::Params) {
        self.state.get_mut(id).unwrap().set_params(params).unwrap();
    }

    pub fn set_params(&mut self, params: S::Params) {
        for id in self.weights.clone().keys() {
            self.set_params_for_weight(id, params.clone());
        }
    }

    pub fn sync_cpu(&self) -> Result<(), G::Error> {
        self.write_weights().load_from_device(&self.weights)
    }

    pub fn write_to_checkpoint(&self, path: &str) -> Result<(), G::Error> {
        self.sync_cpu()?;
        let mut file = File::create(format!("{path}/weights.bin")).unwrap();
        self.read_weights().write_into(&mut file).map_err(|e| format!("{e}"))?;
        let map = self.state.iter().map(|(id, single)| (id.clone(), single)).collect();
        S::write_to_checkpoint(&map, path)
    }

    pub fn load_weights_from_file(&mut self, path: &str) -> Result<(), G::Error> {
        let weights = self.cpu_weights.get_mut().unwrap();
        weights.load_from(File::open(path).unwrap()).map_err(|e| format!("{e}"))?;
        weights.write_to_device(&self.weights)
    }

    pub fn load_from_checkpoint(&mut self, path: &str) -> Result<(), G::Error> {
        self.load_weights_from_file(&format!("{path}/weights.bin"))?;
        let mut map = self.state.iter_mut().map(|(id, single)| (id.clone(), single)).collect();
        S::load_from_checkpoint(&mut map, path)
    }
}

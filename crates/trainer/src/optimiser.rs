pub mod adam;
pub mod clip;
pub mod decay;
pub mod grad_clip;
pub mod radam;
pub mod ranger;
pub mod utils;
pub mod wrap;

use std::{
    collections::{BTreeMap, HashMap},
    fmt::Debug,
    fs::File,
    sync::{Arc, RwLock, RwLockReadGuard, RwLockWriteGuard},
};

use bullet_compiler::tensor::{DType, TValue};
use bullet_gpu::{
    buffer::{Buffer, SyncOnValue},
    kernel::CompiledKernel,
    runtime::{Device, Gpu, Stream},
};

use crate::model::{ModelDefinition, ModelWeights, TensorMap};

pub struct OptimiserUpdateSync<'a, G: Gpu> {
    kernels: Vec<SyncOnValue<G, &'a CompiledKernel<G>>>,
    copies: Vec<SyncOnValue<G, &'a TValue>>,
}

impl<'a, G: Gpu> Default for OptimiserUpdateSync<'a, G> {
    fn default() -> Self {
        Self { kernels: Vec::new(), copies: Vec::new() }
    }
}

impl<'a, G: Gpu> OptimiserUpdateSync<'a, G> {
    pub fn push_kernel(&mut self, val: SyncOnValue<G, &'a CompiledKernel<G>>) {
        self.kernels.push(val);
    }

    pub fn push_copy(&mut self, val: SyncOnValue<G, &'a TValue>) {
        self.copies.push(val);
    }

    pub fn extend_by(&mut self, mut other: Self) {
        self.kernels.append(&mut other.kernels);
        self.copies.append(&mut other.copies);
    }

    pub fn sync(self) -> Result<(), G::Error> {
        for kernel in self.kernels {
            kernel.value()?;
        }

        for copy in self.copies {
            copy.value()?;
        }

        Ok(())
    }
}

type OptimiserUpdateResult<'a, G> = Result<OptimiserUpdateSync<'a, G>, <G as Gpu>::Error>;

pub trait OptimiserState<G: Gpu>: Sized {
    type Params: Clone + Debug + Default;

    fn new(device: &Arc<Device<G>>, size: usize, params: Self::Params) -> Result<Self, G::Error>;

    fn update<'a>(
        &'a mut self,
        stream: &Arc<Stream<G>>,
        weights: Arc<Buffer<G>>,
        grads: Arc<Buffer<G>>,
        gradient_factor: Arc<Buffer<G>>,
        learning_rate: Arc<Buffer<G>>,
    ) -> OptimiserUpdateResult<'a, G>;

    fn reset(&mut self) -> Result<(), G::Error>;

    fn load_from_checkpoint(map: &mut BTreeMap<String, &mut Self>, path: &str) -> Result<(), G::Error>;

    fn write_to_checkpoint(map: &BTreeMap<String, &Self>, path: &str) -> Result<(), G::Error>;

    fn set_params(&mut self, params: Self::Params) -> Result<(), G::Error>;

    /// The max gradient norm for this state if it participates in global norm
    /// clipping, otherwise `None`. Default: `None`.
    fn clip_max_norm(&self) -> Option<f32> {
        None
    }
}

pub struct Optimiser<G: Gpu, S: OptimiserState<G>> {
    device: Arc<Device<G>>,
    weights: TensorMap<G>,
    state: BTreeMap<String, S>,
    pre_update: Vec<Box<dyn AdditionalUpdate<G>>>,
    post_update: Vec<Box<dyn AdditionalUpdate<G>>>,
    cpu_weights: RwLock<ModelWeights>,
    definition: ModelDefinition,
    // Gradient clipping scratch state, lazily initialised on first use.
    clip_sq_ops: HashMap<String, Arc<CompiledKernel<G>>>,
    clip_part_ops: HashMap<String, Arc<CompiledKernel<G>>>,
    clip_tmp: HashMap<String, Arc<Buffer<G>>>,
    clip_totals: Option<Arc<Buffer<G>>>,
    clip_scale_fold_op: Option<(CompiledKernel<G>, f32)>,
    gf_buf: Option<Arc<Buffer<G>>>,
}

pub trait AdditionalUpdate<G: Gpu>: 'static {
    fn apply_update<'a>(&'a mut self, weights: &TensorMap<G>) -> OptimiserUpdateResult<'a, G>;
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
            clip_sq_ops: HashMap::new(),
            clip_part_ops: HashMap::new(),
            clip_tmp: HashMap::new(),
            clip_totals: None,
            clip_scale_fold_op: None,
            gf_buf: None,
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

    pub fn update<'a>(
        &'a mut self,
        stream: &Arc<Stream<G>>,
        mut gradient_factor: Arc<Buffer<G>>,
        learning_rate: Arc<Buffer<G>>,
        gradients: &TensorMap<G>,
    ) -> OptimiserUpdateResult<'a, G> {
        let mut sync = OptimiserUpdateSync::default();

        for additional in &mut self.pre_update {
            sync.extend_by(additional.apply_update(&self.weights)?);
        }

        let clipping_enabled = self.state.values().any(|single| single.clip_max_norm().is_some());
        let mut totals: Option<Arc<Buffer<G>>> = None;
        if clipping_enabled {
            let totals_buf = self
                .clip_totals
                .get_or_insert_with(|| Buffer::zeroed(&self.device, DType::F32, 1).expect("clip_totals allocation"));
            totals = Some(totals_buf.clone());
            let guard = totals_buf.acquire(stream.clone())?;
            unsafe {
                stream.memset(guard.ptr(), totals_buf.bytes(), 0)?;
            }

            for (id, single) in &mut self.state {
                if single.clip_max_norm().is_none() {
                    continue;
                }
                let Some(_grads) = gradients.get(id) else {
                    continue;
                };
                let size = self.weights.get(id).unwrap().size();
                let props = self.device.props();
                if !self.clip_sq_ops.contains_key(id) {
                    let sq = Arc::new(
                        grad_clip::build_sq2_op(size, props)
                            .map_err(|e| <G as Gpu>::Error::from(e.to_string()))?
                            .compile(self.device.clone())?,
                    );
                    let part = Arc::new(
                        grad_clip::build_partial_op(size, props)
                            .map_err(|e| <G as Gpu>::Error::from(e.to_string()))?
                            .compile(self.device.clone())?,
                    );
                    let tmp = Buffer::zeroed(&self.device, DType::F32, size)?;
                    self.clip_sq_ops.insert(id.clone(), sq);
                    self.clip_part_ops.insert(id.clone(), part);
                    self.clip_tmp.insert(id.clone(), tmp);
                }
            }

            for id in self.state.keys() {
                if !self.clip_sq_ops.contains_key(id) {
                    continue;
                }
                let Some(grads) = gradients.get(id) else {
                    continue;
                };
                let sq = self.clip_sq_ops.get(id).unwrap();
                let part = self.clip_part_ops.get(id).unwrap();
                let tmp = self.clip_tmp.get(id).unwrap();
                sync.push_kernel(sq.execute(stream.clone(), vec![grads.clone()], vec![tmp.clone()])?);
                sync.push_kernel(part.execute(
                    stream.clone(),
                    vec![tmp.clone()],
                    vec![totals.clone().expect("clip totals must exist when clipping enabled")],
                )?);
            }
        }

        if let Some(totals) = &totals {
            let max_norms: Vec<f32> = self.state.values().filter_map(|single| single.clip_max_norm()).collect();
            if !max_norms.windows(2).all(|w| w[0] == w[1]) {
                return Err(<G as Gpu>::Error::from(
                    "all clip_max_norm values must be identical for global clipping".to_string(),
                ));
            }
            let max_norm = max_norms.into_iter().next().expect("clipping_enabled implies a max_norm");
            let rebuild = self.clip_scale_fold_op.as_ref().map(|(_, baked)| *baked != max_norm).unwrap_or(true);
            if rebuild {
                let op = grad_clip::build_scale_fold_op(max_norm, self.device.props())
                    .map_err(|e| <G as Gpu>::Error::from(e.to_string()))?
                    .compile(self.device.clone())?;
                self.clip_scale_fold_op = Some((op, max_norm));
            }
            let gf_buf = self
                .gf_buf
                .clone()
                .unwrap_or_else(|| Buffer::zeroed(&self.device, DType::F32, 1).expect("gf_buf allocation"));
            if self.gf_buf.is_none() {
                self.gf_buf = Some(gf_buf.clone());
            }
            let (scale_op, _) = self.clip_scale_fold_op.as_ref().unwrap();
            sync.push_kernel(scale_op.execute(
                stream.clone(),
                vec![gradient_factor.clone(), totals.clone()],
                vec![gf_buf.clone()],
            )?);
            gradient_factor = gf_buf;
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
                )?);
            }
        }

        for additional in &mut self.post_update {
            sync.extend_by(additional.apply_update(&self.weights)?);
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

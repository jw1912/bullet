use std::{collections::BTreeMap, marker::PhantomData, sync::Arc};

use bullet_compiler::{
    ir::IRError,
    tensor::{DType, DValue, TType},
};
use bullet_gpu::{
    buffer::Buffer,
    kernel::KernelSrc,
    pointwise::PointwiseBuilder,
    runtime::{Device, DeviceProps, Gpu, Stream},
};

use super::{OptimiserState, OptimiserUpdateResult};

pub const PARTIAL_ELEMS: usize = 16;

pub fn build_sq2_op(size: usize, props: &DeviceProps) -> Result<KernelSrc, IRError> {
    let (builder, p2size) = PointwiseBuilder::vectorised(size);

    let ty = TType::new(size, DType::F32);

    let grad_buf = builder.new_buffer(ty);
    let tmp_buf = builder.new_buffer(ty);

    let tid = builder.tid();
    let grad = grad_buf.read(tid, p2size);
    tmp_buf.write(tid, grad * grad);

    unsafe { builder.inner().lower("grad_sq2".to_string(), props) }
}

pub fn build_partial_op(size: usize, props: &DeviceProps) -> Result<KernelSrc, IRError> {
    let chunks = size.div_ceil(PARTIAL_ELEMS);
    let builder = PointwiseBuilder::new(chunks);

    let tmp_ty = TType::new(size, DType::F32);
    let totals_ty = TType::new(1, DType::F32);

    let tmp_buf = builder.new_buffer(tmp_ty);
    let totals_buf = builder.new_buffer(totals_ty);

    let tid = builder.tid();
    // The last chunk is short if the size is not a multiple of PARTIAL_ELEMS.
    // Only its elements are read; the missing ones contribute zero.
    let tail = size % PARTIAL_ELEMS;
    let mut acc = builder.new_constant(0.0, 0);
    for k in 0..PARTIAL_ELEMS {
        let idx = tid * (PARTIAL_ELEMS as i32) + (k as i32);
        let val = if tail == 0 || k < tail {
            tmp_buf.read(idx, 0)
        } else {
            // `idx < size` as an i32 flag, i.e. `size - idx - 1 >= 0`.
            let limit = builder.new_constant(size as i32, 0);
            let in_bounds = (limit - idx - 1).is_non_negative();
            tmp_buf.conditional_read(idx, in_bounds, 0.0, 0)
        };
        acc = acc + val;
    }
    let ordinal = builder.new_constant(DValue::I32(0), 0);
    totals_buf.atomic_add(ordinal, acc);
    builder.ir().zero_externally(totals_buf.node());

    unsafe { builder.inner().lower("grad_partial".to_string(), props) }
}

pub fn build_scale_fold_op(max_norm: f32, props: &DeviceProps) -> Result<KernelSrc, IRError> {
    let builder = PointwiseBuilder::new(1);

    let scalar = TType::new(1, DType::F32);
    let totals_ty = TType::new(1, DType::F32);

    let gf_buf = builder.new_buffer(scalar);
    let total_buf = builder.new_buffer(totals_ty);
    let out_buf = builder.new_buffer(scalar);

    let gf = gf_buf.read(0, 0);
    let total_sq = total_buf.read(0, 0);

    // The gradient factor carries the 1/batch-size scaling of the loss, so
    // `total_sq.sqrt() * gf` is the norm of the mean gradient - the same
    // quantity the reference trainer's gradient clipping operates on.
    let mean_norm = total_sq.sqrt() * gf;
    let clamped = mean_norm.max(builder.new_constant(max_norm, 0));
    let scale = builder.new_constant(max_norm, 0) * clamped.recip();
    let scale = scale.min(builder.new_constant(1.0, 0));
    out_buf.write(0, gf * scale);

    unsafe { builder.inner().lower("grad_scale_fold".to_string(), props) }
}

#[derive(Clone, Debug)]
pub struct GradientClipParams<T> {
    pub inner: T,
    pub max_norm: f32,
}

impl<T: Default> Default for GradientClipParams<T> {
    fn default() -> Self {
        // `f32::INFINITY` means "no clipping" (reported as `None` by
        // `GradientClip::clip_max_norm`), so the wrapper is a no-op by default.
        Self { inner: T::default(), max_norm: f32::INFINITY }
    }
}

pub struct GradientClip<G: Gpu, S: OptimiserState<G>> {
    inner: S,
    max_norm: f32,
    _phantom: PhantomData<G>,
}

impl<G: Gpu, S: OptimiserState<G>> OptimiserState<G> for GradientClip<G, S> {
    type Params = GradientClipParams<S::Params>;

    fn new(device: &Arc<Device<G>>, size: usize, params: Self::Params) -> Result<Self, G::Error> {
        Ok(Self { inner: S::new(device, size, params.inner)?, max_norm: params.max_norm, _phantom: PhantomData })
    }

    fn update<'a>(
        &'a mut self,
        stream: &Arc<Stream<G>>,
        weights: Arc<Buffer<G>>,
        grads: Arc<Buffer<G>>,
        gradient_factor: Arc<Buffer<G>>,
        learning_rate: Arc<Buffer<G>>,
    ) -> OptimiserUpdateResult<'a, G> {
        self.inner.update(stream, weights, grads, gradient_factor, learning_rate)
    }

    fn reset(&mut self) -> Result<(), G::Error> {
        self.inner.reset()
    }

    /// The max gradient norm if clipping is enabled, otherwise `None`.
    fn clip_max_norm(&self) -> Option<f32> {
        Some(self.max_norm).filter(|m| m.is_finite())
    }

    fn set_params(&mut self, params: Self::Params) -> Result<(), G::Error> {
        self.max_norm = params.max_norm;
        self.inner.set_params(params.inner)?;
        Ok(())
    }

    fn load_from_checkpoint(map: &mut BTreeMap<String, &mut Self>, path: &str) -> Result<(), G::Error> {
        let mut map = map.iter_mut().map(|(id, single)| (id.clone(), &mut single.inner)).collect();
        S::load_from_checkpoint(&mut map, path)
    }

    fn write_to_checkpoint(map: &BTreeMap<String, &Self>, path: &str) -> Result<(), G::Error> {
        let map = map.iter().map(|(id, single)| (id.clone(), &single.inner)).collect();
        S::write_to_checkpoint(&map, path)
    }
}

impl<G: Gpu, S: OptimiserState<G>> GradientClip<G, S> {
    /// Returns the current clipping threshold, or `None` if clipping is disabled.
    pub fn max_norm(&self) -> Option<f32> {
        Some(self.max_norm).filter(|m| m.is_finite())
    }
}

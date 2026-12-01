use bullet_compiler::{
    ir::IRError,
    tensor::{DType, DValue, TType},
};
use bullet_gpu::{kernel::KernelSrc, pointwise::PointwiseBuilder, runtime::DeviceProps};

/// Elements summed per thread in the partial pass. The unrolled loop grows the
/// kernel source linearly, so this stays small.
pub const PARTIAL_ELEMS: usize = 16;

/// Builds a kernel that writes the squared gradient of a single weight tensor
/// into `OUT[i] = grad[i] * grad[i]`. Fully written by this kernel, no zeroing
/// required.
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

/// Builds a kernel where thread `i` sums `PARTIAL_ELEMS` consecutive squared
/// values starting at `i * PARTIAL_ELEMS` and atomically adds the partial sum
/// into `TOTALS[weight_ordinal]`. The number of atomics is
/// `size / PARTIAL_ELEMS` per weight, independent of the element count.
/// The last chunk may be incomplete; its thread only reads the elements that
/// exist, so no read goes past the end of the buffer.
pub fn build_partial_op(
    size: usize,
    weight_ordinal: usize,
    total_weights: usize,
    props: &DeviceProps,
) -> Result<KernelSrc, IRError> {
    let chunks = size.div_ceil(PARTIAL_ELEMS);
    let builder = PointwiseBuilder::new(chunks);

    let tmp_ty = TType::new(size, DType::F32);
    let totals_ty = TType::new(total_weights, DType::F32);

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
    let ordinal = builder.new_constant(DValue::I32(weight_ordinal as i32), 0);
    totals_buf.atomic_add(ordinal, acc);
    builder.ir().zero_externally(totals_buf.node());

    unsafe { builder.inner().lower("grad_partial".to_string(), props) }
}

/// Builds a kernel that zeroes a buffer elementwise.
pub fn build_zero_op(size: usize, props: &DeviceProps) -> Result<KernelSrc, IRError> {
    let (builder, p2size) = PointwiseBuilder::vectorised(size);

    let ty = TType::new(size, DType::F32);
    let out_buf = builder.new_buffer(ty);

    let tid = builder.tid();
    let zero = builder.new_constant(0.0, p2size);
    out_buf.write(tid, zero);

    unsafe { builder.inner().lower("zero_f32".to_string(), props) }
}

/// Builds a kernel that folds the gradient clipping scale into the gradient
/// factor: `OUT = gf * min(1, max_norm / max(sqrt(total_sq), max_norm))`.
/// `max_norm` is baked at build time; the whole computation stays on the GPU.
pub fn build_scale_fold_op(total_weights: usize, max_norm: f32, props: &DeviceProps) -> Result<KernelSrc, IRError> {
    let builder = PointwiseBuilder::new(1);

    let scalar = TType::new(1, DType::F32);
    let totals_ty = TType::new(total_weights, DType::F32);

    let gf_buf = builder.new_buffer(scalar);
    let total_buf = builder.new_buffer(totals_ty);
    let out_buf = builder.new_buffer(scalar);

    let gf = gf_buf.read(0, 0);
    let mut total_sq = builder.new_constant(0.0, 0);
    for i in 0..total_weights {
        total_sq = total_sq + total_buf.read(i as i32, 0);
    }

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

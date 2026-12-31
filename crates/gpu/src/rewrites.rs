//! Rewrites of matmuls that produce (or are the gradient of) a few values per batch
//! element into pointwise operations and sum reductions, so that they can be fused with
//! the operations around them rather than going through a GEMM.
//!
//! These are only worthwhile where the reductions can be fused, see
//! [`DeviceProps::supports_warp_sum`](crate::runtime::DeviceProps::supports_warp_sum).

use bullet_compiler::{
    ir::{NodeId, Op},
    rewriterule,
    tensor::{
        DType, IRTrace, OpType, Size, TType, TValue, Tensor, TensorIR, TensorOp,
        operation::{
            BroadcastAcrossDimension, CABinary, CABinaryOp, GatherRows, GatherRowsBwd, Matmul, ReduceAcrossDimension,
            Reduction, Select, SelectPad, Transpose,
        },
        transform::{
            IRTransform,
            eliminate::EliminateUnusedOperations,
            rewriterules::{RewritePass, RewriteRule},
        },
    },
};

use crate::{
    pointwise::order::{BucketOrder, MAX_ORDERED_BUCKETS},
    runtime::CUDA_WARP_SIZE,
};

/// Apply all rewrites in this module
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatmulToFusable;
impl IRTransform for MatmulToFusable {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        ir.transform(RewritePass(SelectMatmulToGather))?;
        ir.transform(RewritePass(SelectPadMatmulToInputGrad))?;
        ir.transform(RewritePass(SelectPadReduceToGather))?;
        ir.transform(RewritePass(MatmulToBroadcastReduce))?;
        ir.transform(RewritePass(MatmulToNarrow))?;
        ir.transform(RewritePass(MatmulToNarrowBwd))?;
        ir.transform(EliminateUnusedOperations)
    }
}

/// Most outputs for each batch element of a [`NarrowMatmul`], each of which is a sum over warps
pub const MAX_NARROW_OUTPUTS: usize = 32;

/// Batch elements of a bucketed [`NarrowMatmul`] are only computed in the order of their buckets if the
/// weights of all buckets take more than this, as otherwise they stay in L1 anyway, and the order just
/// scatters the reads and writes of each batch element
pub const MIN_ORDERED_WEIGHT_BYTES: usize = 64 * 1024;

/// A few outputs for each batch element, each the dot product of a row of the (row-major)
/// weights with that batch element's inputs, i.e. `out[b][n] = sum_i weights[r + n][i] * x[b][i]`.
/// With buckets the third input is the bucket of each batch element and `r = outputs * bucket`,
/// otherwise `r = 0`.
///
/// It is computed as the inputs are, so that they need not be read back from memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NarrowMatmul {
    pub batch: Size,
    /// Inputs for each batch element
    pub k: Size,
    pub outputs: usize,
    pub buckets: Option<usize>,
    /// Whether the last input is the [`BucketOrder`] of the buckets, the order in which to
    /// compute the batch elements so that the weights of few buckets are needed at once.
    /// It doesn't change the result.
    pub ordered: bool,
}

impl OpType for NarrowMatmul {
    fn opname(&self) -> String {
        let Self { batch, k, outputs, buckets, ordered } = *self;
        let buckets = buckets.map(|x| format!(", buckets {x}")).unwrap_or_default();
        let ordered = if ordered { ", ordered" } else { "" };
        format!("matmul.narrow<{batch:?}, {k:?} -> {outputs}{buckets}{ordered}>")
    }

    fn inputs(&self) -> Vec<TType> {
        let rows = self.outputs * self.buckets.unwrap_or(1);
        let mut inputs = vec![TType::new(self.k * rows, DType::F32), TType::new(self.batch * self.k, DType::F32)];
        inputs.extend(self.buckets.map(|_| TType::new(self.batch, DType::I32)));
        inputs.extend(self.ordered.then(|| TType::new(self.batch, DType::I32)));
        inputs
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.batch * self.outputs, DType::F32)]
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let (TValue::F32(weights), TValue::F32(x)) = (inputs[0], inputs[1]) else { return false };
        let TValue::F32(out) = &mut outputs[0] else { return false };
        let k = self.k.get();

        for b in 0..self.batch.get() {
            let first = match (self.buckets, inputs.get(2)) {
                (Some(_), Some(TValue::I32(buckets))) => self.outputs * buckets[b] as usize,
                (None, None) => 0,
                _ => return false,
            };

            for n in 0..self.outputs {
                let row = &weights[(first + n) * k..][..k];
                out[b * self.outputs + n] = row.iter().zip(&x[b * k..][..k]).map(|(w, x)| w * x).sum();
            }
        }

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }
}

/// Gradient of the inputs of a [`NarrowMatmul`], i.e. `out[b][i] = sum_n weights[r + n][i] * grad[b][n]`,
/// with the same weights, buckets and `r` as it.
///
/// It is computed where the gradient of the inputs is used, so that it need not be written to memory.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NarrowMatmulBwd {
    pub batch: Size,
    /// Inputs for each batch element
    pub k: Size,
    pub outputs: usize,
    pub buckets: Option<usize>,
}

impl OpType for NarrowMatmulBwd {
    fn opname(&self) -> String {
        let Self { batch, k, outputs, buckets } = *self;
        let buckets = buckets.map(|x| format!(", buckets {x}")).unwrap_or_default();
        format!("matmul.narrow.bwd<{batch:?}, {k:?} -> {outputs}{buckets}>")
    }

    fn inputs(&self) -> Vec<TType> {
        let rows = self.outputs * self.buckets.unwrap_or(1);
        let mut inputs = vec![TType::new(self.k * rows, DType::F32), TType::new(self.batch * self.outputs, DType::F32)];
        inputs.extend(self.buckets.map(|_| TType::new(self.batch, DType::I32)));
        inputs
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.batch * self.k, DType::F32)]
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let (TValue::F32(weights), TValue::F32(grad)) = (inputs[0], inputs[1]) else { return false };
        let TValue::F32(out) = &mut outputs[0] else { return false };
        let k = self.k.get();

        for b in 0..self.batch.get() {
            let first = match (self.buckets, inputs.get(2)) {
                (Some(_), Some(TValue::I32(buckets))) => self.outputs * buckets[b] as usize,
                (None, None) => 0,
                _ => return false,
            };

            let out = &mut out[b * k..][..k];
            out.fill(0.0);

            for n in 0..self.outputs {
                let g = grad[b * self.outputs + n];
                for (o, w) in out.iter_mut().zip(&weights[(first + n) * k..][..k]) {
                    *o += w * g;
                }
            }
        }

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }
}

// Rewrite NxK @ KxB, where N is small, i.e. a layer with few outputs, to a `NarrowMatmul`.
rewriterule! {
    rulename MatmulToNarrow on ir
    rewrites op (mm = [Matmul] (lhs) (rhs))
    {
        let (rows, k) = (mm.lhs.rows, mm.lhs.cols);

        if mm.dtype == DType::F32
            && mm.batch.get() == 1
            && mm.lhs.col_mjr
            && mm.rhs.col_mjr
            && (2..=MAX_NARROW_OUTPUTS).contains(&rows.get())
            && k.is_multiple_of(CUDA_WARP_SIZE.into())
        {
            let (lhs, rhs) = (lhs.id(), rhs.id());
            let transpose = Transpose { dtype: mm.dtype, rows, cols: k };
            let narrow = NarrowMatmul { batch: mm.rhs.cols, k, outputs: rows.get(), buckets: None, ordered: false };
            let weights = ir.add_op([lhs], Ok::<_, IRTrace>(transpose))?[0];
            ir.replace_operation(op.id(), [weights, rhs], narrow)?;
            return Ok(true);
        }
    }
}

// Rewrite KxN @ NxB with a row-major lhs, where N is small, i.e. the gradient of the inputs of a
// layer with few outputs, to a `NarrowMatmulBwd`.
rewriterule! {
    rulename MatmulToNarrowBwd on ir
    rewrites op (mm = [Matmul] (lhs) (rhs))
    {
        let (k, rows) = (mm.lhs.rows, mm.lhs.cols);

        if mm.dtype == DType::F32
            && mm.batch.get() == 1
            && !mm.lhs.col_mjr
            && mm.rhs.col_mjr
            && (2..=MAX_NARROW_OUTPUTS).contains(&rows.get())
        {
            let (lhs, rhs) = (lhs.id(), rhs.id());
            // the same as the transpose of the weights for the `NarrowMatmul`
            let transpose = Transpose { dtype: mm.dtype, rows, cols: k };
            let bwd = NarrowMatmulBwd { batch: mm.rhs.cols, k, outputs: rows.get(), buckets: None };
            let weights = ir.add_op([lhs], Ok::<_, IRTrace>(transpose))?[0];
            ir.replace_operation(op.id(), [weights, rhs], bwd)?;
            return Ok(true);
        }
    }
}

// Rewrite 1xK @ KxN to broadcast, pointwise multiplication and reduction across K.
//
// With a col-major rhs this is the output of a single layer network, and with
// a row-major rhs it is the gradient of the weights in that matmul.
rewriterule! {
    rulename MatmulToBroadcastReduce on ir
    rewrites op (mm = [Matmul] (lhs) (rhs))
    {
        let k = mm.rhs.rows;
        let n = mm.rhs.cols;

        // the innermost dimension of the rhs, i.e. what each warp needs to lie within
        let inner = if mm.rhs.col_mjr { k } else { n };

        if mm.dtype == DType::F32
            && mm.batch.get() == 1
            && mm.lhs.rows.get() == 1
            && inner.is_multiple_of(CUDA_WARP_SIZE.into())
        {
            let (lhs, rhs) = (lhs.id(), rhs.id());

            let (lhs, reduce) = if mm.rhs.col_mjr {
                let reduce = ReduceAcrossDimension::new(mm.dtype, [n, k], 1, Reduction::Sum)?;
                (ir.add_broadcast(lhs, [k], 0, n)?, reduce)
            } else {
                let reduce = ReduceAcrossDimension::new(mm.dtype, [k, n], 0, Reduction::Sum)?;
                (ir.add_broadcast(lhs, [k, 1.into()], 1, n)?, reduce)
            };

            let mul = ir.add_binary(lhs, rhs, CABinary::Mul)?;
            ir.replace_operation(op.id(), [mul], reduce)?;
            return Ok(true);
        }
    }
}

/// Rewrite selecting a few outputs of a matmul, i.e. output buckets, to instead gather
/// the weights for those outputs. Looks through any biases and sums of matmuls.
///
/// The gradient of the weights is left as a matmul: fused into a pointwise kernel it would
/// need an atomic add for every element of the inputs, all into the few elements of the
/// weights, which is far slower than the matmul.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelectMatmulToGather;
impl RewriteRule for SelectMatmulToGather {
    fn apply(&self, ir: &mut TensorIR, op: Op<Tensor>) -> Result<bool, IRTrace> {
        let Some(&select) = op.data().downcast::<Select>() else { return Ok(false) };
        let [values, indices] = op.inputs()[..] else { return Ok(false) };

        if select.dtype != DType::F32 || (select.inner / select.divisor).get() > MAX_NARROW_OUTPUTS {
            return Ok(false);
        }

        if !matches!(gather_kind(ir, values, &select)?, Some(Gatherable::Matmul)) {
            return Ok(false);
        }

        // the order of the buckets, for any `NarrowMatmul`s to use (removed if unused)
        let (batch, buckets) = (select.batch, select.divisor.get());
        let order = if buckets <= MAX_ORDERED_BUCKETS {
            Some(ir.add_op([indices], Ok::<_, IRTrace>(BucketOrder { batch, buckets }))?[0])
        } else {
            None
        };

        let gathered = gather(ir, values, indices, order, &select)?;
        ir.swap_outputs(gathered, op.outputs()[0])?;
        ir.remove_op(op.id())?;
        Ok(true)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Gatherable {
    Matmul,
    BiasOnly,
}

/// Determine if `node` is made up of only sums of matmuls and biases, all of which
/// are used for nothing else
fn gather_kind(ir: &TensorIR, node: NodeId, select: &Select) -> Result<Option<Gatherable>, IRTrace> {
    if ir.is_output(node) || ir.get_node(node)?.children() != 1 {
        return Ok(None);
    }

    if let Some(mm) = ir.parent_op::<Matmul>(node)? {
        let valid = mm.batch.get() == 1
            && mm.lhs.col_mjr
            && mm.rhs.col_mjr
            && mm.lhs.rows == select.inner
            && mm.rhs.cols == select.batch
            && mm.lhs.cols.is_multiple_of(CUDA_WARP_SIZE.into());
        Ok(valid.then_some(Gatherable::Matmul))
    } else if let Some(bias) = ir.parent_op::<BroadcastAcrossDimension>(node)? {
        let valid = bias.outer().get() == 1 && bias.inner() == select.inner && bias.repeats() == select.batch;
        Ok(valid.then_some(Gatherable::BiasOnly))
    } else if let Some(add) = ir.parent_op::<CABinaryOp>(node)?
        && add.op() == CABinary::Add
    {
        let [lhs, rhs] = ir.get_op(ir.get_parent_op(node)?)?.inputs()[..] else { unreachable!() };
        let (Some(lhs), Some(rhs)) = (gather_kind(ir, lhs, select)?, gather_kind(ir, rhs, select)?) else {
            return Ok(None);
        };

        Ok(Some(if lhs == Gatherable::Matmul { lhs } else { rhs }))
    } else {
        Ok(None)
    }
}

/// Construct `select(node, indices)` for a `node` accepted by [`gather_kind`]
fn gather(
    ir: &mut TensorIR,
    node: NodeId,
    indices: NodeId,
    order: Option<NodeId>,
    select: &Select,
) -> Result<NodeId, IRTrace> {
    let Select { dtype, batch, inner: rows, divisor: buckets } = *select;
    let outputs = rows / buckets;
    let [lhs, rhs] = {
        let inputs = ir.get_op(ir.get_parent_op(node)?)?.inputs();
        [inputs[0], *inputs.last().unwrap()]
    };

    if let Some(&mm) = ir.parent_op::<Matmul>(node)? {
        let cols = mm.lhs.cols;

        let lhs = ir.add_op([lhs], Ok::<_, IRTrace>(Transpose { dtype, rows, cols }))?[0];

        if outputs.get() == 1 {
            let weights = ir.add_op([lhs, indices], Ok::<_, IRTrace>(GatherRows { dtype, batch, rows, cols }))?[0];
            let mul = ir.add_binary(weights, rhs, CABinary::Mul)?;
            Ok(ir.add_op([mul], ReduceAcrossDimension::new(dtype, [batch, cols], 1, Reduction::Sum))?[0])
        } else {
            let order = order.filter(|_| rows.get() * cols.get() * dtype.bytes() > MIN_ORDERED_WEIGHT_BYTES);
            let buckets = Some(buckets.get());
            let narrow = NarrowMatmul { batch, k: cols, outputs: outputs.get(), buckets, ordered: order.is_some() };
            let inputs = [lhs, rhs, indices].into_iter().chain(order).collect::<Vec<_>>();
            Ok(ir.add_op(inputs, Ok::<_, IRTrace>(narrow))?[0])
        }
    } else if ir.parent_op::<BroadcastAcrossDimension>(node)?.is_some() {
        // a single column, so already row-major
        let gather = GatherRows { dtype, batch, rows: buckets, cols: outputs };
        Ok(ir.add_op([lhs, indices], Ok::<_, IRTrace>(gather))?[0])
    } else {
        let lhs = gather(ir, lhs, indices, order, select)?;
        let rhs = gather(ir, rhs, indices, order, select)?;
        ir.add_binary(lhs, rhs, CABinary::Add)
    }
}

// Gradient of the inputs of a matmul when a few outputs are selected
rewriterule! {
    rulename SelectPadMatmulToInputGrad on ir
    rewrites op (mm = [Matmul] (weights) (pad = [SelectPad] (grad) (indices)))
    {
        let SelectPad { dtype, batch, inner: rows, divisor } = *pad;
        let cols = mm.lhs.rows;

        let outputs = rows / divisor;
        let valid = dtype == DType::F32
            && mm.batch.get() == 1
            && !mm.lhs.col_mjr
            && mm.rhs.col_mjr
            && mm.rhs.rows == rows
            && mm.rhs.cols == batch;

        if valid && outputs.get() == 1 && cols.is_multiple_of(CUDA_WARP_SIZE.into()) {
            let (weights, grad, indices) = (weights.id(), grad.id(), indices.id());
            let weights = ir.add_op([weights], Ok::<_, IRTrace>(Transpose { dtype, rows, cols }))?[0];
            let weights = ir.add_op([weights, indices], Ok::<_, IRTrace>(GatherRows { dtype, batch, rows, cols }))?[0];
            let grad = ir.add_broadcast(grad, [batch, 1.into()], 1, cols)?;
            let mul = CABinaryOp::new(ir.get_node(grad)?.ty(), CABinary::Mul);
            ir.replace_operation(op.id(), [weights, grad], mul)?;
            return Ok(true);
        }

        if valid && (2..=MAX_NARROW_OUTPUTS).contains(&outputs.get()) {
            let (weights, grad, indices) = (weights.id(), grad.id(), indices.id());
            let weights = ir.add_op([weights], Ok::<_, IRTrace>(Transpose { dtype, rows, cols }))?[0];
            let bwd = NarrowMatmulBwd { batch, k: cols, outputs: outputs.get(), buckets: Some(divisor.get()) };
            ir.replace_operation(op.id(), [weights, grad, indices], bwd)?;
            return Ok(true);
        }
    }
}

// Gradient of the biases when a single output is selected
rewriterule! {
    rulename SelectPadReduceToGather on ir
    rewrites op (reduce = [ReduceAcrossDimension] (pad = [SelectPad] (grad) (indices)))
    {
        let SelectPad { dtype, batch, inner: rows, divisor } = *pad;

        if dtype == DType::F32
            && rows == divisor
            && reduce.reduction() == Reduction::Sum
            && reduce.outer().get() == 1
            && reduce.dimen() == batch
            && reduce.inner() == rows
        {
            let (grad, indices) = (grad.id(), indices.id());
            let bwd = GatherRowsBwd(GatherRows { dtype, batch, rows, cols: 1.into() });
            ir.replace_operation(op.id(), [grad, indices], bwd)?;
            return Ok(true);
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bullet_compiler::{
        model::ModelBuilder,
        tensor::{
            IRBuilder, OpType, TValue,
            operation::MatrixLayout,
            transform::{
                autograd::{LowerForward, TakeGradient},
                canonicalise::CanonicalisePass,
                inline::InlineSubgraphs,
            },
        },
    };

    use crate::{
        function::lower,
        kernel::KernelSrc,
        runtime::{DeviceProps, Dialect},
    };

    use super::*;

    type Inputs = BTreeMap<NodeId, TValue>;

    const BATCH: usize = 64;

    /// Loss and gradients of a dual perspective `(inputs -> hl)x2 -> outputs x buckets` network,
    /// with output bucket selection if `buckets > 1`, followed by `outputs -> 1` if `outputs > 1`
    fn network(hl: usize, outputs: usize, buckets: usize) -> Result<(TensorIR, Inputs), IRTrace> {
        const INPUTS: usize = 24;
        const NNZ: usize = 4;

        let builder = ModelBuilder::default();
        let stm = builder.new_sparse_input("stm", (INPUTS, 1), NNZ);
        let ntm = builder.new_sparse_input("ntm", (INPUTS, 1), NNZ);
        let idx = builder.new_sparse_input("buckets", (buckets, 1), 1);
        let targets = builder.new_dense_input("targets", (1, 1));

        let l0 = builder.new_affine("l0", INPUTS, hl);
        let l1 = builder.new_affine("l1", 2 * hl, outputs * buckets);
        let out = l1.forward(l0.forward(stm).screlu().concat(l0.forward(ntm).screlu()));
        let out = if buckets > 1 { out.select(idx) } else { out };
        let out = if outputs > 1 { builder.new_affine("l2", outputs, 1).forward(out.screlu()) } else { out };
        let loss = out.sigmoid().squared_error(targets).reduce_sum_batch();

        let model = builder.inner();
        let (mut ir, map) = model.lower(BATCH)?;

        let loss = map[&loss.node()];
        ir.register_output(loss);
        ir.optimise()?;
        ir.transform(CanonicalisePass::peephole_activations())?;

        let grad = ir.add_const(TValue::F32(vec![1.0]));
        let (transform, grads) = TakeGradient::new(ir.get_parent_op(loss)?, [grad]);
        ir.transform(transform)?;

        let mut inputs = Inputs::new();

        for (i, id) in model.weights().keys().enumerate() {
            let weight = map[id];
            ir.register_output(grads.borrow()[&weight]);
            let size = ir.get_node(weight)?.ty().size().get();
            inputs.insert(weight, TValue::F32((0..size).map(|x| ((x * 7 + i) % 13) as f32 / 24.0 - 0.2).collect()));
        }

        for (nodes, nnz, max) in [(stm, NNZ, INPUTS), (ntm, NNZ, INPUTS), (idx, 1, buckets)] {
            let seed = nodes.node().inner();
            let values = (0..BATCH * nnz).map(|i| ((i * 5 + i / 7 + seed) % max) as i32).collect();
            inputs.insert(map[&nodes.node()], TValue::I32(values));
        }

        inputs.insert(map[&targets.node()], TValue::F32((0..BATCH).map(|i| (i % 5) as f32 / 4.0).collect()));

        ir.transform(LowerForward)?;
        ir.transform(InlineSubgraphs)?;
        ir.optimise()?;

        inputs.retain(|&id, _| ir.get_node(id).is_ok());

        Ok((ir, inputs))
    }

    fn assert_close(actual: &TValue, expected: &TValue, label: &str) {
        let (TValue::F32(actual), TValue::F32(expected)) = (actual, expected) else { panic!("{label}") };
        assert_eq!(actual.len(), expected.len(), "{label}");
        for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
            assert!((a - b).abs() <= 1e-5 + 1e-4 * b.abs(), "{label} [{i}]: {a} != {b}");
        }
    }

    fn cuda() -> DeviceProps {
        DeviceProps::testing(Dialect::CudaHip, Some(32), false)
    }

    fn count<T: OpType>(ir: &TensorIR) -> usize {
        ir.operations().iter().filter(|op| op.data().downcast::<T>().is_some()).count()
    }

    /// Every matmul is the gradient of the weights of a layer whose outputs are selected,
    /// which the rewrites leave alone
    fn only_weight_grad_matmuls(ir: &TensorIR) -> Result<bool, IRTrace> {
        for op in ir.operations() {
            if op.data().downcast::<Matmul>().is_some() && ir.parent_op::<SelectPad>(op.inputs()[0])?.is_none() {
                return Ok(false);
            }
        }

        Ok(true)
    }

    /// The rewrites preserve the loss and all gradients, and remove all matmuls other than
    /// the gradients of output bucket weights if the hidden layer size allows for it
    fn check_rewrites(hl: usize, buckets: usize, rewritten: bool) -> Result<(), IRTrace> {
        let (mut ir, inputs) = network(hl, 1, buckets)?;
        let expected = ir.evaluate(inputs.clone())?.unwrap();
        let matmuls = count::<Matmul>(&ir);
        assert_eq!(count::<Select>(&ir), usize::from(buckets > 1));

        ir.transform(MatmulToFusable)?;
        ir.check_valid()?;

        if rewritten {
            assert!(only_weight_grad_matmuls(&ir)?);
            assert_eq!(count::<Matmul>(&ir) > 0, buckets > 1);
        } else {
            // other than the gradients of the inputs, over the (padded) gradients of all buckets
            assert_eq!(count::<Matmul>(&ir) + count::<NarrowMatmulBwd>(&ir), matmuls);
        }

        assert_eq!(count::<Select>(&ir), usize::from(buckets > 1 && !rewritten));

        for (id, actual) in ir.evaluate(inputs)?.unwrap() {
            assert_close(&actual, &expected[&id], &format!("hl={hl} buckets={buckets} {id:?}"));
        }

        Ok(())
    }

    #[test]
    fn single_output() -> Result<(), IRTrace> {
        // the gradient of the hidden layer is Mx1 @ 1xN, which `MatmulToBroadcastMul` handles
        let (mut ir, inputs) = network(32, 1, 1)?;
        let expected = ir.evaluate(inputs.clone())?.unwrap();
        ir.transform(MatmulToFusable)?;
        ir.check_valid()?;
        assert!(
            ir.operations().iter().all(|op| op.data().downcast::<Matmul>().is_none_or(|mm| mm.lhs.cols.get() == 1))
        );

        for (id, actual) in ir.evaluate(inputs)?.unwrap() {
            assert_close(&actual, &expected[&id], &format!("{id:?}"));
        }

        Ok(())
    }

    #[test]
    fn output_buckets() -> Result<(), IRTrace> {
        check_rewrites(32, 8, true)
    }

    #[test]
    fn output_buckets_unaligned() -> Result<(), IRTrace> {
        check_rewrites(24, 8, false)
    }

    /// A layer with a few outputs is rewritten to `NarrowMatmul`s (one for each perspective) if there
    /// are few enough and the inputs are aligned, and the gradients of its inputs to `NarrowMatmulBwd`s
    /// if there are few enough, preserving the loss and gradients
    fn check_narrow(hl: usize, outputs: usize, buckets: usize, rewritten: bool) -> Result<(), IRTrace> {
        let (mut ir, inputs) = network(hl, outputs, buckets)?;
        let expected = ir.evaluate(inputs.clone())?.unwrap();

        ir.transform(MatmulToFusable)?;
        ir.check_valid()?;
        assert_eq!(count::<NarrowMatmul>(&ir), if rewritten { 2 } else { 0 });
        // the gradients of the inputs need no alignment
        assert_eq!(count::<NarrowMatmulBwd>(&ir), if outputs <= MAX_NARROW_OUTPUTS { 2 } else { 0 });

        for (id, actual) in ir.evaluate(inputs)?.unwrap() {
            let label = format!("hl={hl} outputs={outputs} buckets={buckets} {id:?}");
            assert_close(&actual, &expected[&id], &label);
        }

        Ok(())
    }

    #[test]
    fn narrow_outputs() -> Result<(), IRTrace> {
        check_narrow(32, 2, 1, true)?;
        check_narrow(64, 16, 1, true)?;
        check_narrow(32, MAX_NARROW_OUTPUTS, 1, true)
    }

    #[test]
    fn narrow_output_buckets() -> Result<(), IRTrace> {
        check_narrow(32, 2, 4, true)?;
        check_narrow(64, 16, 8, true)
    }

    #[test]
    fn narrow_limits() -> Result<(), IRTrace> {
        check_narrow(32, MAX_NARROW_OUTPUTS + 1, 1, false)?;
        check_narrow(24, 16, 1, false)?;
        check_narrow(24, 16, 8, false)
    }

    /// If all outputs are needed then the matmul has to be done anyway
    #[test]
    fn select_of_shared_matmul_is_kept() -> Result<(), IRTrace> {
        let layout = |rows: usize, cols: usize| MatrixLayout { rows: rows.into(), cols: cols.into(), col_mjr: true };

        for shared in [false, true] {
            let builder = IRBuilder::default();
            let weights = builder.add_input(8 * 32, DType::F32);
            let inputs = builder.add_input(32 * BATCH, DType::F32);
            let indices = builder.add_input(BATCH, DType::I32);
            let mm = Matmul::new(DType::F32, 1, layout(8, 32), layout(32, BATCH))?;
            let mm = builder.add_op([weights, inputs], mm)?[0];
            let select = Select { dtype: DType::F32, batch: BATCH.into(), inner: 8.into(), divisor: 8.into() };
            let out = builder.add_op([mm, indices], select)?[0];

            let mut ir = if shared { builder.build([out, mm]) } else { builder.build([out]) };
            ir.transform(MatmulToFusable)?;
            assert_eq!(count::<Select>(&ir), usize::from(shared));
            // with all of the few outputs computed
            assert_eq!(count::<Matmul>(&ir), 0);
            assert_eq!(count::<NarrowMatmul>(&ir), usize::from(shared));
        }

        Ok(())
    }

    /// The output layer should end up in the same vectorised kernel as the accumulators
    fn check_fuses(buckets: usize) -> Result<(), IRTrace> {
        let (mut ir, _) = network(128, 1, buckets)?;
        lower(&mut ir, &cuda())?;

        // with output buckets, the gradients of each perspective's half of the weights are left as matmuls
        assert_eq!(count::<Matmul>(&ir), if buckets > 1 { 2 } else { 0 });

        let is_forward = |src: &str| src.contains("reinterpret_cast<float4*>") && src.matches("__shfl").count() == 2;
        let kernels =
            ir.operations().iter().filter_map(|op| op.data().downcast::<KernelSrc>().cloned()).collect::<Vec<_>>();
        assert_eq!(kernels.iter().filter(|kernel| is_forward(&kernel.source)).count(), 1);

        Ok(())
    }

    #[test]
    fn single_output_fuses() -> Result<(), IRTrace> {
        check_fuses(1)
    }

    #[test]
    fn output_buckets_fuse() -> Result<(), IRTrace> {
        check_fuses(8)
    }

    /// A layer with a few outputs should be computed in the same kernel as the accumulators, with
    /// the warp sums of all outputs of each perspective added by a single atomic
    #[test]
    fn narrow_outputs_fuse() -> Result<(), IRTrace> {
        for buckets in [1, 8] {
            let (mut ir, _) = network(128, 16, buckets)?;
            lower(&mut ir, &cuda())?;
            assert_eq!(count::<NarrowMatmul>(&ir), 0, "buckets={buckets}");

            let is_forward =
                |src: &str| src.contains("reinterpret_cast<float4*>") && src.matches("atomicAdd").count() == 2;
            let ops = ir.operations();
            let kernels = ops.iter().filter_map(|op| op.data().downcast::<KernelSrc>());
            assert_eq!(kernels.filter(|kernel| is_forward(&kernel.source)).count(), 1, "buckets={buckets}");
        }

        Ok(())
    }

    /// With output buckets whose weights don't fit in L1 together, the forward kernel computes batch
    /// elements in the order of their buckets, from a single `BucketOrder` for both perspectives
    #[test]
    fn large_bucketed_weights_are_ordered() -> Result<(), IRTrace> {
        // the weights of all buckets take 64KB and 128KB respectively
        for (hl, ordered) in [(128, false), (256, true)] {
            let (mut ir, _) = network(hl, 16, 8)?;
            lower(&mut ir, &cuda())?;

            let ops = ir.operations();
            let kernels = ops.iter().filter_map(|op| op.data().downcast::<KernelSrc>()).collect::<Vec<_>>();
            let in_order = kernels.iter().filter(|kernel| kernel.source.contains("in the given order")).count();
            assert_eq!(in_order, usize::from(ordered), "hl={hl}");
            let orders = kernels.iter().filter(|kernel| kernel.name == "bucket_order").count();
            assert_eq!(orders, usize::from(ordered), "hl={hl}");
        }

        Ok(())
    }

    /// The gradients of the inputs of a layer with a few outputs are computed in the sparse backward
    /// that uses them (which therefore reads the weights of that layer), rather than written to memory
    #[test]
    fn narrow_input_grads_fuse() -> Result<(), IRTrace> {
        for buckets in [1, 8] {
            let (hl, outputs) = (128, 16);
            let (mut ir, _) = network(hl, outputs, buckets)?;
            lower(&mut ir, &cuda())?;
            assert_eq!(count::<NarrowMatmulBwd>(&ir), 0, "buckets={buckets}");
            // no matmul computes the gradients of the inputs of the layer
            let input_grad = |op: &Op<Tensor>| {
                op.data().downcast::<Matmul>().is_some_and(|mm| mm.lhs.rows.get() == hl && mm.rhs.cols.get() == BATCH)
            };
            assert!(!ir.operations().iter().any(input_grad), "buckets={buckets}");

            let ops = ir.operations();
            let kernels = ops.iter().filter_map(|op| op.data().downcast::<KernelSrc>());
            let backwards =
                kernels.filter(|kernel| kernel.source.contains("__shared__ float stage")).collect::<Vec<_>>();
            assert_eq!(backwards.len(), 1, "buckets={buckets}");
            let weights = TType::new(hl * outputs * buckets, DType::F32);
            assert!(backwards[0].inputs.contains(&weights), "buckets={buckets}");
        }

        Ok(())
    }

    #[test]
    fn only_applies_on_cuda() -> Result<(), IRTrace> {
        for props in [
            DeviceProps::testing(Dialect::CudaHip, Some(32), true),
            DeviceProps::testing(Dialect::CudaHip, None, false),
            DeviceProps::testing(Dialect::Msl, Some(32), false),
        ] {
            let (mut ir, _) = network(32, 1, 8)?;
            lower(&mut ir, &props)?;
            assert!(count::<Matmul>(&ir) > 0, "{props:?}");
        }

        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn cuda_device() -> Result<(), crate::runtime::cuda::CudaError> {
        use crate::{
            buffer::Buffer,
            function::Function,
            runtime::{Device, cuda::Cuda},
        };

        let device = Device::<Cuda>::new(0)?;
        let stream = device.new_stream()?;

        // reductions are over 1, 2, and 4 element vectors respectively, and the
        // accumulators of the last two are laid out by slices of rows
        let mut cases = [32, 64, 128, 256, 512].map(|hl| [(hl, 1, 1), (hl, 1, 8)]).concat();
        // and layers with a few outputs, with and without buckets
        // (the last two with batch elements in the order of their buckets)
        cases.extend([
            (128, 16, 1),
            (128, 16, 8),
            (256, 2, 4),
            (128, 5, 1),
            (64, MAX_NARROW_OUTPUTS, 1),
            (256, 16, 8),
            (512, 16, 4),
        ]);

        for (hl, outputs, buckets) in cases {
            let (ir, inputs) = network(hl, outputs, buckets).unwrap();
            let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();

            let mut bufs = BTreeMap::new();
            for (id, value) in inputs {
                bufs.insert(id, Buffer::from_host(&device, &value)?);
            }
            for (&id, value) in &expected {
                bufs.insert(id, Buffer::zeroed(&device, value.dtype(), value.size())?);
            }

            let mut func = Function::new(device.clone(), ir).unwrap();
            func.prealloc()?;
            func.execute(stream.clone(), &bufs)?.value()?;

            for (id, value) in expected {
                let label = format!("hl={hl} outputs={outputs} buckets={buckets} {id:?}");
                assert_close(&bufs[&id].to_host()?, &value, &label);
            }
        }

        Ok(())
    }
}

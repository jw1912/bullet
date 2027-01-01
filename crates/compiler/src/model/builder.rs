use std::{
    ops::{Add, Div, Mul, Neg, Sub},
    sync::{Mutex, MutexGuard},
};

use crate::{
    ir::NodeId,
    model::{InitSettings, Layout, MType, ModelIR, ModelOperation, operations::*},
    tensor::{
        DType, DValue, TValue,
        operation::{CABinary, Reduction, Unary},
    },
};

pub trait CoercesToModelNode<'a> {
    fn coerce(&self, builder: &'a ModelBuilder) -> ModelNode<'a>;
}

impl<'a> CoercesToModelNode<'a> for f32 {
    fn coerce(&self, builder: &'a ModelBuilder) -> ModelNode<'a> {
        builder.scalar(*self)
    }
}

impl<'a> CoercesToModelNode<'a> for ModelNode<'a> {
    fn coerce(&self, _: &'a ModelBuilder) -> ModelNode<'a> {
        *self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    rows: usize,
    cols: usize,
}

impl Shape {
    pub fn new(rows: usize, cols: usize) -> Self {
        Shape { rows, cols }
    }

    pub fn size(&self) -> usize {
        self.rows * self.cols
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }
}

impl From<(usize, usize)> for Shape {
    fn from((rows, cols): (usize, usize)) -> Self {
        Shape { rows, cols }
    }
}

#[derive(Default)]
pub struct ModelBuilder {
    ir: Mutex<ModelIR>,
}

impl ModelBuilder {
    pub fn ir(&'_ self) -> MutexGuard<'_, ModelIR> {
        self.ir.try_lock().unwrap()
    }

    pub fn inner(&self) -> ModelIR {
        self.ir().clone()
    }

    pub fn add_op<'a>(&'a self, inputs: impl AsRef<[ModelNode<'a>]>, op: impl ModelOperation) -> NodeId {
        let inputs = inputs.as_ref().iter().map(ModelNode::node).collect::<Vec<_>>();
        self.ir().add_op(inputs, op).unwrap()
    }

    pub fn scalar<'a>(&'a self, value: f32) -> ModelNode<'a> {
        let value = TValue::from(DValue::from(value));
        ModelNode { builder: self, node: self.add_op([], Constant::new(value, 1, 1)) }
    }

    pub fn new_dense_input<'a>(&'a self, name: impl Into<String>, shape: impl Into<Shape>) -> ModelNode<'a> {
        let shape = shape.into();
        ModelNode {
            builder: self,
            node: self.ir().add_input(name, true, shape.rows, shape.cols, Layout::Dense(DType::F32)),
        }
    }

    pub fn new_sparse_input<'a>(
        &'a self,
        name: impl Into<String>,
        shape: impl Into<Shape>,
        nnz: usize,
    ) -> ModelNode<'a> {
        let shape = shape.into();
        ModelNode { builder: self, node: self.ir().add_input(name, true, shape.rows, shape.cols, Layout::Sparse(nnz)) }
    }

    pub fn new_constant<'a>(&'a self, shape: impl Into<Shape>, vals: &[f32]) -> ModelNode<'a> {
        let shape = shape.into();
        assert_eq!(shape.size(), vals.len());
        let value = TValue::F32(vals.to_vec());
        ModelNode { builder: self, node: self.add_op([], Constant::new(value, shape.rows, shape.cols)) }
    }

    pub fn new_weights<'a>(
        &'a self,
        name: impl Into<String>,
        shape: impl Into<Shape>,
        init: InitSettings,
    ) -> ModelNode<'a> {
        let shape = shape.into();
        ModelNode { builder: self, node: self.ir().add_weight(name, shape.rows, shape.cols, init) }
    }

    pub fn new_affine(&self, id: &str, input_size: usize, output_size: usize) -> Affine<'_> {
        self.new_affine_custom(id, input_size, output_size, 1)
    }

    pub fn new_affine_custom(
        &self,
        id: impl AsRef<str>,
        input_size: usize,
        output_size: usize,
        bias_cols: usize,
    ) -> Affine<'_> {
        let init = InitSettings::Normal { mean: 0.0, stdev: (2.0 / (input_size as f32 * bias_cols as f32)).sqrt() };
        let weights = self.new_weights(format!("{}w", id.as_ref()), (output_size, input_size), init);
        let bias = self.new_weights(format!("{}b", id.as_ref()), (output_size, bias_cols), InitSettings::Zeroed);
        Affine { weights, bias }
    }
}

#[derive(Clone, Copy)]
pub struct Affine<'a> {
    pub weights: ModelNode<'a>,
    pub bias: ModelNode<'a>,
}

impl<'a> Affine<'a> {
    /// Slice affine layer from `inputs -> outputs` to `inputs -> (end - start)`, so we have
    /// ```text
    /// affine.slice(start, end).forward(inputs) == affine.forward(inputs).slice_rows(start, end)
    /// ```
    /// This generally allows the compiled model to be faster because we can use strided sparse/dense
    /// matmuls directly (i.e. `affine.slice(start, end)` is not materialised into an actual distinct
    /// operation), rather than doing the whole matmul and then potentially having to materialise the
    /// sliced output in addition
    pub fn slice(self, start: usize, end: usize) -> Self {
        Self { weights: self.weights.slice_rows(start, end), bias: self.bias.slice_rows(start, end) }
    }

    /// Apply this affine layer to the input: `matmul(self.weights, input) + self.bias`
    pub fn forward(self, input: ModelNode<'a>) -> ModelNode<'a> {
        self.weights.matmul(input) + self.bias
    }

    /// Set the Kaiming initialisation of the weights as-if the input size to the
    /// affine op is `size`. This can be helpful when you know the inputs will be
    /// extremely sparse as default initialisation can result in the weights being
    /// too small
    pub fn init_with_effective_input_size(&self, size: usize) {
        self.weights.builder.ir().weights.get_mut(&self.weights.node).unwrap().1 =
            InitSettings::Normal { mean: 0.0, stdev: (2.0 / size as f32).sqrt() };
    }
}

#[derive(Clone, Copy)]
pub struct ModelNode<'a> {
    builder: &'a ModelBuilder,
    node: NodeId,
}

impl<'a> ModelNode<'a> {
    pub fn node(&self) -> NodeId {
        self.node
    }

    pub fn ty(&self) -> MType {
        self.builder.ir().ir.node(self.node).unwrap().ty()
    }

    pub fn shape(&self) -> Shape {
        let ty = self.ty();
        Shape::new(ty.rows, ty.cols)
    }

    /// Create a "copy" of this tensor through which no gradients
    /// are propagated. There will be no actual copy performed.
    pub fn detach(self) -> Self {
        Self { node: self.builder.add_op([self], Detach(self.ty())), ..self }
    }

    /// Reinterpret the shape of `self` as `shape` - panics if not possible.
    pub fn reshape(self, shape: impl Into<Shape>) -> Self {
        let shape = shape.into();
        Self { node: self.builder.add_op([self], Reshape::new(self.ty(), shape.rows, shape.cols)), ..self }
    }

    /// Broadcast `M x N` tensor into `(M * reps) x N` tensor
    pub fn broadcast_across_rows(self, reps: usize) -> Self {
        let broadcast = Broadcast(self.ty(), Dim::Rows, Some(reps));
        Self { node: self.builder.add_op([self], broadcast), ..self }
    }

    /// Broadcast `M x N` tensor into `M x (N * reps)` tensor
    pub fn broadcast_across_cols(self, reps: usize) -> Self {
        let broadcast = Broadcast(self.ty(), Dim::Cols, Some(reps));
        Self { node: self.builder.add_op([self], broadcast), ..self }
    }

    /// Broadcast an unbatched tensor across the batch
    pub fn broadcast_across_batch(self) -> Self {
        let broadcast = Broadcast(self.ty(), Dim::Batch, None);
        Self { node: self.builder.add_op([self], broadcast), ..self }
    }

    /// Same as `broadcast_across_cols`
    pub fn repeat(self, reps: usize) -> Self {
        self.broadcast_across_cols(reps)
    }

    /// Reduce sum a batched `M x N` tensor into a single `M x N` tensor
    pub fn reduce_sum_batch(self) -> Self {
        let reduce = Reduce(self.ty(), Dim::Batch, Reduction::Sum);
        Self { node: self.builder.add_op([self], reduce), ..self }
    }

    /// Reduce sum an `M x N` tensor into a `1 x N` tensor
    pub fn reduce_sum_rows(self) -> Self {
        let reduce = Reduce(self.ty(), Dim::Rows, Reduction::Sum);
        Self { node: self.builder.add_op([self], reduce), ..self }
    }

    /// Reduce sum an `M x N` tensor into a `M x 1` tensor
    pub fn reduce_sum_cols(self) -> Self {
        let reduce = Reduce(self.ty(), Dim::Cols, Reduction::Sum);
        Self { node: self.builder.add_op([self], reduce), ..self }
    }

    /// Make a scalar `value` tensor with the same shape as `self`
    pub fn scalar_like(self, value: impl Into<DValue>) -> Self {
        let ty = self.ty();
        let value = match value.into() {
            DValue::F32(val) => TValue::F32(vec![val; ty.single_size()]),
            DValue::F16(val) => TValue::F16(vec![val; ty.single_size()]),
            DValue::I32(val) => TValue::I32(vec![val; ty.single_size()]),
            DValue::Bf16(val) => TValue::Bf16(vec![val; ty.single_size()]),
        };
        let node = self.builder.add_op([], Constant::new(value, ty.rows, ty.cols));
        let scalar = ModelNode { node, ..self };

        if ty.batch { scalar.broadcast_across_batch() } else { scalar }
    }

    fn broadcast_scalar(self, rows: usize, cols: usize) -> Self {
        let broadcast = Broadcast(self.ty(), Dim::Rows, Some(rows * cols));
        Self { node: self.builder.add_op([self], broadcast), ..self }.reshape((rows, cols))
    }

    fn broadcast_to_same(mut self, mut rhs: Self) -> (Self, Self) {
        let sty = self.ty();
        let rty = rhs.ty();

        if sty.single_size() != rty.single_size() {
            if sty.rows == 1 && sty.cols == 1 && !sty.batch {
                self = self.broadcast_scalar(rty.rows, rty.cols);
            }

            if rty.rows == 1 && rty.cols == 1 && !rty.batch {
                rhs = rhs.broadcast_scalar(sty.rows, sty.cols);
            }
        }

        match (sty.batch, rty.batch) {
            (false, true) => self = self.broadcast_across_batch(),
            (true, false) => rhs = rhs.broadcast_across_batch(),
            _ => {}
        }

        (self, rhs)
    }

    /// Apply pointwise unary operation
    pub fn unary(self, unary: Unary) -> Self {
        Self { node: self.builder.add_op([self], PointwiseUnary(self.ty(), unary)), ..self }
    }

    pub fn cast(self, dtype: DType) -> Self {
        self.unary(Unary::Cast(dtype))
    }

    /// Apply pointwise binary operation
    pub fn binary(mut self, mut rhs: Self, binary: CABinary) -> Self {
        let sty = self.ty();
        let rty = rhs.ty();

        if sty.single_size() != rty.single_size() {
            if sty.single_size() == 1 && !sty.batch {
                self = self.broadcast_scalar(rty.rows, rty.cols);
            }

            if rty.single_size() == 1 && !rty.batch {
                rhs = rhs.broadcast_scalar(sty.rows, sty.cols);
            }
        }

        match (sty.batch, rty.batch) {
            (false, true) => self = self.broadcast_across_batch(),
            (true, false) => rhs = rhs.broadcast_across_batch(),
            _ => {}
        }

        Self { node: self.builder.add_op([self, rhs], PointwiseBinary(self.ty(), binary)), ..self }
    }

    pub fn sparse_matmul(self, sparse: Self) -> Self {
        let dsty = self.ty();
        let spty = sparse.ty();

        let Layout::Dense(dtype) = dsty.layout else { panic!("Node is not dense!") };
        let Layout::Sparse(nnz) = spty.layout else { panic!("Node is not sparse!") };
        assert_eq!(dsty.cols, spty.rows);
        assert_eq!(spty.cols, 1);

        let matmul = SparseMatmul { dtype, batch: spty.batch, rows: dsty.rows, cols: dsty.cols, nnz };

        Self { node: self.builder.add_op([self, sparse], matmul), ..self }
    }

    pub fn matmul(self, other: Self) -> Self {
        self.gemm(false, other, false)
    }

    pub fn matmul_with_precision(self, other: Self, precision: DType) -> Self {
        self.gemm_with_precision(false, other, false, precision)
    }

    pub fn gemm(self, ltrans: bool, other: Self, rtrans: bool) -> Self {
        self.gemm_with_precision(ltrans, other, rtrans, DType::F32)
    }

    pub fn gemm_with_precision(self, ltrans: bool, other: Self, rtrans: bool, precision: DType) -> Self {
        let is_float = |dtype| matches!(dtype, DType::F32 | DType::F16 | DType::Bf16);
        assert!(is_float(precision), "unsupported matmul precision {precision:?}");

        let cast = |node: Self| match node.ty().layout {
            Layout::Dense(dtype) if is_float(dtype) && dtype != precision => node.cast(precision),
            _ => node,
        };

        let lhs = cast(self);
        let rhs = cast(other);
        let lty = lhs.ty();
        let rty = rhs.ty();

        let ldtype = match lty.layout {
            Layout::Sparse(_) => unimplemented!("Sparse on left hand side of matmul!"),
            Layout::Dense(dtype) => dtype,
        };

        let rdtype = match rty.layout {
            Layout::Sparse(_) => {
                if ltrans || rtrans {
                    unimplemented!("Transposed SpMM!");
                }
                assert_eq!(precision, DType::F32, "half precision sparse matmul is not supported");
                return lhs.sparse_matmul(rhs);
            }
            Layout::Dense(dtype) => dtype,
        };

        let (m, n) = if ltrans { (lty.cols, lty.rows) } else { (lty.rows, lty.cols) };
        let (rn, k) = if rtrans { (rty.cols, rty.rows) } else { (rty.rows, rty.cols) };

        if ldtype != rdtype || n != rn {
            panic!("Matmul: {lty} @ {rty} is not possible!");
        }

        let matmul = Matmul { lbatch: lty.batch, rbatch: rty.batch, ltrans, rtrans, m, n, k, dtype: ldtype };
        Self { node: lhs.builder.add_op([lhs, rhs], matmul), ..lhs }
    }

    pub fn min(self, value: impl CoercesToModelNode<'a>) -> Self {
        self.binary(value.coerce(self.builder), CABinary::Min)
    }

    pub fn max(self, value: impl CoercesToModelNode<'a>) -> Self {
        self.binary(value.coerce(self.builder), CABinary::Max)
    }

    /// Apply `max(self, 0)`
    pub fn relu(self) -> Self {
        Self { node: self.builder.add_op([self], ReLU(self.ty())), ..self }
    }

    /// Apply `clamp(self, 0, 1)`
    pub fn crelu(self) -> Self {
        Self { node: self.builder.add_op([self], CReLU(self.ty())), ..self }
    }

    /// Apply `clamp(self, 0, 1)^2`
    pub fn screlu(self) -> Self {
        Self { node: self.builder.add_op([self], SCReLU(self.ty())), ..self }
    }

    /// Apply `max(self, 0)^2`
    pub fn sqrrelu(self) -> Self {
        Self { node: self.builder.add_op([self], SqrReLU(self.ty())), ..self }
    }

    /// Apply `1 / (1 + exp(-self))`
    pub fn sigmoid(self) -> Self {
        Self { node: self.builder.add_op([self], Sigmoid(self.ty())), ..self }
    }

    pub fn exp(self) -> Self {
        self.unary(Unary::Exp)
    }

    pub fn abs(self) -> Self {
        self.unary(Unary::Abs)
    }

    /// Apply `abs(self)^power`
    pub fn abs_pow(mut self, power: impl CoercesToModelNode<'a>) -> Self {
        let mut power = power.coerce(self.builder);
        (self, power) = self.broadcast_to_same(power);
        Self { node: self.builder.add_op([self, power], AbsPower(self.ty())), ..self }
    }

    /// Apply `(self - other)^2`
    pub fn squared_error(self, other: Self) -> Self {
        let diff = self - other;
        diff * diff
    }

    /// Apply `abs(self - other)^power`
    pub fn power_error(self, targets: Self, power: f32) -> Self {
        (self - targets).abs_pow(power)
    }

    pub fn softmax_crossentropy_loss(self, targets: Self) -> Self {
        let op = SoftmaxCrossEntropy(self.ty());
        Self { node: self.builder.add_op([self, targets], op), ..self }
    }

    /// Apply `clamp(self, min, max)`, but on the backwards pass
    /// the gradient is propagated as if this was a no-op
    pub fn clip_pass_through_grad(self, min: f32, max: f32) -> Self {
        let op = ClipPassThroughGrad(self.ty(), min, max);
        Self { node: self.builder.add_op([self], op), ..self }
    }

    /// Apply `round/truncate((self * scale)) / scale`, but on the backwards pass
    /// the gradient is propagated as if this was a no-op.
    pub fn faux_quantise(self, scale: f32, round: bool) -> Self {
        let Layout::Dense(dtype) = self.ty().layout else { panic!("Node is not dense!") };
        self.faux_quantise_about(scale, DValue::zero(dtype), round)
    }

    /// Apply `round/truncate(((self - zero_point) * scale)) / scale + zero_point`,
    /// but on the backwards pass the gradient is propagated as if this was a no-op.
    pub fn faux_quantise_about(self, scale: f32, zero_point: DValue, round: bool) -> Self {
        let op = FauxQuantise::new(self.ty(), scale.into(), zero_point, round);
        Self { node: self.builder.add_op([self], op), ..self }
    }

    pub fn concat(self, rhs: Self) -> Self {
        let sty = self.ty();
        let rty = rhs.ty();

        let Layout::Dense(dtype) = sty.layout else { panic!() };

        assert_eq!(sty.layout, rty.layout);
        assert_eq!(sty.cols, rty.cols);
        assert_eq!(sty.cols, 1);
        assert_eq!(sty.batch, rty.batch);

        let op = Concat::new(dtype, sty.rows, rty.rows, sty.batch);
        Self { node: self.builder.add_op([self, rhs], op), ..self }
    }

    /// Shorthand for `self[0, size / 2] * self[size / 2, size]`
    #[deprecated(note = "Intended use no longer applies as you should apply the slicing to the FT.")]
    pub fn pairwise_mul(self) -> Self {
        let size = self.ty().rows;
        self.slice_rows(0, size / 2) * self.slice_rows(size / 2, size)
    }

    /// Given `self` is an `M*B x 1` tensor, `indices` is a sparse `B x 1`
    /// tensor with `nnz == 1`, this operation applies
    /// ```text
    /// matmul(self.reshape(M, B), indices)
    /// ```
    /// Which can be viewed as selecting the chunk of size `M` from `self`
    /// that corresponds to the given index in `indices`
    pub fn select(mut self, mut indices: Self) -> Self {
        let sty = self.ty();
        let ity = indices.ty();

        assert_eq!(ity.layout, Layout::Sparse(1));
        assert_eq!(sty.cols, 1);
        assert_eq!(ity.cols, 1);

        let Layout::Dense(dtype) = sty.layout else { panic!() };

        let batched = sty.batch | ity.batch;
        match (sty.batch, ity.batch) {
            (false, true) => self = self.broadcast_across_batch(),
            (true, false) => indices = indices.broadcast_across_batch(),
            _ => {}
        }

        let op = SelectRows::new(dtype, sty.rows, ity.rows, batched);
        Self { node: self.builder.add_op([self, indices], op), ..self }
    }

    /// Extract `(end - start) x N` tensor from `M x N` tensor
    pub fn slice_rows(self, start: usize, end: usize) -> Self {
        let op = Slice::new(self.ty(), start, end, true);
        Self { node: self.builder.add_op([self], op), ..self }
    }
}

impl Add<Self> for ModelNode<'_> {
    type Output = Self;

    fn add(self, rhs: Self) -> Self::Output {
        self.binary(rhs, CABinary::Add)
    }
}

impl Sub<Self> for ModelNode<'_> {
    type Output = Self;

    fn sub(self, rhs: Self) -> Self::Output {
        self + (-rhs)
    }
}

impl<'a> Add<ModelNode<'a>> for f32 {
    type Output = ModelNode<'a>;

    fn add(self, rhs: ModelNode<'a>) -> Self::Output {
        rhs.builder.scalar(self) + rhs
    }
}

impl Add<f32> for ModelNode<'_> {
    type Output = Self;

    fn add(self, rhs: f32) -> Self::Output {
        rhs + self
    }
}

impl Neg for ModelNode<'_> {
    type Output = Self;

    fn neg(self) -> Self::Output {
        -1.0 * self
    }
}

impl<'a> Sub<ModelNode<'a>> for f32 {
    type Output = ModelNode<'a>;

    fn sub(self, rhs: ModelNode<'a>) -> Self::Output {
        self + (-1.0 * rhs)
    }
}

impl Sub<f32> for ModelNode<'_> {
    type Output = Self;

    fn sub(self, rhs: f32) -> Self::Output {
        self + (-rhs)
    }
}

impl<'a> Mul<ModelNode<'a>> for f32 {
    type Output = ModelNode<'a>;

    fn mul(self, rhs: ModelNode<'a>) -> Self::Output {
        rhs.builder.scalar(self) * rhs
    }
}

impl<'a> Mul<ModelNode<'a>> for ModelNode<'a> {
    type Output = ModelNode<'a>;

    fn mul(self, rhs: ModelNode<'a>) -> Self::Output {
        self.binary(rhs, CABinary::Mul)
    }
}

impl Mul<f32> for ModelNode<'_> {
    type Output = Self;

    fn mul(self, rhs: f32) -> Self::Output {
        rhs * self
    }
}

impl Div<f32> for ModelNode<'_> {
    type Output = Self;

    fn div(self, rhs: f32) -> Self::Output {
        (1.0 / rhs) * self
    }
}

#[allow(clippy::suspicious_arithmetic_impl)]
impl<'a> Div<ModelNode<'a>> for f32 {
    type Output = ModelNode<'a>;

    fn div(self, rhs: ModelNode<'a>) -> Self::Output {
        self * rhs.unary(Unary::Reciprocal)
    }
}

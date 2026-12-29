pub mod autograd;
mod constant;
mod index;
mod linear;
mod pointwise;
mod subgraph;

use std::{any::Any, collections::BTreeSet, fmt::Debug, rc::Rc};

pub use constant::{Constant, ScalarConstant};
pub use index::{
    broadcast::BroadcastAcrossDimension,
    gather::{GatherRows, GatherRowsBwd},
    pad::PadAcrossDimension,
    select::{Select, SelectPad},
    slice::SliceAcrossDimension,
    transpose::Transpose,
};
pub use linear::{
    matmul::{Matmul, MatrixLayout},
    reduce::{ReduceAcrossDimension, Reduction},
    sparse::{SparseMatmul, SparseMatmulBwd, SparseMatmulBwdMulti},
};
pub use pointwise::{
    binary::{CABinary, CABinaryOp, Power},
    copy::CopyOp,
    unary::{Unary, UnaryOp},
};
pub use subgraph::SubGraph;

use crate::{
    ir::Operation,
    tensor::{IRTrace, TNode, TType, TValue},
};

pub trait OpType: Any + Debug + 'static {
    fn opname(&self) -> String;

    fn inputs(&self) -> Vec<TType>;

    fn outputs(&self) -> Vec<TType>;

    /// Returns true if self is provably equal to other
    fn equals(&self, _other: &TensorOp) -> bool {
        false
    }

    /// Evaluates the operation given concrete inputs and sized
    /// output buffers. Returns false if not available.
    fn evaluate(&self, _inputs: Vec<&TValue>, _outputs: Vec<&mut TValue>) -> bool {
        false
    }

    fn commutating_groups(&self) -> Vec<BTreeSet<usize>> {
        Vec::new()
    }

    fn backward<'a>(&self, _inputs: Vec<TNode<'a>>, _output_grads: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        Err(format!("Gradient not implemented for {}", self.opname()).into())
    }

    /// If set, the op is displayed in `TensorIR` output as a call to the given name,
    /// followed by the subgraph as a closure, instead of by `opname`.
    fn as_closure(&self) -> Option<(&str, &SubGraph)> {
        None
    }
}

#[derive(Clone, Debug)]
pub struct TensorOp(pub Rc<dyn OpType>);

impl Operation<TType> for TensorOp {
    fn opname(&self) -> String {
        self.0.opname()
    }

    fn inputs(&self) -> Vec<TType> {
        self.0.inputs()
    }

    fn outputs(&self) -> Vec<TType> {
        self.0.outputs()
    }
}

impl TensorOp {
    pub fn new(op: impl OpType) -> Self {
        Self(Rc::new(op))
    }

    pub fn opname(&self) -> String {
        self.0.opname()
    }

    pub fn inputs(&self) -> Vec<TType> {
        self.0.inputs()
    }

    pub fn outputs(&self) -> Vec<TType> {
        self.0.outputs()
    }

    pub fn downcast_rc<T: OpType>(input: &Rc<dyn OpType>) -> Option<&T> {
        let op: &dyn Any = input.as_ref();
        op.downcast_ref::<T>()
    }

    pub fn downcast<T: OpType>(&self) -> Option<&T> {
        Self::downcast_rc::<T>(&self.0)
    }

    pub fn is_input(&self) -> bool {
        self.downcast::<Input>().is_some()
    }
}

#[derive(Debug)]
pub struct Input(pub TType);

impl OpType for Input {
    fn opname(&self) -> String {
        format!("leaf<{:?}>", self.0)
    }

    fn inputs(&self) -> Vec<TType> {
        Vec::new()
    }

    fn outputs(&self) -> Vec<TType> {
        vec![self.0]
    }

    fn equals(&self, _: &TensorOp) -> bool {
        false
    }

    fn backward<'a>(&self, _inputs: Vec<TNode<'a>>, _output_grads: Vec<TNode<'a>>) -> Result<Vec<TNode<'a>>, IRTrace> {
        Ok(Vec::new())
    }
}

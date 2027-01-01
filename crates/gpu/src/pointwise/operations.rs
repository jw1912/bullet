use std::num::NonZeroU8;

use bullet_compiler::{
    ir::Operation,
    tensor::{
        DType, DValue, Size,
        operation::{CABinary, Unary},
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PType {
    Pointer(DType),
    Variable { ty: DType, p2size: u8 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemIO {
    pub buf_ty: DType,
    pub p2size: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PointwiseOp {
    Buffer(DType, Size),
    Read(MemIO),
    /// Same as `Read`, of data shared by many threads, so (mostly) read from cache
    ReadCached(MemIO),
    ConditionalRead(MemIO, DValue),
    Write(MemIO),
    #[allow(unused)]
    AtomicAdd(MemIO),
    /// Sum a value over all elements held by all threads of a warp,
    /// then atomically add that to memory once per warp
    WarpSumAtomicAdd(MemIO),
    /// Same as `WarpSumAtomicAdd` for each of `count` values at once, into consecutive
    /// elements starting from the index
    WarpSumsAtomicAdd(MemIO, u8),
    Unary {
        ty: DType,
        p2size: u8,
        op: Unary,
    },
    Binary {
        ty: DType,
        p2size: u8,
        op: CABinary,
    },
    Power {
        p2size: u8,
    },
    Constant {
        value: DValue,
        p2size: u8,
    },
    ThreadId,
    Div,
    Rem,
    Broadcast(DType, NonZeroU8),
    SpMM {
        nnz: usize,
        rows: usize,
        cols: usize,
        stride: usize,
        offset: usize,
        ty: DType,
        p2size: u8,
    },
    SpMMT {
        nnz: usize,
        rows: usize,
        cols: usize,
        stride: usize,
        offset: usize,
        ty: DType,
    },
    /// Keep a gradient for `SparseMatmulBwdSorted`
    Stage(usize),
    /// Sum over all threads that handle the same row,
    /// only in kernels with a `SparseMatmulBwdSorted`
    SumRows(usize),
    GatherRows {
        rows: usize,
        cols: usize,
        ty: DType,
        p2size: u8,
    },
    GatherRowsBwd {
        rows: usize,
        cols: usize,
        ty: DType,
    },
}

impl PointwiseOp {
    pub fn is_unique(&self) -> bool {
        self.outputs().is_empty() || matches!(self, Self::Buffer(_, _))
    }
}

impl Operation<PType> for PointwiseOp {
    fn opname(&self) -> String {
        format!("{self:?}").to_lowercase()
    }

    fn inputs(&self) -> Vec<PType> {
        match *self {
            Self::Read(io) | Self::ReadCached(io) => {
                vec![PType::Pointer(io.buf_ty), PType::Variable { ty: DType::I32, p2size: 0 }]
            }
            Self::ConditionalRead(io, _) => {
                vec![
                    PType::Pointer(io.buf_ty),
                    PType::Variable { ty: DType::I32, p2size: 0 },
                    PType::Variable { ty: DType::I32, p2size: 0 },
                ]
            }
            Self::Write(io) | Self::AtomicAdd(io) | Self::WarpSumAtomicAdd(io) => {
                vec![
                    PType::Pointer(io.buf_ty),
                    PType::Variable { ty: DType::I32, p2size: 0 },
                    PType::Variable { ty: io.buf_ty, p2size: io.p2size },
                ]
            }
            Self::WarpSumsAtomicAdd(io, count) => {
                let mut inputs = vec![PType::Pointer(io.buf_ty), PType::Variable { ty: DType::I32, p2size: 0 }];
                inputs.extend(std::iter::repeat_n(PType::Variable { ty: io.buf_ty, p2size: io.p2size }, count.into()));
                inputs
            }
            Self::Unary { ty, p2size, .. } => vec![PType::Variable { ty, p2size }],
            Self::Binary { ty, p2size, .. } => vec![PType::Variable { ty, p2size }; 2],
            Self::Power { p2size } => vec![PType::Variable { ty: DType::F32, p2size }; 2],
            Self::Constant { .. } | Self::Buffer { .. } | Self::ThreadId => Vec::new(),
            Self::Div | Self::Rem => vec![PType::Variable { ty: DType::I32, p2size: 0 }; 2],
            Self::Broadcast(ty, _) => vec![PType::Variable { ty, p2size: 0 }],
            Self::Stage(_) | Self::SumRows(_) => vec![PType::Variable { ty: DType::F32, p2size: 0 }],
            Self::SpMM { ty, .. } | Self::GatherRows { ty, .. } => {
                vec![PType::Pointer(ty), PType::Pointer(DType::I32), PType::Variable { ty: DType::I32, p2size: 0 }]
            }
            Self::SpMMT { ty, .. } | Self::GatherRowsBwd { ty, .. } => vec![
                PType::Pointer(ty),
                PType::Pointer(DType::I32),
                PType::Variable { ty: DType::I32, p2size: 0 },
                PType::Variable { ty, p2size: 0 },
            ],
        }
    }

    fn outputs(&self) -> Vec<PType> {
        match *self {
            Self::Buffer(ty, _) => vec![PType::Pointer(ty)],
            Self::Read(io) | Self::ReadCached(io) => vec![PType::Variable { ty: io.buf_ty, p2size: io.p2size }],
            Self::ConditionalRead(io, _) => vec![PType::Variable { ty: io.buf_ty, p2size: io.p2size }],
            Self::Write(_)
            | Self::AtomicAdd(_)
            | Self::WarpSumAtomicAdd(_)
            | Self::WarpSumsAtomicAdd(_, _)
            | Self::SpMMT { .. }
            | Self::GatherRowsBwd { .. }
            | Self::Stage(_)
            | Self::SumRows(_) => Vec::new(),
            Self::Unary { ty, p2size, op } => vec![PType::Variable { ty: op.dtype(ty).unwrap(), p2size }],
            Self::Binary { ty, p2size, .. } => vec![PType::Variable { ty, p2size }],
            Self::Power { p2size } => vec![PType::Variable { ty: DType::F32, p2size }],
            Self::Constant { value, p2size } => vec![PType::Variable { ty: value.dtype(), p2size }],
            Self::ThreadId => vec![PType::Variable { ty: DType::I32, p2size: 0 }],
            Self::Div | Self::Rem => vec![PType::Variable { ty: DType::I32, p2size: 0 }],
            Self::Broadcast(ty, p2size) => vec![PType::Variable { ty, p2size: p2size.get() }],
            Self::SpMM { ty, p2size, .. } | Self::GatherRows { ty, p2size, .. } => vec![PType::Variable { ty, p2size }],
        }
    }
}

use std::{
    collections::{BTreeMap, BTreeSet},
    fmt::{self, Write},
};

use bullet_compiler::{
    ir::{IR, IRError, NodeId, TypeSystem},
    tensor::{
        DType, DValue, IRTrace, Size, TType,
        operation::{CABinary, GatherRows, SparseMatmul, Unary},
    },
};

use crate::{
    kernel::KernelSrc,
    pointwise::{
        operations::{MemIO, PType, PointwiseOp},
        sparse::{self, SparseMatmulBwdSorted, StagedBwd},
        write::{code_str, half_conversions, tystr},
    },
    runtime::{CUDA_WARP_SIZE, DeviceProps, Dialect, Dim3},
};

/// Threads of kernels with sparse matmuls are laid out by slices of this many rows, so that
/// the threads in flight all read the same slice of the weights, and the rows of features
/// shared between nearby positions are reused from L1.
///
/// Even when vectorised a slice is whole warps, so each warp still handles consecutive
/// elements (as warp sums need).
const SPMM_SLICE_ROWS: usize = 128;
const _: () = assert!(SPMM_SLICE_ROWS / 4 >= CUDA_WARP_SIZE);

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Pointwise;
impl TypeSystem for Pointwise {
    type Type = PType;
    type OpData = PointwiseOp;
}

#[derive(Clone, Debug)]
pub struct PointwiseIR {
    ir: IR<Pointwise>,
    size: Size,
    tid: NodeId,
    bufs: Vec<NodeId>,
    read_from: BTreeSet<NodeId>,
    written_to: BTreeSet<NodeId>,
    needs_zero: BTreeSet<NodeId>,
    /// The kernel is laid out around these if present (which are all laid out the same),
    /// alongside their `[weights, pairs, counts]` and the slot each of their terms is staged in
    sorted_bwds: Vec<(SparseMatmulBwdSorted, [NodeId; 3], Vec<usize>)>,
    /// Number of gradients staged for `sorted_bwds`, see `sparse::StageLayout`
    staged: usize,
    /// Destinations of each `SumRows`
    row_sums: Vec<NodeId>,
    /// The order to handle batch elements in, alongside the number of threads for each
    order: Option<(NodeId, usize)>,
}

impl PointwiseIR {
    pub fn new(size: Size) -> Result<Self, IRError> {
        let mut ir = IR::default();

        let [tid] = ir.add_op([], PointwiseOp::ThreadId)?[..] else {
            return Err("Invalid number outputs!".into());
        };

        Ok(Self {
            ir,
            tid,
            size,
            bufs: Vec::new(),
            read_from: BTreeSet::new(),
            written_to: BTreeSet::new(),
            needs_zero: BTreeSet::new(),
            sorted_bwds: Vec::new(),
            staged: 0,
            row_sums: Vec::new(),
            order: None,
        })
    }

    pub fn tid(&self) -> NodeId {
        self.tid
    }

    /// Number of threads this kernel is launched with
    pub fn size(&self) -> Size {
        self.size
    }

    /// Type of the given node
    pub fn ty(&self, node: NodeId) -> Result<PType, IRError> {
        Ok(self.ir.node(node)?.ty())
    }

    pub fn add_buf(&mut self, ty: TType) -> NodeId {
        let node = self.ir.add_op([], PointwiseOp::Buffer(ty.dtype(), ty.size())).unwrap()[0];
        self.bufs.push(node);
        node
    }

    pub fn add_const(&mut self, value: DValue, p2size: u8) -> NodeId {
        self.ir.add_op([], PointwiseOp::Constant { value, p2size }).unwrap()[0]
    }

    pub fn read(&mut self, buf: NodeId, idx: NodeId, p2size: u8) -> Result<NodeId, IRError> {
        self.read_with(buf, idx, p2size, PointwiseOp::Read)
    }

    /// Same as [`PointwiseIR::read`], of data shared by many threads, which therefore counts
    /// for little in the memory cost, see [`PointwiseIR::estimate_memory_cost`]
    pub fn read_cached(&mut self, buf: NodeId, idx: NodeId, p2size: u8) -> Result<NodeId, IRError> {
        self.read_with(buf, idx, p2size, PointwiseOp::ReadCached)
    }

    fn read_with(
        &mut self,
        buf: NodeId,
        idx: NodeId,
        p2size: u8,
        op: impl FnOnce(MemIO) -> PointwiseOp,
    ) -> Result<NodeId, IRError> {
        let PType::Pointer(buf_ty) = self.ir.node(buf)?.ty() else {
            return Err("Only buffers allowed as input here!".into());
        };

        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(idx)?.ty() else {
            return Err("Only scalar integers allowed as indices!".into());
        };

        let io = MemIO { buf_ty, p2size };

        self.read_from.insert(buf);
        self.ir.add_op([buf, idx], op(io)).map(|x| x[0])
    }

    pub fn conditional_read(
        &mut self,
        buf: NodeId,
        idx: NodeId,
        cond: NodeId,
        fallback: DValue,
        p2size: u8,
    ) -> Result<NodeId, IRError> {
        let PType::Pointer(buf_ty) = self.ir.node(buf)?.ty() else {
            return Err("Only buffers allowed as input here!".into());
        };

        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(idx)?.ty() else {
            return Err("Only scalar integers allowed as indices!".into());
        };

        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(cond)?.ty() else {
            return Err("Only scalar integers allowed as condition!".into());
        };

        if fallback.dtype() != buf_ty {
            return Err("Fallback value does not match dtype!".into());
        }

        let io = MemIO { buf_ty, p2size };

        self.read_from.insert(buf);
        self.ir.add_op([buf, idx, cond], PointwiseOp::ConditionalRead(io, fallback)).map(|x| x[0])
    }

    pub fn write(&mut self, buf: NodeId, idx: NodeId, val: NodeId) -> Result<(), IRError> {
        let PType::Pointer(buf_ty) = self.ir.node(buf)?.ty() else {
            return Err("Only buffers allowed as input here!".into());
        };

        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(idx)?.ty() else {
            return Err("Only scalar integers allowed as indices!".into());
        };

        let PType::Variable { ty: cmp_ty, p2size } = self.ir.node(val)?.ty() else {
            return Err("Mismatched types!".into());
        };

        if cmp_ty != buf_ty {
            return Err("Mismatched buffer and value types!".into());
        }

        let io = MemIO { buf_ty, p2size };

        self.written_to.insert(buf);
        self.ir.add_op([buf, idx, val], PointwiseOp::Write(io)).map(|_| ())
    }

    pub fn atomic_add(&mut self, buf: NodeId, idx: NodeId, val: NodeId) -> Result<(), IRError> {
        self.accumulate(buf, idx, val, PointwiseOp::AtomicAdd)
    }

    /// `idx` must be the same for all threads in a warp, and every thread in a warp
    /// must be active, i.e. the number of threads launched must be a multiple of the
    /// warp size
    pub fn warp_sum_atomic_add(&mut self, buf: NodeId, idx: NodeId, val: NodeId) -> Result<(), IRError> {
        if !self.size.is_multiple_of(CUDA_WARP_SIZE.into()) {
            return Err("Warp sums require whole warps!".into());
        }

        self.accumulate(buf, idx, val, PointwiseOp::WarpSumAtomicAdd)
    }

    /// Same as [`PointwiseIR::warp_sum_atomic_add`] for each of `vals`, into consecutive
    /// elements starting from `idx`
    pub fn warp_sums_atomic_add(&mut self, buf: NodeId, idx: NodeId, vals: &[NodeId]) -> Result<(), IRError> {
        if !self.size.is_multiple_of(CUDA_WARP_SIZE.into()) {
            return Err("Warp sums require whole warps!".into());
        }

        let count = u8::try_from(vals.len()).ok().filter(|&x| x > 0 && usize::from(x) <= CUDA_WARP_SIZE);
        let Some(count) = count else { return Err("Unsupported number of warp sums!".into()) };

        let mut io = None;
        for &val in vals {
            let this = self.accumulated_io(buf, idx, val)?;
            if io.is_some_and(|io| io != this) {
                return Err("Mismatched types!".into());
            }
            io = Some(this);
        }

        self.written_to.insert(buf);
        self.needs_zero.insert(buf);
        let inputs = [buf, idx].into_iter().chain(vals.iter().copied()).collect::<Vec<_>>();
        self.ir.add_op(inputs, PointwiseOp::WarpSumsAtomicAdd(io.unwrap(), count)).map(|_| ())
    }

    fn accumulate(
        &mut self,
        buf: NodeId,
        idx: NodeId,
        val: NodeId,
        op: impl FnOnce(MemIO) -> PointwiseOp,
    ) -> Result<(), IRError> {
        let io = self.accumulated_io(buf, idx, val)?;
        self.written_to.insert(buf);
        self.needs_zero.insert(buf);
        self.ir.add_op([buf, idx, val], op(io)).map(|_| ())
    }

    fn accumulated_io(&self, buf: NodeId, idx: NodeId, val: NodeId) -> Result<MemIO, IRError> {
        let PType::Pointer(buf_ty) = self.ir.node(buf)?.ty() else {
            return Err("Only buffers allowed as input here!".into());
        };

        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(idx)?.ty() else {
            return Err("Only scalar integers allowed as indices!".into());
        };

        let PType::Variable { ty: cmp_ty, p2size } = self.ir.node(val)?.ty() else {
            return Err("Mismatched types!".into());
        };

        if cmp_ty != buf_ty {
            return Err("Mismatched buffer and value types!".into());
        }

        Ok(MemIO { buf_ty, p2size })
    }

    pub fn broadcast(&mut self, node: NodeId, p2size: u8) -> Result<NodeId, IRError> {
        let PType::Variable { ty, p2size: 0 } = self.ir.node(node)?.ty() else {
            return Err("Only scalar variables allowed in broadcast!".into());
        };

        self.ir.add_op([node], PointwiseOp::Broadcast(ty, p2size.try_into().unwrap())).map(|x| x[0])
    }

    pub fn unary(&mut self, node: NodeId, op: Unary) -> Result<NodeId, IRError> {
        let PType::Variable { ty, p2size } = self.ir.node(node)?.ty() else {
            return Err("Only variables allowed in unary ops!".into());
        };

        if op.is_integer_half_cast(ty) {
            return Err("Cannot cast between integer and half precision types!".into());
        }

        if op.dtype(ty).is_none() {
            return Err("Unary op failed type check!".into());
        }

        self.ir.add_op([node], PointwiseOp::Unary { ty, p2size, op }).map(|x| x[0])
    }

    pub fn binary(&mut self, lhs: NodeId, rhs: NodeId, op: CABinary) -> Result<NodeId, IRError> {
        let PType::Variable { ty, p2size } = self.ir.node(lhs)?.ty() else {
            return Err("Only variables allowed in unary ops!".into());
        };

        let PType::Variable { ty: ty2, p2size: p2size2 } = self.ir.node(rhs)?.ty() else {
            return Err("Only variables allowed in unary ops!".into());
        };

        if ty != ty2 || p2size != p2size2 {
            return Err("Mismatched types!".into());
        }

        self.ir.add_op([lhs, rhs], PointwiseOp::Binary { ty, p2size, op }).map(|x| x[0])
    }

    pub fn powf(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId, IRError> {
        let PType::Variable { ty: DType::F32, p2size } = self.ir.node(lhs)?.ty() else {
            return Err("Only variables allowed in unary ops!".into());
        };

        let PType::Variable { ty: DType::F32, p2size: p2size2 } = self.ir.node(rhs)?.ty() else {
            return Err("Only variables allowed in unary ops!".into());
        };

        if p2size != p2size2 {
            return Err("Mismatched types!".into());
        }

        self.ir.add_op([lhs, rhs], PointwiseOp::Power { p2size }).map(|x| x[0])
    }

    pub fn div(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId, IRError> {
        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(lhs)?.ty() else {
            return Err("Only scalar integer variables allowed in div!".into());
        };

        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(rhs)?.ty() else {
            return Err("Only scalar integer variables allowed in div!".into());
        };

        self.ir.add_op([lhs, rhs], PointwiseOp::Div).map(|x| x[0])
    }

    pub fn rem(&mut self, lhs: NodeId, rhs: NodeId) -> Result<NodeId, IRError> {
        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(lhs)?.ty() else {
            return Err("Only scalar integer variables allowed in rem!".into());
        };

        let PType::Variable { ty: DType::I32, p2size: 0 } = self.ir.node(rhs)?.ty() else {
            return Err("Only scalar integer variables allowed in rem!".into());
        };

        self.ir.add_op([lhs, rhs], PointwiseOp::Rem).map(|x| x[0])
    }

    pub fn sparse_matmul(
        &mut self,
        weights: NodeId,
        indices: NodeId,
        p2size: u8,
        matmul: SparseMatmul,
    ) -> Result<NodeId, IRError> {
        let PType::Pointer(ty) = self.ir.node(weights)?.ty() else {
            return Err("Only pointer allowed!".into());
        };

        let PType::Pointer(DType::I32) = self.ir.node(indices)?.ty() else {
            return Err("Only integer pointer allowed!".into());
        };

        let op = PointwiseOp::SpMM {
            nnz: matmul.nnz().get(),
            rows: matmul.rows().get(),
            cols: matmul.cols().get(),
            stride: matmul.stride().get(),
            offset: matmul.offset(),
            ty,
            p2size,
        };

        self.read_from.insert(weights);
        self.read_from.insert(indices);
        self.ir.add_op([weights, indices, self.tid], op).map(|x| x[0])
    }

    pub fn sparse_matmul_bwd(
        &mut self,
        weights: NodeId,
        indices: NodeId,
        gradients: NodeId,
        matmul: SparseMatmul,
    ) -> Result<(), IRError> {
        let PType::Pointer(ty) = self.ir.node(weights)?.ty() else {
            return Err("Only pointer allowed!".into());
        };

        let PType::Pointer(DType::I32) = self.ir.node(indices)?.ty() else {
            return Err("Only integer pointer allowed!".into());
        };

        let op = PointwiseOp::SpMMT {
            nnz: matmul.nnz().get(),
            rows: matmul.rows().get(),
            cols: matmul.cols().get(),
            stride: matmul.stride().get(),
            offset: matmul.offset(),
            ty,
        };

        self.needs_zero.insert(weights);
        self.read_from.insert(indices);
        self.written_to.insert(weights);
        self.ir.add_op([weights, indices, self.tid, gradients], op).map(|_| ())
    }

    /// Stage `gradient` for use by sparse backwards, returning the slot it is staged in
    pub fn stage(&mut self, gradient: NodeId) -> Result<usize, IRError> {
        let slot = self.staged;
        self.ir.add_op([gradient], PointwiseOp::Stage(slot))?;
        self.staged += 1;
        Ok(slot)
    }

    /// `sorted` are the outputs of `SortSparseIndices`, and `slots` where the gradient of each term is staged
    pub fn sparse_matmul_bwd_sorted(
        &mut self,
        weights: NodeId,
        sorted: [NodeId; 2],
        slots: Vec<usize>,
        bwd: SparseMatmulBwdSorted,
    ) -> Result<(), IRError> {
        if self.sorted_bwds.first().is_some_and(|(first, ..)| !first.same_layout(&bwd)) {
            return Err("Sparse backwards in one kernel must be laid out the same!".into());
        }

        if slots.len() != bwd.terms.len() || slots.iter().any(|&slot| slot >= self.staged) {
            return Err("Invalid staged gradients!".into());
        }

        self.needs_zero.insert(weights);
        self.written_to.insert(weights);
        self.read_from.extend(sorted);
        self.sorted_bwds.push((bwd, [weights, sorted[0], sorted[1]], slots));
        Ok(())
    }

    /// Handle batch elements, each of `per_element` threads, in the order given by `buf`, a permutation of
    /// the batch - only a hint, as this doesn't change the result. With more than one order, the first is used.
    pub fn order_by(&mut self, buf: NodeId, per_element: usize) -> Result<(), IRError> {
        let PType::Pointer(DType::I32) = self.ir.node(buf)?.ty() else {
            return Err("Order must be a buffer of integers!".into());
        };

        if !self.size.get().is_multiple_of(per_element) || !per_element.is_multiple_of(CUDA_WARP_SIZE) {
            return Err("Batch elements must each be whole warps!".into());
        }

        if self.order.is_none() {
            self.read_from.insert(buf);
            self.order = Some((buf, per_element));
        }

        Ok(())
    }

    /// Accumulate `value` into `buf[row]`, only in kernels with a `SparseMatmulBwdSorted`
    pub fn sum_rows(&mut self, buf: NodeId, value: NodeId) -> Result<(), IRError> {
        self.ir.add_op([value], PointwiseOp::SumRows(self.row_sums.len()))?;
        self.row_sums.push(buf);
        self.needs_zero.insert(buf);
        self.written_to.insert(buf);
        Ok(())
    }

    pub fn gather_rows(
        &mut self,
        matrix: NodeId,
        indices: NodeId,
        p2size: u8,
        gather: GatherRows,
    ) -> Result<NodeId, IRError> {
        let PType::Pointer(ty) = self.ir.node(matrix)?.ty() else {
            return Err("Only pointer allowed!".into());
        };

        let PType::Pointer(DType::I32) = self.ir.node(indices)?.ty() else {
            return Err("Only integer pointer allowed!".into());
        };

        let op = PointwiseOp::GatherRows { rows: gather.rows.get(), cols: gather.cols.get(), ty, p2size };

        self.read_from.insert(matrix);
        self.read_from.insert(indices);
        self.ir.add_op([matrix, indices, self.tid], op).map(|x| x[0])
    }

    pub fn gather_rows_bwd(
        &mut self,
        matrix: NodeId,
        indices: NodeId,
        values: NodeId,
        gather: GatherRows,
    ) -> Result<(), IRError> {
        let PType::Pointer(ty) = self.ir.node(matrix)?.ty() else {
            return Err("Only pointer allowed!".into());
        };

        let PType::Pointer(DType::I32) = self.ir.node(indices)?.ty() else {
            return Err("Only integer pointer allowed!".into());
        };

        let op = PointwiseOp::GatherRowsBwd { rows: gather.rows.get(), cols: gather.cols.get(), ty };

        self.needs_zero.insert(matrix);
        self.read_from.insert(indices);
        self.written_to.insert(matrix);
        self.ir.add_op([matrix, indices, self.tid, values], op).map(|_| ())
    }

    pub fn eliminate_common_subexprs(&mut self) -> Result<(), IRTrace> {
        let mut seen: BTreeMap<Vec<NodeId>, Vec<(PointwiseOp, Vec<NodeId>)>> = BTreeMap::new();

        for id in self.ir.topo_order_ops()? {
            let op = self.ir.op(id)?.clone();

            if op.data().is_unique() {
                continue;
            }

            let bucket = seen.entry(op.inputs().to_vec()).or_default();

            if let Some((_, outs)) = bucket.iter().find(|(data, _)| data == op.data()) {
                for (&keep, &dup) in outs.iter().zip(op.outputs()) {
                    self.ir.replace_input_no_cycle_check(keep, dup)?;
                }

                self.ir.remove_op(id)?;
            } else {
                bucket.push((*op.data(), op.outputs().to_vec()));
            }
        }

        Ok(())
    }

    /// If threads are laid out by slices of rows (see [`SPMM_SLICE_ROWS`]), the number of threads
    /// for each position, and in each slice of a position
    fn spmm_slices(&self, props: &DeviceProps) -> Option<(usize, usize)> {
        // sorted backwards have their own layout, and ROCm loads indices once for each wave,
        // assuming it handles a single position
        if !self.sorted_bwds.is_empty() || props.dialect() != Dialect::CudaHip || props.is_rocm() {
            return None;
        }

        let mut slices = None;
        for op in self.ir.operations() {
            if let PointwiseOp::SpMM { rows, p2size, .. } = *op.data() {
                let these = (rows >> p2size, SPMM_SLICE_ROWS >> p2size);
                if !rows.is_multiple_of(SPMM_SLICE_ROWS) || slices.is_some_and(|x| x != these) {
                    return None;
                }
                slices = Some(these);
            }
        }

        slices.filter(|&(rows, slice)| rows > slice && self.size.get().is_multiple_of(rows))
    }

    pub fn source_code(&self, kernel_name: &str, props: &DeviceProps) -> Result<String, fmt::Error> {
        let name = |id: NodeId| format!("n{}", id.inner());
        let mut code = String::new();
        let slices = self.spmm_slices(props);
        // sorted backwards have their own layout
        let cuda = props.dialect() == Dialect::CudaHip && !props.is_rocm();
        let order = self.order.filter(|_| self.sorted_bwds.is_empty() && cuda);

        for op_id in self.ir.topo_order_ops().unwrap() {
            let op = self.ir.op(op_id).unwrap();

            if !matches!(op.data(), PointwiseOp::Buffer { .. }) {
                let mut src = match op.data() {
                    PointwiseOp::ThreadId if !self.sorted_bwds.is_empty() => "const int OUT1 = tid;".to_string(),
                    PointwiseOp::ThreadId if slices.is_some() || order.is_some() => {
                        let size = self.size.get();
                        let mut src = format!(
                            "\
const int idx_in_grid = blockIdx.x + blockIdx.y * gridDim.x + blockIdx.z * gridDim.x * gridDim.y;
const int UNIQ1 = idx_in_grid * blockDim.x + threadIdx.x;
if (UNIQ1 >= {size}) return;
"
                        );

                        let laid_out = if let Some((rows, slice)) = slices {
                            let per_slice = size / rows * slice;
                            src += &format!(
                                "\
// laid out by slices of rows, which are each handled for every position in turn
const int UNIQ2 = UNIQ1 % {per_slice} / {slice} * {rows} + UNIQ1 / {per_slice} * {slice} + UNIQ1 % {slice};
"
                            );
                            "UNIQ2"
                        } else {
                            "UNIQ1"
                        };

                        if let Some((buf, per)) = order {
                            let buf = name(buf);
                            src += &format!(
                                "\
// with batch elements in the given order
const int OUT1 = {buf}[{laid_out} / {per}] * {per} + {laid_out} % {per};"
                            );
                        } else {
                            src += &format!("const int OUT1 = {laid_out};");
                        }

                        src
                    }
                    &data => code_str(data, self.size, props).unwrap(),
                };

                // in reverse, so that e.g. `IN1` doesn't replace the start of `IN10`
                for (i, &id) in op.inputs().iter().enumerate().rev() {
                    src = src.replace(&format!("IN{}", i + 1), &name(id));
                }

                for (i, &id) in op.outputs().iter().enumerate() {
                    src = src.replace(&format!("OUT{}", i + 1), &name(id));
                }

                src = src.replace("UNIQ", &format!("uniq_{}_", op_id.inner()));

                writeln!(&mut code, "{src}")?;
            }
        }

        if !self.sorted_bwds.is_empty() {
            let sums = self.row_sums.iter().map(|&buf| name(buf)).collect::<Vec<_>>();
            let bwds = self.sorted_bwds.iter().map(|(bwd, bufs, slots)| StagedBwd { bwd, bufs: bufs.map(name), slots });
            code = sparse::wrap_body(bwds.collect(), &code, &sums);
        }

        let mut src = String::new();

        let uses_half = self.ir.operations().any(|op| match *op.data() {
            PointwiseOp::Unary { ty, op: Unary::Cast(cast), .. } => {
                [ty, cast].iter().any(|t| matches!(t, DType::F16 | DType::Bf16))
            }
            _ => false,
        });

        match props.dialect() {
            Dialect::CudaHip => {
                if uses_half {
                    writeln!(&mut src, "{}", half_conversions(props))?;
                }

                write!(&mut src, "extern \"C\" __global__ void {kernel_name}(")?;

                for (i, &input) in self.bufs.iter().enumerate() {
                    let comma = if i > 0 { ", " } else { "" };
                    let PType::Pointer(ty) = self.ir.node(input).unwrap().ty() else { panic!() };
                    write!(&mut src, "{comma}{}* {}", tystr(ty), name(input))?;
                }
            }
            Dialect::Msl => {
                writeln!(&mut src, "#include <metal_stdlib>")?;
                writeln!(&mut src, "using namespace metal;")?;
                writeln!(&mut src)?;

                if uses_half {
                    writeln!(&mut src, "{}", half_conversions(props))?;
                }

                write!(&mut src, "kernel void {kernel_name}(")?;

                for (i, &input) in self.bufs.iter().enumerate() {
                    let comma = if i > 0 { ", " } else { "" };
                    let PType::Pointer(ty) = self.ir.node(input).unwrap().ty() else { panic!() };
                    write!(&mut src, "{comma}device {}* {} [[buffer({i})]]", tystr(ty), name(input))?;
                }

                let comma = if !self.bufs.is_empty() { ", " } else { "" };
                write!(&mut src, "{comma}uint metal_tid [[thread_position_in_grid]]")?;
            }
        }

        writeln!(&mut src, ") {{")?;

        for line in code.lines() {
            writeln!(&mut src, "    {line}")?;
        }

        writeln!(&mut src, "}}")?;

        Ok(src)
    }

    pub fn estimate_memory_cost(&self) -> Result<Size, IRError> {
        let mut cost = 0;

        let estcost = |bytes, p2size| bytes * [8, 7, 6][usize::from(p2size)];

        for op in self.ir.operations() {
            use PointwiseOp as P;
            match *op.data() {
                P::Read(io) | P::Write(io) | P::AtomicAdd(io) | P::ConditionalRead(io, _) => {
                    let bytes_per_thread = io.buf_ty.bytes() * 2usize.pow(u32::from(io.p2size));
                    cost += estcost(bytes_per_thread, io.p2size);
                }
                P::ReadCached(io) => {
                    let bytes_per_thread = io.buf_ty.bytes() * 2usize.pow(u32::from(io.p2size));
                    cost += estcost(bytes_per_thread, io.p2size).div_ceil(CUDA_WARP_SIZE);
                }
                P::WarpSumAtomicAdd(io) => {
                    cost += estcost(io.buf_ty.bytes(), 0).div_ceil(CUDA_WARP_SIZE);
                }
                P::WarpSumsAtomicAdd(io, count) => {
                    cost += (usize::from(count) * estcost(io.buf_ty.bytes(), 0)).div_ceil(CUDA_WARP_SIZE);
                }
                P::GatherRows { ty, p2size, .. } => {
                    let bytes_per_thread = ty.bytes() * 2usize.pow(u32::from(p2size));
                    cost += estcost(DType::I32.bytes(), 0) + estcost(bytes_per_thread, p2size);
                }
                P::GatherRowsBwd { ty, .. } => {
                    cost += estcost(DType::I32.bytes() + ty.bytes(), 0);
                }
                P::SpMM { nnz, ty, p2size, .. } => {
                    let bytes_per_thread = nnz * ty.bytes() * 2usize.pow(u32::from(p2size));
                    cost += estcost(bytes_per_thread, p2size);
                }
                P::SpMMT { nnz, ty, .. } => {
                    cost += estcost(nnz * ty.bytes(), 0);
                }
                P::Stage(_)
                | P::SumRows(_)
                | P::Unary { .. }
                | P::Binary { .. }
                | P::Power { .. }
                | P::ThreadId
                | P::Constant { .. }
                | P::Buffer { .. }
                | P::Div
                | P::Rem
                | P::Broadcast(_, _) => {}
            }
        }

        Ok(self.size * cost)
    }

    /// ### Safety
    ///
    /// User must ensure same invariants as KernelSrc hold
    pub unsafe fn lower(&self, name: String, props: &DeviceProps) -> Result<KernelSrc, IRError> {
        let mut inputs = Vec::new();
        let mut outputs = Vec::new();
        let mut arg_order = Vec::new();
        let mut requires_zero = BTreeSet::new();

        for &buf in &self.bufs {
            let rf = self.read_from.contains(&buf);
            let wt = self.written_to.contains(&buf);

            let PointwiseOp::Buffer(dtype, size) = *self.ir.op(self.ir.parent_op(buf)?)?.data() else { panic!() };

            if wt {
                arg_order.push((outputs.len(), false));

                if self.needs_zero.contains(&buf) {
                    requires_zero.insert(outputs.len());
                }

                outputs.push(TType::new(size, dtype));
            } else if rf {
                arg_order.push((inputs.len(), true));
                inputs.push(TType::new(size, dtype));
            } else {
                return Err("Unused buffer!".into());
            }
        }

        let source = self.source_code(&name, props).map_err(|e| IRError::from(format!("{e:?}")))?;
        let (gdim, bdim) = match self.sorted_bwds.first() {
            Some((bwd, ..)) => bwd.dims(),
            None => {
                let blocks = self.size.get().div_ceil(256);
                (Dim3 { x: blocks.try_into().unwrap(), y: 1, z: 1 }, 256)
            }
        };

        unsafe { Ok(KernelSrc::new(inputs, outputs, name, source, arg_order, requires_zero, gdim, bdim, 0)) }
    }
}

#[cfg(any(feature = "cuda", feature = "rocm", feature = "metal"))]
#[cfg(test)]
mod tests {
    use bullet_compiler::tensor::TValue;

    use crate::{
        buffer::Buffer,
        runtime::{Device, Gpu},
    };

    use super::*;

    fn fmadd<G: Gpu>() -> Result<(), G::Error> {
        let ty = TType::new(4, DType::F32);

        let mut ir = PointwiseIR::new(4.into()).unwrap();
        let input1 = ir.add_buf(ty);
        let input2 = ir.add_buf(ty);

        let tid = ir.tid();

        let scalar = ir.add_const(2.0.into(), 2);
        let value1 = ir.read(input1, tid, 2).unwrap();
        let value2 = ir.read(input2, tid, 2).unwrap();

        let value3 = ir.binary(scalar, value1, CABinary::Mul).unwrap();
        let value4 = ir.binary(value3, value2, CABinary::Add).unwrap();
        ir.write(input2, tid, value4).unwrap();

        let device = Device::<G>::new(0)?;
        let kernel = unsafe { ir.lower("fmadd".to_string(), device.props()).unwrap() }.compile(device.clone())?;
        let stream = device.new_stream()?;

        let values1 = TValue::F32(vec![1.0, 2.0, 3.0, 4.0]);
        let values2 = TValue::F32(vec![4.0, 3.0, 2.0, 1.0]);

        let input1_buf = Buffer::from_host(&device, &values1)?;
        let input2_buf = Buffer::from_host(&device, &values2)?;

        kernel.execute(stream.clone(), vec![input1_buf], vec![input2_buf.clone()])?.value()?;

        let actual = input2_buf.to_host()?;

        assert_eq!(actual, TValue::F32(vec![6.0, 7.0, 8.0, 9.0]));

        Ok(())
    }

    #[cfg(feature = "cuda")]
    mod cuda {
        use crate::runtime::cuda::{Cuda, CudaError};

        #[test]
        fn fmadd() -> Result<(), CudaError> {
            super::fmadd::<Cuda>()
        }
    }

    #[cfg(feature = "rocm")]
    mod rocm {
        use crate::runtime::rocm::{ROCm, ROCmError};

        #[test]
        fn fmadd() -> Result<(), ROCmError> {
            super::fmadd::<ROCm>()
        }
    }

    #[cfg(feature = "metal")]
    mod metal {
        use crate::runtime::metal::{Metal, MetalError};

        #[test]
        fn fmadd() -> Result<(), MetalError> {
            super::fmadd::<Metal>()
        }
    }
}

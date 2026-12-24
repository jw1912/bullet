//! Gather-based sparse matmul backwards, as two ops.
//!
//! The default lowering of [`SparseMatmulBwdMulti`] does one global `atomicAdd` per (position,
//! active feature, row), which makes it bound by L2 atomic throughput. Where supported it is
//! instead split into
//!
//! - [`SortSparseIndices`], which only depends on the sparse indices, and sorts the
//!   (position, index list) pairs of each chunk of [`POSITIONS`] positions by feature;
//! - [`SparseMatmulBwdSorted`], which walks the sorted pairs to sum the gradients of each feature
//!   before they reach memory, and is fused with the calculation of those gradients.

use std::fmt::Write;

use bullet_compiler::{
    ir::IRError,
    tensor::{
        DType, DValue, IRTrace, OpType, Size, TType, TValue, TensorIR, TensorOp,
        operation::SparseMatmulBwdMulti,
        transform::{IRTransform, modify::AddOperation},
    },
};

use crate::{
    kernel::KernelSrc,
    runtime::{DeviceProps, Dialect, Dim3},
};

/// Positions per chunk.
pub const POSITIONS: usize = 64;
/// Rows handled by each block of the backward kernel, one per lane of a warp.
pub const ROWS: usize = 32;
/// The gradients of each block of the backward kernel are kept in shared memory.
const MAX_STAGE_BYTES: usize = 48 * 1024;
const SORT_THREADS: u32 = 256;
/// Most counters of the counting sort, which live in shared memory: with more
/// features than that, features are binned by their low bits.
const MAX_BINS: usize = 8192;

/// For each chunk of [`POSITIONS`] positions, sort the (position, index list) pairs by feature.
///
/// Takes `lists` lists of sparse indices, and returns
/// - `[batch / POSITIONS, POSITIONS * nnz * lists]` pairs, each being
///   `(feature << pair_bits) | (position in chunk * lists + list)`;
/// - the number of pairs in each chunk, after which the contents are unspecified.
///
/// Features that share their low bits may be interleaved if there are more than [`MAX_BINS`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SortSparseIndices {
    batch: Size,
    cols: Size,
    nnz: Size,
    lists: usize,
}

impl SortSparseIndices {
    pub fn new(batch: Size, cols: Size, nnz: Size, lists: usize) -> Result<Self, IRError> {
        let sort = Self { batch, cols, nnz, lists };

        if lists == 0 || !batch.is_multiple_of(POSITIONS.into()) {
            return Err(format!("Batch size must be a multiple of {POSITIONS}!").into());
        }

        if cols.get() > 1 << (31 - sort.pair_bits()) {
            return Err("Feature does not fit in a sorted pair!".into());
        }

        Ok(sort)
    }

    pub fn batch(&self) -> Size {
        self.batch
    }

    pub fn cols(&self) -> Size {
        self.cols
    }

    pub fn nnz(&self) -> Size {
        self.nnz
    }

    pub fn lists(&self) -> usize {
        self.lists
    }

    pub fn chunks(&self) -> usize {
        self.batch.get() / POSITIONS
    }

    /// Space for pairs in each chunk
    pub fn chunk_pairs(&self) -> usize {
        POSITIONS * self.nnz.get() * self.lists
    }

    /// Bits of a sorted pair below the feature
    pub fn pair_bits(&self) -> u32 {
        (POSITIONS * self.lists).next_power_of_two().trailing_zeros()
    }

    fn bins(&self) -> usize {
        self.cols.get().min(MAX_BINS)
    }

    /// CUDA only
    fn lower(&self) -> Result<KernelSrc, IRError> {
        let lists = self.lists;
        let [cols, nnz] = [self.cols, self.nnz].map(|x| x.get());
        let pair_bits = self.pair_bits();
        let chunk_pairs = self.chunk_pairs();
        let bins = self.bins();
        let bin = if cols <= MAX_BINS { "sb_j".to_string() } else { format!("(sb_j & {})", MAX_BINS - 1) };
        let name = "sort_sparse_indices";

        let mut source = String::new();
        let params = (0..lists).map(|p| format!("const int* sb_idx{p}")).collect::<Vec<_>>().join(", ");
        let select = (0..lists).rev().fold(String::new(), |acc, p| {
            if acc.is_empty() { format!("sb_idx{p}") } else { format!("sb_p == {p} ? sb_idx{p} : {acc}") }
        });
        let rows_loop = |body: &str| {
            format!(
                "\
    for (int sb_row = threadIdx.x; sb_row < {pr}; sb_row += blockDim.x) {{
        const int sb_p = sb_row % {lists};
        const int* sb_idx = {select};
        for (int sb_i = 0; sb_i < {nnz}; sb_i++) {{
            const int sb_j = sb_idx[(sb_b0 + sb_row / {lists}) * {nnz} + sb_i];
            if (sb_j < 0 || sb_j >= {cols}) break;
            {body}
        }}
    }}",
                pr = POSITIONS * lists,
            )
        };
        write!(
            &mut source,
            "\
extern \"C\" __global__ void {name}({params}, int* sb_pairs, int* sb_counts) {{
    __shared__ int sb_hist[{bins}];
    __shared__ int sb_total;
    const int sb_b0 = blockIdx.x * {POSITIONS};
    for (int sb_k = threadIdx.x; sb_k < {bins}; sb_k += blockDim.x) sb_hist[sb_k] = 0;
    __syncthreads();
{count}
    __syncthreads();
    if (threadIdx.x < 32) {{
        const int sb_per = ({bins} + 31) / 32;
        const int sb_lane = threadIdx.x;
        int sb_sum = 0;
        for (int sb_i = 0; sb_i < sb_per; sb_i++) {{
            const int sb_k = sb_lane * sb_per + sb_i;
            if (sb_k < {bins}) sb_sum += sb_hist[sb_k];
        }}
        int sb_incl = sb_sum;
        for (int sb_o = 1; sb_o < 32; sb_o <<= 1) {{
            const int sb_v = __shfl_up_sync(0xffffffff, sb_incl, sb_o);
            if (sb_lane >= sb_o) sb_incl += sb_v;
        }}
        int sb_run = sb_incl - sb_sum;
        for (int sb_i = 0; sb_i < sb_per; sb_i++) {{
            const int sb_k = sb_lane * sb_per + sb_i;
            if (sb_k < {bins}) {{
                const int sb_v = sb_hist[sb_k];
                sb_hist[sb_k] = sb_run;
                sb_run += sb_v;
            }}
        }}
        if (sb_lane == 31) sb_total = sb_incl;
    }}
    __syncthreads();
    int* sb_out = sb_pairs + blockIdx.x * {chunk_pairs};
{scatter}
    if (threadIdx.x == 0) sb_counts[blockIdx.x] = sb_total;
}}
",
            count = rows_loop(&format!("atomicAdd(&sb_hist[{bin}], 1);")),
            scatter = rows_loop(&format!("sb_out[atomicAdd(&sb_hist[{bin}], 1)] = (sb_j << {pair_bits}) | sb_row;")),
        )
        .map_err(|e| IRError::from(format!("{e:?}")))?;

        let arg_order = (0..lists).map(|i| (i, true)).chain([(0, false), (1, false)]).collect();
        let gdim = Dim3 { x: self.chunks().try_into().unwrap(), y: 1, z: 1 };

        // safety: writes at most `chunk_pairs` pairs and one count for each chunk,
        // and reads `nnz` indices for each position of each list
        Ok(unsafe {
            KernelSrc::new(
                self.inputs(),
                self.outputs(),
                name.to_string(),
                source,
                arg_order,
                Default::default(),
                gdim,
                SORT_THREADS,
                0,
            )
        })
    }
}

impl OpType for SortSparseIndices {
    fn opname(&self) -> String {
        let Self { batch, cols, nnz, lists } = *self;
        format!("sparse.sort.indices<{batch:?}, {cols:?}, {nnz:?}, {lists}>")
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.batch * self.nnz, DType::I32); self.lists]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.batch * self.nnz * self.lists, DType::I32), TType::new(self.chunks(), DType::I32)]
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let nnz = self.nnz.get();

        for chunk in 0..self.chunks() {
            let mut pairs = Vec::new();

            for slot in 0..POSITIONS * self.lists {
                let position = chunk * POSITIONS + slot / self.lists;

                for i in 0..nnz {
                    let DValue::I32(feature) = inputs[slot % self.lists].read(position * nnz + i) else { panic!() };
                    if feature < 0 || feature as usize >= self.cols.get() {
                        break;
                    }

                    pairs.push((feature << self.pair_bits()) | slot as i32);
                }
            }

            pairs.sort_by_key(|pair| (pair >> self.pair_bits()) as usize % self.bins());

            outputs[1].write(chunk, DValue::I32(pairs.len() as i32));
            for (i, pair) in pairs.into_iter().enumerate() {
                outputs[0].write(chunk * self.chunk_pairs() + i, DValue::I32(pair));
            }
        }

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }
}

/// One of the matmuls accumulated by [`SparseMatmulBwdSorted`]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SortedTerm {
    /// Which of the sorted index lists it uses
    pub list: usize,
    /// Offset into each column of the weights
    pub offset: usize,
}

/// Same as [`SparseMatmulBwdMulti`], but takes the gradients
/// of each term followed by the outputs of [`SortSparseIndices`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseMatmulBwdSorted {
    sort: SortSparseIndices,
    rows: Size,
    stride: Size,
    terms: Vec<SortedTerm>,
}

impl SparseMatmulBwdSorted {
    pub fn new(sort: SortSparseIndices, rows: Size, stride: Size, terms: Vec<SortedTerm>) -> Result<Self, IRError> {
        if !rows.is_multiple_of(ROWS.into()) {
            return Err(format!("Rows must be a multiple of {ROWS}!").into());
        }

        if terms.is_empty() || terms.len() * POSITIONS * ROWS * DType::F32.bytes() > MAX_STAGE_BYTES {
            return Err("Gradients do not fit in shared memory!".into());
        }

        if terms.iter().any(|term| term.list >= sort.lists || term.offset + rows.get() > stride.get()) {
            return Err("Term out of bounds!".into());
        }

        Ok(Self { sort, rows, stride, terms })
    }

    pub fn sort(&self) -> SortSparseIndices {
        self.sort
    }

    pub fn rows(&self) -> Size {
        self.rows
    }

    pub fn stride(&self) -> Size {
        self.stride
    }

    pub fn terms(&self) -> &[SortedTerm] {
        &self.terms
    }
}

impl OpType for SparseMatmulBwdSorted {
    fn opname(&self) -> String {
        let SortSparseIndices { batch, cols, .. } = self.sort;
        format!("sparse.matmul.bwd.sorted<{batch:?}, {:?}x{cols:?}>", self.rows)
    }

    fn inputs(&self) -> Vec<TType> {
        let gradients = TType::new(self.sort.batch * self.rows, DType::F32);
        [vec![gradients; self.terms.len()], self.sort.outputs()].concat()
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.stride * self.sort.cols, DType::F32)]
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let (gradients, sorted) = inputs.split_at(self.terms.len());
        let ([TValue::I32(pairs), TValue::I32(counts)], TValue::F32(weights)) = (sorted, &mut *outputs[0]) else {
            return false;
        };

        weights.fill(0.0);

        for (chunk, &count) in counts.iter().enumerate() {
            for pair in &pairs[chunk * self.sort.chunk_pairs()..][..count as usize] {
                let feature = (pair >> self.sort.pair_bits()) as usize;
                let slot = (pair & ((1 << self.sort.pair_bits()) - 1)) as usize;
                let position = chunk * POSITIONS + slot / self.sort.lists;

                for (term, gradients) in self.terms.iter().zip(gradients) {
                    let TValue::F32(gradients) = gradients else { return false };

                    if term.list == slot % self.sort.lists {
                        for row in 0..self.rows.get() {
                            weights[feature * self.stride.get() + term.offset + row] +=
                                gradients[position * self.rows.get() + row];
                        }
                    }
                }
            }
        }

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }
}

/// Split [`SparseMatmulBwdMulti`] into [`SortSparseIndices`] and [`SparseMatmulBwdSorted`] where
/// supported. Set `BULLET_SPARSE_BWD=0` to disable this.
#[derive(Clone, Debug)]
pub struct SplitSparseMatmulBwd(pub(crate) DeviceProps);

impl IRTransform for SplitSparseMatmulBwd {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        let props = &self.0;

        if props.dialect() != Dialect::CudaHip
            || props.is_rocm()
            || props.warp_size() != Some(32)
            || std::env::var("BULLET_SPARSE_BWD").is_ok_and(|v| v == "0")
        {
            return Ok(());
        }

        for op in ir.operations() {
            let Some(bwd) = op.data().downcast::<SparseMatmulBwdMulti>() else { continue };
            let first = bwd.inner()[0].0;

            if bwd.dtype() != DType::F32
                || bwd.inner().iter().any(|x| x.0.nnz() != first.nnz() || x.0.stride() != first.stride())
            {
                continue;
            }

            // consistent ordering, so that identical sorts can be eliminated
            let mut lists = op.inputs().iter().skip(1).step_by(2).copied().collect::<Vec<_>>();
            lists.sort();
            lists.dedup();

            let mut inputs = Vec::new();
            let mut terms = Vec::new();
            for (bwd, input) in bwd.inner().iter().zip(op.inputs().chunks_exact(2)) {
                inputs.push(input[0]);
                terms.push(SortedTerm { list: lists.binary_search(&input[1]).unwrap(), offset: bwd.0.offset() });
            }

            // anything unsupported is left to the default lowering
            let Ok(sort) = SortSparseIndices::new(bwd.batch(), bwd.cols(), first.nnz(), lists.len()) else { continue };
            let Ok(sorted) = SparseMatmulBwdSorted::new(sort, bwd.rows(), first.stride(), terms) else { continue };

            inputs.extend(ir.add_op(lists, Ok::<_, IRTrace>(sort))?);
            ir.replace_op(op.id(), AddOperation::new(inputs, Ok(TensorOp::new(sorted))))?;
        }

        Ok(())
    }
}

/// Codegen [`SortSparseIndices`] to [`KernelSrc`] ops
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CodegenSortSparseIndices;

impl IRTransform for CodegenSortSparseIndices {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        for op in ir.operations() {
            if let Some(sort) = op.data().downcast::<SortSparseIndices>() {
                let add = AddOperation::new(op.inputs(), Ok(TensorOp::new(sort.lower()?)));
                ir.replace_op(op.id(), add)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bullet_compiler::{
        ir::NodeId,
        tensor::{IRBuilder, operation::SparseMatmul, transform::eliminate::EliminateCommonSubExpressions},
    };

    use crate::pointwise::{
        FusedPointwise,
        transforms::{CodegenPointwise, FusePointwise, LowerPointwise},
    };

    use super::*;

    fn cuda() -> DeviceProps {
        DeviceProps::testing(Dialect::CudaHip, Some(32), false)
    }

    /// Two index lists, two offsets, four sparse backwards summed into one gradient plus a
    /// bias reduction, with indices that end early (padding and out of range values).
    fn example(rows: usize, cols: usize) -> (TensorIR, BTreeMap<NodeId, TValue>) {
        let (batch, nnz) = (192, 6);
        let stride = 2 * rows;
        let bwd = |offset| SparseMatmul::new(DType::F32, batch, rows, cols, stride, offset, nnz).unwrap().invert();

        let b = IRBuilder::default();
        let ga = b.add_input(batch * rows, DType::F32);
        let gb = b.add_input(batch * rows, DType::F32);
        let x = b.add_input(batch * rows, DType::F32);
        let i1 = b.add_input(batch * nnz, DType::I32);
        let i2 = b.add_input(batch * nnz, DType::I32);

        let g1 = (ga * x).unwrap();
        let g2 = (gb * x).unwrap();
        let w1 = b.add_op([g1, i1], bwd(0)).unwrap()[0];
        let w2 = b.add_op([g2, i2], bwd(rows)).unwrap()[0];
        let w3 = b.add_op([g2, i1], bwd(rows)).unwrap()[0];
        let w4 = b.add_op([g1, i2], bwd(0)).unwrap()[0];
        let w = (((w1 + w2).unwrap() + w3).unwrap() + w4).unwrap();
        let bias = (g1 + g2).unwrap().reduce_sum([batch, rows], 0).unwrap();

        let mut ir = b.build([w, bias]);
        ir.optimise().unwrap();

        let mut seed = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = move || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut floats = || TValue::F32((0..batch * rows).map(|_| (next() % 2001) as f32 / 1000.0 - 1.0).collect());
        let (va, vb, vx) = (floats(), floats(), floats());
        let mut indices = || {
            TValue::I32(
                (0..batch * nnz)
                    .map(|_| match next() % 10 {
                        0 => -1,
                        1 => cols as i32,
                        // features 8192 apart share a bin of the prep sort
                        2 | 3 if cols > MAX_BINS => ((next() % 4) as usize * MAX_BINS + (next() % 3) as usize) as i32,
                        v => (v as i32 * 7 + (next() % cols as u64) as i32) % cols as i32,
                    })
                    .collect(),
            )
        };
        let (v1, v2) = (indices(), indices());

        let inputs = [(ga.node(), va), (gb.node(), vb), (x.node(), vx), (i1.node(), v1), (i2.node(), v2)];
        (ir, inputs.into())
    }

    fn assert_close(expected: &BTreeMap<NodeId, TValue>, actual: impl Fn(NodeId) -> TValue) {
        for (&id, want) in expected {
            let (TValue::F32(want), TValue::F32(got)) = (want, actual(id)) else { panic!() };
            for (i, (a, b)) in want.iter().zip(&got).enumerate() {
                assert!((a - b).abs() <= 1e-4 * (1.0 + a.abs()), "{id:?}[{i}]: expected {a}, got {b}");
            }
        }
    }

    fn count<T: OpType>(ir: &TensorIR) -> usize {
        ir.operations().iter().filter(|op| op.data().downcast::<T>().is_some()).count()
    }

    fn fuse(ir: &mut TensorIR) {
        ir.transform(SplitSparseMatmulBwd(cuda())).unwrap();
        ir.transform(LowerPointwise(cuda())).unwrap();
        ir.transform(FusePointwise(cuda())).unwrap();
        ir.transform(EliminateCommonSubExpressions).unwrap();
    }

    #[test]
    fn split_is_equivalent() {
        // the second has features that share bins when sorting
        for (rows, cols) in [(64, 40), (32, 20_000)] {
            let (mut ir, inputs) = example(rows, cols);
            let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();

            ir.transform(SplitSparseMatmulBwd(cuda())).unwrap();
            assert_eq!(count::<SortSparseIndices>(&ir), 1);
            assert_eq!(count::<SparseMatmulBwdSorted>(&ir), 1);
            assert_eq!(count::<SparseMatmulBwdMulti>(&ir), 0);

            let actual = ir.evaluate(inputs).unwrap().unwrap();
            assert_close(&expected, |id| actual[&id].clone());
        }
    }

    /// The gradients and the bias reduction are all still fused into the backward
    #[test]
    fn fuses_into_one_kernel() {
        let (mut ir, _) = example(512, 40);
        fuse(&mut ir);
        assert_eq!(count::<SortSparseIndices>(&ir), 1);
        assert_eq!(count::<FusedPointwise>(&ir), 1);

        ir.transform(CodegenPointwise(cuda())).unwrap();
        ir.transform(CodegenSortSparseIndices).unwrap();
        assert_eq!(count::<KernelSrc>(&ir), 2);

        let ops = ir.operations();
        let main = ops.iter().filter_map(|op| op.data().downcast::<KernelSrc>()).find(|x| x.name.starts_with("kernel"));
        let main = main.unwrap();
        assert_eq!(main.gdim, Dim3 { x: 3, y: 16, z: 1 });

        // gradients must be read at the (position, row) they are staged for
        let tid = "= (sb_b0 + sb_s) * 512 + sb_r0 + sb_c;";
        let line = main.source.lines().find(|line| line.contains(tid)).unwrap();
        let tid = line.trim().strip_prefix("const int ").unwrap().split(' ').next().unwrap();
        assert_eq!(main.source.matches(&format!("[{tid}];")).count(), 3);
    }

    /// Different weights with the same features only need them sorted once,
    /// and don't get fused as each kernel is laid out around a single backward
    #[test]
    fn sort_is_shared() {
        let matmul = |cols| SparseMatmul::new(DType::F32, 128, 64, cols, 64, 0, 6).unwrap().invert();

        for (cols, sorts) in [([40, 40], 1), ([40, 41], 2)] {
            let b = IRBuilder::default();
            let i = b.add_input(128 * 6, DType::I32);
            let outs = cols.map(|cols| {
                let g = b.add_input(128 * 64, DType::F32);
                b.add_op([g, i], SparseMatmulBwdMulti::new(matmul(cols))).unwrap()[0]
            });

            let mut ir = b.build(outs);
            fuse(&mut ir);
            assert_eq!(count::<SortSparseIndices>(&ir), sorts);
            assert_eq!(count::<FusedPointwise>(&ir), 2);
        }
    }

    #[test]
    fn applies_only_to_supported_shapes_and_devices() {
        let splits = |batch, rows, cols, terms, props| {
            let bwd = SparseMatmul::new(DType::F32, batch, rows, cols, rows, 0, 6).unwrap().invert();
            let mut multi = SparseMatmulBwdMulti::new(bwd);
            (1..terms).for_each(|_| multi.push(bwd).unwrap());

            let b = IRBuilder::default();
            let i = b.add_input(batch * 6, DType::I32);
            let inputs = (0..terms).flat_map(|_| [b.add_input(batch * rows, DType::F32), i]).collect::<Vec<_>>();
            let out = b.add_op(inputs, multi).unwrap()[0];
            let mut ir = b.build([out]);

            ir.transform(SplitSparseMatmulBwd(props)).unwrap();
            count::<SparseMatmulBwdSorted>(&ir) == 1
        };

        assert!(splits(128, 64, 40, 1, cuda()));
        assert!(splits(128, 64, 100_000, 1, cuda()));
        assert!(splits(128, 64, 1 << 24, 1, cuda()));
        assert!(splits(128, 64, 40, 6, cuda()));
        assert!(!splits(128, 64, 40, 7, cuda()), "gradients do not fit in shared memory");
        assert!(!splits(128, 48, 40, 1, cuda()), "rows not a multiple of 32");
        assert!(!splits(96, 64, 40, 1, cuda()), "batch not a multiple of 64");
        assert!(!splits(128, 64, (1 << 25) + 1, 1, cuda()), "feature does not fit in a sorted pair");
        assert!(!splits(128, 64, 40, 1, DeviceProps::testing(Dialect::CudaHip, Some(64), true)), "ROCm");
        assert!(!splits(128, 64, 40, 1, DeviceProps::testing(Dialect::Msl, Some(32), false)), "Metal");
    }

    /// Full pipeline on the device against the CPU evaluation
    #[cfg(feature = "cuda")]
    #[test]
    fn matches_cpu() {
        use crate::{
            buffer::Buffer,
            function::Function,
            runtime::{Device, cuda::Cuda},
        };

        // respectively: small, enough rows that the default lowering would change the launch order,
        // and more features than the sort has counters with weights larger than the L2 of most GPUs
        for (rows, cols) in [(64, 40), (512, 40), (64, 100_000)] {
            let (ir, inputs) = example(rows, cols);
            let expected = ir.evaluate(inputs.clone()).unwrap().unwrap();

            let device = Device::<Cuda>::new(0).unwrap();
            let stream = device.new_stream().unwrap();
            let mut func = Function::new(device.clone(), ir).unwrap();
            func.prealloc().unwrap();

            let mut bufs = BTreeMap::new();
            for (id, value) in inputs {
                bufs.insert(id, Buffer::from_host(&device, &value).unwrap());
            }
            for (&id, value) in &expected {
                bufs.insert(id, Buffer::zeroed(&device, DType::F32, value.size()).unwrap());
            }

            func.execute(stream, &bufs).unwrap().value().unwrap();
            assert_close(&expected, |id| bufs[&id].to_host().unwrap());
        }
    }
}

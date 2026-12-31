//! Gather-based sparse matmul backwards.
//!
//! The default lowering of [`SparseMatmulBwdMulti`] does one global atomic per (position, active
//! feature, row), which bottlenecks on L2. Where supported it is instead split into two ops:
//!
//! - [`SortSparseIndices`] sorts the active features of each chunk of [`POSITIONS`] positions;
//! - [`SparseMatmulBwdSorted`] uses that to sum the gradients for each feature in a chunk
//!   in registers, so only needs one global atomic per (chunk, distinct feature, row).
//!
//! Sorted backwards laid out the same can share a kernel, staging their gradients only once.

use std::collections::{BTreeMap, BTreeSet};

use bullet_compiler::tensor::{
    DType, IRTrace, OpType, Size, TType, TValue, TensorIR, TensorOp,
    operation::SparseMatmulBwdMulti,
    transform::{IRTransform, modify::AddOperation},
};

use crate::{
    kernel::KernelSrc,
    runtime::{DeviceProps, Dialect, Dim3},
};

/// Positions per chunk
const POSITIONS: usize = 64;
/// Rows handled by each block of the backward, one per lane of a warp
const ROWS: usize = 32;
/// Threads in each block of the backward
const THREADS: usize = 512;
/// Counters used to sort, features with the same low bits share one
const BINS: usize = 8192;
/// Each cell of staged gradients takes 8KB of shared memory, and sums over rows and the pairs
/// buffer 2KB each, of the 48KB allowed
pub const MAX_STAGED: usize = 5;
pub const MAX_ROW_SUMS: usize = 3;

/// Takes `lists` lists of sparse indices, and for each chunk returns
/// - pairs of `(feature << pair_bits) | (position in chunk * lists + list)`, such that
///   equal features are (mostly, if they share a counter) next to each other;
/// - the number of pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SortSparseIndices {
    pub batch: Size,
    pub cols: Size,
    pub nnz: Size,
    pub lists: usize,
}

impl SortSparseIndices {
    fn chunks(&self) -> usize {
        self.batch.get() / POSITIONS
    }

    /// Space for pairs in each chunk
    fn chunk_pairs(&self) -> usize {
        POSITIONS * self.nnz.get() * self.lists
    }

    /// Bits of a pair below the feature
    fn pair_bits(&self) -> u32 {
        (POSITIONS * self.lists).next_power_of_two().trailing_zeros()
    }

    fn lower(&self) -> KernelSrc {
        let Self { cols, nnz, lists, .. } = *self;
        let bins = cols.get().min(BINS);
        let params = (0..lists).map(|i| format!("const int* idx{i}, ")).collect::<String>();
        let idxs = (0..lists).map(|i| format!("idx{i}")).collect::<Vec<_>>().join(", ");

        let for_each_feature = |body: String| {
            format!(
                "\
    for (int slot = threadIdx.x; slot < {slots}; slot += blockDim.x) {{
        const int* idx = idxs[slot % {lists}] + (blockIdx.x * {POSITIONS} + slot / {lists}) * {nnz};
        for (int i = 0; i < {nnz}; i++) {{
            const int feature = idx[i];
            if (feature < 0 || feature >= {cols}) break;
            {body}
        }}
    }}",
                slots = POSITIONS * lists,
                nnz = nnz.get(),
                cols = cols.get(),
            )
        };

        // counting sort
        let source = format!(
            "\
extern \"C\" __global__ void sort_sparse_indices({params}int* pairs, int* counts) {{
    __shared__ int bins[{bins}];
    const int* idxs[] = {{ {idxs} }};
    for (int i = threadIdx.x; i < {bins}; i += blockDim.x) bins[i] = 0;
    __syncthreads();
{count}
    __syncthreads();
    // exclusive prefix sum, each lane handling a contiguous range of bins
    if (threadIdx.x < 32) {{
        const int start = threadIdx.x * {per_lane};
        const int end = min(start + {per_lane}, {bins});
        int total = 0;
        for (int i = start; i < end; i++) total += bins[i];
        for (int offset = 1; offset < 32; offset *= 2) {{
            const int below = __shfl_up_sync(0xffffffff, total, offset);
            if (threadIdx.x >= offset) total += below;
        }}
        if (threadIdx.x == 31) counts[blockIdx.x] = total;
        for (int i = end - 1; i >= start; i--) {{
            total -= bins[i];
            bins[i] = total;
        }}
    }}
    __syncthreads();
    pairs += blockIdx.x * {chunk_pairs};
{scatter}
}}
",
            count = for_each_feature(format!("atomicAdd(&bins[feature % {BINS}], 1);")),
            scatter = for_each_feature(format!(
                "pairs[atomicAdd(&bins[feature % {BINS}], 1)] = (feature << {}) | slot;",
                self.pair_bits()
            )),
            per_lane = bins.div_ceil(32),
            chunk_pairs = self.chunk_pairs(),
        );

        // safety: indices are read, and pairs written, only within the space for each chunk
        unsafe {
            KernelSrc::new(
                self.inputs(),
                self.outputs(),
                "sort_sparse_indices".to_string(),
                source,
                (0..lists).map(|i| (i, true)).chain([(0, false), (1, false)]).collect(),
                BTreeSet::new(),
                Dim3 { x: self.chunks().try_into().unwrap(), y: 1, z: 1 },
                256,
                0,
            )
        }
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
        [self.chunks() * self.chunk_pairs(), self.chunks()].map(|size| TType::new(size, DType::I32)).to_vec()
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let [TValue::I32(all_pairs), TValue::I32(counts)] = &mut outputs[..] else { return false };

        for (chunk, count) in counts.iter_mut().enumerate() {
            let mut pairs = Vec::new();

            for slot in 0..POSITIONS * self.lists {
                let TValue::I32(idx) = inputs[slot % self.lists] else { return false };
                let position = chunk * POSITIONS + slot / self.lists;
                let features = idx.chunks(self.nnz.get()).nth(position).unwrap().iter();
                let active = features.take_while(|&&x| x >= 0 && (x as usize) < self.cols.get());
                pairs.extend(active.map(|x| (x << self.pair_bits()) | slot as i32));
            }

            pairs.sort();
            *count = pairs.len() as i32;
            all_pairs[chunk * self.chunk_pairs()..][..pairs.len()].copy_from_slice(&pairs);
        }

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }
}

/// Same as [`SparseMatmulBwdMulti`], but takes the gradients
/// of each term followed by the outputs of [`SortSparseIndices`]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseMatmulBwdSorted {
    pub sort: SortSparseIndices,
    pub rows: Size,
    pub stride: Size,
    /// Index list and offset of each term
    pub terms: Vec<(usize, usize)>,
}

impl SparseMatmulBwdSorted {
    /// Each block handles `ROWS` rows of a chunk. Blocks with the same rows are launched together,
    /// as they accumulate into the same (small) slice of the weights.
    pub fn dims(&self) -> (Dim3, u32) {
        let [x, y] = [self.sort.chunks(), self.rows.get() / ROWS].map(|x| x.try_into().unwrap());
        (Dim3 { x, y, z: 1 }, THREADS as u32)
    }

    /// Whether kernels laid out around `self` and `other` are the same, so that both can share one
    pub fn same_layout(&self, other: &Self) -> bool {
        self.sort.batch == other.sort.batch && self.rows == other.rows
    }

    fn offsets(&self) -> Vec<usize> {
        self.terms.iter().map(|term| term.1).collect::<BTreeSet<_>>().into_iter().collect()
    }

    /// Gradients summed into each cell of the area this stages into, see [`StageLayout`]
    fn area<G: Copy + Ord>(&self, gradients: &[G]) -> Vec<Vec<G>> {
        let lists = self.sort.lists;
        let offsets = self.offsets();
        let mut cells = vec![Vec::new(); offsets.len() * lists];

        for (&(list, offset), &gradient) in self.terms.iter().zip(gradients) {
            cells[offsets.binary_search(&offset).unwrap() * lists + list].push(gradient);
        }

        // so that areas staging the same gradients are equal
        cells.iter_mut().for_each(|cell| cell.sort());
        cells
    }

    /// Sum the staged gradients into the weights, from the area starting at cell `base`
    fn accumulate(&self, [weights, pairs, counts]: [String; 3], base: usize) -> String {
        let lists = self.sort.lists;
        let pair_bits = self.sort.pair_bits();
        let offsets = self.offsets();

        let init = offsets.iter().map(|x| format!("    float acc{x} = 0.0f;\n")).collect::<String>();
        let accumulate = offsets
            .iter()
            .enumerate()
            .map(|(k, offset)| format!("acc{offset} += staged[{}]; ", (base + k * lists) * POSITIONS * ROWS))
            .collect::<String>();
        let flush = offsets
            .iter()
            .map(|x| {
                format!(
                    "if (acc{x} != 0.0f) atomicAdd({weights} + feature * {} + {x} + row, acc{x}); acc{x} = 0.0f;",
                    self.stride.get()
                )
            })
            .collect::<Vec<_>>()
            .join(" ");

        // the pair is the same across the warp
        let step = format!(
            "\
            if (pair >> {pair_bits} != feature) {{
                {flush}
                feature = pair >> {pair_bits};
            }}
            const float* staged = lane_stage + (pair & {mask}) * {ROWS};
            {accumulate}",
            mask = (1 << pair_bits) - 1,
        );

        format!(
            "\
// each warp sums a slice of the sorted pairs, with each lane handling a row
{{
    const int* chunk = {pairs} + blockIdx.x * {chunk_pairs};
    const int count = {counts}[blockIdx.x];
    const int end = count * (warp + 1) / {warps};
    const float* lane_stage = stage + lane;
    int feature = -1;
{init}\
    int start = count * warp / {warps};
    // whole groups of 32 pairs, which need no bounds checks
    for (; start + 32 <= end; start += 32) {{
        __syncwarp();
        warp_pairs[lane] = chunk[start + lane];
        __syncwarp();
        #pragma unroll
        for (int i = 0; i < 32; i++) {{
            const int pair = warp_pairs[i];
{step}
        }}
    }}
    // then the rest
    __syncwarp();
    if (start + lane < end) warp_pairs[lane] = chunk[start + lane];
    __syncwarp();
    for (int i = 0; i < end - start; i++) {{
        const int pair = warp_pairs[i];
{step}
    }}
    {flush}
}}
",
            warps = THREADS / 32,
            chunk_pairs = self.sort.chunk_pairs(),
        )
    }
}

/// Where gradients are staged in shared memory for sorted backwards.
///
/// Each backward accumulates from an area of `[offset][position * lists + list][row]`, so for any
/// pair the gradient of each offset is a constant distance from `slot * ROWS`. An area is made of
/// `offsets * lists` cells of `POSITIONS * ROWS` gradients, and backwards that would stage the
/// same gradients share one.
pub struct StageLayout<G> {
    /// Each area, by what it stages and the number of lists of its backwards, alongside its first cell
    areas: Vec<(usize, Vec<Vec<G>>, usize)>,
    /// Area of each backward
    bwds: Vec<usize>,
}

impl<G: Copy + Ord> StageLayout<G> {
    /// `bwds` are all laid out the same, along with the gradient of each of their terms
    pub fn new(bwds: &[(&SparseMatmulBwdSorted, &[G])]) -> Self {
        let mut areas = Vec::new();
        let mut cells = 0;
        let mut seen = BTreeMap::new();

        let bwds = bwds
            .iter()
            .map(|(bwd, gradients)| {
                let key = (bwd.sort.lists, bwd.area(gradients));
                *seen.entry(key.clone()).or_insert_with(|| {
                    let base = cells;
                    cells += key.1.len();
                    areas.push((key.0, key.1, base));
                    areas.len() - 1
                })
            })
            .collect();

        Self { areas, bwds }
    }

    /// Number of cells of shared memory needed
    pub fn cells(&self) -> usize {
        self.areas.iter().map(|(_, cells, _)| cells.len()).sum()
    }

    /// First cell of the area of the `i`th backward
    fn base(&self, i: usize) -> usize {
        self.areas[self.bwds[i]].2
    }

    /// Write the gradients of each cell, given the name of each gradient, for the position `pos`
    fn write(&self, name: impl Fn(G) -> String) -> String {
        let mut code = String::new();

        for (lists, cells, base) in &self.areas {
            for (i, cell) in cells.iter().enumerate() {
                let value = if cell.is_empty() {
                    "0.0f".to_string()
                } else {
                    cell.iter().map(|&g| name(g)).collect::<Vec<_>>().join(" + ")
                };

                let (block, list) = (base + i / lists * lists, i % lists);
                code += &format!(
                    "stage[{} + (pos * {lists} + {list}) * {ROWS} + lane] = {value};\n",
                    block * POSITIONS * ROWS
                );
            }
        }

        code
    }
}

/// A [`SparseMatmulBwdSorted`] in a kernel, with the names of its `[weights, pairs, counts]`
/// buffers and which staged gradient each of its terms uses
pub struct StagedBwd<'a> {
    pub bwd: &'a SparseMatmulBwdSorted,
    pub bufs: [String; 3],
    pub slots: &'a [usize],
}

/// Given code that computes the gradients for a single (position, row), naming the `i`th staged
/// gradient `staged{i}`, generate the body of the whole kernel, which runs each of `bwds` (all laid
/// out the same) on them in turn. `sums` are the names of the buffers that each `SumRows`
/// accumulates into.
pub fn wrap_body(bwds: Vec<StagedBwd>, body: &str, sums: &[String]) -> String {
    let rows = bwds[0].bwd.rows.get();
    assert!(bwds.iter().all(|x| x.bwd.same_layout(bwds[0].bwd)), "Sparse backwards are not laid out the same!");

    let layout = StageLayout::new(&bwds.iter().map(|x| (x.bwd, x.slots)).collect::<Vec<_>>());
    let write_stage = layout.write(|i| format!("staged{i}"));

    let init_sums = (0..sums.len()).map(|i| format!("float sum{i} = 0.0f;\n")).collect::<String>();
    let share_sums = (0..sums.len())
        .map(|i| format!("__shared__ float sums{i}[{THREADS}];\nsums{i}[threadIdx.x] = sum{i};\n"))
        .collect::<String>();
    let write_sums = sums
        .iter()
        .enumerate()
        .map(|(i, buf)| {
            format!(
                "\
if (warp == 0) {{
    for (int i = lane + 32; i < {THREADS}; i += 32) sum{i} += sums{i}[i];
    atomicAdd({buf} + row, sum{i});
}}
"
            )
        })
        .collect::<String>();

    let accumulate =
        bwds.into_iter().enumerate().map(|(i, x)| x.bwd.accumulate(x.bufs, layout.base(i))).collect::<String>();

    format!(
        "\
__shared__ float stage[{size}];
__shared__ int pairs_buf[{THREADS}];
const int lane = threadIdx.x % 32;
const int warp = threadIdx.x / 32;
int* warp_pairs = pairs_buf + warp * 32;
const int row = blockIdx.y * {ROWS} + lane;
{init_sums}\
for (int pos = warp; pos < {POSITIONS}; pos += {warps}) {{
const int tid = (blockIdx.x * {POSITIONS} + pos) * {rows} + row;
{body}\
{write_stage}\
}}
{share_sums}\
__syncthreads();
{write_sums}\
{accumulate}",
        size = layout.cells() * POSITIONS * ROWS,
        warps = THREADS / 32,
    )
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
        let [gradients @ .., TValue::I32(pairs), TValue::I32(counts)] = &inputs[..] else { return false };
        let TValue::F32(weights) = &mut outputs[0] else { return false };
        let [rows, stride] = [self.rows, self.stride].map(|x| x.get());
        let SortSparseIndices { lists, .. } = self.sort;

        weights.fill(0.0);

        for (chunk, &count) in counts.iter().enumerate() {
            for pair in &pairs[chunk * self.sort.chunk_pairs()..][..count as usize] {
                let feature = (pair >> self.sort.pair_bits()) as usize;
                let slot = (pair & ((1 << self.sort.pair_bits()) - 1)) as usize;
                let position = chunk * POSITIONS + slot / lists;

                for (&(list, offset), gradients) in self.terms.iter().zip(gradients) {
                    let TValue::F32(gradients) = gradients else { return false };
                    if slot % lists == list {
                        for row in 0..rows {
                            weights[feature * stride + offset + row] += gradients[position * rows + row];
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

/// Split [`SparseMatmulBwdMulti`] into [`SortSparseIndices`] and [`SparseMatmulBwdSorted`]
/// where supported.
#[derive(Clone, Debug)]
pub struct SplitSparseMatmulBwd(pub(crate) DeviceProps);

impl IRTransform for SplitSparseMatmulBwd {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        if self.0.dialect() != Dialect::CudaHip || self.0.is_rocm() {
            return Ok(());
        }

        for op in ir.operations() {
            let Some(multi) = op.data().downcast::<SparseMatmulBwdMulti>() else { continue };
            let bwds = multi.inner();
            let first = bwds[0].0;

            // sorted and unique, so that equal `SortSparseIndices` can be eliminated
            let lists = op.inputs().iter().skip(1).step_by(2).copied().collect::<BTreeSet<_>>();
            let lists = lists.into_iter().collect::<Vec<_>>();
            let gradients = op.inputs().iter().step_by(2).copied();
            let terms = op.inputs().chunks(2).zip(bwds);
            let terms = terms.map(|(input, bwd)| (lists.binary_search(&input[1]).unwrap(), bwd.0.offset())).collect();

            let sort =
                SortSparseIndices { batch: first.batch(), cols: first.cols(), nnz: first.nnz(), lists: lists.len() };
            let sorted = SparseMatmulBwdSorted { sort, rows: first.rows(), stride: first.stride(), terms };

            let gradients = gradients.collect::<Vec<_>>();
            let cells = StageLayout::new(&[(&sorted, &gradients[..])]).cells();

            if first.dtype() == DType::F32
                && cells <= MAX_STAGED
                && bwds.iter().all(|bwd| bwd.0.nnz() == first.nnz())
                && first.batch().get().is_multiple_of(POSITIONS)
                && first.rows().get().is_multiple_of(ROWS)
                && first.cols().get() <= 1 << (31 - sort.pair_bits())
            {
                let pairs = ir.add_op(lists, Ok::<_, IRTrace>(sort))?;
                let inputs = gradients.into_iter().chain(pairs).collect::<Vec<_>>();
                ir.replace_op(op.id(), AddOperation::new(inputs, Ok(TensorOp::new(sorted))))?;
            }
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
                ir.replace_op(op.id(), AddOperation::new(op.inputs(), Ok(TensorOp::new(sort.lower()))))?;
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

        let mut rng = Rng::default();
        let (va, vb, vx) = (rng.floats(batch * rows), rng.floats(batch * rows), rng.floats(batch * rows));
        let (v1, v2) = (rng.indices(batch, nnz, cols), rng.indices(batch, nnz, cols));

        let inputs = [(ga.node(), va), (gb.node(), vb), (x.node(), vx), (i1.node(), v1), (i2.node(), v2)];
        (ir, inputs.into())
    }

    /// Two weights with a different number of features and active features, each with two index
    /// lists and two offsets (like the stm and ntm inputs of a feature transformer), whose sparse
    /// backwards share the same two gradients, plus a bias reduction.
    fn two_weights(rows: usize, [cols1, cols2]: [usize; 2]) -> (TensorIR, BTreeMap<NodeId, TValue>) {
        let (batch, [nnz1, nnz2]) = (192, [6, 3]);
        let stride = 2 * rows;
        let bwd =
            |cols, nnz, offset| SparseMatmul::new(DType::F32, batch, rows, cols, stride, offset, nnz).unwrap().invert();

        let b = IRBuilder::default();
        let ga = b.add_input(batch * rows, DType::F32);
        let gb = b.add_input(batch * rows, DType::F32);
        let x = b.add_input(batch * rows, DType::F32);
        let lists = [nnz1, nnz1, nnz2, nnz2].map(|nnz| b.add_input(batch * nnz, DType::I32));

        let g1 = (ga * x).unwrap();
        let g2 = (gb * x).unwrap();
        let weights = [(cols1, nnz1, &lists[..2]), (cols2, nnz2, &lists[2..])].map(|(cols, nnz, lists)| {
            let terms = [(g1, lists[0], 0), (g2, lists[1], 0), (g2, lists[0], rows), (g1, lists[1], rows)];
            let mut terms = terms.map(|(g, i, offset)| b.add_op([g, i], bwd(cols, nnz, offset)).unwrap()[0]);
            terms.iter_mut().reduce(|acc, x| {
                *acc = (*acc + *x).unwrap();
                acc
            });
            terms[0]
        });
        let bias = (g1 + g2).unwrap().reduce_sum([batch, rows], 0).unwrap();

        let mut ir = b.build([weights[0], weights[1], bias]);
        ir.optimise().unwrap();

        let mut rng = Rng::default();
        let mut inputs = BTreeMap::from([ga, gb, x].map(|input| (input.node(), rng.floats(batch * rows))));
        for (list, (nnz, cols)) in lists.iter().zip([(nnz1, cols1), (nnz1, cols1), (nnz2, cols2), (nnz2, cols2)]) {
            inputs.insert(list.node(), rng.indices(batch, nnz, cols));
        }

        (ir, inputs)
    }

    /// Uses as much shared memory as the backward is allowed
    fn largest(rows: usize, cols: usize) -> (TensorIR, BTreeMap<NodeId, TValue>) {
        let (batch, nnz) = (192, 6);
        let bwd = SparseMatmul::new(DType::F32, batch, rows, cols, rows, 0, nnz).unwrap().invert();

        let b = IRBuilder::default();
        let x = b.add_input(batch * rows, DType::F32);
        let outer = (0..MAX_STAGED).map(|_| b.add_input(batch * rows, DType::F32)).collect::<Vec<_>>();
        let lists = (0..MAX_STAGED).map(|_| b.add_input(batch * nnz, DType::I32)).collect::<Vec<_>>();

        let gradients = outer.iter().map(|&g| (g * x).unwrap()).collect::<Vec<_>>();
        let mut terms = gradients.iter().zip(&lists).map(|(&g, &i)| b.add_op([g, i], bwd).unwrap()[0]);
        let first = terms.next().unwrap();
        let w = terms.fold(first, |acc, x| (acc + x).unwrap());
        let sums = gradients[..MAX_ROW_SUMS].iter().map(|g| g.reduce_sum([batch, rows], 0).unwrap());

        let mut ir = b.build([w].into_iter().chain(sums).collect::<Vec<_>>());
        ir.optimise().unwrap();

        let mut rng = Rng::default();
        let mut inputs = BTreeMap::new();
        for g in [x].into_iter().chain(outer) {
            inputs.insert(g.node(), rng.floats(batch * rows));
        }
        for i in lists {
            inputs.insert(i.node(), rng.indices(batch, nnz, cols));
        }
        (ir, inputs)
    }

    /// Deterministic random test inputs
    struct Rng(u64);

    impl Default for Rng {
        fn default() -> Self {
            Self(0x9E37_79B9_7F4A_7C15)
        }
    }

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn floats(&mut self, size: usize) -> TValue {
            TValue::F32((0..size).map(|_| (self.next() % 2001) as f32 / 1000.0 - 1.0).collect())
        }

        /// Indices that sometimes end early (padding and out of range values)
        fn indices(&mut self, batch: usize, nnz: usize, cols: usize) -> TValue {
            TValue::I32(
                (0..batch * nnz)
                    .map(|_| match self.next() % 10 {
                        0 => -1,
                        1 => cols as i32,
                        // features 8192 apart share a bin of the prep sort
                        2 | 3 if cols > BINS => ((self.next() % 4) as usize * BINS + (self.next() % 3) as usize) as i32,
                        v => (v as i32 * 7 + (self.next() % cols as u64) as i32) % cols as i32,
                    })
                    .collect(),
            )
        }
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

        // which is laid out by (position, row), rather than splitting up the usual thread ID
        assert!(main.source.contains("= tid;") && !main.source.contains(" / n"));
        assert!(main.source.contains("sum0 += n"), "bias not summed before the atomic");
    }

    /// Different weights with the same features only need them sorted once,
    /// and their backwards share a kernel as they are laid out the same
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
            assert_eq!(count::<FusedPointwise>(&ir), 1);
        }
    }

    /// Backwards of different weights share a kernel, and stage the same gradients once
    #[test]
    fn fuses_different_weights() {
        let (mut ir, _) = two_weights(64, [40, 100]);
        fuse(&mut ir);
        assert_eq!(count::<SortSparseIndices>(&ir), 2);
        assert_eq!(count::<SparseMatmulBwdSorted>(&ir), 0);
        assert_eq!(count::<FusedPointwise>(&ir), 1);

        ir.transform(CodegenPointwise(cuda())).unwrap();
        let ops = ir.operations();
        let main = ops.iter().find_map(|op| op.data().downcast::<KernelSrc>()).unwrap();
        // one cell for each (offset, list), of 64 positions by 32 rows
        assert!(main.source.contains("__shared__ float stage[8192];"), "gradients staged more than once");
        assert!(main.source.contains("sum0 += n"), "bias not summed before the atomic");
    }

    /// Only backwards laid out the same, whose gradients fit in shared memory together, share a kernel
    #[test]
    fn fuses_only_with_same_layout() {
        // each term has its own list, so stages into a cell of its own
        let kernels = |rows: [usize; 2], gradients: [usize; 2], shared: bool| {
            let b = IRBuilder::default();
            let lists = (0..3).map(|_| b.add_input(128 * 6, DType::I32)).collect::<Vec<_>>();
            let common = (0..gradients[0]).map(|_| b.add_input(128 * rows[0], DType::F32)).collect::<Vec<_>>();

            let outs = [0, 1].map(|w| {
                let bwd = SparseMatmul::new(DType::F32, 128, rows[w], 40 + w, rows[w], 0, 6).unwrap().invert();
                let mut multi = SparseMatmulBwdMulti::new(bwd);
                (1..gradients[w]).for_each(|_| multi.push(bwd).unwrap());

                let inputs = (0..gradients[w]).flat_map(|j| {
                    let g = if shared { common[j] } else { b.add_input(128 * rows[w], DType::F32) };
                    [g, lists[j]]
                });
                b.add_op(inputs.collect::<Vec<_>>(), multi).unwrap()[0]
            });

            let mut ir = b.build(outs);
            fuse(&mut ir);
            assert_eq!(count::<SparseMatmulBwdSorted>(&ir), 0);
            count::<FusedPointwise>(&ir)
        };

        assert_eq!(kernels([64, 64], [2, 3], false), 1);
        assert_eq!(kernels([64, 32], [1, 1], false), 2, "different rows");
        assert_eq!(kernels([64, 64], [3, 3], false), 2, "gradients do not fit in shared memory");
        assert_eq!(kernels([64, 64], [3, 3], true), 1, "shared gradients only staged once");
    }

    /// Staging as many gradients and summing as many rows as are allowed still fuses
    #[test]
    fn fuses_largest() {
        let (mut ir, _) = largest(64, 40);
        fuse(&mut ir);
        assert_eq!(count::<SparseMatmulBwdSorted>(&ir), 0);
        assert_eq!(count::<FusedPointwise>(&ir), 1);

        ir.transform(CodegenPointwise(cuda())).unwrap();
        let ops = ir.operations();
        let main = ops.iter().find_map(|op| op.data().downcast::<KernelSrc>()).unwrap();
        assert!(main.source.contains(&format!("__shared__ float stage[{}];", MAX_STAGED * 64 * 32)));
        assert!(main.source.contains(&format!("__shared__ float sums{}", MAX_ROW_SUMS - 1)));
    }

    #[test]
    fn applies_only_to_supported_shapes_and_devices() {
        // with `cells` lists, each of `terms / cells` terms
        let splits_into = |batch, rows, cols, terms: usize, cells: usize, props| {
            let bwd = SparseMatmul::new(DType::F32, batch, rows, cols, rows, 0, 6).unwrap().invert();
            let mut multi = SparseMatmulBwdMulti::new(bwd);
            (1..terms).for_each(|_| multi.push(bwd).unwrap());

            let b = IRBuilder::default();
            let lists = (0..cells).map(|_| b.add_input(batch * 6, DType::I32)).collect::<Vec<_>>();
            let inputs =
                (0..terms).flat_map(|j| [b.add_input(batch * rows, DType::F32), lists[j % cells]]).collect::<Vec<_>>();
            let out = b.add_op(inputs, multi).unwrap()[0];
            let mut ir = b.build([out]);

            ir.transform(SplitSparseMatmulBwd(props)).unwrap();
            count::<SparseMatmulBwdSorted>(&ir) == 1
        };
        let splits = |batch, rows, cols, cells, props| splits_into(batch, rows, cols, cells, cells, props);

        assert!(splits(128, 64, 40, 1, cuda()));
        assert!(splits(128, 64, 100_000, 1, cuda()));
        assert!(splits(128, 64, 1 << 24, 1, cuda()));
        assert!(splits(128, 64, 40, 5, cuda()));
        assert!(!splits(128, 64, 40, 6, cuda()), "gradients do not fit in shared memory");
        assert!(splits_into(128, 64, 40, 12, 2, cuda()), "terms of the same list summed into a cell");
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

        // respectively: small, more rows than fit in a single block, more features than the sort has
        // counters with weights larger than the L2 of most GPUs, backwards of two weights in one kernel,
        // and all the shared memory allowed
        let examples =
            [example(64, 40), example(512, 40), example(64, 100_000), two_weights(64, [40, 20_000]), largest(64, 40)];

        for (ir, inputs) in examples {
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

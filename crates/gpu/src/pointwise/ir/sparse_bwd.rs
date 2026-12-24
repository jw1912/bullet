//! Lowering of kernels containing [`PointwiseOp::SpMMTSorted`].
//!
//! Each block handles `ROWS` rows of a chunk of `POSITIONS` positions. It evaluates the fused
//! pointwise body for those once, keeping the gradients in shared memory, then walks the sorted
//! pairs of the chunk summing in registers, with one global atomic per (feature, row, offset).
//! (Shared-memory float atomics are no way out on most NVIDIA GPUs: they compile to CAS loops)
//!
//! Every other op of the fused kernel is emitted as usual, except scalar F32 atomic adds (e.g. the
//! bias gradient reductions), which would otherwise hit the few cache lines of a small buffer
//! once per element, making the L2 slices holding them a hot spot whose load depended on where
//! the buffer happened to be placed (up to 20% slower kernels): each thread sums its additions
//! to the same index in registers, then the block sums the threads of each lane, so that a
//! block adds once per index instead of once per position.

use std::fmt::Write;

use bullet_compiler::{ir::IRError, tensor::DType};

use crate::{
    kernel::KernelSrc,
    pointwise::{
        operations::{MemIO, PointwiseOp},
        sparse::{POSITIONS, ROWS},
    },
    runtime::{DeviceProps, Dim3},
};

use super::{KernelArgs, PointwiseIR};

const THREADS: u32 = 512;

/// Position of `x` in `list`, appending it if absent.
fn slot<T: PartialEq + Copy>(list: &mut Vec<T>, x: T) -> usize {
    list.iter().position(|&y| y == x).unwrap_or_else(|| {
        list.push(x);
        list.len() - 1
    })
}

impl PointwiseIR {
    /// Atomic adds summed in the block before reaching memory.
    fn reducible(io: MemIO) -> bool {
        io.p2size == 0 && io.buf_ty == DType::F32
    }

    pub(super) fn has_sorted_bwd(&self) -> bool {
        self.ir.operations().any(|op| matches!(op.data(), PointwiseOp::SpMMTSorted { .. }))
    }

    /// ### Safety
    ///
    /// Same invariants as [`PointwiseIR::lower`].
    pub(super) unsafe fn lower_sorted_bwd(&self, name: String, props: &DeviceProps) -> Result<KernelSrc, IRError> {
        let fmt_err = |e: std::fmt::Error| IRError::from(format!("{e:?}"));

        // blocks are laid out by position and row, so the thread ID can't have been changed
        if !matches!(self.ir.op(self.ir.parent_op(self.tid)?)?.data(), PointwiseOp::ThreadId) {
            return Err("Sorted sparse matmul backwards chooses its own launch order!".into());
        }

        // distinct offsets into the weights gradient
        let mut offsets = Vec::new();
        // every backward, by stage slot: (op, index list, offset slot)
        let mut terms = Vec::new();
        let mut shared = None;

        for id in self.ir.topo_order_ops()? {
            let op = self.ir.op(id)?;
            if let PointwiseOp::SpMMTSorted { sort, rows, stride, term } = *op.data() {
                let [weights, pairs, counts, _] = op.inputs()[..] else { panic!() };

                let this = (weights, pairs, counts, sort, rows, stride);
                if *shared.get_or_insert(this) != this {
                    return Err("Only one sorted sparse matmul backwards allowed per kernel!".into());
                }

                terms.push((id, term.list, slot(&mut offsets, term.offset)));
            }
        }

        let Some((weights, pairs, counts, sort, rows, stride)) = shared else {
            return Err("No sorted sparse matmul backwards in kernel!".into());
        };

        if self.size.get() != sort.batch().get() * rows {
            return Err("Mismatched kernel size!".into());
        }

        let slots = terms.len();
        let num_idx = sort.lists();
        let cols = sort.cols().get();
        let chunks = sort.chunks();
        let chunk_pairs = sort.chunk_pairs();
        let pair_bits = sort.pair_bits();
        // grid order: with row slices fastest, the blocks running at the same time (a few chunks) add
        // to every column of the weights gradient, which stays in L2 only if it is small; with chunks
        // fastest, they all add to one slice of `ROWS` columns (at most `cols * ROWS * 4` bytes, the
        // features of the batch touch fewer), so that a weights gradient much larger than L2 is read
        // and written back once instead of once per chunk touching it. Chunk-major costs little when
        // the gradient fits (<1% on a 4.7 MB gradient with a 48 MB L2): it is also the choice when
        // the L2 size is unknown.
        let chunk_major = props.l2_size().is_none_or(|l2| cols * stride * 4 > l2 / 2);
        let (row_block, chunk_block) = if chunk_major { ("y", "x") } else { ("x", "y") };

        let KernelArgs { inputs, outputs, arg_order, requires_zero } = self.kernel_args()?;

        // main kernel, phase 1: the fused body for each (position, row) of the block, with the
        // reducible atomic adds summed per thread while their index stays the same
        let reducible = self
            .ir
            .operations()
            .filter(|op| matches!(*op.data(), PointwiseOp::AtomicAdd(io) if Self::reducible(io)))
            .count();
        // the block sums go through the stage once phase 2 is done with it
        let reduce = POSITIONS * slots * ROWS >= reducible * 2 * THREADS as usize;
        let mut atomics = Vec::new();
        let body = self
            .body_code(props, |id, op| match op {
                PointwiseOp::ThreadId => Some(format!("const int OUT1 = (sb_b0 + sb_s) * {rows} + sb_r0 + sb_c;")),
                PointwiseOp::SpMMTSorted { .. } => {
                    let k = terms.iter().position(|&(op, _, _)| op == id).unwrap();
                    Some(format!("sb_stage[(sb_s * {slots} + {k}) * {ROWS} + sb_c] = IN4;"))
                }
                &PointwiseOp::AtomicAdd(io) if reduce && Self::reducible(io) => {
                    let k = atomics.len();
                    atomics.push(Self::var_name(self.ir.op(id).unwrap().inputs()[0]));
                    Some(format!(
                        "if (IN2 != sb_ai{k}) {{ if (sb_ai{k} >= 0) atomicAdd(IN1 + sb_ai{k}, sb_av{k}); sb_ai{k} = IN2; \
                         sb_av{k} = 0.0f; }} sb_av{k} += IN3;"
                    ))
                }
                _ => None,
            })
            .map_err(fmt_err)?;

        let mut main = self.signature(&name, props).map_err(fmt_err)?;

        for k in 0..atomics.len() {
            writeln!(&mut main, "    int sb_ai{k} = -1;\n    float sb_av{k} = 0.0f;").map_err(fmt_err)?;
        }

        write!(
            &mut main,
            "    __shared__ float sb_stage[{stage}];
    const int sb_chunk = blockIdx.{chunk_block};
    const int sb_r0 = blockIdx.{row_block} * {ROWS};
    const int sb_b0 = sb_chunk * {POSITIONS};
    for (int sb_k = threadIdx.x; sb_k < {POSITIONS} * {ROWS}; sb_k += blockDim.x) {{
        const int sb_s = sb_k / {ROWS};
        const int sb_c = sb_k % {ROWS};
",
            stage = POSITIONS * slots * ROWS,
        )
        .map_err(fmt_err)?;

        for line in body.lines() {
            writeln!(&mut main, "        {line}").map_err(fmt_err)?;
        }

        // phase 2: each warp sums a slice of the sorted pairs, lane = row
        let w = Self::var_name(weights);
        let accs = (0..offsets.len()).map(|d| format!("sb_acc{d} = 0.0f")).collect::<Vec<_>>().join(", ");
        let flush = offsets
            .iter()
            .enumerate()
            .map(|(d, off)| {
                format!(
                    "if (sb_acc{d} != 0.0f) atomicAdd({w} + sb_cur * {stride} + {off} + sb_r0 + sb_lane, sb_acc{d}); \
                     sb_acc{d} = 0.0f;"
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        let mut cases = String::new();
        for p in 0..num_idx {
            write!(&mut cases, "case {p}: ").map_err(fmt_err)?;
            for (k, &(_, sp, d)) in terms.iter().enumerate() {
                if sp == p {
                    write!(&mut cases, "sb_acc{d} += sb_src[{}]; ", k * ROWS).map_err(fmt_err)?;
                }
            }
            write!(&mut cases, "break; ").map_err(fmt_err)?;
        }

        // after phase 2, the threads of a lane, which all handled the same row, are summed by warp 0
        // for each atomic, with one add per distinct index (one when the index only depends on the
        // row), through the stage
        let mut block_sums = String::new();
        if !atomics.is_empty() {
            writeln!(&mut block_sums, "    __syncthreads();").map_err(fmt_err)?;
            for k in 0..atomics.len() {
                let (ri, rv) = (2 * k * THREADS as usize, (2 * k + 1) * THREADS as usize);
                write!(
                    &mut block_sums,
                    "    reinterpret_cast<int*>(sb_stage)[{ri} + threadIdx.x] = sb_ai{k};\n    sb_stage[{rv} + threadIdx.x] = sb_av{k};\n"
                )
                .map_err(fmt_err)?;
            }
            write!(&mut block_sums, "    __syncthreads();\n    if (threadIdx.x < 32) {{").map_err(fmt_err)?;
            for (k, buf) in atomics.iter().enumerate() {
                let (ri, rv) = (2 * k * THREADS as usize, (2 * k + 1) * THREADS as usize);
                write!(
                    &mut block_sums,
                    "
        {{
            const int* sb_ri = reinterpret_cast<const int*>(sb_stage) + {ri};
            const int sb_i = sb_ri[threadIdx.x];
            float sb_v = 0.0f;
            for (int sb_t = threadIdx.x; sb_t < blockDim.x; sb_t += 32) {{
                const int sb_j = sb_ri[sb_t];
                if (sb_j == sb_i) sb_v += sb_stage[{rv} + sb_t];
                else if (sb_j >= 0) atomicAdd({buf} + sb_j, sb_stage[{rv} + sb_t]);
            }}
            if (sb_i >= 0) atomicAdd({buf} + sb_i, sb_v);
        }}"
                )
                .map_err(fmt_err)?;
            }
            write!(&mut block_sums, "\n    }}\n").map_err(fmt_err)?;
        }

        write!(
            &mut main,
            "    }}
    __syncthreads();
    const int sb_lane = threadIdx.x & 31;
    const int sb_warp = threadIdx.x >> 5;
    const int sb_warps = blockDim.x >> 5;
    const int sb_n = {counts}[sb_chunk];
    const int* sb_list = {pairs} + sb_chunk * {chunk_pairs};
    const int sb_lo = sb_n * sb_warp / sb_warps;
    const int sb_hi = sb_n * (sb_warp + 1) / sb_warps;
    float {accs};
    int sb_cur = -1;
    for (int sb_base = sb_lo; sb_base < sb_hi; sb_base += 32) {{
        const int sb_mine = sb_base + sb_lane < sb_hi ? sb_list[sb_base + sb_lane] : 0;
        const int sb_m = min(32, sb_hi - sb_base);
        for (int sb_i = 0; sb_i < sb_m; sb_i++) {{
            const int sb_pr = __shfl_sync(0xffffffff, sb_mine, sb_i);
            const int sb_f = sb_pr >> {pair_bits};
            if (sb_f != sb_cur) {{
                if (sb_cur >= 0) {{ {flush} }}
                sb_cur = sb_f;
            }}
            const int sb_sp = sb_pr & {pair_mask};
            const float* sb_src = sb_stage + (sb_sp / {num_idx}) * {slot_stride} + sb_lane;
            switch (sb_sp % {num_idx}) {{ {cases}}}
        }}
    }}
    if (sb_cur >= 0) {{ {flush} }}
{block_sums}}}
",
            pairs = Self::var_name(pairs),
            counts = Self::var_name(counts),
            slot_stride = slots * ROWS,
            pair_mask = (1 << pair_bits) - 1,
        )
        .map_err(fmt_err)?;

        let [chunks, row_blocks] = [chunks, rows / ROWS].map(|x| x.try_into().unwrap());
        let gdim = if chunk_major {
            Dim3 { x: chunks, y: row_blocks, z: 1 }
        } else {
            Dim3 { x: row_blocks, y: chunks, z: 1 }
        };

        Ok(unsafe { KernelSrc::new(inputs, outputs, name, main, arg_order, requires_zero, gdim, THREADS, 0) })
    }
}

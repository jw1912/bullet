//! Ordering batch elements by output bucket.
//!
//! A kernel computing a bucketed [`NarrowMatmul`](crate::rewrites::NarrowMatmul) reads the
//! weights of each batch element's bucket, which together are too large to stay in L1 if the
//! batch elements in flight have random buckets. Computing them in the order given by
//! [`BucketOrder`] instead means those in flight (mostly) share a bucket.

use std::collections::BTreeSet;

use bullet_compiler::tensor::{
    DType, IRTrace, OpType, Size, TType, TValue, TensorIR, TensorOp,
    transform::{IRTransform, modify::AddOperation},
};

use crate::{kernel::KernelSrc, runtime::Dim3};

/// Threads of the single block that orders the batch
const THREADS: usize = 1024;
const WARPS: usize = THREADS / 32;
// the sums of all warps are summed by a single warp
const _: () = assert!(WARPS == 32);
/// Each warp keeps a counter for each bucket in shared memory, of the 48KB allowed
pub const MAX_ORDERED_BUCKETS: usize = 256;

/// Takes the bucket of each batch element, and returns the batch elements sorted by bucket
/// (stably, with buckets out of range treated as the nearest in range).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BucketOrder {
    pub batch: Size,
    pub buckets: usize,
}

impl BucketOrder {
    fn clamped(&self, bucket: i32) -> usize {
        bucket.clamp(0, self.buckets as i32 - 1) as usize
    }

    fn lower(&self) -> KernelSrc {
        assert!(self.buckets <= MAX_ORDERED_BUCKETS);
        let Self { batch, buckets } = *self;
        let batch = batch.get();
        let counters = buckets * WARPS;

        // for each warp's chunk of 32 batch elements, each lane's bucket, or `buckets` if past the end,
        // and the lanes with the same bucket
        let for_each_element = |body: &str| {
            format!(
                "\
    #pragma unroll 4
    for (int i = start + lane; i < start + {chunk}; i += 32) {{
        const int bucket = i < {batch} ? min(max(buckets[i], 0), {last}) : {buckets};
        const unsigned same = __match_any_sync(0xffffffff, bucket);
        const bool leader = (same & below) == 0;
        int* counter = counts + bucket * {WARPS} + warp;
{body}
    }}",
                chunk = batch.div_ceil(WARPS).next_multiple_of(32),
                last = buckets - 1,
            )
        };

        // counting sort, with each warp counting a contiguous chunk of the batch, so that the prefix
        // sum of the counts in (bucket, warp) order gives where each warp's elements go
        let source = format!(
            "\
extern \"C\" __global__ void bucket_order(const int* buckets, int* order) {{
    __shared__ int counts[{counters}];
    __shared__ int warp_sums[{WARPS}];
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const unsigned below = (1u << lane) - 1;
    const int start = warp * {chunk};
    for (int i = threadIdx.x; i < {counters}; i += {THREADS}) counts[i] = 0;
    __syncthreads();
{count}
    __syncthreads();
    // exclusive prefix sum, each thread handling a contiguous range of counters
    const int first = min(int(threadIdx.x) * {per_thread}, {counters});
    const int end = min(first + {per_thread}, {counters});
    int total = 0;
    for (int i = first; i < end; i++) total += counts[i];
    int sum = total;
    for (int offset = 1; offset < 32; offset *= 2) {{
        const int below = __shfl_up_sync(0xffffffff, sum, offset);
        if (lane >= offset) sum += below;
    }}
    if (lane == 31) warp_sums[warp] = sum;
    __syncthreads();
    if (warp == 0) {{
        int warp_sum = warp_sums[lane];
        for (int offset = 1; offset < 32; offset *= 2) {{
            const int below = __shfl_up_sync(0xffffffff, warp_sum, offset);
            if (lane >= offset) warp_sum += below;
        }}
        warp_sums[lane] = warp_sum;
    }}
    __syncthreads();
    sum += (warp > 0 ? warp_sums[warp - 1] : 0) - total;
    for (int i = first; i < end; i++) {{
        const int count = counts[i];
        counts[i] = sum;
        sum += count;
    }}
    __syncthreads();
{scatter}
}}
",
            chunk = batch.div_ceil(WARPS).next_multiple_of(32),
            per_thread = counters.div_ceil(THREADS),
            count = for_each_element("        if (bucket < BUCKETS && leader) *counter += __popc(same);"),
            scatter = for_each_element(
                "\
        const int dest = bucket < BUCKETS ? *counter + __popc(same & below) : 0;
        __syncwarp();
        if (bucket < BUCKETS) {
            order[dest] = i;
            if (leader) *counter += __popc(same);
        }
        __syncwarp();"
            ),
        )
        .replace("BUCKETS", &buckets.to_string());

        // safety: buckets are read only within the batch, and the order is written at the offsets of the
        // batch elements in the counting sort, so within it
        unsafe {
            KernelSrc::new(
                self.inputs(),
                self.outputs(),
                "bucket_order".to_string(),
                source,
                vec![(0, true), (0, false)],
                BTreeSet::new(),
                Dim3 { x: 1, y: 1, z: 1 },
                THREADS as u32,
                0,
            )
        }
    }
}

impl OpType for BucketOrder {
    fn opname(&self) -> String {
        format!("bucket.order<{:?}, {}>", self.batch, self.buckets)
    }

    fn inputs(&self) -> Vec<TType> {
        vec![TType::new(self.batch, DType::I32)]
    }

    fn outputs(&self) -> Vec<TType> {
        vec![TType::new(self.batch, DType::I32)]
    }

    fn evaluate(&self, inputs: Vec<&TValue>, mut outputs: Vec<&mut TValue>) -> bool {
        let (TValue::I32(buckets), TValue::I32(order)) = (inputs[0], &mut outputs[0]) else { return false };

        let mut sorted = (0..self.batch.get()).collect::<Vec<_>>();
        sorted.sort_by_key(|&i| self.clamped(buckets[i]));

        for (out, i) in order.iter_mut().zip(sorted) {
            *out = i as i32;
        }

        true
    }

    fn equals(&self, other: &TensorOp) -> bool {
        other.downcast::<Self>() == Some(self)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodegenBucketOrder;

impl IRTransform for CodegenBucketOrder {
    fn apply(&self, ir: &mut TensorIR) -> Result<(), IRTrace> {
        for op in ir.operations() {
            if let Some(order) = op.data().downcast::<BucketOrder>() {
                ir.replace_op(op.id(), AddOperation::new(op.inputs(), Ok(TensorOp::new(order.lower()))))?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use bullet_compiler::{
        ir::NodeId,
        tensor::{IRBuilder, TValue},
    };

    use super::*;

    /// Ordering `batch` elements with buckets that are sometimes out of range
    fn example(batch: usize, buckets: usize) -> (TensorIR, NodeId, TValue) {
        let builder = IRBuilder::default();
        let input = builder.add_input(batch, DType::I32);
        let order = builder.add_op([input], BucketOrder { batch: batch.into(), buckets }).unwrap()[0];
        let ir = builder.build([order]);
        let values = (0..batch).map(|i| ((i * 7919 + i / 3) % (buckets + 2)) as i32 - 1).collect();
        (ir, input.node(), TValue::I32(values))
    }

    #[test]
    fn sorts_stably() {
        let (ir, input, values) = example(200, 5);
        let TValue::I32(buckets) = &values else { unreachable!() };
        let outputs = ir.evaluate(std::collections::BTreeMap::from([(input, values.clone())])).unwrap().unwrap();
        let TValue::I32(order) = outputs.values().next().unwrap() else { panic!() };

        let key = |i: i32| buckets[i as usize].clamp(0, 4);
        assert!(order.windows(2).all(|x| (key(x[0]), x[0]) < (key(x[1]), x[1])));
        assert_eq!(order.len(), 200);
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn matches_cpu() {
        use std::collections::BTreeMap;

        use crate::{
            buffer::Buffer,
            function::Function,
            runtime::{Device, cuda::Cuda},
        };

        let device = Device::<Cuda>::new(0).unwrap();
        let stream = device.new_stream().unwrap();

        // fewer elements than threads, a partial chunk for each warp, a large batch, and the most buckets
        for (batch, buckets) in [(64, 8), (1000, 3), (131_072, 8), (10_000, MAX_ORDERED_BUCKETS)] {
            let (ir, input, values) = example(batch, buckets);
            let expected = ir.evaluate(std::collections::BTreeMap::from([(input, values.clone())])).unwrap().unwrap();

            let mut func = Function::new(device.clone(), ir).unwrap();
            func.prealloc().unwrap();

            let mut bufs = BTreeMap::new();
            bufs.insert(input, Buffer::from_host(&device, &values).unwrap());
            for (&id, value) in &expected {
                bufs.insert(id, Buffer::zeroed(&device, DType::I32, value.size()).unwrap());
            }

            func.execute(stream.clone(), &bufs).unwrap().value().unwrap();

            for (id, value) in expected {
                assert_eq!(bufs[&id].to_host().unwrap(), value, "batch={batch} buckets={buckets}");
            }
        }
    }
}

/*
Benchmarks a training step of the network in `examples/advanced`, without output buckets.

Run with
    cargo bench -p bullet_lib --features cuda --bench advanced_nobuckets

It uses the batch prepared by the `advanced` bench, so run that first.
*/
// the batch is only loaded here, never prepared
#[allow(dead_code)]
mod common;

// without the inputs mapper, which needs the buckets
#[allow(dead_code)]
#[path = "../examples/advanced/inputs.rs"]
mod inputs;

use bullet_lib::game::inputs::{ChessBucketsMirrored, SparseInputType};
use bullet_trainer::{
    model::{InitSettings, ModelDefinition, ModelInputs, ModelWeights},
    optimiser::{
        Optimiser,
        adam::{AdamW, AdamWParams},
    },
    run::DefaultDevice,
};

use common::BenchSettings;

const L1: usize = 768;
const L2: usize = 16;
const L3: usize = 32;
const Q0: i16 = 255;
const Q1: i16 = 128;

const FT_SHIFT: usize = 8;
const FT_SHIFT_SCALE: f32 = Q0 as f32 / ((1 << FT_SHIFT) as f32);
const I8_RANGE: f32 = i8::MAX as f32 / (Q1 as f32);
const L1_RANGE: f32 = I8_RANGE * FT_SHIFT_SCALE * FT_SHIFT_SCALE;
const PP_RANGE: f32 = i8::MAX as f32 / (Q0 as f32);

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

const BATCH_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/bench/advanced.batch");

const SETTINGS: BenchSettings =
    BenchSettings { batch_size: 16_384 * 8, warmup_steps: 20, steps_per_trial: 200, trials: 5, learning_rate: 0.001 };

fn main() {
    let pp = inputs::PawnPawnInputs::new(inputs::three_file_band_mask());
    let psqt = ChessBucketsMirrored::new(BUCKET_LAYOUT);

    let inputs = ModelInputs::default()
        .add_sparse("stm/pp", (pp.num_inputs(), 1), pp.max_active())
        .add_sparse("ntm/pp", (pp.num_inputs(), 1), pp.max_active())
        .add_sparse("stm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
        .add_sparse("ntm/psqt", (psqt.num_inputs(), 1), psqt.max_active())
        .add_dense("targets", (1, 1));

    let defn = ModelDefinition::build(&inputs, |builder, ((((stm_pp, ntm_pp), stm_psqt), ntm_psqt), target)| {
        let l0_pp = builder.new_affine("l0/pp/", pp.num_inputs(), L1);

        let l0f = builder.new_weights("l0/fac", (L1, 768), InitSettings::Zeroed);
        let psqt_init = InitSettings::Normal { mean: 0.0, stdev: (2f32 / 32.0).sqrt() };
        let mut l0_psqt = builder.new_weights("l0/psqt", (L1, psqt.num_inputs()), psqt_init);
        l0_psqt = l0_psqt + l0f.repeat(psqt.num_inputs() / 768);

        let l1 = builder.new_affine("l1/", L1, L2);
        let l2 = builder.new_affine("l2/", L2 * 2, L3);
        let l3 = builder.new_affine("l3/", L3, 1);

        let ft = |pp, psqt, start, end| {
            (l0_pp.slice(start, end).forward(pp) + l0_psqt.slice_rows(start, end).matmul(psqt)).crelu()
        };
        let stm_hidden = ft(stm_pp, stm_psqt, 0, L1 / 2) * ft(stm_pp, stm_psqt, L1 / 2, L1);
        let ntm_hidden = ft(ntm_pp, ntm_psqt, 0, L1 / 2) * ft(ntm_pp, ntm_psqt, L1 / 2, L1);
        let l0_out = stm_hidden.concat(ntm_hidden);

        let l0_out_norm = l0_out.reduce_sum_rows() / (L1 as f32);

        let l1_out = l1.forward(l0_out);
        let hl2 = l1_out.concat(l1_out.abs_pow(2.0)).crelu();

        let l2_out = l2.forward(hl2);
        let hl3 = l2_out.crelu();

        let l3_out = l3.forward(hl3);

        let loss = l3_out.sigmoid().squared_error(target);

        let loss = loss + 0.005 * l0_out_norm;

        (Some(loss.reduce_sum_batch()), vec![("output".to_string(), l3_out)])
    });

    let weights = ModelWeights::new(&defn, 12412421);
    let device = DefaultDevice::new(0).unwrap();
    let mut optimiser = Optimiser::<_, AdamW<_>>::new(defn, weights, device, AdamWParams::default()).unwrap();

    let l0_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    optimiser.set_params_for_weight("l0/fac", l0_clip);
    optimiser.set_params_for_weight("l0/psqt", l0_clip);

    let pp_clip = AdamWParams { max_weight: PP_RANGE, min_weight: -PP_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l0/pp/w", pp_clip);

    let l1_clip = AdamWParams { max_weight: L1_RANGE, min_weight: -L1_RANGE, ..Default::default() };
    optimiser.set_params_for_weight("l1/w", l1_clip);

    // the same batch as the advanced bench, which prepares it
    let mut batch =
        common::load_or_prepare_batch(BATCH_PATH, || panic!("Run the advanced bench first to prepare the batch"));
    batch.remove("buckets");
    common::bench_training_step("advanced (no buckets)", &mut optimiser, &batch, &SETTINGS);
}

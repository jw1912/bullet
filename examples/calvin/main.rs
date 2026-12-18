#[path = "../hobbes/filter.rs"]
mod filter;

use bullet_lib::{
    game::inputs::{ChessBucketsMirrored, get_num_buckets},
    nn::{
        InitSettings,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{
            TrainingSchedule, TrainingSteps,
            lr::{self, LrScheduler},
            wdl::{self, WdlScheduler},
        },
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::{ViriBinpackLoader, ViriFilter},
    },
};

const NET_NAME: &str = "calvin1024_8b";
const READ_BUF_MB: usize = 8192;
const READ_THREADS: usize = 8;
const MAP_THREADS: usize = 8;
const SAVE_RATE: usize = 32;
const DATA_PATH_1: &str = "/Users/dan/git/dan/hobbes-data/hobbes-all.vf";
const DATA_PATH_2: &str = "/Users/dan/git/dan/hobbes-data/hobbes-best.vf";

const SUPERBATCHES_STAGE0: usize = 100;
const SUPERBATCHES_STAGE1: usize = 800;
const SUPERBATCHES_STAGE2: usize = 200;
const SCALE: f32 = 400.0;

// Calvin's network: (768x8hm -> 1024)x2 -> 1, with SCReLU.
const HL_SIZE: usize = 1024;
const QA: i16 = 255;
const QB: i16 = 64;
const INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
    0, 1, 2, 3,
    4, 4, 5, 5,
    6, 6, 6, 6,
    6, 6, 6, 6,
    6, 6, 6, 6,
    7, 7, 7, 7,
    7, 7, 7, 7,
    7, 7, 7, 7,
];

fn main() {
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .save_format(&[
            // merge in the factoriser weights
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            let l0f = builder.new_weights("l0f", (HL_SIZE, 768), InitSettings::Zeroed);
            let mut l0 = builder.new_affine("l0", 768 * INPUT_BUCKETS, HL_SIZE);
            l0.init_with_effective_input_size(32);
            l0.weights = l0.weights + l0f.repeat(INPUT_BUCKETS);

            let l1 = builder.new_affine("l1", 2 * HL_SIZE, 1);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            l1.forward(stm_hidden.concat(ntm_hidden))
        });

    let l0_clip = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);
    trainer.optimiser.set_params_for_weight("l0f", l0_clip);

    let settings =
        LocalSettings { threads: MAP_THREADS, test_set: None, output_directory: "checkpoints", batch_queue_size: 32 };

    let loader =
        |path| ViriBinpackLoader::new(path, READ_BUF_MB, READ_THREADS, ViriFilter::Custom(filter::should_keep));
    let loader_1 = loader(DATA_PATH_1);
    let loader_2 = loader(DATA_PATH_2);

    const WARMUP_SBS: usize = SUPERBATCHES_STAGE0 / 2;
    const COOLDOWN_SBS: usize = SUPERBATCHES_STAGE0 - WARMUP_SBS;
    let stage0 = schedule(
        0,
        SUPERBATCHES_STAGE0,
        lr::Sequence {
            first: lr::LinearDecayLR { initial_lr: 1e-4, final_lr: 5e-3, final_superbatch: WARMUP_SBS },
            second: lr::LinearDecayLR { initial_lr: 5e-3, final_lr: 1e-4, final_superbatch: COOLDOWN_SBS },
            first_scheduler_final_superbatch: WARMUP_SBS,
        },
        wdl::ConstantWDL { value: 0.2 },
    );
    trainer.run(&stage0, &settings, &loader_1);

    let stage1 = schedule(
        1,
        SUPERBATCHES_STAGE1,
        lr::LinearDecayLR { initial_lr: 1e-3, final_lr: 1e-6, final_superbatch: SUPERBATCHES_STAGE1 },
        wdl::LinearWDL { start: 0.2, end: 0.5 },
    );
    trainer.run(&stage1, &settings, &loader_1);

    let stage2 = schedule(
        2,
        SUPERBATCHES_STAGE2,
        lr::LinearDecayLR { initial_lr: 1e-5, final_lr: 1e-7, final_superbatch: SUPERBATCHES_STAGE2 },
        wdl::ConstantWDL { value: 1.0 },
    );
    trainer.run(&stage2, &settings, &loader_2);
}

fn schedule<LR: LrScheduler, WDL: WdlScheduler>(
    stage: usize,
    end_superbatch: usize,
    lr_scheduler: LR,
    wdl_scheduler: WDL,
) -> TrainingSchedule<LR, WDL> {
    TrainingSchedule {
        net_id: format!("{NET_NAME}-stage{stage}"),
        eval_scale: SCALE,
        steps: TrainingSteps {
            batch_size: 16_384 * 8,
            batches_per_superbatch: 6104 / 8,
            start_superbatch: 1,
            end_superbatch,
        },
        wdl_scheduler,
        lr_scheduler,
        save_rate: SAVE_RATE,
    }
}

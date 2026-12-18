#[path = "../hobbes/filter.rs"]
mod filter;
mod net;

use bullet_lib::{
    trainer::{
        schedule::{
            TrainingSchedule, TrainingSteps,
            lr::{self, LrScheduler},
            wdl::{self, WdlScheduler},
        },
        settings::LocalSettings,
    },
    value::loader::{ViriBinpackLoader, ViriFilter},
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

fn main() {
    let mut trainer = net::trainer();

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

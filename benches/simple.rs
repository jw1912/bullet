/*
Benchmarks a training step of the network in `examples/simple.rs`, with a larger hidden layer:
    (768 -> 1024)x2 -> 1

Run with
    cargo bench -p bullet_lib --features cuda --bench simple

The batch is prepared from `data/baseline.data` on the first run and cached
in `data/bench/`, pass `-- --prepare` to prepare it again.
*/
mod common;

use bullet_lib::{
    game::{formats::bulletformat::ChessBoard, inputs::Chess768},
    nn::optimiser::AdamW,
    trainer::save::SavedFormat,
    value::{ValueTrainerBuilder, loader::DirectSequentialDataLoader},
};
use bullet_trainer::{
    model::{ModelInputs, ModelInputsMapper},
    reader::ReadMapLoader,
};

use common::BenchSettings;

const HIDDEN_SIZE: usize = 1024;
const SCALE: f32 = 400.0;
const WDL: f32 = 0.75;

const DATA_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/baseline.data");
const BATCH_PATH: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../data/bench/simple.batch");

const SETTINGS: BenchSettings =
    BenchSettings { batch_size: 16_384, warmup_steps: 100, steps_per_trial: 1000, trials: 5, learning_rate: 0.001 };

fn main() {
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(Chess768)
        .save_format(&[SavedFormat::id("l0w"), SavedFormat::id("l0b"), SavedFormat::id("l1w"), SavedFormat::id("l1b")])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
            let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, 1);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer)
        });

    let batch = common::load_or_prepare_batch(BATCH_PATH, || {
        let reader = DirectSequentialDataLoader::new(&[DATA_PATH]);
        common::first_batch(ReadMapLoader::new(reader, make_inputs_mapper(), 4), SETTINGS.batch_size)
    });

    common::bench_training_step("simple", &mut trainer.optimiser, &batch, &SETTINGS);
}

/// Prepares the same inputs as `ValueTrainer` does for the network above
fn make_inputs_mapper() -> ModelInputsMapper<ChessBoard> {
    use bullet_lib::game::inputs::SparseInputType;

    let nnz = Chess768.max_active();

    let inputs = ModelInputs::default()
        .add_sparse("stm", (768, 1), nnz)
        .add_sparse("nstm", (768, 1), nnz)
        .add_dense("targets", (1, 1));

    ModelInputsMapper::build(&inputs, move |pos: &ChessBoard, _, ((stm, ntm), target)| {
        let mut cnt = 0;
        Chess768.map_features(pos, |our, opp| {
            stm[cnt] = our as i32;
            ntm[cnt] = opp as i32;
            cnt += 1;
        });

        if cnt < nnz {
            stm[cnt] = -1;
            ntm[cnt] = -1;
        }

        let score = 1.0 / (1.0 + (-f32::from(pos.score) / SCALE).exp());
        let result = f32::from(pos.result) / 2.0;
        target[0] = WDL * result + (1.0 - WDL) * score;
    })
}

//! Trains the mirrored evaluation network:
//! (768 x input buckets -> hidden)x2 -> 8 output buckets, with the board
//! mirrored so the viewer's king is on files a-d.
//!
//! usage: bucketed --data <shuffled.bin> [--hidden N] [--layout single|four|eight|sixteen]
//!                 [--id NAME] [--superbatches N] [--batches N] [--wdl X]
//!                 [--lr X] [--threads N] [--load CHECKPOINT]
//!                 [--mix FILE:TIMES]... [--passes N] [--seed N]
//!
//! `--load` starts from the weights and optimiser state of an earlier run
//! (a directory under `checkpoints/`), to train it further on other data;
//! then `--lr` should be small.
//!
//! With `--mix FILE:TIMES`, which may be given several times, the records of
//! FILE are spread at random among those of the `--data` files so that FILE
//! is read TIMES times in each pass over them (see `src/mix.rs`); the files
//! must be shuffled. `--passes N` sets the batches of a superbatch so that
//! the run makes N passes over all of it.
//!
//! `--layout` chooses the king buckets (see `src/layouts.rs`); the default is
//! `four`.
//!
//! The hidden size, the bucket layout, `NUM_OUTPUT_BUCKETS`, `QA`, `QB` and
//! `SCALE` must match `src/nnue.rs` in the engine (with `MIRRORED = true`).

use bullet_lib::{
    game::{inputs::ChessBucketsMirrored, outputs::MaterialCount},
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader},
};
use tabx_trainer::{
    layouts::{self, LAYOUT_FOUR},
    mix::{self, MixedLoader},
};

const NUM_OUTPUT_BUCKETS: usize = 8;
const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;
/// Positions in a batch.
const BATCH: usize = 16_384;

struct Args {
    data: Vec<String>,
    hidden: usize,
    layout: [usize; 32],
    id: String,
    superbatches: usize,
    /// Batches of 16384 positions per superbatch.
    batches: usize,
    /// Weight of the game result in the training target (the rest is the search score).
    wdl: f32,
    lr: f32,
    threads: usize,
    /// Checkpoint directory of an earlier run to start from.
    load: Option<String>,
    /// Extra files to mix in, each as `FILE:TIMES`.
    mix: Vec<String>,
    /// Passes over the data in the whole run; sets `batches` if given.
    passes: Option<f64>,
    /// Seed for the placing of the extra files' records.
    seed: u64,
}

fn parse_args() -> Args {
    let mut args = Args {
        data: Vec::new(),
        hidden: 512,
        layout: LAYOUT_FOUR,
        id: "net".to_string(),
        superbatches: 40,
        batches: 6104,
        wdl: 0.5,
        lr: 0.001,
        threads: 4,
        load: None,
        mix: Vec::new(),
        passes: None,
        seed: 1,
    };
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        let mut value = || iter.next().unwrap_or_else(|| panic!("missing value for {flag}"));
        match flag.as_str() {
            "--data" => args.data.push(value()),
            "--hidden" => args.hidden = value().parse().expect("number"),
            "--layout" => args.layout = layouts::parse(&value()),
            "--id" => args.id = value(),
            "--superbatches" => args.superbatches = value().parse().expect("number"),
            "--batches" => args.batches = value().parse().expect("number"),
            "--wdl" => args.wdl = value().parse().expect("number"),
            "--lr" => args.lr = value().parse().expect("number"),
            "--threads" => args.threads = value().parse().expect("number"),
            "--load" => args.load = Some(value()),
            "--mix" => args.mix.push(value()),
            "--passes" => args.passes = Some(value().parse().expect("number")),
            "--seed" => args.seed = value().parse().expect("number"),
            other => panic!("unknown option {other}"),
        }
    }
    assert!(!args.data.is_empty(), "at least one --data file is required");
    args
}

fn main() {
    let args = parse_args();

    let hidden = args.hidden;
    let layout = args.layout;
    let input_buckets = layouts::buckets(&layout);

    // With several king buckets a "factoriser" is trained alongside: a set of
    // weights shared by all buckets, folded into each bucket when saving.
    let l0w = if input_buckets > 1 {
        SavedFormat::id("l0w").transform(move |store, weights| {
            let factoriser = store.get("l0f").values.f32().repeat(input_buckets);
            weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
        })
    } else {
        SavedFormat::id("l0w")
    };

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(layout))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            l0w.round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // Transposed so each output bucket's weights are contiguous.
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let mut l0 = builder.new_affine("l0", 768 * input_buckets, hidden);
            if input_buckets > 1 {
                let l0f = builder.new_weights("l0f", Shape::new(hidden, 768), InitSettings::Zeroed);
                l0.weights = l0.weights + l0f.repeat(input_buckets);
            }

            let l1 = builder.new_affine("l1", 2 * hidden, NUM_OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            l1.forward(stm_hidden.concat(ntm_hidden)).select(output_buckets)
        });

    if input_buckets > 1 {
        // The saved first-layer weight is the sum of two trained weights, so
        // each is clipped more tightly to keep the sum inside the quantised range.
        let stricter_clipping = AdamWParams { max_weight: 0.99, min_weight: -0.99, ..Default::default() };
        trainer.optimiser.set_params_for_weight("l0w", stricter_clipping);
        trainer.optimiser.set_params_for_weight("l0f", stricter_clipping);
    }

    if let Some(path) = &args.load {
        trainer.load_from_checkpoint(path);
    }

    // The data: the files one after the other, or with `--mix` the extra
    // files spread among them.
    let mixed = (!args.mix.is_empty()).then(|| MixedLoader::new(&args.data, &args.mix, args.seed));
    let a_pass = match &mixed {
        Some(loader) => {
            println!("{}", loader.describe());
            loader.records_per_pass()
        }
        None => args.data.iter().map(|path| mix::records(path)).sum(),
    };
    let batches = match args.passes {
        Some(passes) => mix::batches_per_superbatch(a_pass, passes, args.superbatches, BATCH),
        None => args.batches,
    };

    let schedule = TrainingSchedule {
        net_id: args.id.clone(),
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: BATCH,
            batches_per_superbatch: batches,
            start_superbatch: 1,
            end_superbatch: args.superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: args.wdl },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: args.lr,
            final_lr: args.lr * 0.01,
            final_superbatch: args.superbatches,
        },
        save_rate: args.superbatches,
    };

    let settings = LocalSettings {
        threads: args.threads,
        test_set: None,
        output_directory: "checkpoints",
        batch_queue_size: 64,
    };

    match &mixed {
        Some(loader) => trainer.run(&schedule, &settings, loader),
        None => {
            let files: Vec<&str> = args.data.iter().map(String::as_str).collect();
            trainer.run(&schedule, &settings, &loader::DirectSequentialDataLoader::new(&files));
        }
    }
}

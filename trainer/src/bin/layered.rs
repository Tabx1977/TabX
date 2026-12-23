//! Trains the layered evaluation network:
//! (768 x input buckets -> hidden)x2 -> L1 -> L2 -> 1, the last three layers
//! once per output bucket, with the board mirrored so the viewer's king is on
//! files a-d.
//!
//! Each side's `hidden` first-layer outputs are clipped to 0..1 and multiplied
//! in pairs (the first half with the second), which leaves `hidden / 2`
//! products a side and `hidden` inputs to the second layer. The two small
//! layers use the squared clipped activation.
//!
//! usage: layered --data <shuffled.bin> [--hidden N] [--l1 N] [--l2 N]
//!                [--layout single|four|eight|sixteen]
//!                [--id NAME] [--superbatches N] [--batches N] [--wdl X]
//!                [--lr X] [--threads N] [--sparsity X] [--load CHECKPOINT]
//!                [--mix FILE:TIMES]... [--passes N] [--seed N]
//!                [--probe-score-only] [--loss-power X]
//!
//! `--layout` chooses the king buckets: the first layer has a set of weights
//! for each bucket, and each side uses the set for the square its own king
//! stands on (see `src/layouts.rs`). The default, `single`, is one set. With
//! more than one, a "factoriser" is trained alongside, as in `bucketed.rs`:
//! one set of weights that every bucket shares and that is added to each
//! bucket's own, so that what holds wherever the king is learns from every
//! position. It is folded into the buckets' weights when the network is
//! saved. Each of the two is then kept within +-0.99, so that their sum fits
//! the range of the quantised weights.
//!
//! `--load` starts from the weights and optimiser state of an earlier run
//! (a directory under `checkpoints/`) of the same shape, to train it further
//! on other data; then `--lr` should be small.
//!
//! With `--sparsity X` the loss of every position grows by X times the mean
//! of its pairwise products. The engine skips the products that are zero,
//! so a network that is pushed towards fewer of them is faster to evaluate;
//! the loss the trainer reports then includes this term.
//!
//! With `--mix FILE:TIMES`, which may be given several times, the records of
//! FILE are spread at random among those of the `--data` files so that FILE
//! is read TIMES times in each pass over them (see `src/mix.rs`); the files
//! must be shuffled. `--passes N` sets the batches of a superbatch so that
//! the run makes N passes over all of it.
//!
//! With `--probe-score-only` a probe (a record whose last byte has bit 3 set,
//! see the engine's `src/datagen.rs`) is trained on its search score alone,
//! whatever `--wdl` says. Nobody played a probe out: its "result" was drawn
//! at random from its score, which on average is the score again, so the
//! result only adds noise to its target. Other records are not affected.
//!
//! `--loss-power X` makes the loss of a position |output - target|^X in
//! place of the squared difference (X = 2, the default).
//!
//! The saved file holds, in this order:
//!   first-layer weights   i16  B x 768 x hidden (per king bucket and input,
//!                                               x 255; B is the number of
//!                                               buckets, 1 for `single`)
//!   first-layer biases    i16  hidden          (x 255)
//!   second-layer weights  f32  8 x L1 x hidden (per bucket and output)
//!   second-layer biases   f32  8 x L1
//!   third-layer weights   f32  8 x L2 x L1     (per bucket and output)
//!   third-layer biases    f32  8 x L2
//!   output weights        f32  8 x L2
//!   output biases         f32  8
//! and is padded to a multiple of 64 bytes. With king buckets, the first-layer
//! weights of a bucket are its own plus the factoriser's. The engine's build
//! script turns the second layer's weights into 8 bits, with a step of its
//! own for each output; they are kept within +-0.99 here so that no step is
//! coarser than 1/128. The engine has to be built with the same layout
//! (`TABX_NET_LAYOUT`).

use bullet_lib::{
    game::{formats::bulletformat::ChessBoard, inputs::ChessBucketsMirrored, outputs::MaterialCount},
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
    layouts::{self, LAYOUT_SINGLE},
    mix::{self, MixedLoader},
};

const NUM_OUTPUT_BUCKETS: usize = 8;
const SCALE: i32 = 400;
/// First-layer weights and biases are stored times this.
const QA: i16 = 255;
/// Largest second-layer weight.
const L1_LIMIT: f32 = 0.99;
/// Positions in a batch.
const BATCH: usize = 16_384;
/// The bit of a record's last byte that marks a probe (see `src/datagen.rs`).
const PROBE_BIT: u8 = 0x08;

/// With `--probe-score-only`: the weight of the result in a record's target,
/// none for a probe.
fn score_only_for_probes(pos: &ChessBoard, wdl: f32) -> f32 {
    if pos.extra()[2] & PROBE_BIT != 0 { 0.0 } else { wdl }
}

struct Args {
    data: Vec<String>,
    hidden: usize,
    l1: usize,
    l2: usize,
    /// King bucket of each king square on files a-d.
    layout: [usize; 32],
    id: String,
    superbatches: usize,
    /// Batches of 16384 positions per superbatch.
    batches: usize,
    /// Weight of the game result in the training target (the rest is the search score).
    wdl: f32,
    lr: f32,
    threads: usize,
    /// Weight of the mean pairwise product in the loss.
    sparsity: f32,
    /// Checkpoint directory to start from.
    load: Option<String>,
    /// Extra files to mix in, each as `FILE:TIMES`.
    mix: Vec<String>,
    /// Passes over the data in the whole run; sets `batches` if given.
    passes: Option<f64>,
    /// Seed for the placing of the extra files' records.
    seed: u64,
    /// Train probes on their search score alone.
    probe_score_only: bool,
    /// Exponent of the loss (2 for the squared error).
    loss_power: f32,
}

fn parse_args() -> Args {
    let mut args = Args {
        data: Vec::new(),
        hidden: 1024,
        l1: 16,
        l2: 32,
        layout: LAYOUT_SINGLE,
        id: "layered".to_string(),
        superbatches: 60,
        batches: 6104,
        wdl: 0.3,
        lr: 0.001,
        threads: 4,
        sparsity: 0.0,
        load: None,
        mix: Vec::new(),
        passes: None,
        seed: 1,
        probe_score_only: false,
        loss_power: 2.0,
    };
    let mut iter = std::env::args().skip(1);
    while let Some(flag) = iter.next() {
        let mut value = || iter.next().unwrap_or_else(|| panic!("missing value for {flag}"));
        match flag.as_str() {
            "--data" => args.data.push(value()),
            "--hidden" => args.hidden = value().parse().expect("number"),
            "--l1" => args.l1 = value().parse().expect("number"),
            "--l2" => args.l2 = value().parse().expect("number"),
            "--layout" => args.layout = layouts::parse(&value()),
            "--id" => args.id = value(),
            "--superbatches" => args.superbatches = value().parse().expect("number"),
            "--batches" => args.batches = value().parse().expect("number"),
            "--wdl" => args.wdl = value().parse().expect("number"),
            "--lr" => args.lr = value().parse().expect("number"),
            "--threads" => args.threads = value().parse().expect("number"),
            "--sparsity" => args.sparsity = value().parse().expect("number"),
            "--load" => args.load = Some(value()),
            "--mix" => args.mix.push(value()),
            "--passes" => args.passes = Some(value().parse().expect("number")),
            "--seed" => args.seed = value().parse().expect("number"),
            "--probe-score-only" => args.probe_score_only = true,
            "--loss-power" => args.loss_power = value().parse().expect("number"),
            other => panic!("unknown option {other}"),
        }
    }
    assert!(!args.data.is_empty(), "at least one --data file is required");
    assert!(args.hidden % 2 == 0, "--hidden must be even: its outputs are multiplied in pairs");
    assert!(args.loss_power > 1.0, "--loss-power must be above 1");
    args
}

fn main() {
    let args = parse_args();
    let (hidden, l1_size, l2_size) = (args.hidden, args.l1, args.l2);
    let layout = args.layout;
    let input_buckets = layouts::buckets(&layout);

    let sparsity = args.sparsity;
    let loss_power = args.loss_power;

    // The network: its output, and the pairwise products of both sides.
    macro_rules! network {
        ($builder:ident, $stm:ident, $ntm:ident, $buckets:ident) => {{
            let mut l0 = $builder.new_affine("l0", 768 * input_buckets, hidden);
            // Before the factoriser is added: this sets how the weight "l0w"
            // starts, and looks it up as `l0.weights`, which the sum below
            // is not.
            l0.init_with_effective_input_size(32);
            if input_buckets > 1 {
                // The factoriser, repeated for every bucket (bucket after
                // bucket, as the inputs are numbered) and added to the
                // buckets' own weights. `slice` below takes its rows from
                // `l0.weights`, so from the sum, and the factoriser trains
                // along with the rest.
                let l0f = $builder.new_weights("l0f", Shape::new(hidden, 768), InitSettings::Zeroed);
                l0.weights = l0.weights + l0f.repeat(input_buckets);
            }
            let l1 = $builder.new_affine("l1", hidden, NUM_OUTPUT_BUCKETS * l1_size);
            let l2 = $builder.new_affine("l2", l1_size, NUM_OUTPUT_BUCKETS * l2_size);
            let l3 = $builder.new_affine("l3", l2_size, NUM_OUTPUT_BUCKETS);

            // The first half of the first layer times the second half.
            let half = |input, start, end| l0.slice(start, end).forward(input).crelu();
            let stm_hidden = half($stm, 0, hidden / 2) * half($stm, hidden / 2, hidden);
            let ntm_hidden = half($ntm, 0, hidden / 2) * half($ntm, hidden / 2, hidden);
            let products = stm_hidden.concat(ntm_hidden);

            let out1 = l1.forward(products).select($buckets).screlu();
            let out2 = l2.forward(out1).select($buckets).screlu();
            (l3.forward(out2).select($buckets), products)
        }};
    }

    // With king buckets, the factoriser is folded into every bucket's
    // weights when saving: it is the same for each, and the buckets follow
    // one another, so it is simply repeated.
    let l0w = if input_buckets > 1 {
        SavedFormat::id("l0w").transform(move |store, weights| {
            let factoriser = store.get("l0f").values.f32().repeat(input_buckets);
            weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
        })
    } else {
        SavedFormat::id("l0w")
    };

    let builder = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(layout))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            l0w.round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // Transposed so the weights of one bucket, and in it of one
            // output, are contiguous.
            SavedFormat::id("l1w").transpose(),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ]);
    let builder = if args.probe_score_only { builder.wdl_adjust_function(score_only_for_probes) } else { builder };
    let mut trainer = if sparsity > 0.0 || loss_power != 2.0 {
        builder.build_custom(move |builder, (stm_inputs, ntm_inputs, output_buckets), targets| {
            let (output, products) = network!(builder, stm_inputs, ntm_inputs, output_buckets);
            let predicted = output.sigmoid();
            let mut loss = if loss_power == 2.0 {
                predicted.squared_error(targets)
            } else {
                predicted.power_error(targets, loss_power)
            };
            if sparsity > 0.0 {
                let mean_product = products.reduce_sum_rows() / hidden as f32;
                loss = loss + sparsity * mean_product;
            }
            (output, loss)
        })
    } else {
        builder.loss_fn(|output, target| output.sigmoid().squared_error(target)).build(
            |builder, stm_inputs, ntm_inputs, output_buckets| {
                network!(builder, stm_inputs, ntm_inputs, output_buckets).0
            },
        )
    };

    let limit = AdamWParams { max_weight: L1_LIMIT, min_weight: -L1_LIMIT, ..Default::default() };
    trainer.optimiser.set_params_for_weight("l1w", limit);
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

mod attacks;
mod bench;
mod calibrate;
mod datagen;
mod evalimport;
mod history;
mod movegen;
mod movepick;
mod nnue;
mod params;
mod position;
mod probes;
mod retarget;
mod search;
mod tablebase;
mod tt;
#[cfg(test)]
mod tests;
mod types;
mod uci;
mod zobrist;

use position::Position;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        None => uci::run(),
        Some("bench") => {
            let depth = args.get(1).and_then(|d| d.parse().ok()).unwrap_or(bench::DEFAULT_DEPTH);
            bench::run(depth);
        }
        Some("perft") => {
            let depth: u32 = args.get(1).and_then(|d| d.parse().ok()).unwrap_or(6);
            let fen = if args.len() > 2 { args[2..].join(" ") } else { position::START_FEN.into() };
            match Position::from_fen(&fen) {
                Ok(pos) => uci::perft_divide(&pos, depth, false),
                Err(e) => eprintln!("{e}"),
            }
        }
        Some("datagen") => {
            let mut cfg = datagen::Config {
                out: "data/selfplay.bin".into(),
                threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
                positions: 10_000_000,
                nodes: 5000,
                dfrc: false,
                books: Vec::new(),
                random_plies: (8, 9),
                hash_mb: 1,
                side_lines: 0.0,
                side_max_loss: i32::MAX,
                probes: 0.0,
                second_out: None,
                second_nodes: 5000,
                second_hash_mb: 1,
                seed: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(1, |d| d.as_nanos() as u64),
            };
            let mut random_plies = None;
            let mut book_part = (0, 1);
            let mut iter = args[1..].iter();
            while let Some(arg) = iter.next() {
                let mut value = || iter.next().cloned().unwrap_or_default();
                match arg.as_str() {
                    "--book" => {
                        let path = value();
                        match std::fs::read_to_string(&path) {
                            Ok(text) => {
                                let lines: Vec<String> = text
                                    .lines()
                                    .map(str::trim)
                                    .filter(|line| !line.is_empty())
                                    .map(String::from)
                                    .collect();
                                if lines.is_empty() {
                                    eprintln!("no openings in {path}");
                                    return;
                                }
                                cfg.books.push(lines);
                            }
                            Err(e) => {
                                eprintln!("cannot read {path}: {e}");
                                return;
                            }
                        }
                    }
                    "--random-plies" => {
                        // "N" or "MIN-MAX".
                        let text = value();
                        let (low, high) = text.split_once('-').unwrap_or((&text, &text));
                        match (low.parse::<usize>(), high.parse::<usize>()) {
                            (Ok(low), Ok(high)) if low <= high => random_plies = Some((low, high)),
                            _ => {
                                eprintln!("--random-plies takes a number or a range such as 0-2");
                                return;
                            }
                        }
                    }
                    "--book-part" => {
                        // "I/N": the I-th of N parts of every book.
                        let text = value();
                        let parts = text.split_once('/').map(|(i, n)| (i.parse::<usize>(), n.parse::<usize>()));
                        match parts {
                            Some((Ok(i), Ok(n))) if 1 <= i && i <= n => book_part = (i - 1, n),
                            _ => {
                                eprintln!("--book-part takes I/N, such as 2/4 for the second of four parts");
                                return;
                            }
                        }
                    }
                    "--out" => cfg.out = value(),
                    "--threads" => cfg.threads = value().parse().unwrap_or(cfg.threads).max(1),
                    "--positions" => cfg.positions = value().parse().unwrap_or(cfg.positions),
                    "--nodes" => cfg.nodes = value().parse().unwrap_or(cfg.nodes).max(1),
                    "--seed" => cfg.seed = value().parse().unwrap_or(cfg.seed),
                    "--hash" => cfg.hash_mb = value().parse().unwrap_or(cfg.hash_mb).max(1),
                    "--side-lines" => {
                        // In percent of the positions of a game.
                        cfg.side_lines = value().parse::<f64>().unwrap_or(0.0).clamp(0.0, 100.0) / 100.0
                    }
                    "--side-max-loss" => cfg.side_max_loss = value().parse().unwrap_or(cfg.side_max_loss),
                    "--probes" => {
                        // In percent of the positions of a game.
                        cfg.probes = value().parse::<f64>().unwrap_or(0.0).clamp(0.0, 100.0) / 100.0
                    }
                    "--second-out" => cfg.second_out = Some(value()),
                    "--second-nodes" => cfg.second_nodes = value().parse().unwrap_or(cfg.second_nodes).max(1),
                    "--second-hash" => {
                        cfg.second_hash_mb = value().parse().unwrap_or(cfg.second_hash_mb).max(1)
                    }
                    "--dfrc" => cfg.dfrc = true,
                    other => {
                        eprintln!("unknown datagen option '{other}'");
                        return;
                    }
                }
            }
            // After a book position a few random moves are enough to make the games differ.
            cfg.random_plies = random_plies.unwrap_or(if cfg.books.is_empty() { (8, 9) } else { (0, 2) });
            // One part of every book, for a run that shares its openings with others.
            let (part, parts) = book_part;
            for book in &mut cfg.books {
                let mut number = 0;
                book.retain(|_| {
                    number += 1;
                    (number - 1) % parts == part
                });
                if book.is_empty() {
                    eprintln!("a book has no line for part {} of {parts}", part + 1);
                    return;
                }
            }
            datagen::run(cfg);
        }
        Some("import-evals") => {
            let mut cfg = evalimport::Config {
                out: "data/lichess.bin".into(),
                threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
                min_depth: 16,
                scale: 128,
                limit: 0,
                lines: 0,
                plies: 2,
                known: None,
                shards: 0,
                also: None,
            };
            let mut iter = args[1..].iter();
            while let Some(arg) = iter.next() {
                let mut value = || iter.next().cloned().unwrap_or_default();
                match arg.as_str() {
                    "--out" => cfg.out = value(),
                    "--threads" => cfg.threads = value().parse().unwrap_or(cfg.threads).max(1),
                    "--min-depth" => cfg.min_depth = value().parse().unwrap_or(cfg.min_depth),
                    "--scale" => cfg.scale = value().parse().unwrap_or(cfg.scale),
                    "--limit" => cfg.limit = value().parse().unwrap_or(0),
                    "--lines" => cfg.lines = value().parse().unwrap_or(0),
                    "--plies" => cfg.plies = value().parse().unwrap_or(cfg.plies).max(1),
                    "--known" => cfg.known = Some(value()),
                    "--shards" => cfg.shards = value().parse().unwrap_or(0),
                    "--also" => cfg.also = Some(value()),
                    other => {
                        eprintln!("unknown import-evals option '{other}'");
                        return;
                    }
                }
            }
            if cfg.lines > 0 {
                evalimport::run_lines(cfg);
            } else {
                evalimport::run(cfg);
            }
        }
        Some("index-evals") => {
            let mut cfg = evalimport::IndexConfig {
                out: "tools/lichess-evals/evals.idx".into(),
                threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
                limit: 0,
            };
            let mut iter = args[1..].iter();
            while let Some(arg) = iter.next() {
                let mut value = || iter.next().cloned().unwrap_or_default();
                match arg.as_str() {
                    "--out" => cfg.out = value(),
                    "--threads" => cfg.threads = value().parse().unwrap_or(cfg.threads).max(1),
                    "--limit" => cfg.limit = value().parse().unwrap_or(0),
                    other => {
                        eprintln!("unknown index-evals option '{other}'");
                        return;
                    }
                }
            }
            evalimport::index(cfg);
        }
        Some("calibrate") => {
            let mut cfg = calibrate::Config {
                groups: vec![Vec::new()],
                out: String::new(),
                result_weights: None,
                keep_scores: false,
            };
            let mut iter = args[1..].iter();
            while let Some(arg) = iter.next() {
                let mut value = || iter.next().cloned().unwrap_or_default();
                match arg.as_str() {
                    "--in" => cfg.groups.last_mut().unwrap().push(value()),
                    "--next" => cfg.groups.push(Vec::new()),
                    "--out" => cfg.out = value(),
                    "--keep-scores" => cfg.keep_scores = true,
                    "--result-weights" => {
                        let weights: Vec<f64> =
                            value().split(',').map(|w| w.trim().parse().unwrap_or(-1.0)).collect();
                        match <[f64; calibrate::BUCKETS]>::try_from(weights) {
                            Ok(weights) if weights.iter().all(|w| (0.0..=1.0).contains(w)) => {
                                cfg.result_weights = Some(weights)
                            }
                            _ => {
                                eprintln!("--result-weights takes eight numbers from 0 to 1, fewest pieces first");
                                return;
                            }
                        }
                    }
                    other => {
                        eprintln!("unknown calibrate option '{other}'");
                        return;
                    }
                }
            }
            cfg.groups.retain(|group| !group.is_empty());
            if cfg.groups.is_empty() || cfg.out.is_empty() {
                eprintln!("calibrate needs --in FILE (once or more) and --out FILE");
                return;
            }
            calibrate::run(cfg);
        }
        Some("probes") => {
            let mut cfg = probes::Config {
                input: String::new(),
                out: String::new(),
                skip: 0,
                positions: u64::MAX,
                threads: std::thread::available_parallelism().map_or(1, |n| n.get()),
                nodes: 5000,
                hash_mb: 1,
                seed: std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .map_or(1, |d| d.as_nanos() as u64),
                moves: 1,
                screen: u64::MAX,
                audit: String::new(),
            };
            let mut iter = args[1..].iter();
            while let Some(arg) = iter.next() {
                let mut value = || iter.next().cloned().unwrap_or_default();
                match arg.as_str() {
                    "--moves" => cfg.moves = value().parse().unwrap_or(1).min(1),
                    "--screen" => cfg.screen = value().parse().unwrap_or(cfg.screen),
                    "--audit" => cfg.audit = value(),
                    "--in" => cfg.input = value(),
                    "--out" => cfg.out = value(),
                    "--skip" => cfg.skip = value().parse().unwrap_or(0),
                    "--positions" => cfg.positions = value().parse().unwrap_or(cfg.positions),
                    "--threads" => cfg.threads = value().parse().unwrap_or(cfg.threads).max(1),
                    "--nodes" => cfg.nodes = value().parse().unwrap_or(cfg.nodes).max(1),
                    "--hash" => cfg.hash_mb = value().parse().unwrap_or(cfg.hash_mb).max(1),
                    "--seed" => cfg.seed = value().parse().unwrap_or(cfg.seed),
                    other => {
                        eprintln!("unknown probes option '{other}'");
                        return;
                    }
                }
            }
            if cfg.input.is_empty() || cfg.out.is_empty() {
                eprintln!("probes needs --in FILE and --out FILE");
                return;
            }
            if cfg.screen == u64::MAX {
                cfg.screen = cfg.nodes / datagen::PROBE_SCREEN;
            }
            if cfg.screen == 0 && !cfg.audit.is_empty() {
                eprintln!("--audit needs a first look to judge: --screen must not be 0");
                return;
            }
            probes::run(cfg);
        }
        Some("retarget") => {
            let mut cfg = retarget::Config { inputs: Vec::new(), out: String::new(), weights: Vec::new() };
            let mut iter = args[1..].iter();
            while let Some(arg) = iter.next() {
                let mut value = || iter.next().cloned().unwrap_or_default();
                match arg.as_str() {
                    "--in" => cfg.inputs.push(value()),
                    "--out" => cfg.out = value(),
                    "--weights" => {
                        cfg.weights = value().split(',').map(|w| w.trim().parse().unwrap_or(-1.0)).collect()
                    }
                    other => {
                        eprintln!("unknown retarget option '{other}'");
                        return;
                    }
                }
            }
            if cfg.inputs.is_empty() || cfg.out.is_empty() {
                eprintln!("retarget needs --in FILE (once or more), --out FILE and --weights W0,W1,...");
                return;
            }
            retarget::run(cfg);
        }
        Some(other) => {
            eprintln!("unknown command '{other}'");
            eprintln!("usage: tabx                        UCI mode");
            eprintln!("       tabx bench [depth]");
            eprintln!("       tabx perft <depth> [fen]");
            eprintln!("       tabx datagen [--out FILE] [--threads N] [--positions N] [--nodes N] [--hash MB] [--seed N]");
            eprintln!("                      [--book FILE]... [--book-part I/N] [--random-plies N|MIN-MAX] [--dfrc]");
            eprintln!("                      [--side-lines PERCENT [--side-max-loss CENTIPAWNS]] [--probes PERCENT]");
            eprintln!("                      [--second-out FILE] [--second-nodes N] [--second-hash MB]");
            eprintln!("       tabx import-evals [--out FILE] [--threads N] [--min-depth N] [--scale PERCENT] [--limit LINES]");
            eprintln!("                      [--lines N [--plies M] [--known FILE] [--shards N] [--also FILE]]");
            eprintln!("       tabx index-evals [--out FILE] [--threads N] [--limit LINES]");
            eprintln!("       tabx probes --in FILE --out FILE [--skip N] [--positions N] [--threads N] [--nodes N] [--hash MB] [--seed N]");
            eprintln!("                      [--moves 0]");
            eprintln!("       tabx retarget --in FILE... --out FILE --weights W0,W1,...");
            eprintln!("       tabx calibrate --in FILE... [--next --in FILE...]... --out FILE");
            eprintln!("                      [--result-weights W0,...,W7] [--keep-scores]");
            eprintln!("                      (both read the Lichess evaluation database, uncompressed, from standard input)");
        }
    }
}

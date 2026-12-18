//! Syzygy tablebases over UCI, tested on the real engine over its standard
//! input and output: the options, a directory that is not there, and what
//! a search reports with the tables and without them.
//!
//! The tables are the directory `TABX_SYZYGY` names, or else
//! `tools/syzygy/3-4-5` in the repository (the 3-4-5 piece set, which is
//! not part of it). Without them the tests that need them pass without
//! checking anything, and say so.

use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

/// King and queen against king.
const WON_ENDING: &str = "8/8/8/8/8/2k5/8/KQ6 w - - 0 1";
/// Six pieces, so not in the tables, until the queen takes the rook.
const CAPTURE_INTO_TABLES: &str = "4k3/p7/8/7r/8/5Q2/8/3KN3 w - - 0 1";

fn tables() -> Option<String> {
    let dir = std::env::var("TABX_SYZYGY")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tools/syzygy/3-4-5").to_string());
    if std::path::Path::new(&dir).is_dir() {
        Some(dir)
    } else {
        eprintln!("skipped: no Syzygy tables in {dir} (TABX_SYZYGY can name another directory)");
        None
    }
}

struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Engine {
    fn start() -> Engine {
        let mut child = Command::new(env!("CARGO_BIN_EXE_tabx"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("the engine starts");
        let stdin = child.stdin.take().expect("engine input");
        let stdout = child.stdout.take().expect("engine output");
        let (sender, lines) = mpsc::channel();
        std::thread::spawn(move || {
            for line in BufReader::new(stdout).lines() {
                let Ok(line) = line else { break };
                if sender.send(line).is_err() {
                    break;
                }
            }
        });
        Engine { child, stdin, lines }
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").expect("engine accepts input");
        self.stdin.flush().expect("engine accepts input");
    }

    /// Every line up to and including the first that starts with `prefix`,
    /// which has to arrive within 30 seconds.
    fn lines_until(&mut self, prefix: &str) -> Vec<String> {
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut seen = Vec::new();
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) => {
                    let done = line.starts_with(prefix);
                    seen.push(line);
                    if done {
                        return seen;
                    }
                }
                Err(_) => panic!("no line starting with {prefix:?} after {seen:?}"),
            }
        }
    }

    /// The `info string` lines that answer a `setoption`, up to `readyok`.
    fn set_option(&mut self, name: &str, value: &str) -> Vec<String> {
        self.send(&format!("setoption name {name} value {value}"));
        self.send("isready");
        let mut lines = self.lines_until("readyok");
        lines.pop();
        lines
    }

    /// The last `info depth` line and the `bestmove` line of a search.
    fn search(&mut self, fen: &str, depth: u32) -> (String, String) {
        self.send(&format!("position fen {fen}"));
        self.send(&format!("go depth {depth}"));
        let mut lines = self.lines_until("bestmove");
        let bestmove = lines.pop().unwrap();
        let info = lines.into_iter().rfind(|line| line.starts_with("info depth")).expect("an info line");
        (info, bestmove)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The number after `name` in an info line.
fn field(line: &str, name: &str) -> Option<i64> {
    let mut tokens = line.split_whitespace();
    tokens.find(|&t| t == name)?;
    tokens.next()?.parse().ok()
}

#[test]
fn options_are_listed() {
    let mut engine = Engine::start();
    engine.send("uci");
    let lines = engine.lines_until("uciok");
    for option in [
        "option name SyzygyPath type string default <empty>",
        "option name SyzygyProbeDepth type spin default 1 min 1 max 100",
        "option name Syzygy50MoveRule type check default true",
        "option name SyzygyProbeLimit type spin default 7 min 0 max 7",
    ] {
        assert!(lines.iter().any(|line| line == option), "{option} not in {lines:?}");
    }
}

#[test]
fn a_missing_directory_is_reported_and_harmless() {
    let mut engine = Engine::start();
    let answer = engine.set_option("SyzygyPath", "/no/such/tablebase directory");
    assert_eq!(answer.len(), 2, "{answer:?}");
    assert!(answer[0].starts_with("info string Cannot read the tablebase directory /no/such/tablebase directory: "));
    assert_eq!(answer[1], "info string Found 0 WDL and 0 DTZ tablebase files (up to 0-man).");
    // The engine plays on, without tables.
    let (info, bestmove) = engine.search(WON_ENDING, 6);
    assert!(!info.contains("tbhits"), "{info}");
    assert!(bestmove.starts_with("bestmove "), "{bestmove}");
}

/// A path in another encoding than UTF-8, as a GUI may send it from a
/// Windows code page, is reported as one that cannot be read; the engine
/// does not stop reading its input.
#[test]
fn a_path_that_is_not_utf8_is_reported() {
    let mut engine = Engine::start();
    engine.stdin.write_all(b"setoption name SyzygyPath value /no/such/Se\xf1al\nisready\n").unwrap();
    engine.stdin.flush().unwrap();
    let answer = engine.lines_until("readyok");
    assert!(answer[0].starts_with("info string Cannot read the tablebase directory /no/such/Se\u{fffd}al: "), "{answer:?}");
    let (_, bestmove) = engine.search(WON_ENDING, 4);
    assert!(bestmove.starts_with("bestmove "), "{bestmove}");
}

#[test]
fn searches_report_tablebase_hits() {
    let Some(dir) = tables() else { return };
    let mut engine = Engine::start();
    // A missing directory next to the real one does not keep it from loading.
    let separator = if cfg!(windows) { ';' } else { ':' };
    let answer = engine.set_option("SyzygyPath", &format!("/no/such/directory{separator}{dir}"));
    assert_eq!(answer.len(), 2, "{answer:?}");
    assert_eq!(answer[1], "info string Found 145 WDL and 145 DTZ tablebase files (up to 5-man).");

    // At a root in the tables: the root moves count as hits, and the score
    // is the tables' win.
    let (info, _) = engine.search(WON_ENDING, 8);
    assert!(field(&info, "tbhits").is_some_and(|hits| hits > 0), "{info}");
    assert!(info.contains("score cp 20000") || info.contains("score mate"), "{info}");

    // Above the tables, positions after captures into them are probed. The
    // principal variation goes on past the capture: there the tables only
    // bound the score, and the search looks for a mate.
    let (info, bestmove) = engine.search(CAPTURE_INTO_TABLES, 8);
    assert!(field(&info, "tbhits").is_some_and(|hits| hits > 0), "{info}");
    assert!(field(&info, "cp").is_some_and(|cp| cp > 19_000), "{info}");
    assert!(bestmove.starts_with("bestmove f3h5"), "{bestmove}");
    let pv = info.split(" pv ").nth(1).expect("a pv");
    assert!(pv.split_whitespace().count() >= 2, "{info}");

    // "<empty>" unloads them: no hits reported, and the score is an evaluation.
    assert!(engine.set_option("SyzygyPath", "<empty>").is_empty());
    let (info, _) = engine.search(CAPTURE_INTO_TABLES, 8);
    assert!(!info.contains("tbhits"), "{info}");
    assert!(field(&info, "cp").is_some_and(|cp| cp < 19_000), "{info}");
}

//! Whole games through the UCI loop: the engine against itself over pipes,
//! as a match program or a GUI plays it, on a clock of each kind and once in
//! Chess960. Every move has to be legal and in time. The games are short and
//! prove nothing about strength; they show that a built engine plays on the
//! system the tests run on.

use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, Color, Position};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::time::{Duration, Instant};

/// How far a clock may run over before the test fails. A shared test machine
/// can stop a process for a moment; an engine that ignores its clock runs
/// over by much more.
const LATE_MS: i64 = 400;
/// A game that is not over by then is left there.
const MAX_PLIES: usize = 160;

struct Engine {
    child: Child,
    stdin: ChildStdin,
    lines: Receiver<String>,
}

impl Engine {
    fn start(chess960: bool) -> Engine {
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
        let mut engine = Engine { child, stdin, lines };
        engine.send("uci");
        assert!(engine.wait_for("uciok", 10_000).is_some(), "no answer to uci");
        engine.send(&format!("setoption name UCI_Chess960 value {chess960}"));
        engine.send("setoption name Hash value 64");
        engine.send("ucinewgame");
        engine.send("isready");
        assert!(engine.wait_for("readyok", 10_000).is_some(), "no answer to isready");
        engine
    }

    fn send(&mut self, line: &str) {
        writeln!(self.stdin, "{line}").expect("engine accepts input");
        self.stdin.flush().expect("engine accepts input");
    }

    /// The next line that starts with `prefix`, if one arrives within `ms` milliseconds.
    fn wait_for(&mut self, prefix: &str, ms: u64) -> Option<String> {
        let deadline = Instant::now() + Duration::from_millis(ms);
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            match self.lines.recv_timeout(left) {
                Ok(line) if line.starts_with(prefix) => return Some(line),
                Ok(_) => {}
                Err(_) => return None,
            }
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = writeln!(self.stdin, "quit");
        let _ = self.stdin.flush();
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Ok(Some(_)) = self.child.try_wait() {
                return;
            }
            std::thread::sleep(Duration::from_millis(10));
        }
        let _ = self.child.kill();
    }
}

/// A clock: milliseconds at the start, the increment, and after how many
/// moves the starting time is added again, if it is.
struct Clock {
    start: i64,
    inc: i64,
    moves: Option<i64>,
}

/// Plays a game and gives back the number of plies played.
fn play(fen: &str, chess960: bool, clock: &Clock) -> usize {
    let mode = if chess960 { CastlingMode::Chess960 } else { CastlingMode::Standard };
    let mut pos: Chess = fen.parse::<Fen>().expect("a FEN").into_position(mode).expect("a legal position");
    let mut engines = [Engine::start(chess960), Engine::start(chess960)];
    let mut left = [clock.start; 2];
    let mut made = [0i64; 2];
    let mut moves = String::new();
    for ply in 0..MAX_PLIES {
        if pos.is_game_over() {
            return ply;
        }
        let side = usize::from(pos.turn() == Color::Black);
        let engine = &mut engines[side];
        engine.send(&format!("position fen {fen} moves{moves}"));
        let to_go = clock.moves.map_or(String::new(), |n| format!(" movestogo {}", n - made[side] % n));
        engine.send(&format!(
            "go wtime {} btime {} winc {} binc {}{to_go}",
            left[0].max(1),
            left[1].max(1),
            clock.inc,
            clock.inc
        ));
        let asked = Instant::now();
        let answer = engine
            .wait_for("bestmove", (left[side] + 5_000) as u64)
            .unwrap_or_else(|| panic!("no move after{moves} with {} ms left", left[side]));
        left[side] -= asked.elapsed().as_millis() as i64;
        assert!(left[side] >= -LATE_MS, "{} ms over the clock after{moves}", -left[side]);
        let text = answer.split_whitespace().nth(1).expect("a move after bestmove");
        let mv = text
            .parse::<UciMove>()
            .ok()
            .and_then(|uci| uci.to_move(&pos).ok())
            .unwrap_or_else(|| panic!("the illegal move {text} after{moves}"));
        pos.play_unchecked(mv);
        moves.push(' ');
        moves.push_str(text);
        made[side] += 1;
        left[side] = left[side].max(0) + clock.inc;
        if clock.moves.is_some_and(|n| made[side] % n == 0) {
            left[side] += clock.start;
        }
    }
    MAX_PLIES
}

const START: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

#[test]
fn a_game_with_an_increment() {
    let plies = play(START, false, &Clock { start: 2_000, inc: 40, moves: None });
    assert!(plies > 20, "over after {plies} plies");
}

#[test]
fn a_game_with_moves_to_a_control() {
    let plies = play(START, false, &Clock { start: 1_500, inc: 0, moves: Some(20) });
    assert!(plies > 20, "over after {plies} plies");
}

#[test]
fn a_game_without_an_increment() {
    let plies = play(START, false, &Clock { start: 4_000, inc: 0, moves: None });
    assert!(plies > 20, "over after {plies} plies");
}

#[test]
fn a_game_of_chess960() {
    let start = "bqnbrkrn/pppppppp/8/8/8/8/PPPPPPPP/BQNBRKRN w GEge - 0 1";
    let plies = play(start, true, &Clock { start: 2_000, inc: 40, moves: None });
    assert!(plies > 20, "over after {plies} plies");
}

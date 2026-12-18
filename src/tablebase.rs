//! Syzygy endgame tablebases.
//!
//! The tables are read by the `shakmaty-syzygy` crate (by Niklas Fiekas,
//! GPL-3.0-or-later), which works on positions of its sister crate
//! `shakmaty`: a position is copied into that type for every probe. TabX uses
//! the results the way Stockfish does:
//!
//! * At the root of every search, if the root itself is in the tables, the
//!   moves are ranked by their distance to zeroing (DTZ), which also takes the
//!   fifty-move count into account, or by their win/draw/loss value (WDL) if
//!   the DTZ tables are missing. The search then only looks at the moves of the
//!   best rank (`rank_root_moves`).
//! * Inside the search, a position right after a capture or a pawn move with
//!   few enough pieces gets its WDL value from the tables (`Tablebases::probe_wdl`,
//!   used in `Search::search`).
//!
//! Nothing is probed unless `SyzygyPath` names a directory with tables.

use crate::movegen::{MoveList, generate_all};
use crate::position::Position;
use crate::search::{TB_VALUE, from_centipawns};
use crate::types::*;
use shakmaty::{Board, ByColor, ByRole, CastlingMode, Chess, FromSetup, Setup};
use shakmaty_syzygy::{Dtz, Tablebase, Wdl};
use std::cmp::Reverse;
use std::collections::HashSet;
use std::ffi::OsString;
use std::io;
use std::path::PathBuf;

/// Separates the directories in `SyzygyPath`, as in Stockfish: Windows paths
/// contain colons ("C:\...").
pub const PATH_SEPARATOR: char = if cfg!(windows) { ';' } else { ':' };

/// The largest number of pieces any Syzygy table has, and the upper end of
/// `SyzygyProbeLimit`.
pub const MAX_CARDINALITY: u32 = 7;

/// Ranks of root moves run from `-MAX_DTZ` to `MAX_DTZ`, as in Stockfish.
const MAX_DTZ: i32 = 1 << 18;

/// The UCI options for the tablebases, with Stockfish's names and defaults.
#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// `SyzygyProbeDepth`: positions with exactly `probe_limit` pieces are
    /// only probed this many plies or more from the search horizon; smaller
    /// ones at any depth. If `probe_limit` is above the largest tables, as by
    /// default with tables of up to 5 or 6 pieces, every position the tables
    /// cover is probed at any depth, and this has no effect.
    pub probe_depth: i32,
    /// `Syzygy50MoveRule`: a win that the fifty-move rule turns into a draw
    /// (a "cursed win") counts as a draw, and a loss it saves ("blessed")
    /// as a draw too. Off, they count as a win and a loss.
    pub rule50: bool,
    /// `SyzygyProbeLimit`: positions with more pieces are not probed.
    pub probe_limit: u32,
}

impl Settings {
    pub const DEFAULT: Settings = Settings { probe_depth: 1, rule50: true, probe_limit: MAX_CARDINALITY };
}

/// The tables found in the directories of `SyzygyPath`.
pub struct Tablebases {
    tables: Tablebase<Chess>,
}

impl Tablebases {
    /// Adds the tables of every directory in `paths`, which are separated by
    /// `PATH_SEPARATOR`. `report` hears of directories that cannot be read,
    /// of files that cannot be tables, and of what was found. `None` if
    /// there are no tables at all.
    pub fn load(paths: &str, report: &mut dyn FnMut(String)) -> Option<Tablebases> {
        let mut tables = new_tablebase();
        // The same table in two directories counts once (the later one is used).
        let (mut wdl, mut dtz) = (HashSet::<OsString>::new(), HashSet::<OsString>::new());
        for directory in paths.split(PATH_SEPARATOR).filter(|d| !d.is_empty()) {
            let entries = match std::fs::read_dir(directory) {
                Ok(entries) => entries,
                Err(e) => {
                    report(format!("Cannot read the tablebase directory {directory}: {e}"));
                    continue;
                }
            };
            let mut files: Vec<PathBuf> = entries.filter_map(|entry| entry.ok().map(|e| e.path())).collect();
            files.sort();
            for file in files {
                let found = match file.extension().and_then(|e| e.to_str()) {
                    Some("rtbw") => &mut wdl,
                    Some("rtbz") => &mut dtz,
                    _ => continue,
                };
                match tables.add_file(&file) {
                    Ok(()) => {
                        found.insert(file.file_name().unwrap_or_default().to_os_string());
                    }
                    // A name that is not one of a table, such as "KQvK.rtbw.part".
                    Err(e) if e.kind() == io::ErrorKind::InvalidInput => {}
                    // Such as a file of the wrong size, which a broken download leaves.
                    Err(e) => report(format!("Ignored {}: {e}", file.display())),
                }
            }
        }
        report(format!(
            "Found {} WDL and {} DTZ tablebase files (up to {}-man).",
            wdl.len(),
            dtz.len(),
            tables.max_pieces()
        ));
        (tables.max_pieces() > 0).then_some(Tablebases { tables })
    }

    /// The largest number of pieces of any table.
    pub fn max_pieces(&self) -> u32 {
        self.tables.max_pieces() as u32
    }

    /// The WDL value of `pos` for the side to move, as if the fifty-move count
    /// were 0: from -2 (loss) over -1 (loss saved by the fifty-move rule), 0
    /// (draw) and 1 (win spoiled by the fifty-move rule) to 2 (win). Needs only
    /// the WDL tables. `None` if a table is missing or `pos` has castling
    /// rights or more pieces than the tables.
    pub fn probe_wdl(&self, pos: &Position) -> Option<i32> {
        if pos.castling() != 0 || pos.occupied().count() > self.max_pieces() {
            return None;
        }
        self.tables.probe_wdl_after_zeroing(&to_chess(pos)?).ok().map(i32::from)
    }

    /// The distance to zeroing of `pos` in plies, in Stockfish's terms:
    /// positive if the side to move wins, negative if it loses, 0 for a draw;
    /// beyond 100 or -100 for a result that the fifty-move rule changes, and
    /// -1 when the side to move is mated. The true distance can be one ply
    /// more than the value returned (the tables round some), but never where
    /// that would decide the result: not for a distance of exactly 100 right
    /// after a capture or pawn move. Needs the DTZ tables as well.
    pub fn probe_dtz(&self, pos: &Position) -> Option<i32> {
        if pos.castling() != 0 || pos.occupied().count() > self.max_pieces() {
            return None;
        }
        self.tables.probe_dtz(&to_chess(pos)?).ok().map(|dtz| dtz.ignore_rounding().0)
    }
}

/// The table reader. Probes inside the search are frequent, and with memory
/// maps a probe costs about half of what it does with the crate's default
/// reader, which makes a system call for every read (a WDL probe of up to
/// five pieces took 1.6 against 3.3 microseconds on this project's
/// machine). A memory map relies on the files not changing while it exists
/// and turns a failing disk into a crash instead of an error, which is how
/// Stockfish and the other engines that read Syzygy tables use them too. The
/// maps are advised for random access, as Stockfish does. 32-bit builds,
/// which may not have the address space, read through system calls.
fn new_tablebase() -> Tablebase<Chess> {
    #[cfg(target_pointer_width = "64")]
    {
        use shakmaty_syzygy::filesystem::MmapFilesystem;
        // SAFETY: the table files are only read, and nothing in the engine
        // writes to them; see above for what this relies on.
        let filesystem = unsafe { MmapFilesystem::new() }.with_advise_random(true);
        Tablebase::with_filesystem(std::sync::Arc::new(filesystem))
    }
    #[cfg(not(target_pointer_width = "64"))]
    Tablebase::new()
}

/// `pos` as a position of the `shakmaty` crate, without castling rights
/// (probes are only made without them). `None` for a position the crate
/// refuses, which no game reaches.
pub(crate) fn to_chess(pos: &Position) -> Option<Chess> {
    use shakmaty::{Bitboard as Bb, Color as SColor, Square as SSquare};
    let pieces = |pt: PieceType| Bb(pos.by_type(pt).0);
    let board = Board::try_from_bitboards(
        ByRole {
            pawn: pieces(PieceType::Pawn),
            knight: pieces(PieceType::Knight),
            bishop: pieces(PieceType::Bishop),
            rook: pieces(PieceType::Rook),
            queen: pieces(PieceType::Queen),
            king: pieces(PieceType::King),
        },
        ByColor { black: Bb(pos.by_color(Color::Black).0), white: Bb(pos.by_color(Color::White).0) },
    )
    .ok()?;
    let setup = Setup {
        board,
        turn: if pos.stm() == Color::White { SColor::White } else { SColor::Black },
        // TabX keeps the square only when a pawn can capture there.
        ep_square: (pos.ep() != Square::NONE).then(|| SSquare::new(pos.ep().0 as u32)),
        halfmoves: pos.halfmove() as u32,
        ..Setup::empty()
    };
    // A check that no last move could have given is still a position the
    // tables know.
    match Chess::from_setup(setup, CastlingMode::Standard) {
        Ok(chess) => Some(chess),
        Err(error) => error.ignore_impossible_check().ok(),
    }
}

/// A root move with its place among the others by the tablebases (higher is
/// better), and the score to report for it, in the search's units.
#[derive(Clone, Copy, Debug)]
pub struct RankedMove {
    pub mv: Move,
    pub rank: i32,
    pub score: i32,
}

/// How a search uses the tablebases, decided at its root.
#[derive(Clone, Debug)]
pub struct RootTablebase {
    /// Positions with at most this many pieces are probed inside the search;
    /// none if 0.
    pub cardinality: u32,
    pub probe_depth: i32,
    pub rule50: bool,
    /// The root moves were ranked: `moves`, best first.
    pub root_in_tb: bool,
    pub moves: Vec<RankedMove>,
}

impl RootTablebase {
    /// No tablebases.
    pub const OFF: RootTablebase =
        RootTablebase { cardinality: 0, probe_depth: 0, rule50: true, root_in_tb: false, moves: Vec::new() };

    /// The score to report for a root move: its tablebase score if the root
    /// is in the tables.
    pub fn score_of(&self, mv: Move) -> Option<i32> {
        if !self.root_in_tb {
            return None;
        }
        self.moves.iter().find(|m| m.mv == mv).map(|m| m.score)
    }
}

/// Decides how the search of `root` uses the tablebases, and ranks its moves
/// if it is in them (Stockfish's `rank_root_moves`). `game_keys` are the
/// hashes of the earlier positions of the game, oldest first.
pub fn rank_root_moves(
    tables: Option<&Tablebases>,
    settings: Settings,
    root: &Position,
    game_keys: &[u64],
) -> RootTablebase {
    let Some(tables) = tables else { return RootTablebase::OFF };
    let mut tb = RootTablebase {
        cardinality: settings.probe_limit.min(MAX_CARDINALITY),
        probe_depth: settings.probe_depth,
        rule50: settings.rule50,
        root_in_tb: false,
        moves: Vec::new(),
    };
    // Below the largest tables, positions are probed at every depth.
    if tb.cardinality > tables.max_pieces() {
        tb.cardinality = tables.max_pieces();
        tb.probe_depth = 0;
    }
    let mut legal = MoveList::new();
    generate_all(root, &mut legal);
    let pieces = root.occupied().count();
    if legal.is_empty() || tb.cardinality < pieces || root.castling() != 0 {
        return tb;
    }

    let mut moves: Vec<RankedMove> = legal.iter().map(|&mv| RankedMove { mv, rank: 0, score: 0 }).collect();
    // Where the only zeroing move is mate, the distance to zeroing is the
    // distance to mate: then the moves are told apart by it.
    let rank_dtz = root.by_type(PieceType::Pawn).is_empty()
        && (pieces == 3 || (pieces == 4 && (root.by_type(PieceType::Queen) | root.by_type(PieceType::Rook)).is_empty()));
    let mut dtz_available = true;
    tb.root_in_tb = root_probe(tables, root, &mut moves, game_keys, settings.rule50, rank_dtz);
    if !tb.root_in_tb {
        // Without the DTZ tables, the WDL tables still rank the moves.
        dtz_available = false;
        tb.root_in_tb = root_probe_wdl(tables, root, &mut moves, game_keys, settings.rule50);
    }
    if tb.root_in_tb {
        // A stable sort, so moves of the same rank stay in the order of the generator.
        moves.sort_by_key(|m| Reverse(m.rank));
        // The ranking settles everything the search could learn from the
        // tables, unless it is a win known only by WDL: then the search has
        // to find the way to convert it, and probes help.
        if dtz_available || moves[0].score <= 0 {
            tb.cardinality = 0;
        }
        tb.moves = moves;
    }
    tb
}

/// Ranks the root moves by DTZ (Stockfish's `root_probe`). False if a table is missing.
fn root_probe(
    tables: &Tablebases,
    root: &Position,
    moves: &mut [RankedMove],
    game_keys: &[u64],
    rule50: bool,
    rank_dtz: bool,
) -> bool {
    let count50 = root.halfmove() as i32;
    let repeated = has_repeated(game_keys, root);
    let bound = if rule50 { MAX_DTZ / 2 - 100 } else { 1 };
    let pawn = from_centipawns(100);
    for m in moves.iter_mut() {
        let mut child = *root;
        child.make_move(m.mv);
        let mut dtz = if child.halfmove() == 0 {
            // After a capture or a pawn move, the WDL value says it all.
            let Some(wdl) = tables.probe_wdl(&child) else { return false };
            before_zeroing(-wdl)
        } else if (rule50 && is_fifty_move_draw(&child)) || is_threefold(game_keys, root, &child) {
            // One ply from the root, a repetition is one of the game: a draw.
            0
        } else {
            let Some(dtz) = tables.probe_dtz(&child) else { return false };
            -dtz + (-dtz).signum()
        };
        // A mate gets the distance 1.
        if dtz == 2 && is_checkmate(&child) {
            dtz = 1;
        }
        // Better moves rank higher. Sure wins rank alike, and so do sure
        // losses, unless a draw by the fifty-move rule is in sight.
        let rank = if dtz > 0 {
            if dtz + count50 <= 99 && !repeated {
                MAX_DTZ - if rank_dtz { dtz } else { 0 }
            } else {
                MAX_DTZ / 2 - (dtz + count50)
            }
        } else if dtz < 0 {
            if -dtz * 2 + count50 < 100 { -MAX_DTZ - if rank_dtz { dtz } else { 0 } } else { -MAX_DTZ / 2 + (-dtz + count50) }
        } else {
            0
        };
        m.rank = rank;
        // The score to report: a win, or for a win that the fifty-move rule
        // spoils up to half a pawn as it gets closer to a real one, and never
        // less than the smallest score above a draw (Stockfish's floor, 3/200
        // of a pawn, rounds to nothing in TabX's units); and the same for
        // losses.
        m.score = if rank >= bound {
            TB_VALUE
        } else if rank > 0 {
            ((3.max(rank - (MAX_DTZ / 2 - 200)) * pawn) / 200).max(1)
        } else if rank == 0 {
            0
        } else if rank > -bound {
            (((-3).min(rank + (MAX_DTZ / 2 - 200)) * pawn) / 200).min(-1)
        } else {
            -TB_VALUE
        };
    }
    true
}

/// Ranks the root moves by WDL (Stockfish's `root_probe_wdl`), for when DTZ
/// tables are missing. False if a WDL table is missing too.
fn root_probe_wdl(
    tables: &Tablebases,
    root: &Position,
    moves: &mut [RankedMove],
    game_keys: &[u64],
    rule50: bool,
) -> bool {
    const RANKS: [i32; 5] = [-MAX_DTZ, -MAX_DTZ + 101, 0, MAX_DTZ - 101, MAX_DTZ];
    const SCORES: [i32; 5] = [-TB_VALUE, -2, 0, 2, TB_VALUE];
    for m in moves.iter_mut() {
        let mut child = *root;
        child.make_move(m.mv);
        let wdl = if is_fifty_move_draw(&child) || is_threefold(game_keys, root, &child) {
            0
        } else {
            let Some(wdl) = tables.probe_wdl(&child) else { return false };
            -wdl
        };
        m.rank = RANKS[(wdl + 2) as usize];
        let wdl = if rule50 { wdl } else { 2 * wdl.signum() };
        m.score = SCORES[(wdl + 2) as usize];
    }
    true
}

/// The DTZ of a position whose best move is zeroing, given its WDL value.
fn before_zeroing(wdl: i32) -> i32 {
    let wdl = match wdl {
        -2 => Wdl::Loss,
        -1 => Wdl::BlessedLoss,
        1 => Wdl::CursedWin,
        2 => Wdl::Win,
        _ => Wdl::Draw,
    };
    Dtz::before_zeroing(wdl).0
}

fn is_checkmate(pos: &Position) -> bool {
    let mut list = MoveList::new();
    generate_all(pos, &mut list);
    pos.in_check() && list.is_empty()
}

/// Drawn by the fifty-move rule (a mate on the last move still counts).
fn is_fifty_move_draw(pos: &Position) -> bool {
    pos.halfmove() >= 100 && !is_checkmate(pos)
}

/// `child`, a position one ply after `root`, occurred twice before in the game.
fn is_threefold(game_keys: &[u64], root: &Position, child: &Position) -> bool {
    let keys: Vec<u64> = game_keys.iter().copied().chain(std::iter::once(root.hash())).collect();
    let window = child.repetition_window().min(keys.len());
    (4..=window).step_by(2).filter(|&distance| keys[keys.len() - distance] == child.hash()).count() >= 2
}

/// Some position occurred twice since the last capture or pawn move up to
/// and including `root`.
fn has_repeated(game_keys: &[u64], root: &Position) -> bool {
    let window = root.repetition_window().min(game_keys.len());
    let recent: Vec<u64> =
        game_keys[game_keys.len() - window..].iter().copied().chain(std::iter::once(root.hash())).collect();
    recent.iter().enumerate().any(|(i, key)| recent[i + 1..].contains(key))
}

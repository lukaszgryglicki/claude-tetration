//! The journal: every request that the log has a line for, with what the
//! log does not say: the program that sent it (`User-Agent`), the page
//! that it came from (`Referer`, `Origin`), the languages of its reader,
//! how the browser made it (`Sec-Fetch-*`), and the protocol.
//!
//! The requests are kept in memory, the last `TET_WEB_HISTORY` of them and
//! at most `TET_WEB_HISTORY_MB` of them, for the views of `views.rs`. Every
//! text of an entry has a longest length: what a client sends is long when
//! the client wants it to be. With `TET_WEB_JOURNAL=file` each one is also a
//! line of that file, which is read back when the server starts: what the
//! views show does not begin anew with every restart. A line has its fields
//! between tabs:
//!
//! ```text
//! time client method status seconds bytes how program outcome calculation-seconds
//! target command result agent referer origin language fetch protocol
//! ```
//!
//! The file is turned over when it has grown to `TET_WEB_JOURNAL_MB`: it
//! becomes `file.1`, in the place of the one before, and a new one begins.
//!
//! What a request asked of a program, and how that ended, is read from the
//! note that the log has for it (`note` in `main.rs`), here and nowhere
//! else: the same reading turns the lines of an old log into a journal
//! (`tet-web --import-log`).

use std::borrow::Cow;
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::views::Kind;

/// The first line of a journal file.
pub const HEAD: &str = "tet-web journal 1";

/// The agent of an entry that comes from a log, which does not say it.
pub const UNKNOWN: &str = "?";

/// The most characters that an entry keeps of the address of its client,
/// of its method, of its target, of its command and of its result, and of
/// each thing that the sender said of itself. The server cuts what it
/// writes into its log to less than these (`api::brief`), except the
/// reason why a request was turned away, which repeats what was sent.
const CLIENT: usize = 64;
const METHOD: usize = 16;
const TARGET: usize = 2048;
const TEXT: usize = 512;
const SAID: usize = 512;

/// A text of at most `most` characters: a longer one is cut, with a mark
/// where it was cut.
fn short(text: &str, most: usize) -> Cow<'_, str> {
    if text.len() <= most || text.chars().count() <= most {
        return Cow::Borrowed(text);
    }
    let mut cut: String = text.chars().take(most.saturating_sub(1)).collect();
    cut.push('…');
    Cow::Owned(cut)
}

/// The program that a request asked.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Program {
    /// None: a page, a file, a request that was refused before.
    #[default]
    None,
    Tet,
    Sm,
}

impl Program {
    pub fn name(self) -> &'static str {
        match self {
            Program::None => "-",
            Program::Tet => "tet",
            Program::Sm => "sm",
        }
    }

    pub fn named(name: &str) -> Option<Program> {
        match name {
            "-" | "" | "none" => Some(Program::None),
            "tet" => Some(Program::Tet),
            "sm" | "symbolic-math" => Some(Program::Sm),
            _ => None,
        }
    }
}

/// How a request came to its calculation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Via {
    #[default]
    None,
    /// The outcome was kept.
    Hit,
    /// The request started the calculation.
    Miss,
    /// An earlier request had started it.
    Wait,
    /// No request at all: the end of a calculation that none waited for
    /// any more.
    End,
    /// The request asked to stop a calculation, not to make it.
    Stop,
}

impl Via {
    pub fn name(self) -> &'static str {
        match self {
            Via::None => "-",
            Via::Hit => "HIT",
            Via::Miss => "MISS",
            Via::Wait => "WAIT",
            Via::End => "DONE",
            Via::Stop => "STOP",
        }
    }

    pub fn named(name: &str) -> Option<Via> {
        match name.to_ascii_uppercase().as_str() {
            "-" | "" | "NONE" => Some(Via::None),
            "HIT" => Some(Via::Hit),
            "MISS" => Some(Via::Miss),
            "WAIT" => Some(Via::Wait),
            "DONE" | "END" => Some(Via::End),
            "STOP" => Some(Via::Stop),
            _ => None,
        }
    }
}

/// How what a request asked for ended.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Ended {
    /// Nothing was asked of a program.
    #[default]
    None,
    /// A result.
    Value,
    /// The program refused the input, or found no answer.
    Refused,
    /// The time limit.
    Timeout,
    /// No free slot.
    Busy,
    /// Neither an answer nor a refusal of the program.
    Failed,
    /// Not ended when the request was answered.
    Running,
    /// The request never reached a program: it was no calculation.
    Rejected,
    /// Somebody asked to stop the calculation.
    Stopped,
}

impl Ended {
    pub const ALL: [Ended; 9] = [
        Ended::None,
        Ended::Value,
        Ended::Refused,
        Ended::Timeout,
        Ended::Busy,
        Ended::Failed,
        Ended::Running,
        Ended::Rejected,
        Ended::Stopped,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Ended::None => "-",
            Ended::Value => "ok",
            Ended::Refused => "refused",
            Ended::Timeout => "timeout",
            Ended::Busy => "busy",
            Ended::Failed => "failed",
            Ended::Running => "running",
            Ended::Rejected => "rejected",
            Ended::Stopped => "stopped",
        }
    }

    pub fn named(name: &str) -> Option<Ended> {
        match name {
            "" | "none" => Some(Ended::None),
            name => Ended::ALL.into_iter().find(|ended| ended.name() == name),
        }
    }
}

/// One request, or the end of a calculation that no request waited for
/// (`method` and `via` are `DONE` then, and the client and what it said of
/// itself are those of the request that had started it).
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    /// Seconds since 1970.
    pub time: u64,
    pub client: Arc<str>,
    pub method: Arc<str>,
    /// The path and the query, as they were sent.
    pub target: String,
    pub status: u16,
    /// How long the reply took.
    pub seconds: f64,
    /// The length of the body of the reply.
    pub bytes: u64,
    pub via: Via,
    pub program: Program,
    pub ended: Ended,
    /// How long the program ran for the outcome, where that is known.
    pub calc: Option<f64>,
    /// The command line, as the log has it.
    pub command: String,
    /// The result, or the reason why there is none, as the log has it.
    pub result: String,
    pub agent: Arc<str>,
    pub referer: Arc<str>,
    pub origin: Arc<str>,
    pub language: Arc<str>,
    /// `Sec-Fetch-Site/Mode/Dest`, of a browser that sends them.
    pub fetch: Arc<str>,
    /// The protocol of the request and of its encryption, where the proxy
    /// says them.
    pub proto: Arc<str>,
    /// What sent it, as far as its agent tells: found once, when the entry
    /// is made, and no field of the file.
    pub kind: Kind,
}

/// What a request tells about its sender: the headers that are kept.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Sender {
    pub agent: String,
    /// The page that the request came from: the whole address of a page
    /// of another site, the path alone of a page of this one.
    pub referer: String,
    pub origin: String,
    pub language: String,
    pub fetch: String,
    pub proto: String,
}

/// A value of a header for the journal: one line, of a bounded length.
pub fn tidy(text: &str, most: usize) -> String {
    let plain: String = text
        .trim()
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(most + 1)
        .collect();
    if plain.chars().count() > most {
        let mut cut: String = plain.chars().take(most).collect();
        cut.push_str("...");
        cut
    } else {
        plain
    }
}

/// The address of a page as the journal has it. A page of this site, the
/// one that the request names as its `Host`, is its path alone: so the
/// pages of other sites stand out, and they are what tells where the
/// readers come from.
fn placed(address: &str, host: &str) -> String {
    let rest = ["https://", "http://"]
        .iter()
        .find_map(|scheme| address.strip_prefix(scheme));
    let Some(rest) = rest.filter(|_| !host.is_empty()) else {
        return address.to_string();
    };
    let (site, path) = rest.split_at(rest.find(['/', '?', '#']).unwrap_or(rest.len()));
    match (site.eq_ignore_ascii_case(host), path.starts_with('/')) {
        (false, _) => address.to_string(),
        (true, true) => path.to_string(),
        (true, false) => format!("/{path}"),
    }
}

impl Sender {
    /// The sender as the headers of its request tell it; `header` gives
    /// the value of a header by its name in lower case.
    pub fn of<'a>(header: impl Fn(&str) -> Option<&'a str>) -> Sender {
        let value = |name: &str, most: usize| tidy(header(name).unwrap_or(""), most);
        let host = header("host").unwrap_or("").trim();
        let fetch: Vec<String> = ["sec-fetch-site", "sec-fetch-mode", "sec-fetch-dest"]
            .iter()
            .map(|name| value(name, 24))
            .collect();
        let proto = [value("x-request-proto", 16), value("x-request-tls", 16)]
            .into_iter()
            .filter(|part| !part.is_empty())
            .collect::<Vec<_>>()
            .join(" ");
        Sender {
            agent: value("user-agent", 400),
            referer: placed(&value("referer", 400), host),
            origin: placed(&value("origin", 200), host),
            language: value("accept-language", 100),
            fetch: match fetch.iter().all(String::is_empty) {
                true => String::new(),
                false => fetch.join("/"),
            },
            proto,
        }
    }
}

/// The time as `2026-11-14T08:15:00Z`.
pub fn stamp(seconds: u64) -> String {
    crate::timestamp(UNIX_EPOCH + Duration::from_secs(seconds))
}

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since| since.as_secs())
}

/// The seconds since 1970 of a moment in universal time: `2026-11-14`,
/// `2026-11-14T08:15`, `2026-11-14T08:15:00Z`; a space may stand for the T.
pub fn moment(text: &str) -> Option<u64> {
    let text = text.trim().trim_end_matches('Z');
    let (date, time) = match text.split_once(['T', ' ']) {
        Some((date, time)) => (date, time),
        None => (text, "00:00:00"),
    };
    let number = |text: &str, digits: usize| {
        (text.len() == digits && text.bytes().all(|byte| byte.is_ascii_digit()))
            .then(|| text.parse::<u64>().ok())
            .flatten()
    };
    let mut parts = date.split('-');
    let (year, month, day) = (
        number(parts.next()?, 4)?,
        number(parts.next()?, 2)?,
        number(parts.next()?, 2)?,
    );
    let mut clock = time.split(':');
    let (hour, minute, second) = (
        number(clock.next()?, 2)?,
        number(clock.next()?, 2)?,
        match clock.next() {
            Some(second) => number(second, 2)?,
            None => 0,
        },
    );
    if parts.next().is_some() || clock.next().is_some() {
        return None;
    }
    if year < 1970 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    if hour > 23 || minute > 59 || second > 60 {
        return None;
    }
    // The day number of a civil date, after Howard Hinnant.
    let year = if month <= 2 { year - 1 } else { year };
    let (era, year_of_era) = (year / 400, year % 400);
    let shifted_month = if month > 2 { month - 3 } else { month + 9 };
    let day_of_year = (153 * shifted_month + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    let days = (era * 146_097 + day_of_era).checked_sub(719_468)?;
    Some(days * 86_400 + hour * 3_600 + minute * 60 + second)
}

/// What the note of a line of the log says: the program, how the request
/// came to its calculation, and how that ended.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Noted {
    pub via: Via,
    pub program: Program,
    pub ended: Ended,
    pub calc: Option<f64>,
    pub command: String,
    pub result: String,
}

/// The length of the mark that the log puts where it cut a text short,
/// `...(314 characters)`, when `text` begins with one.
fn cut_mark(text: &str) -> Option<usize> {
    let rest = text.strip_prefix("...(")?;
    let digits = rest.bytes().take_while(u8::is_ascii_digit).count();
    let end = rest[digits..].strip_prefix(" characters)")?;
    (digits > 0).then(|| text.len() - end.len())
}

/// The command at the beginning of `text`, and what follows it: ` = ` and
/// a result, `: ` and a reason, or nothing. The command is as a shell reads
/// it, so that neither of the two counts inside its quotes; one that the
/// log cut short ends with the mark of the cut.
fn command_and_rest(text: &str) -> (&str, &str) {
    let bytes = text.as_bytes();
    let mut quoted = false;
    let mut at = 0;
    while at < bytes.len() {
        if bytes[at] == b'.' {
            if let Some(length) = cut_mark(&text[at..]) {
                return text.split_at(at + length);
            }
        }
        match bytes[at] {
            b'\'' => quoted = !quoted,
            b'\\' if !quoted && bytes.get(at + 1) == Some(&b'\'') => at += 1,
            b' ' if !quoted && bytes[at..].starts_with(b" = ") => return text.split_at(at),
            b':' if !quoted && matches!(bytes.get(at + 1), Some(b' ') | None) => {
                return text.split_at(at)
            }
            _ => {}
        }
        at += 1;
    }
    (text, "")
}

/// The reasons that are no refusal of a program: the server could not run
/// it, or it did not end as a program ends.
const FAILURES: [&str; 11] = [
    "could not be started",
    "could not be waited for",
    "did not print the two lines",
    "unexpected exit code",
    "was stopped by the system",
    "is longer than the",
    "is not installed on this server",
    "the computation was interrupted",
    "no directory for the run",
    "no file for the output",
    "could not be read",
];

/// How a calculation ended, from what the log has after its command and
/// from the status of the reply; and the result or the reason.
fn ended(rest: &str, status: u16) -> (Ended, String) {
    let by_status = || match status {
        202 => Ended::Running,
        409 => Ended::Stopped,
        422 => Ended::Refused,
        500 => Ended::Failed,
        503 => Ended::Busy,
        504 => Ended::Timeout,
        _ => Ended::Value,
    };
    if let Some(result) = rest.strip_prefix(" = ") {
        // (a run of symbolic-math with an input that failed has its output)
        let unclean = result
            .split_once(" file(s)")
            .is_some_and(|(_, after)| after.starts_with(crate::api::UNCLEAN));
        let ended = if status == 422 || unclean {
            Ended::Refused
        } else {
            Ended::Value
        };
        return (ended, result.to_string());
    }
    let Some(reason) = rest.strip_prefix(':') else {
        return (by_status(), rest.trim().to_string());
    };
    let reason = reason.trim_start();
    let ended = if reason.starts_with("still running after") {
        Ended::Running
    } else if reason.starts_with("no result within") {
        Ended::Timeout
    } else if reason.starts_with("all slots are busy") {
        Ended::Busy
    } else if reason.starts_with(crate::api::STOPPED) || reason.starts_with("told to stop") {
        Ended::Stopped
    } else if reason.starts_with("nothing to stop") {
        Ended::None
    } else if FAILURES.iter().any(|mark| reason.contains(mark)) {
        Ended::Failed
    } else {
        Ended::Refused
    };
    (ended, reason.to_string())
}

/// Reads the note that a line of the log has after the time of its reply.
pub fn noted(note: &str, status: u16) -> Noted {
    let note = note.trim();
    if note.is_empty() {
        return Noted::default();
    }
    if let Some(message) = note.strip_prefix("rejected: ") {
        return Noted {
            ended: Ended::Rejected,
            result: message.to_string(),
            ..Noted::default()
        };
    }
    let (first, rest) = note.split_once(' ').unwrap_or((note, ""));
    let via = match first {
        "HIT" => Via::Hit,
        "MISS" => Via::Miss,
        "WAIT" => Via::Wait,
        "STOP" => Via::Stop,
        _ => {
            return Noted {
                result: note.to_string(),
                ..Noted::default()
            }
        }
    };
    // (the first days of the log said `WAIT running 186s tet ...`)
    let (running, mut rest) = match rest.strip_prefix("running ") {
        Some(rest) => (true, rest),
        None => (false, rest),
    };
    let mut calc = None;
    if let Some((word, after)) = rest.split_once(' ') {
        let number = word.strip_suffix('s').filter(|number| {
            number.starts_with(|c: char| c.is_ascii_digit())
                && number
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || byte == b'.')
        });
        if let Some(seconds) = number.and_then(|number| number.parse::<f64>().ok()) {
            calc = Some(seconds);
            rest = after;
        }
    }
    let program = if rest == "tet" || rest.starts_with("tet ") {
        Program::Tet
    } else if rest.starts_with("symbolic-math") {
        Program::Sm
    } else {
        Program::None
    };
    let (command, after) = command_and_rest(rest);
    let (mut ended, result) = ended(after, status);
    if running {
        (ended, calc) = (Ended::Running, None);
    }
    Noted {
        via,
        program,
        ended,
        calc,
        command: command.to_string(),
        result,
    }
}

/// Where ` -> STATUS SECONDSs` stands in a line of the log: what is before
/// it, the status, the seconds, and what follows.
fn arrow(text: &str) -> Option<(&str, u16, f64, &str)> {
    let mut from = 0;
    while let Some(found) = text[from..].find(" -> ") {
        let at = from + found;
        let rest = &text[at + 4..];
        let status = rest
            .get(..4)
            .filter(|four| four.ends_with(' ') && four[..3].bytes().all(|b| b.is_ascii_digit()))
            .and_then(|four| four[..3].parse::<u16>().ok());
        if let Some(status) = status {
            let after = &rest[4..];
            let end = after
                .find(|c: char| !(c.is_ascii_digit() || c == '.'))
                .unwrap_or(after.len());
            if end > 0 && after[end..].starts_with('s') {
                if let Ok(seconds) = after[..end].parse::<f64>() {
                    return Some((&text[..at], status, seconds, &after[end + 1..]));
                }
            }
        }
        from = at + 4;
    }
    None
}

/// The names that many entries share, each kept once.
#[derive(Default)]
pub struct Names {
    known: HashSet<Arc<str>>,
    /// The count of the names when the unused ones were dropped last.
    swept: usize,
}

impl Names {
    pub fn get(&mut self, text: &str) -> Arc<str> {
        if let Some(known) = self.known.get(text) {
            return known.clone();
        }
        // The names of entries that are kept no more go, now and then.
        if self.known.len() >= 2 * self.swept + 4096 {
            self.known.retain(|name| Arc::strong_count(name) > 1);
            self.swept = self.known.len();
        }
        let name: Arc<str> = Arc::from(text);
        self.known.insert(name.clone());
        name
    }
}

fn escaped(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\t' => out.push_str("\\t"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            c if c.is_control() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

fn unescaped(text: &str) -> String {
    if !text.contains('\\') {
        return text.to_string();
    }
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        match chars.next() {
            Some('t') => out.push('\t'),
            Some('n') => out.push('\n'),
            Some('r') => out.push('\r'),
            Some(other) => out.push(other),
            None => out.push('\\'),
        }
    }
    out
}

impl Entry {
    /// The entry of a request: `note` is what the log says about it.
    #[allow(clippy::too_many_arguments)]
    pub fn of_request(
        names: &mut Names,
        time: u64,
        client: &str,
        method: &str,
        target: &str,
        status: u16,
        seconds: f64,
        bytes: u64,
        note: &str,
        sender: &Sender,
    ) -> Entry {
        let noted = noted(note, status);
        Entry {
            time,
            client: names.get(&short(client, CLIENT)),
            method: names.get(&short(method, METHOD)),
            target: short(target, TARGET).into_owned(),
            status,
            seconds,
            bytes,
            via: noted.via,
            program: noted.program,
            ended: noted.ended,
            calc: noted.calc,
            command: short(&noted.command, TEXT).into_owned(),
            result: short(&noted.result, TEXT).into_owned(),
            agent: names.get(&short(&sender.agent, SAID)),
            referer: names.get(&short(&sender.referer, SAID)),
            origin: names.get(&short(&sender.origin, SAID)),
            language: names.get(&short(&sender.language, SAID)),
            fetch: names.get(&short(&sender.fetch, SAID)),
            proto: names.get(&short(&sender.proto, SAID)),
            kind: crate::views::kind(&sender.agent, &sender.fetch),
        }
    }

    /// What the entry costs in memory, about: its texts, each counted
    /// whole though entries share the ones that many have, and a round
    /// figure for the rest.
    fn weight(&self) -> usize {
        let texts = [
            self.target.len(),
            self.command.len(),
            self.result.len(),
            self.client.len(),
            self.method.len(),
            self.agent.len(),
            self.referer.len(),
            self.origin.len(),
            self.language.len(),
            self.fetch.len(),
            self.proto.len(),
        ];
        std::mem::size_of::<Entry>() + 64 + texts.iter().sum::<usize>()
    }

    /// The entry of a calculation that ended when no request waited for
    /// it any more: `logged` is what the log has after its time, and
    /// `seconds` is how long it ran. `starter` is the request that had
    /// started it, where that is known: the end belongs to its client.
    pub fn of_end(
        names: &mut Names,
        time: u64,
        starter: Option<&Entry>,
        command: &str,
        status: u16,
        seconds: f64,
        logged: &str,
    ) -> Entry {
        let (ended, result) = ended(logged, status);
        let empty = names.get("");
        let unknown = names.get(UNKNOWN);
        let mut entry = Entry {
            time,
            client: names.get("-"),
            method: names.get("DONE"),
            target: String::new(),
            status,
            seconds,
            bytes: 0,
            via: Via::End,
            program: match command {
                command if command == "tet" || command.starts_with("tet ") => Program::Tet,
                command if command.starts_with("symbolic-math") => Program::Sm,
                _ => Program::None,
            },
            ended,
            calc: Some(seconds),
            command: short(command, TEXT).into_owned(),
            result: short(&result, TEXT).into_owned(),
            agent: unknown,
            referer: empty.clone(),
            origin: empty.clone(),
            language: empty.clone(),
            fetch: empty.clone(),
            proto: empty,
            kind: Kind::Old,
        };
        if let Some(starter) = starter {
            entry.belongs_to(starter);
        }
        entry
    }

    /// Makes the end of a calculation that of the request that started it.
    fn belongs_to(&mut self, starter: &Entry) {
        self.client = starter.client.clone();
        self.agent = starter.agent.clone();
        self.referer = starter.referer.clone();
        self.origin = starter.origin.clone();
        self.language = starter.language.clone();
        self.fetch = starter.fetch.clone();
        self.proto = starter.proto.clone();
        self.kind = starter.kind;
    }

    /// Whether this is the end of a calculation, not a request.
    pub fn is_end(&self) -> bool {
        self.via == Via::End
    }

    /// Whether the request asked for a calculation that a program was, or
    /// had been, run for.
    pub fn is_calculation(&self) -> bool {
        !matches!(self.via, Via::None | Via::End | Via::Stop)
    }

    /// Whether the entry started a calculation that had not ended when
    /// it was answered: the one that the end of it belongs to.
    fn started(&self, command: &str) -> bool {
        self.via == Via::Miss && self.ended == Ended::Running && self.command == command
    }

    /// How long a program ran because of this entry: the time of the
    /// calculation that it started and saw the end of.
    pub fn ran(&self) -> f64 {
        match (self.via, self.ended) {
            (_, Ended::Running) | (Via::Hit | Via::Wait | Via::None | Via::Stop, _) => 0.0,
            (Via::Miss, Ended::Busy) => 0.0,
            // (the time limit has no time of its own in the log: the
            // request waited that long)
            (Via::Miss | Via::End, _) => self.calc.unwrap_or(self.seconds),
        }
    }

    /// The entry as a line of the journal file.
    pub fn line(&self) -> String {
        let calc = self
            .calc
            .map_or("-".to_string(), |seconds| format!("{seconds:.3}"));
        [
            stamp(self.time),
            escaped(&self.client),
            escaped(&self.method),
            self.status.to_string(),
            format!("{:.3}", self.seconds),
            self.bytes.to_string(),
            self.via.name().to_string(),
            self.program.name().to_string(),
            self.ended.name().to_string(),
            calc,
            escaped(&self.target),
            escaped(&self.command),
            escaped(&self.result),
            escaped(&self.agent),
            escaped(&self.referer),
            escaped(&self.origin),
            escaped(&self.language),
            escaped(&self.fetch),
            escaped(&self.proto),
        ]
        .join("\t")
    }

    /// The entry that a line of the journal file is.
    pub fn of_line(names: &mut Names, line: &str) -> Option<Entry> {
        let fields: Vec<&str> = line.split('\t').collect();
        if fields.len() < 13 {
            return None;
        }
        // (a file is what somebody may have written: its texts are no
        // longer than those that the server writes)
        let text = |at: usize, most: usize| {
            fields.get(at).map_or(String::new(), |field| {
                short(&unescaped(field), most).into_owned()
            })
        };
        let (agent, fetch) = (text(13, SAID), text(17, SAID));
        Some(Entry {
            time: moment(fields[0])?,
            client: names.get(&text(1, CLIENT)),
            method: names.get(&text(2, METHOD)),
            status: fields[3].parse().ok()?,
            seconds: fields[4].parse().ok()?,
            bytes: fields[5].parse().ok()?,
            via: Via::named(fields[6])?,
            program: Program::named(fields[7])?,
            ended: Ended::named(fields[8])?,
            calc: match fields[9] {
                "-" | "" => None,
                seconds => Some(seconds.parse().ok()?),
            },
            target: text(10, TARGET),
            command: text(11, TEXT),
            result: text(12, TEXT),
            kind: crate::views::kind(&agent, &fetch),
            agent: names.get(&agent),
            referer: names.get(&text(14, SAID)),
            origin: names.get(&text(15, SAID)),
            language: names.get(&text(16, SAID)),
            fetch: names.get(&fetch),
            proto: names.get(&text(18, SAID)),
        })
    }

    /// The entry that a line of the log is: a request, or the end of a
    /// calculation (`- DONE`). `None` for the other lines of a log.
    pub fn of_log_line(names: &mut Names, line: &str) -> Option<Entry> {
        let (before, status, seconds, after) = arrow(line)?;
        let mut parts = before.splitn(4, ' ');
        let (time, client, method, target) =
            (parts.next()?, parts.next()?, parts.next()?, parts.next()?);
        let time = moment(time).filter(|_| time.len() == 20)?;
        if (client, method) == ("-", "DONE") {
            return Some(Entry::of_end(
                names, time, None, target, status, seconds, after,
            ));
        }
        if !method.bytes().all(|byte| byte.is_ascii_uppercase()) || !target.starts_with('/') {
            return None;
        }
        let sender = Sender {
            agent: UNKNOWN.to_string(),
            ..Sender::default()
        };
        Some(Entry::of_request(
            names, time, client, method, target, status, seconds, 0, after, &sender,
        ))
    }
}

/// The file that a journal file becomes when it is turned over.
fn turned(file: &Path) -> PathBuf {
    let mut name = file.as_os_str().to_owned();
    name.push(".1");
    PathBuf::from(name)
}

#[derive(Default)]
struct State {
    entries: VecDeque<Arc<Entry>>,
    /// What the entries cost in memory, about.
    bytes: usize,
    names: Names,
    out: Option<File>,
    /// The length of the file.
    size: u64,
    /// The last line could not be written.
    failed: bool,
}

impl State {
    /// Keeps an entry, and drops the oldest ones while there are more than
    /// `keep` of them or they cost more than `room` bytes.
    fn keep(&mut self, entry: Entry, keep: usize, room: usize) {
        self.bytes += entry.weight();
        self.entries.push_back(Arc::new(entry));
        while self.entries.len() > 1 && (self.entries.len() > keep || self.bytes > room) {
            if let Some(oldest) = self.entries.pop_front() {
                self.bytes = self.bytes.saturating_sub(oldest.weight());
            }
        }
    }
}

pub struct Journal {
    state: Mutex<State>,
    /// The file that the entries are lines of, if there is one.
    file: Option<PathBuf>,
    /// How many entries are kept in memory, and in how many bytes.
    keep: usize,
    room: usize,
    /// The length beyond which the file is turned over.
    turn: u64,
}

/// A new file for the lines of a journal: for its owner alone, since it
/// has the addresses of the clients.
fn created(path: &Path) -> std::io::Result<File> {
    let mut options = std::fs::OpenOptions::new();
    options.append(true).create(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    options.open(path)
}

impl Journal {
    /// The journal of `file`, which is read when it is there; without a
    /// file the entries are in memory alone: the last `keep` of them, in
    /// `room` bytes at most. The text is for the log: what was read, or
    /// why the file cannot be used.
    pub fn open(
        file: Option<PathBuf>,
        keep: usize,
        room: usize,
        turn: u64,
    ) -> (Journal, Option<String>) {
        let (keep, room) = (keep.max(1), room.max(1 << 16));
        let mut state = State::default();
        let mut remark = None;
        if let Some(path) = &file {
            let (mut read, mut bad) = (0u64, 0u64);
            for part in [turned(path), path.clone()] {
                let Ok(found) = File::open(&part) else {
                    continue;
                };
                let mut lines = BufReader::new(found);
                let mut line = Vec::new();
                while lines
                    .read_until(b'\n', &mut line)
                    .is_ok_and(|count| count > 0)
                {
                    let text = String::from_utf8_lossy(&line);
                    let text = text.trim_end_matches(['\n', '\r']);
                    if !text.is_empty() && text != HEAD {
                        match Entry::of_line(&mut state.names, text) {
                            Some(entry) => {
                                read += 1;
                                state.keep(entry, keep, room);
                            }
                            None => bad += 1,
                        }
                    }
                    line.clear();
                }
            }
            let opened = created(path).and_then(|mut out| {
                let size = out.metadata()?.len();
                if size == 0 {
                    writeln!(out, "{HEAD}")?;
                }
                Ok((out, size.max(HEAD.len() as u64 + 1)))
            });
            let mut said = format!("{}: {read} entries read", path.display());
            if bad > 0 {
                said.push_str(&format!(", {bad} lines not understood"));
            }
            let kept = state.entries.len() as u64;
            if kept < read {
                said.push_str(&format!(", of which the views have the last {kept}"));
            }
            match opened {
                Ok((out, size)) => {
                    state.out = Some(out);
                    state.size = size;
                }
                Err(error) => {
                    said.push_str(&format!(
                        "; it cannot be written ({error}): what comes now is in memory alone"
                    ));
                    state.failed = true;
                }
            }
            remark = Some(said);
        }
        let journal = Journal {
            state: Mutex::new(state),
            file,
            keep,
            room,
            turn: turn.max(1 << 16),
        };
        (journal, remark)
    }

    fn state(&self) -> std::sync::MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Turns the file over: it becomes `file.1`, and a new one begins.
    fn turn_over(path: &Path, state: &mut State) -> std::io::Result<()> {
        state.out = None;
        std::fs::rename(path, turned(path))?;
        let mut out = created(path)?;
        writeln!(out, "{HEAD}")?;
        state.out = Some(out);
        state.size = HEAD.len() as u64 + 1;
        Ok(())
    }

    /// Keeps an entry that `make` builds with the names of the journal,
    /// and writes its line. The text is for the log: why the file could
    /// not be written, said when that begins.
    pub fn append(&self, make: impl FnOnce(&mut Names) -> Entry) -> Option<String> {
        let mut guard = self.state();
        let state = &mut *guard;
        let entry = make(&mut state.names);
        let line = entry.line();
        state.keep(entry, self.keep, self.room);
        let path = self.file.as_deref()?;
        let mut written = Ok(());
        if state.out.is_some() && state.size > self.turn {
            written = Journal::turn_over(path, state);
        }
        if state.out.is_none() && written.is_ok() {
            // (a file that could not be written before is tried again)
            written = created(path).map(|out| {
                state.size = out.metadata().map_or(0, |found| found.len());
                state.out = Some(out);
            });
        }
        if written.is_ok() {
            if let Some(out) = &mut state.out {
                written = out.write_all(format!("{line}\n").as_bytes());
                state.size += line.len() as u64 + 1;
            }
        }
        match written {
            Ok(()) => {
                state.failed = false;
                None
            }
            Err(error) => {
                state.out = None;
                let news = !state.failed;
                state.failed = true;
                news.then(|| {
                    format!(
                        "the file {} cannot be written: {error}; the requests are kept in memory",
                        path.display()
                    )
                })
            }
        }
    }

    /// The entries as they are now, the oldest first: a view works on
    /// them while the requests that arrive go on being written.
    pub fn entries(&self) -> Vec<Arc<Entry>> {
        self.state().entries.iter().cloned().collect()
    }

    /// The request that started the calculation of `command` and stopped
    /// waiting for it: the one that the end of it belongs to. It is an
    /// entry of `since` or later, the moment when the calculation was
    /// asked for: an earlier one started an earlier run of the same.
    pub fn starter(&self, command: &str, since: u64) -> Option<Arc<Entry>> {
        self.state()
            .entries
            .iter()
            .rev()
            .take(20_000)
            .take_while(|entry| entry.time >= since)
            .find(|entry| entry.started(command))
            .cloned()
    }
}

/// Turns the lines of a log into the lines of a journal: the requests and
/// the ends of calculations; the other lines of a log are counted. The end
/// of a calculation gets the client that had started it.
pub fn import(input: impl BufRead, mut output: impl Write) -> std::io::Result<[u64; 3]> {
    let mut names = Names::default();
    let mut starters: HashMap<String, Entry> = HashMap::new();
    let (mut requests, mut ends, mut others) = (0, 0, 0);
    writeln!(output, "{HEAD}")?;
    let mut input = input;
    let mut line = Vec::new();
    while input.read_until(b'\n', &mut line)? > 0 {
        let text = String::from_utf8_lossy(&line);
        match Entry::of_log_line(&mut names, text.trim_end_matches(['\n', '\r'])) {
            Some(mut entry) if entry.is_end() => {
                if let Some(starter) = starters.remove(&entry.command) {
                    entry.belongs_to(&starter);
                }
                ends += 1;
                writeln!(output, "{}", entry.line())?;
            }
            Some(entry) => {
                requests += 1;
                writeln!(output, "{}", entry.line())?;
                if entry.started(&entry.command) {
                    starters.insert(entry.command.clone(), entry);
                }
            }
            None => others += 1,
        }
        line.clear();
    }
    output.flush()?;
    Ok([requests, ends, others])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::{brief, Outcome, Written};

    fn scratch(name: &str) -> PathBuf {
        let directory =
            std::env::temp_dir().join(format!("tet-web-journal-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        std::fs::create_dir_all(&directory).unwrap();
        directory.join("journal")
    }

    fn request(names: &mut Names, time: u64, client: &str, target: &str, note: &str) -> Entry {
        let sender = Sender {
            agent: "Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0".into(),
            referer: "https://tetrationforum.org/showthread.php?tid=1830".into(),
            language: "pl,en;q=0.7".into(),
            fetch: "cross-site/navigate/document".into(),
            proto: "HTTP/2.0 tls1.3".into(),
            ..Sender::default()
        };
        Entry::of_request(
            names, time, client, "GET", target, 200, 0.25, 1234, note, &sender,
        )
    }

    #[test]
    fn moments_are_read_as_they_are_written() {
        for seconds in [0, 951_782_399, 951_782_400, 1_794_643_200, 4_102_444_799] {
            assert_eq!(moment(&stamp(seconds)), Some(seconds), "{}", stamp(seconds));
        }
        assert_eq!(moment("2026-11-14"), Some(1_794_614_400));
        assert_eq!(moment("2026-11-14T08:00"), Some(1_794_643_200));
        assert_eq!(moment("2026-11-14 08:00:00"), Some(1_794_643_200));
        assert_eq!(moment(" 2026-11-14T08:00:00Z "), Some(1_794_643_200));
        for wrong in [
            "",
            "yesterday",
            "2026-13-01",
            "2026-11-32",
            "2026-11-14T24:00",
            "2026-11-14T08:60",
            "26-11-14",
            "2026-11-14T08",
            "2026-11-14T08:00:00:00",
            "1969-12-31",
            "2026-11-14-01",
        ] {
            assert_eq!(moment(wrong), None, "{wrong}");
        }
    }

    #[test]
    fn the_note_of_the_log_says_what_was_asked_and_how_it_ended() {
        let read = |note: &str, status: u16| noted(note, status);
        let value = read(
            "MISS 0.017s tet 30 2 3 = 16.0000000000000000000000000000 0",
            200,
        );
        assert_eq!(
            value,
            Noted {
                via: Via::Miss,
                program: Program::Tet,
                ended: Ended::Value,
                calc: Some(0.017),
                command: "tet 30 2 3".into(),
                result: "16.0000000000000000000000000000 0".into(),
            }
        );
        // Neither a `=` nor a `:` inside the quotes of a word ends the command.
        let quoted = read(
            "HIT 0.134s symbolic-math -d 40 'x^2 = 4' 'f(x) := x: it''s' 'a'\\''b = c' = 3 line(s), 0 file(s): x = -2",
            200,
        );
        assert_eq!(
            (quoted.via, quoted.program, quoted.ended, quoted.calc),
            (Via::Hit, Program::Sm, Ended::Value, Some(0.134))
        );
        assert_eq!(
            quoted.command,
            "symbolic-math -d 40 'x^2 = 4' 'f(x) := x: it''s' 'a'\\''b = c'"
        );
        assert_eq!(quoted.result, "3 line(s), 0 file(s): x = -2");
        // A command that the log cut short ends with the mark of the cut.
        let long = format!(
            "symbolic-math 'save_png(\"a.png\", {})'",
            "x + ".repeat(120)
        );
        let cut = brief(&long, 300);
        let note = format!("MISS 12.137s {cut} = 4 line(s), 1 file(s): plot");
        let read_cut = read(&note, 200);
        assert_eq!(read_cut.command, cut);
        assert_eq!(read_cut.result, "4 line(s), 1 file(s): plot");
        assert_eq!(read_cut.calc, Some(12.137));
        // What the first days of the log looked like.
        let old = read("MISS 0.017s tet 30 2 3", 200);
        assert_eq!(
            (old.ended, old.command.as_str(), old.result.as_str()),
            (Ended::Value, "tet 30 2 3", "")
        );
        let waited = read("WAIT running 186s tet 250 2 0.54", 202);
        assert_eq!(
            (
                waited.via,
                waited.ended,
                waited.calc,
                waited.command.as_str()
            ),
            (Via::Wait, Ended::Running, None, "tet 250 2 0.54")
        );
        // No calculation at all.
        assert_eq!(read("", 200), Noted::default());
        let rejected = read(
            "rejected: func is tet, ate, slog, sroot or ssrt, not \"exp\"",
            400,
        );
        assert_eq!(
            (rejected.ended, rejected.via, rejected.program),
            (Ended::Rejected, Via::None, Program::None)
        );
        assert_eq!(
            rejected.result,
            "func is tet, ate, slog, sroot or ssrt, not \"exp\""
        );
    }

    #[test]
    fn every_outcome_is_read_back_from_what_the_log_says_of_it() {
        let file = Written {
            name: "p.png".into(),
            bytes: vec![1, 2, 3],
        };
        let failures = [
            "tet could not be started: No such file or directory (os error 2)",
            "tet could not be waited for: gone",
            "tet did not print the two lines of a result",
            "tet ended with the unexpected exit code 3",
            "tet was stopped by the system (signal: 9 (SIGKILL)): it needed more memory",
            "the result is longer than the 16 MiB that this server returns",
            "symbolic-math is not installed on this server",
            "the computation was interrupted",
            "no directory for the run: full",
            "no file for the output: full",
            "the output could not be read: gone",
            "the files could not be read: gone",
        ];
        let mut cases = vec![
            (
                Outcome::Value {
                    re: "1.4587818160364217007".into(),
                    im: "0".into(),
                    seconds: 0.585,
                },
                Ended::Value,
            ),
            (
                Outcome::Output {
                    text: "x = 2\nx = 3\n".into(),
                    files: vec![file],
                    clean: true,
                    seconds: 0.01,
                },
                Ended::Value,
            ),
            (
                Outcome::Output {
                    text: "error: no such thing\n".into(),
                    files: Vec::new(),
                    clean: false,
                    seconds: 0.01,
                },
                Ended::Refused,
            ),
            (
                Outcome::Refused {
                    message: "integer tower at height 6: exponential overflow".into(),
                    seconds: 0.005,
                },
                Ended::Refused,
            ),
            (Outcome::Timeout { limit: 21_600 }, Ended::Timeout),
            (Outcome::Busy, Ended::Busy),
        ];
        for message in failures {
            cases.push((
                Outcome::Failed {
                    message: message.into(),
                },
                Ended::Failed,
            ));
        }
        for (outcome, expected) in cases {
            // As the note of a request of the API has it, with its status ...
            let seconds = outcome
                .seconds()
                .map_or(String::new(), |seconds| format!(" {seconds:.3}s"));
            let note = format!("MISS{seconds} tet 20 2 0.5{}", outcome.logged());
            let read = noted(&note, outcome.status());
            assert_eq!(read.ended, expected, "{note}");
            assert_eq!(read.command, "tet 20 2 0.5", "{note}");
            assert_eq!(read.calc, outcome.seconds(), "{note}");
            // ... and as that of the page has it, whose status is always 200.
            assert_eq!(noted(&note, 200).ended, expected, "{note} (the page)");
            // The end of a calculation that nobody waited for.
            let mut names = Names::default();
            let end = Entry::of_end(
                &mut names,
                7,
                None,
                "tet 20 2 0.5",
                outcome.status(),
                301.5,
                &outcome.logged(),
            );
            assert_eq!((end.ended, end.calc), (expected, Some(301.5)), "{note}");
            assert!(end.is_end() && !end.is_calculation());
        }
        let pending = noted("MISS tet 300 2 0.51: still running after 5 minutes", 202);
        assert_eq!((pending.ended, pending.calc), (Ended::Running, None));
        assert_eq!(
            noted("WAIT tet 300 2 0.51: still running after 5 minutes", 200).ended,
            Ended::Running
        );
    }

    #[test]
    fn an_entry_is_a_line_of_the_file_and_is_read_back_from_it() {
        let mut names = Names::default();
        let asked = request(
            &mut names,
            1_794_643_200,
            "2001:db8::7",
            "/sm?format=html&expr=x%5E2%20%3D%204",
            "MISS 0.134s symbolic-math 'x^2 = 4' = 2 line(s), 0 file(s): x = -2",
        );
        let line = asked.line();
        assert_eq!(
            line,
            "2026-11-14T08:00:00Z\t2001:db8::7\tGET\t200\t0.250\t1234\tMISS\tsm\tok\t0.134\t\
             /sm?format=html&expr=x%5E2%20%3D%204\tsymbolic-math 'x^2 = 4'\t\
             2 line(s), 0 file(s): x = -2\t\
             Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0\t\
             https://tetrationforum.org/showthread.php?tid=1830\t\tpl,en;q=0.7\t\
             cross-site/navigate/document\tHTTP/2.0 tls1.3"
        );
        assert_eq!(Entry::of_line(&mut names, &line), Some(asked));
        // A page: no program, nothing to say.
        let page = request(&mut names, 5, "192.0.2.1", "/", "");
        assert!(
            page.line().contains("\t-\t-\t-\t-\t/\t\t\t"),
            "{}",
            page.line()
        );
        assert_eq!(Entry::of_line(&mut names, &page.line()), Some(page));
        // What a text must not have in a line of fields is written otherwise.
        let mut odd = request(&mut names, 5, "192.0.2.1", "/", "");
        odd.result = "a\tb\\c\nd\re\u{7}".into();
        let line = odd.line();
        assert!(line.contains("\ta\\tb\\\\c\\nd\\re \t"), "{line}");
        let back = Entry::of_line(&mut names, &line).unwrap();
        assert_eq!(back.result, "a\tb\\c\nd\re ");
        // The names that entries share are kept once.
        assert!(Arc::ptr_eq(&back.agent, &odd.agent));
        // Lines that are no entries.
        for wrong in [
            "",
            HEAD,
            "2026-11-14T08:00:00Z\t192.0.2.1\tGET",
            "then\t192.0.2.1\tGET\t200\t0.250\t0\t-\t-\t-\t-\t/\t\t",
            "2026-11-14T08:00:00Z\t192.0.2.1\tGET\tfine\t0.250\t0\t-\t-\t-\t-\t/\t\t",
            "2026-11-14T08:00:00Z\t192.0.2.1\tGET\t200\t0.250\t0\tMAYBE\t-\t-\t-\t/\t\t",
        ] {
            assert_eq!(Entry::of_line(&mut names, wrong), None, "{wrong:?}");
        }
        // A line of an older file, with fewer fields at its end, is read.
        let short = "2026-11-14T08:00:00Z\t192.0.2.1\tGET\t200\t0.250\t0\t-\t-\t-\t-\t/\t\t";
        let read = Entry::of_line(&mut names, short).unwrap();
        assert_eq!((&*read.agent, &*read.proto), ("", ""));
    }

    #[test]
    fn what_a_client_sends_is_kept_no_longer_than_an_entry_may_be() {
        let mut names = Names::default();
        let long = |letter: &str, count: usize| letter.repeat(count);
        let sender = Sender {
            agent: long("a", 5_000),
            referer: long("r", 5_000),
            origin: long("o", 5_000),
            language: long("l", 5_000),
            fetch: long("f", 5_000),
            proto: long("p", 5_000),
        };
        // A request that was turned away: the reason repeats what was sent.
        let note = format!("rejected: unknown parameter \"{}\"", long("x", 15_000));
        let entry = Entry::of_request(
            &mut names,
            5,
            &long("9", 1_000),
            &long("G", 5_000),
            &format!("/?{}", long("t", 15_000)),
            400,
            0.0,
            100,
            &note,
            &sender,
        );
        let count = |text: &str| text.chars().count();
        assert_eq!(
            (
                count(&entry.client),
                count(&entry.method),
                count(&entry.target)
            ),
            (CLIENT, METHOD, TARGET)
        );
        assert_eq!((entry.ended, count(&entry.result)), (Ended::Rejected, TEXT));
        assert!(
            entry.result.starts_with("unknown parameter \"xxx") && entry.result.ends_with("x…")
        );
        for said in [
            &entry.agent,
            &entry.referer,
            &entry.origin,
            &entry.language,
            &entry.fetch,
            &entry.proto,
        ] {
            assert_eq!(count(said), SAID);
        }
        assert!(entry.weight() < 8 * 1024, "{}", entry.weight());
        // The line of the file is read back as the same entry: what was cut
        // is not cut again.
        assert_eq!(Entry::of_line(&mut names, &entry.line()), Some(entry));
        // A calculation: its command and what came of it.
        let note = format!(
            "MISS 0.5s symbolic-math '{}' = 1 line(s), 0 file(s): {}",
            long("c", 5_000),
            long("ż", 5_000)
        );
        let asked = Entry::of_request(
            &mut names,
            5,
            "192.0.2.1",
            "GET",
            "/sm",
            200,
            0.5,
            9,
            &note,
            &sender,
        );
        assert_eq!((count(&asked.command), count(&asked.result)), (TEXT, TEXT));
        assert!(asked.result.ends_with("ż…") && asked.result.len() > TEXT);
        let end = Entry::of_end(
            &mut names,
            5,
            None,
            &long("c", 5_000),
            500,
            9.0,
            &format!(": {}", long("e", 5_000)),
        );
        assert_eq!((count(&end.command), count(&end.result)), (TEXT, TEXT));
        // A line of a file that the server did not write.
        let line = format!(
            "2026-11-14T08:00:00Z\t{0}\t{0}\t200\t0.250\t0\t-\t-\t-\t-\t{0}\t{0}\t{0}\t{0}\t{0}\t{0}\t{0}\t{0}\t{0}",
            long("z", 100_000)
        );
        let read = Entry::of_line(&mut names, &line).unwrap();
        assert!(read.weight() < 8 * 1024, "{}", read.weight());
        assert_eq!((count(&read.client), count(&read.agent)), (CLIENT, SAID));
        // What is short stays as it is, to the last character.
        for (text, most, expected) in [
            ("", 3, ""),
            ("abc", 3, "abc"),
            ("abcd", 3, "ab…"),
            ("żółw", 4, "żółw"),
            ("żółwie", 4, "żół…"),
            ("ab…", 3, "ab…"),
        ] {
            assert_eq!(short(text, most), expected, "{text}");
        }
    }

    #[test]
    fn the_entries_in_memory_cost_no_more_than_they_may() {
        // Room for the texts of about sixty entries of this size.
        let (journal, _) = Journal::open(None, 1_000, 1 << 16, 1 << 20);
        let target = format!("/?{}", "t".repeat(1_000));
        for index in 0..200 {
            journal.append(|names| request(names, index, "192.0.2.1", &target, ""));
        }
        let entries = journal.entries();
        assert!((40..70).contains(&entries.len()), "{}", entries.len());
        // The last ones are the ones that are there.
        assert_eq!(entries.last().unwrap().time, 199);
        assert_eq!(entries[0].time, 200 - entries.len() as u64);
        let cost: usize = entries.iter().map(|entry| entry.weight()).sum();
        assert!(cost <= 1 << 16, "{cost}");
        assert_eq!(journal.state().bytes, cost);
        // An entry that is alone is kept, whatever it costs; and the count
        // is the other bound.
        let (few, _) = Journal::open(None, 3, 1 << 30, 1 << 20);
        for index in 0..10 {
            few.append(|names| request(names, index, "192.0.2.1", &target, ""));
        }
        let times: Vec<u64> = few.entries().iter().map(|entry| entry.time).collect();
        assert_eq!(times, [7, 8, 9]);
    }

    #[test]
    fn the_values_of_headers_are_one_line_of_a_bounded_length() {
        assert_eq!(tidy("  curl/8.11.0\r\n", 400), "curl/8.11.0");
        assert_eq!(tidy("a\tb\u{0}c", 400), "a b c");
        assert_eq!(
            tidy(&"x".repeat(500), 400),
            format!("{}...", "x".repeat(400))
        );
        assert_eq!(tidy("żółw".repeat(2).as_str(), 5), "żółwż...");
        let headers = [
            ("host", "hyp4.example.org"),
            ("user-agent", "Mozilla/5.0 Firefox/140.0"),
            ("referer", "https://example.org/a"),
            ("accept-language", "en-GB,en;q=0.9"),
            ("sec-fetch-site", "same-origin"),
            ("sec-fetch-dest", "document"),
            ("x-request-proto", "HTTP/3.0"),
            ("x-request-tls", "tls1.3"),
        ];
        let sender = Sender::of(|name| {
            headers
                .iter()
                .find(|(known, _)| *known == name)
                .map(|(_, value)| *value)
        });
        assert_eq!(
            sender,
            Sender {
                agent: "Mozilla/5.0 Firefox/140.0".into(),
                referer: "https://example.org/a".into(),
                origin: String::new(),
                language: "en-GB,en;q=0.9".into(),
                fetch: "same-origin//document".into(),
                proto: "HTTP/3.0 tls1.3".into(),
            }
        );
        assert_eq!(Sender::of(|_| None), Sender::default());
        // A page of this site is its path: the others are what stands out.
        for (address, expected) in [
            (
                "https://hyp4.example.org/?func=tet&base=2",
                "/?func=tet&base=2",
            ),
            ("http://HYP4.example.org/sm", "/sm"),
            ("https://hyp4.example.org", "/"),
            ("https://hyp4.example.org?x=1", "/?x=1"),
            (
                "https://hyp4.example.org.evil.test/",
                "https://hyp4.example.org.evil.test/",
            ),
            (
                "https://example.org/hyp4.example.org/",
                "https://example.org/hyp4.example.org/",
            ),
            (
                "android-app://com.google.android.gm/",
                "android-app://com.google.android.gm/",
            ),
            ("null", "null"),
            ("", ""),
        ] {
            assert_eq!(placed(address, "hyp4.example.org"), expected, "{address}");
        }
        // (a request that names no host has every address as it is)
        assert_eq!(
            placed("https://hyp4.example.org/", ""),
            "https://hyp4.example.org/"
        );
        let own = [
            ("host", "hyp4.example.org"),
            ("referer", "https://hyp4.example.org/?func=tet"),
            ("origin", "https://hyp4.example.org"),
        ];
        let sender = Sender::of(|name| {
            own.iter()
                .find(|(known, _)| *known == name)
                .map(|(_, value)| *value)
        });
        assert_eq!(
            (sender.referer.as_str(), sender.origin.as_str()),
            ("/?func=tet", "/")
        );
    }

    #[test]
    fn the_lines_of_a_log_are_entries() {
        let mut names = Names::default();
        let mut read = |line: &str| Entry::of_log_line(&mut names, line);
        let asked = read(
            "2026-11-14T14:53:49Z 203.0.113.5 GET /?func=ate&base=2&value=65536&format=text -> 200 1.721s \
             MISS 1.721s tet --ate 20 2 65536 = 4.0000000000000000000 0",
        )
        .unwrap();
        assert_eq!(
            (asked.time, &*asked.client, &*asked.method, asked.status),
            (1_794_668_029, "203.0.113.5", "GET", 200)
        );
        assert_eq!(asked.target, "/?func=ate&base=2&value=65536&format=text");
        assert_eq!(
            (
                asked.via,
                asked.program,
                asked.ended,
                asked.calc,
                asked.seconds
            ),
            (Via::Miss, Program::Tet, Ended::Value, Some(1.721), 1.721)
        );
        assert_eq!(asked.command, "tet --ate 20 2 65536");
        assert_eq!(asked.result, "4.0000000000000000000 0");
        assert!(asked.is_calculation() && asked.ran() == 1.721);
        // A request of another kind, with and without the space at its end.
        for line in [
            "2026-11-14T07:30:47Z 127.0.0.1 GET /healthz -> 200 0.000s ",
            "2026-11-30T12:36:35Z 192.0.2.200 GET /app.js -> 200 0.000s",
        ] {
            let plain = read(line).unwrap();
            assert_eq!(
                (plain.via, plain.program, plain.ended, plain.calc),
                (Via::None, Program::None, Ended::None, None)
            );
            assert!(!plain.is_calculation() && plain.ran() == 0.0);
        }
        // A target that the log cut short has a space in it.
        let long = read(
            "2026-11-20T21:44:40Z 192.0.2.200 GET /sm?expr=save_jxl(%22zeta.jxl%22...(314 characters) \
             -> 200 12.139s MISS 12.137s symbolic-math 'save_jxl(\"zeta.jxl\", plot4d(zeta(z)))' \
             = 4 line(s), 1 file(s): plot4d of zeta(z)",
        )
        .unwrap();
        assert_eq!(
            long.target,
            "/sm?expr=save_jxl(%22zeta.jxl%22...(314 characters)"
        );
        assert_eq!(long.program, Program::Sm);
        assert_eq!(long.result, "4 line(s), 1 file(s): plot4d of zeta(z)");
        // What was not ready in time, and its end.
        let waited = read(
            "2026-11-27T01:59:19Z 2001:db8:1:2:6caf:62ce:6145:2d5e GET \
             /?format=html&prec=20&func=ssrt&numbers=2&value=650&height=-0.47 -> 200 300.001s \
             MISS tet --ssrt 20 650 -0.47: still running after 5 minutes",
        )
        .unwrap();
        assert_eq!((waited.ended, waited.calc), (Ended::Running, None));
        assert_eq!(waited.ran(), 0.0);
        let done = read(
            "2026-11-27T07:54:19Z - DONE tet --ssrt 20 650 -0.47 -> 504 21600.008s: no result \
             within 6 hours, the limit of this server; tet itself has no limit: build it and run \
             the command",
        )
        .unwrap();
        assert!(done.is_end() && !done.is_calculation());
        assert_eq!(
            (&*done.client, done.ended, done.calc, done.status),
            ("-", Ended::Timeout, Some(21_600.008), 504)
        );
        assert_eq!(
            (done.via, &*done.method, &*done.agent, done.kind),
            (Via::End, "DONE", UNKNOWN, Kind::Old)
        );
        assert_eq!(done.command, "tet --ssrt 20 650 -0.47");
        assert_eq!(done.ran(), 21_600.008);
        let early = read("2026-11-14T13:46:58Z - DONE tet 300 2 0.5 -> 200 237.698s").unwrap();
        assert_eq!((early.ended, early.calc), (Ended::Value, Some(237.698)));
        // A page whose calculation failed has the status of a page.
        let page = read(
            "2026-11-27T01:48:34Z 192.0.2.9 GET /?format=html&func=tet&base=2&height=6 -> 200 0.004s \
             HIT 0.005s tet 20 2 6: integer tower at height 6: exponential overflow",
        )
        .unwrap();
        assert_eq!((page.via, page.ended), (Via::Hit, Ended::Refused));
        // A lambda of symbolic-math has an arrow of its own.
        let arrow = read(
            "2026-11-21T10:00:00Z 192.0.2.9 GET /sm?expr=g -> 200 0.020s MISS 0.018s \
             symbolic-math 'g := x -> 200 0.5s; g(1)' = 1 line(s), 0 file(s): 3",
        )
        .unwrap();
        assert_eq!(arrow.target, "/sm?expr=g");
        assert_eq!(arrow.command, "symbolic-math 'g := x -> 200 0.5s; g(1)'");
        // The other lines of a log are none.
        for line in [
            "2026-11-14T07:30:47Z tet-web listening on 127.0.0.1:8080: tet=/usr/local/bin/tet revision=\"8209ca7+\"",
            "2026-11-14T14:58:55Z - SETTINGS a request waits 2 minutes, a calculation may take 10 s",
            "2026-11-23T16:26:17Z - COUNTER the file cannot be written: full",
            "Nov 23 15:00:00 ovh newsyslog[42836]: logfile turned over due to size>5000K",
            "",
            "2026-11-14T07:30:47Z 127.0.0.1 GET /healthz -> fine",
            "yesterday 127.0.0.1 GET /healthz -> 200 0.000s",
        ] {
            assert!(read(line).is_none(), "{line}");
        }
    }

    #[test]
    fn a_log_becomes_a_journal_and_the_end_of_a_calculation_gets_its_client() {
        let text = "2026-11-14T07:30:47Z tet-web listening on 127.0.0.1:8080: tet=/usr/local/bin/tet\n\
                   2026-11-14T07:30:48Z 127.0.0.1 GET /healthz -> 200 0.000s \n\
                   2026-11-27T01:59:19Z 198.51.100.7 GET /?func=ssrt&value=650&height=-0.47 -> 202 300.001s MISS tet --ssrt 20 650 -0.47: still running after 5 minutes\n\
                   2026-11-27T02:00:00Z 203.0.113.5 GET /?func=ssrt&value=650&height=-0.47 -> 202 0.000s WAIT tet --ssrt 20 650 -0.47: still running after 5 minutes\n\
                   2026-11-27T07:54:19Z - DONE tet --ssrt 20 650 -0.47 -> 504 21600.008s: no result within 6 hours\n\
                   2026-11-27T08:00:00Z - DONE tet 20 2 0.5 -> 200 301.000s = 1.4587818160364217007 0\n";
        let mut log = text.as_bytes().to_vec();
        log.extend_from_slice(b"\xff\xfe not a line of text\n");
        let mut written = Vec::new();
        let counts = import(&log[..], &mut written).unwrap();
        assert_eq!(counts, [3, 2, 2]);
        let written = String::from_utf8(written).unwrap();
        let lines: Vec<&str> = written.lines().collect();
        assert_eq!(lines.len(), 6);
        assert_eq!(lines[0], HEAD);
        let mut names = Names::default();
        let entries: Vec<Entry> = lines[1..]
            .iter()
            .map(|line| Entry::of_line(&mut names, line).unwrap())
            .collect();
        // The end belongs to the client whose request started it ...
        assert_eq!(
            (&*entries[3].client, &*entries[3].method, entries[3].ended),
            ("198.51.100.7", "DONE", Ended::Timeout)
        );
        assert!(lines[4].contains("\tDONE\t504\t21600.008\t0\tDONE\ttet\ttimeout\t21600.008\t\t"));
        // ... and one whose start the log does not have belongs to nobody.
        assert_eq!(&*entries[4].client, "-");
    }

    #[test]
    fn the_file_keeps_the_entries_over_a_restart_and_is_turned_over_when_it_is_long() {
        let file = scratch("kept");
        let (journal, remark) = Journal::open(Some(file.clone()), 5, 1 << 30, 1 << 16);
        assert_eq!(remark, Some(format!("{}: 0 entries read", file.display())));
        for index in 0..8 {
            let none = journal.append(|names| {
                request(names, 100 + index, "192.0.2.1", &format!("/?n={index}"), "")
            });
            assert_eq!(none, None);
        }
        // Memory has the last five; the file has them all.
        let targets = |journal: &Journal| -> Vec<String> {
            let entries = journal.entries();
            entries.iter().map(|entry| entry.target.clone()).collect()
        };
        assert_eq!(
            targets(&journal),
            ["/?n=3", "/?n=4", "/?n=5", "/?n=6", "/?n=7"]
        );
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(text.starts_with(&format!("{HEAD}\n")));
        assert_eq!(text.lines().count(), 9);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&file).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600);
        }
        drop(journal);
        // Another server goes on from the file.
        std::fs::write(&file, format!("{text}something else\n\n{HEAD}\n")).unwrap();
        let (again, remark) = Journal::open(Some(file.clone()), 100, 1 << 30, 1 << 16);
        assert_eq!(
            remark,
            Some(format!(
                "{}: 8 entries read, 1 lines not understood",
                file.display()
            ))
        );
        assert_eq!(again.entries().len(), 8);
        again.append(|names| request(names, 200, "192.0.2.2", "/?n=8", ""));
        assert_eq!(targets(&again).last().unwrap(), "/?n=8");
        // A file that has grown long becomes file.1, and a new one begins.
        let long = "x".repeat(700);
        for index in 0..120 {
            again.append(|names| {
                request(
                    names,
                    300 + index,
                    "192.0.2.3",
                    &format!("/?{long}={index}"),
                    "",
                )
            });
        }
        let older = turned(&file);
        assert!(older.exists());
        let (new, old) = (
            std::fs::read_to_string(&file).unwrap(),
            std::fs::read_to_string(&older).unwrap(),
        );
        assert!(new.starts_with(&format!("{HEAD}\n")) && old.starts_with(&format!("{HEAD}\n")));
        assert!(new.len() < (1 << 16) + 2000 && old.len() > (1 << 16));
        let entries = |text: &str| {
            text.lines()
                .filter(|line| line.starts_with("1970-"))
                .count()
        };
        assert_eq!(entries(&new) + entries(&old), 129);
        drop(again);
        // A server that keeps fewer entries than the files have says so.
        let (some, remark) = Journal::open(Some(file.clone()), 10, 1 << 30, 1 << 16);
        assert_eq!(
            remark,
            Some(format!(
                "{}: 129 entries read, 1 lines not understood, of which the views have the last 10",
                file.display()
            ))
        );
        assert_eq!(some.entries().len(), 10);
        drop(some);
        // Both files are read, the older one first.
        let (both, _) = Journal::open(Some(file.clone()), 1000, 1 << 30, 1 << 16);
        let targets = targets(&both);
        assert_eq!(targets.len(), 129);
        assert_eq!(targets[0], "/?n=0");
        assert_eq!(targets[128], format!("/?{long}=119"));
        let _ = std::fs::remove_dir_all(file.parent().unwrap());
    }

    #[test]
    fn without_a_file_or_with_one_that_cannot_be_written_the_entries_are_in_memory() {
        let (journal, remark) = Journal::open(None, 3, 1 << 30, 1 << 20);
        assert_eq!(remark, None);
        assert_eq!(
            journal.append(|names| request(names, 1, "192.0.2.1", "/", "")),
            None
        );
        assert_eq!(journal.entries().len(), 1);
        // A directory in the place of the file.
        let file = scratch("unwritable");
        std::fs::create_dir(&file).unwrap();
        let (journal, remark) = Journal::open(Some(file.clone()), 3, 1 << 30, 1 << 20);
        let remark = remark.unwrap();
        assert!(
            remark.contains("it cannot be written") && remark.ends_with("in memory alone"),
            "{remark}"
        );
        // (said at the start: not once more with every request)
        assert_eq!(
            journal.append(|names| request(names, 1, "192.0.2.1", "/", "")),
            None
        );
        assert_eq!(journal.entries().len(), 1);
        let _ = std::fs::remove_dir_all(file.parent().unwrap());
    }

    #[test]
    fn the_end_of_a_calculation_finds_the_client_that_started_it() {
        let (journal, _) = Journal::open(None, 100, 1 << 30, 1 << 20);
        let still = "MISS tet 300 2 0.51: still running after 5 minutes";
        journal.append(|names| request(names, 1, "198.51.100.7", "/?a", still));
        journal.append(|names| {
            request(
                names,
                2,
                "203.0.113.5",
                "/?a",
                "WAIT tet 300 2 0.51: still running after 5 minutes",
            )
        });
        journal
            .append(|names| request(names, 3, "192.0.2.1", "/?b", "MISS 0.5s tet 20 2 0.5 = 1 0"));
        let starter = journal.starter("tet 300 2 0.51", 0).unwrap();
        assert_eq!(&*starter.client, "198.51.100.7");
        assert_eq!(journal.starter("tet 20 2 0.5", 0), None);
        assert_eq!(journal.starter("tet 1 1 1", 0), None);
        // (a request of before the calculation was asked for started
        // another run of the same)
        assert!(journal.starter("tet 300 2 0.51", 1).is_some());
        assert_eq!(journal.starter("tet 300 2 0.51", 2), None);
        // The end is an entry of that client, with what it said of itself;
        // it is no request, and the time of the program is its own.
        journal.append(|names| {
            Entry::of_end(
                names,
                400,
                Some(&starter),
                "tet 300 2 0.51",
                200,
                399.5,
                " = 1.4 0",
            )
        });
        let entries = journal.entries();
        let end = entries.last().unwrap();
        assert_eq!(
            (&*end.client, &*end.agent, &*end.referer, end.kind),
            (
                &*starter.client,
                &*starter.agent,
                &*starter.referer,
                Kind::Browser
            )
        );
        assert_eq!(
            (
                end.via,
                end.ended,
                end.ran(),
                end.is_end(),
                end.is_calculation()
            ),
            (Via::End, Ended::Value, 399.5, true, false)
        );
        assert_eq!(
            Entry::of_line(&mut Names::default(), &end.line()).as_ref(),
            Some(&**end)
        );
        // One whose start is not known belongs to nobody.
        let lone = Entry::of_end(
            &mut Names::default(),
            5,
            None,
            "tet 1 1 1",
            504,
            9.0,
            ": no result within 9 s",
        );
        assert_eq!(
            (&*lone.client, lone.kind, lone.ended),
            ("-", Kind::Old, Ended::Timeout)
        );
    }

    #[test]
    fn names_that_no_entry_has_any_more_are_dropped() {
        let mut names = Names::default();
        let kept = names.get("kept");
        for index in 0..20_000 {
            names.get(&format!("name {index}"));
        }
        assert!(names.known.len() < 12_000, "{}", names.known.len());
        assert!(Arc::ptr_eq(&names.get("kept"), &kept));
    }
}

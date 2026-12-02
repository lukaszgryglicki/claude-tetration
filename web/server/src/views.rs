//! The views of the journal: who asked, what, how often and how long it
//! took. They are for the machine of the server alone, like the listing of
//! the cache: they show what everybody asked for, and from where.
//!
//! A view is a selection of the entries (`since`, `program`, `client`,
//! `own`, `kind`, `text` ...), shown as rows, the last ones or the ones
//! that are most of something (`sort`), or in groups (`by`) with their
//! counts.

use std::collections::{BTreeSet, HashMap, HashSet};
use std::net::IpAddr;
use std::sync::Arc;

use crate::journal::{moment, stamp, Ended, Entry, Program, Via, UNKNOWN};

/// What sent a request, as far as its `User-Agent` and the headers of a
/// browser tell.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// The name of a browser, and the `Sec-Fetch` headers that browsers
    /// send; or a browser for texts, which has none.
    Browser,
    /// The name of a browser without those headers: an old browser, or a
    /// program that says it is one.
    Maybe,
    /// A crawler, a monitor, a scanner, a fetcher of previews.
    Bot,
    /// A crawler or an assistant of a language model.
    Ai,
    /// A program that speaks HTTP: curl, a library, a script.
    Tool,
    /// No `User-Agent` at all.
    None,
    /// An entry from a log, from before the journal: not known.
    Old,
}

impl Kind {
    pub const ALL: [Kind; 7] = [
        Kind::Browser,
        Kind::Maybe,
        Kind::Bot,
        Kind::Ai,
        Kind::Tool,
        Kind::None,
        Kind::Old,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kind::Browser => "browser",
            Kind::Maybe => "maybe",
            Kind::Bot => "bot",
            Kind::Ai => "ai",
            Kind::Tool => "tool",
            Kind::None => "none",
            Kind::Old => "old",
        }
    }

    pub fn named(name: &str) -> Option<Kind> {
        Kind::ALL.into_iter().find(|kind| kind.name() == name)
    }
}

/// The crawlers and assistants of language models, by a part of their
/// names in lower case.
const AI: [&str; 30] = [
    "gptbot",
    "chatgpt",
    "oai-searchbot",
    "openai",
    "claudebot",
    "claude-user",
    "claude-searchbot",
    "claude-web",
    "anthropic",
    "perplexity",
    "google-extended",
    "google-notebooklm",
    "gemini",
    "bytespider",
    "ccbot",
    "cohere",
    "mistralai",
    "youbot",
    "duckassistbot",
    "meta-externalagent",
    "meta-externalfetcher",
    "applebot-extended",
    "diffbot",
    "ai2bot",
    "kagibot",
    "firecrawl",
    "jinabot",
    "tavily",
    "timpibot",
    "imagesiftbot",
];

const BOTS: [&str; 44] = [
    "bot",
    "crawl",
    "spider",
    "slurp",
    "scan",
    "monitor",
    "preview",
    "facebookexternalhit",
    "facebookcatalog",
    "censys",
    "zgrab",
    "nmap",
    "expanse",
    "internet-measurement",
    "internetmeasurement",
    "headlesschrome",
    "phantomjs",
    "lighthouse",
    "archive.org",
    "ia_archiver",
    "feedfetcher",
    "probe",
    "uptime",
    "pingdom",
    "statuscake",
    "netcraft",
    "leakix",
    "shodan",
    "nuclei",
    "nikto",
    "sqlmap",
    "gobuster",
    "dirbuster",
    "semrush",
    "ahrefs",
    "yandex",
    "whatsapp",
    "skypeuripreview",
    "embedly",
    "validator",
    "checker",
    "inspect",
    "l9explore",
    "odin",
];

const TOOLS: [&str; 32] = [
    "curl/",
    "wget",
    "python",
    "go-http-client",
    "java/",
    "okhttp",
    "libwww",
    "lwp::",
    "httpclient",
    "axios",
    "node-fetch",
    "node.js",
    "undici",
    "got (",
    "ruby",
    "perl",
    "php",
    "reqwest",
    "hyper/",
    "aiohttp",
    "postman",
    "insomnia",
    "powershell",
    "winhttp",
    "libfetch",
    "cfnetwork",
    "dart",
    "guzzle",
    "restsharp",
    "pycurl",
    "httpie",
    "k6/",
];

/// Browsers for texts: they send none of the headers of the others.
const TEXT_BROWSERS: [&str; 4] = ["links (", "elinks", "lynx/", "w3m/"];

/// The kind of sender that a `User-Agent` and `Sec-Fetch` headers tell.
pub fn kind(agent: &str, fetch: &str) -> Kind {
    if agent == UNKNOWN {
        return Kind::Old;
    }
    let lower = agent.to_ascii_lowercase();
    let has = |marks: &[&str]| marks.iter().any(|mark| lower.contains(mark));
    if lower.is_empty() {
        Kind::None
    } else if TEXT_BROWSERS.iter().any(|mark| lower.starts_with(mark)) {
        // (before the tools: Lynx names the library that it is made of)
        Kind::Browser
    } else if has(&AI) {
        Kind::Ai
    } else if has(&BOTS) {
        Kind::Bot
    } else if has(&TOOLS) {
        Kind::Tool
    } else if lower.starts_with("mozilla/") || lower.starts_with("opera/") {
        match fetch.is_empty() {
            true => Kind::Maybe,
            false => Kind::Browser,
        }
    } else {
        Kind::Tool
    }
}

/// The network of a client: its address, or the first 64 bits of an IPv6
/// address, which are the network of one client; the counter of the page
/// counts clients the same way.
pub fn network(client: &str) -> String {
    match client
        .parse::<IpAddr>()
        .map(|address| address.to_canonical())
    {
        Ok(IpAddr::V6(address)) => {
            let parts = address.segments();
            format!(
                "{:x}:{:x}:{:x}:{:x}::/64",
                parts[0], parts[1], parts[2], parts[3]
            )
        }
        Ok(IpAddr::V4(address)) => address.to_string(),
        Err(_) => client.to_string(),
    }
}

/// A client as a request from elsewhere is shown it: an IPv4 address
/// without its last byte, an IPv6 address by its first 48 bits. The machine
/// of the server itself stays what it is.
pub fn masked(client: &str) -> String {
    match client
        .parse::<IpAddr>()
        .map(|address| address.to_canonical())
    {
        Ok(address) if address.is_loopback() => client.to_string(),
        Ok(IpAddr::V4(address)) => {
            let bytes = address.octets();
            format!("{}.{}.{}.0", bytes[0], bytes[1], bytes[2])
        }
        Ok(IpAddr::V6(address)) => {
            let parts = address.segments();
            format!("{:x}:{:x}:{:x}::", parts[0], parts[1], parts[2])
        }
        Err(_) => client.to_string(),
    }
}

/// The address that stands for every address of the owner where the
/// addresses are cut short.
pub const OWNER: &str = "0.0.0.0";

/// A client as a request from elsewhere is shown it: the owner as `OWNER`,
/// everybody else cut short (`masked`); the machine of the server itself
/// stays what it is.
pub fn outward(client: &str, own: &[String]) -> String {
    let local = client
        .parse::<IpAddr>()
        .is_ok_and(|address| address.to_canonical().is_loopback());
    match !local && is_own(client, own) {
        true => OWNER.to_string(),
        false => masked(client),
    }
}

/// What a view says first when it is not shown as the machine itself sees
/// it.
pub const MASKED: &str = "# as everybody sees it: the addresses of the clients without their last \
byte (IPv4) or beyond their first 48 bits (IPv6), the owner's as 0.0.0.0, and without the numbers \
of the calculations that still run\n";

/// The command of a calculation that still runs, as a request from
/// elsewhere is shown it: the program, the function and the precision.
/// The numbers are left out: who knows them can stop the calculation.
pub fn veiled(command: &str) -> String {
    let mut words = command.split(' ');
    let mut kept = Vec::new();
    match words.next() {
        Some("tet") => {
            kept.push("tet");
            for word in words {
                kept.push(word);
                if !word.starts_with("--") {
                    break;
                }
            }
        }
        Some(program) => kept.push(program),
        None => {}
    }
    format!("{} ...", kept.join(" "))
}

/// The entries and the owner's addresses as a request from elsewhere is
/// shown them (`masked`, `veiled`); `running` has the commands of the
/// calculations that run now. A page of this site that a request came from
/// is shown without its query: it may be the page of such a calculation.
pub fn public(
    entries: &[Arc<Entry>],
    own: &[String],
    running: &HashSet<String>,
) -> (Vec<Arc<Entry>>, Vec<String>) {
    let shown = entries
        .iter()
        .map(|entry| {
            let mut entry = Entry::clone(entry);
            entry.client = outward(&entry.client, own).into();
            if running.contains(&entry.command) {
                entry.command = veiled(&entry.command);
                if let Some((path, _)) = entry.target.split_once('?') {
                    entry.target = format!("{path}?...");
                }
            }
            if let Some((path, _)) = entry
                .referer
                .split_once('?')
                .filter(|_| !elsewhere(&entry.referer))
            {
                entry.referer = format!("{path}?...").into();
            }
            Arc::new(entry)
        })
        .collect();
    (shown, vec![OWNER.to_string()])
}

/// What names clients, in lower case: a whole address (`203.0.113.7`), the
/// beginning of addresses, which ends with a `.` or a `:` (`203.0.113.`,
/// `2001:db8:1:`), or a network (`203.0.113.0/24`, `2001:db8:1:2::/64`).
/// `Err` with what the text is none of. An address without such an end is
/// that address alone: `203.0.113.7` does not name `203.0.113.70`.
pub fn pattern(text: &str) -> Result<String, String> {
    let text = text.trim().to_ascii_lowercase();
    let known = if let Some((address, bits)) = text.split_once('/') {
        let digits = !bits.is_empty() && bits.bytes().all(|byte| byte.is_ascii_digit());
        match (address.parse::<IpAddr>(), bits.parse::<u8>()) {
            (Ok(IpAddr::V4(_)), Ok(bits)) => digits && bits <= 32,
            (Ok(IpAddr::V6(_)), Ok(bits)) => digits && bits <= 128,
            _ => false,
        }
    } else if text.ends_with(['.', ':']) {
        text.len() > 1
            && text
                .bytes()
                .all(|byte| byte.is_ascii_hexdigit() || byte == b'.' || byte == b':')
    } else {
        text.parse::<IpAddr>().is_ok()
    };
    match known {
        true => Ok(text),
        false => Err(format!(
            "{text:?} is no address (203.0.113.7), no beginning of addresses, which ends with \
             a . or a : (203.0.113. or 2001:db8:1:), and no network (2001:db8:1:2::/64)"
        )),
    }
}

/// Whether two addresses have their first `bits` bits in common.
fn same_bits(one: u128, other: u128, bits: u32) -> bool {
    bits == 0 || (one ^ other) >> (128 - bits.min(128)) == 0
}

/// Whether a client is one that a pattern names (`pattern`).
fn is_at(client: &str, pattern: &str) -> bool {
    if let Some((network, bits)) = pattern.split_once('/') {
        let (Ok(client), Ok(network), Ok(bits)) = (
            client.parse::<IpAddr>(),
            network.parse::<IpAddr>(),
            bits.parse::<u32>(),
        ) else {
            return false;
        };
        return match (client.to_canonical(), network) {
            (IpAddr::V4(client), IpAddr::V4(network)) => same_bits(
                u128::from(u32::from(client)) << 96,
                u128::from(u32::from(network)) << 96,
                bits.min(32),
            ),
            (IpAddr::V6(client), IpAddr::V6(network)) => {
                same_bits(u128::from(client), u128::from(network), bits)
            }
            _ => false,
        };
    }
    if pattern.ends_with(['.', ':']) {
        return client
            .get(..pattern.len())
            .is_some_and(|start| start.eq_ignore_ascii_case(pattern));
    }
    // (an address is the same however it is written)
    match (client.parse::<IpAddr>(), pattern.parse::<IpAddr>()) {
        (Ok(client), Ok(named)) => client.to_canonical() == named.to_canonical(),
        _ => client.eq_ignore_ascii_case(pattern),
    }
}

/// Whether a client is the machine of the server itself, or one that the
/// settings name as the owner's (`TET_WEB_OWN`: patterns, see `pattern`).
pub fn is_own(client: &str, own: &[String]) -> bool {
    let local = client
        .parse::<IpAddr>()
        .is_ok_and(|address| address.to_canonical().is_loopback());
    local || own.iter().any(|named| is_at(client, named))
}

/// What the entries are grouped by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Field {
    Client,
    Net,
    Day,
    Hour,
    Program,
    Func,
    Command,
    Agent,
    Kind,
    Browser,
    Os,
    Referer,
    Origin,
    Language,
    Status,
    Path,
    Outcome,
    Via,
    Proto,
}

impl Field {
    const ALL: [(&'static str, Field); 19] = [
        ("client", Field::Client),
        ("net", Field::Net),
        ("day", Field::Day),
        ("hour", Field::Hour),
        ("program", Field::Program),
        ("func", Field::Func),
        ("command", Field::Command),
        ("agent", Field::Agent),
        ("kind", Field::Kind),
        ("browser", Field::Browser),
        ("os", Field::Os),
        ("referer", Field::Referer),
        ("origin", Field::Origin),
        ("language", Field::Language),
        ("status", Field::Status),
        ("path", Field::Path),
        ("outcome", Field::Outcome),
        ("via", Field::Via),
        ("proto", Field::Proto),
    ];

    fn name(self) -> &'static str {
        Field::ALL
            .iter()
            .find(|(_, field)| *field == self)
            .map_or("", |(name, _)| name)
    }

    /// Fields whose groups have an order of their own: time, or a few
    /// names.
    fn ordered(self) -> bool {
        matches!(self, Field::Day | Field::Hour)
    }
}

/// How rows are ordered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowSort {
    /// By time: the last ones are shown.
    Time,
    /// The calculations that ran longest first.
    Longest,
    /// The requests whose reply took longest first.
    Slowest,
    /// The largest replies first.
    Size,
}

/// How groups are ordered: by one of their columns, the most first, or by
/// their names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupSort {
    Requests,
    Calcs,
    Tet,
    Sm,
    Errors,
    Ran,
    Longest,
    Clients,
    Browsers,
    Days,
    First,
    Last,
    Name,
}

/// Which of the owner's own requests a view shows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Own {
    /// All requests, the owner's among them.
    With,
    /// Not the owner's.
    Without,
    /// Only the owner's.
    Only,
}

/// The view that options are for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum View {
    /// `/log`: rows, or groups with `by`.
    Log,
    /// `/users`: groups, the clients unless `by` says otherwise.
    Users,
    /// `/summary`: tables of its own, of the entries that the options
    /// select.
    Summary,
}

/// The options of a view.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    /// How many rows or groups; `None` is all of them.
    pub most: Option<usize>,
    /// Whether `most` was asked for, or is the usual number.
    pub asked: bool,
    pub since: Option<u64>,
    pub until: Option<u64>,
    pub program: Option<Program>,
    pub clients: Vec<String>,
    pub not: Vec<String>,
    /// `None`: not said. The rows and the groups show all then, and the
    /// overview is of the others.
    pub own: Option<Own>,
    pub status: Option<String>,
    pub via: Option<Via>,
    pub outcome: Option<Ended>,
    pub kind: Option<Kind>,
    /// A text that the entry has somewhere, in lower case.
    pub text: Option<String>,
    /// Only what has to do with a calculation: the requests for one, and
    /// the ends of the long ones.
    pub calcs: bool,
    /// Only the calculations that ran at least so long.
    pub min: Option<f64>,
    pub by: Option<Field>,
    pub rows: RowSort,
    pub groups: Option<GroupSort>,
    pub wide: bool,
    /// Groups in fewer columns: without their first entry, and a client
    /// without its whole agent.
    pub brief: bool,
    pub tsv: bool,
    /// The most characters of the last column of a row.
    pub width: usize,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            most: None,
            asked: false,
            since: None,
            until: None,
            program: None,
            clients: Vec::new(),
            not: Vec::new(),
            own: None,
            status: None,
            via: None,
            outcome: None,
            kind: None,
            text: None,
            calcs: false,
            min: None,
            by: None,
            rows: RowSort::Time,
            groups: None,
            wide: false,
            brief: false,
            tsv: false,
            width: 120,
        }
    }
}

/// A moment that a view is told: a date or a time (`2026-11-29`,
/// `2026-11-29T14:00`), or how long ago (`90m`, `24h`, `7d`, `45s`).
fn told_moment(name: &str, text: &str, now: u64) -> Result<u64, String> {
    if let Some(seconds) = moment(text) {
        return Ok(seconds);
    }
    let digits = text.trim_end_matches(|c: char| !c.is_ascii_digit());
    let factor = match &text[digits.len()..] {
        "s" => Some(1),
        "m" => Some(60),
        "h" => Some(3_600),
        "d" => Some(86_400),
        _ => None,
    };
    digits
        .parse::<u64>()
        .ok()
        .filter(|_| !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_digit()))
        .zip(factor)
        .and_then(|(count, factor)| count.checked_mul(factor))
        .map(|ago| now.saturating_sub(ago))
        .ok_or_else(|| {
            format!(
                "{name}={text:?} is no moment: a date or a time as 2026-11-29 or \
                 2026-11-29T14:00 (UTC), or how long ago as 90m, 24h, 7d"
            )
        })
}

fn yes(name: &str, text: &str) -> Result<bool, String> {
    match text {
        "" | "1" | "yes" | "on" | "true" => Ok(true),
        "0" | "no" | "off" | "false" => Ok(false),
        _ => Err(format!("{name}={text:?} is neither 1 nor 0")),
    }
}

impl Options {
    /// The options that a query asks of a view.
    pub fn parse(query: &[(String, String)], now: u64, view: View) -> Result<Options, String> {
        let mut options = Options::default();
        let mut sort = None;
        // The overview has its tables as they are: what would say how
        // entries are shown says nothing there, and is not taken for it.
        const SHOWN: [&str; 9] = [
            "by", "sort", "last", "top", "n", "wide", "brief", "format", "width",
        ];
        if view == View::Summary {
            if let Some((name, _)) = query
                .iter()
                .find(|(name, _)| SHOWN.contains(&name.as_str()))
            {
                return Err(format!(
                    "{name} is no option of the overview, which has its tables as they are: it \
                     takes the options that say which entries (/views lists them)"
                ));
            }
        }
        for (name, value) in query {
            let value = value.trim();
            let list = || {
                value
                    .split(',')
                    .map(str::trim)
                    .filter(|part| !part.is_empty())
                    .map(str::to_string)
                    .collect::<Vec<String>>()
            };
            let one_of = |names: String| format!("{name}={value:?} is not one of {names}");
            match name.as_str() {
                "last" | "top" | "n" => {
                    options.asked = true;
                    options.most = match value {
                        "all" => None,
                        count => Some(
                            count
                                .parse::<usize>()
                                .ok()
                                .filter(|count| *count > 0)
                                .ok_or_else(|| {
                                    format!("{name}={value:?} is neither a number above 0 nor all")
                                })?,
                        ),
                    };
                }
                "since" => options.since = Some(told_moment(name, value, now)?),
                "until" => options.until = Some(told_moment(name, value, now)?),
                "program" | "p" => {
                    options.program =
                        Some(Program::named(value).ok_or_else(|| one_of("tet, sm, none".into()))?);
                }
                "client" | "not" => {
                    // (`-` is the client of an end that nobody's request
                    // is known to have started)
                    let named = list()
                        .iter()
                        .map(|text| match text.as_str() {
                            "-" => Ok(text.clone()),
                            text => pattern(text),
                        })
                        .collect::<Result<Vec<String>, String>>()
                        .map_err(|reason| format!("{name} has {reason}"))?;
                    match name.as_str() {
                        "client" => options.clients = named,
                        _ => options.not = named,
                    }
                }
                "own" => {
                    options.own = Some(match value {
                        "only" => Own::Only,
                        other => match yes(name, other) {
                            Ok(true) => Own::With,
                            Ok(false) => Own::Without,
                            Err(_) => return Err(one_of("1, 0, only".into())),
                        },
                    });
                }
                "status" => {
                    let digits = value.trim_end_matches('x');
                    if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
                        return Err(format!(
                            "{name}={value:?} is no status: 200, 404, or a class as 4xx, 5xx"
                        ));
                    }
                    options.status = Some(digits.to_string());
                }
                "via" | "source" => {
                    options.via = Some(
                        Via::named(value)
                            .ok_or_else(|| one_of("hit, miss, wait, done, stop, none".into()))?,
                    );
                }
                "outcome" => {
                    options.outcome = Some(Ended::named(value).ok_or_else(|| {
                        one_of(
                            "ok, refused, timeout, busy, failed, running, rejected, stopped, none"
                                .into(),
                        )
                    })?);
                }
                "kind" => {
                    options.kind = Some(
                        Kind::named(value)
                            .ok_or_else(|| one_of(Kind::ALL.map(Kind::name).join(", ")))?,
                    );
                }
                "text" => options.text = Some(value.to_lowercase()).filter(|text| !text.is_empty()),
                "calcs" | "calc" => options.calcs = yes(name, value)?,
                "min" => {
                    options.min = Some(
                        value
                            .trim_end_matches('s')
                            .parse::<f64>()
                            .ok()
                            .filter(|seconds| *seconds >= 0.0)
                            .ok_or_else(|| format!("{name}={value:?} is no number of seconds"))?,
                    );
                }
                "by" => {
                    options.by = Some(
                        Field::ALL
                            .iter()
                            .find(|(known, _)| *known == value)
                            .map(|(_, field)| *field)
                            .ok_or_else(|| one_of(Field::ALL.map(|(known, _)| known).join(", ")))?,
                    );
                }
                "sort" => sort = Some(value.to_string()),
                "wide" => options.wide = yes(name, value)?,
                "brief" => options.brief = yes(name, value)?,
                "format" => {
                    options.tsv = match value {
                        "tsv" => true,
                        "text" | "" => false,
                        _ => return Err(one_of("text, tsv".into())),
                    };
                }
                "width" => {
                    options.width = value
                        .parse::<usize>()
                        .map_err(|_| format!("{name}={value:?} is no number of characters"))?;
                }
                _ => return Err(format!("{name} is no option of a view: /views lists them")),
            }
        }
        // (before the order is read: the clients are groups)
        if view == View::Users && options.by.is_none() {
            options.by = Some(Field::Net);
        }
        if let Some(sort) = sort {
            let rows = [
                ("time", RowSort::Time),
                ("longest", RowSort::Longest),
                ("slowest", RowSort::Slowest),
                ("size", RowSort::Size),
            ];
            let groups = [
                ("requests", GroupSort::Requests),
                ("calcs", GroupSort::Calcs),
                ("tet", GroupSort::Tet),
                ("sm", GroupSort::Sm),
                ("errors", GroupSort::Errors),
                ("ran", GroupSort::Ran),
                ("seconds", GroupSort::Ran),
                ("longest", GroupSort::Longest),
                ("clients", GroupSort::Clients),
                ("browsers", GroupSort::Browsers),
                ("days", GroupSort::Days),
                ("first", GroupSort::First),
                ("last", GroupSort::Last),
                ("name", GroupSort::Name),
            ];
            let named =
                |names: Vec<&str>| format!("sort={sort:?} is not one of {}", names.join(", "));
            match options.by {
                None => {
                    options.rows = rows
                        .iter()
                        .find(|(known, _)| *known == sort)
                        .map(|(_, order)| *order)
                        .ok_or_else(|| named(rows.iter().map(|(known, _)| *known).collect()))?;
                }
                Some(_) => {
                    options.groups = Some(
                        groups
                            .iter()
                            .find(|(known, _)| *known == sort)
                            .map(|(_, order)| *order)
                            .ok_or_else(|| {
                                named(groups.iter().map(|(known, _)| *known).collect())
                            })?,
                    );
                }
            }
        }
        Ok(options)
    }

    /// Whether the view shows this entry.
    fn takes(&self, entry: &Entry, own: &[String]) -> bool {
        let within = self.since.is_none_or(|since| entry.time >= since)
            && self.until.is_none_or(|until| entry.time < until);
        let mine = || is_own(&entry.client, own);
        within
            && self.program.is_none_or(|program| entry.program == program)
            && (self.clients.is_empty()
                || self.clients.iter().any(|named| is_at(&entry.client, named)))
            && !self.not.iter().any(|named| is_at(&entry.client, named))
            && match self.own {
                None | Some(Own::With) => true,
                Some(Own::Without) => !mine(),
                Some(Own::Only) => mine(),
            }
            && self
                .status
                .as_ref()
                .is_none_or(|status| entry.status.to_string().starts_with(status.as_str()))
            && self.via.is_none_or(|via| entry.via == via)
            && self.outcome.is_none_or(|outcome| entry.ended == outcome)
            && self.kind.is_none_or(|wanted| entry.kind == wanted)
            && (!self.calcs || entry.via != Via::None)
            && self
                .min
                .is_none_or(|least| entry.ran() >= least && entry.ran() > 0.0)
            && self.text.as_ref().is_none_or(|text| {
                [
                    &*entry.client,
                    entry.target.as_str(),
                    entry.command.as_str(),
                    entry.result.as_str(),
                    &*entry.agent,
                    &*entry.referer,
                    &*entry.origin,
                ]
                .iter()
                .any(|field| field.to_lowercase().contains(text.as_str()))
            })
    }
}

/// A text cut to `most` characters, with a mark where it was cut.
fn cut(text: &str, most: usize) -> String {
    if most == 0 || text.chars().count() <= most {
        return text.to_string();
    }
    let mut short: String = text.chars().take(most.saturating_sub(1)).collect();
    short.push('…');
    short
}

/// Seconds for a column: milliseconds where they are few.
fn spent(seconds: f64) -> String {
    if seconds >= 1000.0 {
        format!("{seconds:.0}")
    } else {
        format!("{seconds:.3}")
    }
}

/// Writes a cell. No cell has a character that would be a command to the
/// terminal that shows it, or the end of a field or of a line: what a
/// client sent is shown.
fn push_plain(out: &mut String, cell: &str) {
    if cell.contains(char::is_control) {
        out.extend(cell.chars().map(|c| if c.is_control() { ' ' } else { c }));
    } else {
        out.push_str(cell);
    }
}

/// Writes the cells of a row between tabs, and the end of its line.
fn push_row<'a>(out: &mut String, cells: impl IntoIterator<Item = &'a str>) {
    for (at, cell) in cells.into_iter().enumerate() {
        if at > 0 {
            out.push('\t');
        }
        push_plain(out, cell);
    }
    out.push('\n');
}

/// A table: its columns as wide as their longest cell, numbers to the
/// right; or its cells between tabs.
fn table(heads: &[&str], rows: &[Vec<String>], right: &[bool], tsv: bool) -> String {
    let mut out = String::new();
    if tsv {
        push_row(&mut out, heads.iter().copied());
        for row in rows {
            push_row(&mut out, row.iter().map(String::as_str));
        }
        return out;
    }
    let mut widths: Vec<usize> = heads.iter().map(|head| head.chars().count()).collect();
    for row in rows {
        for (at, cell) in row.iter().enumerate() {
            widths[at] = widths[at].max(cell.chars().count());
        }
    }
    let last = heads.len().saturating_sub(1);
    let mut text = String::new();
    let mut line = |cells: &mut dyn Iterator<Item = &str>| {
        text.clear();
        for (at, cell) in cells.enumerate() {
            let pad = widths[at].saturating_sub(cell.chars().count());
            if right.get(at).copied().unwrap_or(false) {
                text.extend(std::iter::repeat_n(' ', pad));
                push_plain(&mut text, cell);
            } else {
                push_plain(&mut text, cell);
                if at != last {
                    text.extend(std::iter::repeat_n(' ', pad));
                }
            }
            if at != last {
                text.push_str("  ");
            }
        }
        out.push_str(text.trim_end());
        out.push('\n');
    };
    line(&mut heads.iter().copied());
    for row in rows {
        line(&mut row.iter().map(String::as_str));
    }
    out
}

/// What an entry asked and what came of it, in a few words.
fn what(entry: &Entry) -> String {
    if entry.via == Via::None {
        let said = match (entry.ended, entry.result.as_str()) {
            (Ended::Rejected, reason) => format!(" rejected: {reason}"),
            (_, "") => String::new(),
            (_, other) => format!(" {other}"),
        };
        return format!("{} {}{said}", entry.method, entry.target);
    }
    let came = match (entry.ended, entry.result.as_str()) {
        (_, "") => String::new(),
        (Ended::Value, result) => format!(" = {result}"),
        (Ended::Refused, result) if result.contains(" line(s), ") => format!(" = {result}"),
        (_, reason) => format!(": {reason}"),
    };
    format!("{}{came}", entry.command)
}

/// The function of the calculation of an entry: `tet`, `ate`, `ssrt`,
/// `pen`, `plog`, `proot`, `lzer`, `lzinv`, or the other program.
fn function(entry: &Entry) -> &'static str {
    match entry.program {
        Program::None => "-",
        Program::Sm => "symbolic-math",
        Program::Tet => match entry.command.split(' ').nth(1) {
            Some("--ate" | "--slog") => "ate",
            Some("--ssrt" | "--sroot") => "ssrt",
            Some("--pen") => "pen",
            Some("--plog") => "plog",
            Some("--proot") => "proot",
            Some("--lzer") => "lzer",
            Some("--lzinv") => "lzinv",
            _ => "tet",
        },
    }
}

/// What stands for an agent that is not known: an entry from a log.
const NOT_KNOWN: &str = "(not known)";

/// The program that an agent names, without its version: the browser, or
/// what a program of another kind calls itself first.
fn product(agent: &str) -> String {
    match agent {
        "" => return "(none)".to_string(),
        UNKNOWN => return NOT_KNOWN.to_string(),
        _ => {}
    }
    let name = |text: &str| -> String {
        let name: String = text
            .chars()
            .take_while(|c| !matches!(c, '/' | ';' | ')' | '(' | ' ' | ','))
            .collect();
        match name.as_str() {
            "" => "(odd)".to_string(),
            _ => name,
        }
    };
    // A crawler that says what it is in the words of a browser.
    if let Some((_, rest)) = agent.split_once("compatible; ") {
        return name(rest);
    }
    if !agent.starts_with("Mozilla/") {
        return name(agent);
    }
    // (in this order: each of them names the ones after it as well)
    const BROWSERS: [(&str, &str); 12] = [
        ("Edg", "Edge"),
        ("OPR/", "Opera"),
        ("SamsungBrowser/", "Samsung Internet"),
        ("YaBrowser/", "Yandex"),
        ("Firefox/", "Firefox"),
        ("FxiOS/", "Firefox"),
        ("HeadlessChrome/", "HeadlessChrome"),
        ("CriOS/", "Chrome"),
        ("Chromium/", "Chromium"),
        ("Chrome/", "Chrome"),
        ("Safari/", "Safari"),
        ("AppleWebKit/", "WebKit"),
    ];
    BROWSERS
        .iter()
        .find(|(mark, _)| agent.contains(mark))
        .map_or("Mozilla", |(_, browser)| browser)
        .to_string()
}

/// The system that an agent says it runs on.
fn system(agent: &str) -> String {
    if agent == UNKNOWN {
        return NOT_KNOWN.to_string();
    }
    // (in this order: a telephone names the system that it descends from)
    const SYSTEMS: [(&str, &str); 14] = [
        ("Windows Phone", "Windows Phone"),
        ("Windows", "Windows"),
        ("Android", "Android"),
        ("iPhone", "iOS"),
        ("iPad", "iOS"),
        ("iPod", "iOS"),
        ("CrOS", "ChromeOS"),
        ("Mac OS X", "macOS"),
        ("Macintosh", "macOS"),
        ("FreeBSD", "FreeBSD"),
        ("OpenBSD", "OpenBSD"),
        ("NetBSD", "NetBSD"),
        ("Linux", "Linux"),
        ("X11", "Unix"),
    ];
    SYSTEMS
        .iter()
        .find(|(mark, _)| agent.contains(mark))
        .map_or("-", |(_, system)| system)
        .to_string()
}

/// What stands for the pages of the site itself where sites are named.
const HERE: &str = "(this site)";

/// Whether a `Referer` names a page of another site: the journal has the
/// pages of this one as paths.
fn elsewhere(address: &str) -> bool {
    !address.is_empty() && !address.starts_with('/')
}

/// The site that a `Referer` or an `Origin` names: its scheme and host.
fn site(address: &str) -> String {
    match address.split_once("://") {
        Some((scheme, rest)) => {
            let host = rest.split(['/', '?', '#']).next().unwrap_or(rest);
            format!("{scheme}://{host}")
        }
        None if address.is_empty() => "-".to_string(),
        None if address.starts_with('/') => HERE.to_string(),
        None => address.to_string(),
    }
}

/// The first of the languages that an `Accept-Language` names.
fn first_language(languages: &str) -> String {
    let first = languages.split([',', ';']).next().unwrap_or("").trim();
    or_dash(&first.to_ascii_lowercase())
}

fn or_dash(text: &str) -> String {
    match text {
        "" => "-".to_string(),
        text => text.to_string(),
    }
}

/// The name of the group of an entry.
fn key(entry: &Entry, field: Field) -> String {
    match field {
        Field::Client => entry.client.to_string(),
        Field::Net => network(&entry.client),
        Field::Day => stamp(entry.time)[..10].to_string(),
        Field::Hour => stamp(entry.time)[11..13].to_string(),
        Field::Program => entry.program.name().to_string(),
        Field::Func => function(entry).to_string(),
        Field::Command => or_dash(&entry.command),
        Field::Agent => match &*entry.agent {
            "" => "(none)".to_string(),
            UNKNOWN => "(not known: from the log)".to_string(),
            agent => agent.to_string(),
        },
        Field::Kind => entry.kind.name().to_string(),
        Field::Browser => product(&entry.agent),
        Field::Os => system(&entry.agent),
        Field::Referer => site(&entry.referer),
        Field::Origin => site(&entry.origin),
        Field::Language => first_language(&entry.language),
        Field::Status => entry.status.to_string(),
        Field::Path => entry
            .target
            .split('?')
            .next()
            .map_or("-".to_string(), or_dash),
        Field::Outcome => entry.ended.name().to_string(),
        Field::Via => entry.via.name().to_string(),
        Field::Proto => or_dash(&entry.proto),
    }
}

/// The counts of a group.
#[derive(Default)]
struct Group {
    requests: u64,
    calcs: u64,
    tet: u64,
    sm: u64,
    hits: u64,
    errors: u64,
    ran: f64,
    longest: f64,
    clients: HashSet<String>,
    /// The clients among them that browsers are.
    browsers: HashSet<String>,
    days: BTreeSet<u64>,
    first: u64,
    last: u64,
    /// The kind that says most about it, and the agent of its last entry
    /// of that kind.
    kind: Option<Kind>,
    agent: Option<Arc<str>>,
    /// The languages that its last entry with some names.
    language: Option<Arc<str>>,
    /// The first page of another site that one of its requests came from.
    from: Option<Arc<str>>,
}

/// How much a kind says about a client that sent requests of several
/// kinds: a person at a browser before a machine that says what it is,
/// and that before one that does not.
fn telling(kind: Kind) -> u8 {
    match kind {
        Kind::Browser => 6,
        Kind::Ai => 5,
        Kind::Bot => 4,
        Kind::Maybe => 3,
        Kind::Tool => 2,
        Kind::None => 1,
        Kind::Old => 0,
    }
}

impl Group {
    fn add(&mut self, entry: &Entry) {
        if !entry.is_end() {
            self.requests += 1;
        }
        if entry.is_calculation() {
            self.calcs += 1;
            match entry.program {
                Program::Tet => self.tet += 1,
                Program::Sm => self.sm += 1,
                Program::None => {}
            }
            if entry.via == Via::Hit {
                self.hits += 1;
            }
        }
        // What was asked and gave no result: the server turned it away,
        // the program refused it or failed, or the time limit ended it,
        // be that after the request stopped waiting.
        if matches!(
            entry.ended,
            Ended::Rejected | Ended::Refused | Ended::Timeout | Ended::Busy | Ended::Failed
        ) {
            self.errors += 1;
        }
        let ran = entry.ran();
        self.ran += ran;
        self.longest = self.longest.max(ran);
        // Who asked, and on which days: the requests say it, not the ends
        // of calculations.
        if !entry.is_end() {
            let client = network(&entry.client);
            if entry.kind == Kind::Browser {
                self.browsers.insert(client.clone());
            }
            self.clients.insert(client);
            self.days.insert(entry.time / 86_400);
        }
        if self.first == 0 || entry.time < self.first {
            self.first = entry.time;
        }
        self.last = self.last.max(entry.time);
        if !entry.is_end()
            && self
                .kind
                .is_none_or(|known| telling(entry.kind) >= telling(known))
        {
            self.kind = Some(entry.kind);
            self.agent = Some(entry.agent.clone());
        }
        if !entry.language.is_empty() {
            self.language = Some(entry.language.clone());
        }
        if self.from.is_none() && elsewhere(&entry.referer) {
            self.from = Some(entry.referer.clone());
        }
    }

    fn hit_share(&self) -> String {
        match self.calcs {
            0 => "-".to_string(),
            calcs => format!("{:.0}%", 100.0 * self.hits as f64 / calcs as f64),
        }
    }
}

/// The entries that a view shows, the oldest first.
fn selected<'a>(entries: &'a [Arc<Entry>], options: &Options, own: &[String]) -> Vec<&'a Entry> {
    entries
        .iter()
        .map(|entry| &**entry)
        .filter(|entry| options.takes(entry, own))
        .collect()
}

/// A line about what a view shows, for people.
fn headline(shown: usize, of: usize, all: &[&Entry], what: &str) -> String {
    let span = match (all.first(), all.last()) {
        (Some(first), Some(last)) => {
            format!(", from {} to {}", stamp(first.time), stamp(last.time))
        }
        _ => String::new(),
    };
    let count = if shown == of {
        format!("{of}")
    } else {
        format!("{shown} of {of}")
    };
    format!("# {count} {what}{span}\n")
}

const ROW_HEADS: [&str; 9] = [
    "time", "client", "kind", "st", "took", "via", "ran", "prog", "what",
];
const WIDE_HEADS: [&str; 7] = [
    "bytes", "proto", "fetch", "language", "referer", "origin", "agent",
];
const TSV_HEADS: [&str; 22] = [
    "time", "client", "kind", "own", "method", "status", "took", "bytes", "via", "program",
    "outcome", "ran", "target", "command", "result", "agent", "referer", "origin", "language",
    "fetch", "proto", "net",
];

/// The rows of a view: the selection in its order, the last `most` by
/// time or the first `most` of another order.
fn rows(found: &[&Entry], options: &Options, own: &[String]) -> String {
    let most = match (options.most, options.asked) {
        (most, true) => most,
        (_, false) => Some(50),
    };
    let mut shown: Vec<&Entry> = found.to_vec();
    match options.rows {
        RowSort::Time => {
            if let Some(most) = most {
                let from = shown.len().saturating_sub(most);
                shown.drain(..from);
            }
        }
        order => {
            let measure = |entry: &Entry| match order {
                RowSort::Longest => entry.ran(),
                // (the end of a calculation is no reply)
                RowSort::Slowest if entry.is_end() => 0.0,
                RowSort::Slowest => entry.seconds,
                _ => entry.bytes as f64,
            };
            // (what has nothing of the measure is no row of such an order)
            shown.retain(|entry| measure(entry) > 0.0);
            shown.sort_by(|a, b| {
                measure(b)
                    .total_cmp(&measure(a))
                    .then_with(|| b.time.cmp(&a.time))
            });
            if let Some(most) = most {
                shown.truncate(most);
            }
        }
    }
    let mark = |entry: &Entry| match is_own(&entry.client, own) {
        true => format!("{}*", entry.kind.name()),
        false => entry.kind.name().to_string(),
    };
    let ran = |entry: &Entry| match entry.calc {
        Some(seconds) => spent(seconds),
        None => "-".to_string(),
    };
    if options.tsv {
        // (each row is written as it is made: all the entries there are
        // may be asked for)
        let mut out = String::new();
        push_row(&mut out, TSV_HEADS);
        for entry in &shown {
            let (time, status, bytes) = (
                stamp(entry.time),
                entry.status.to_string(),
                entry.bytes.to_string(),
            );
            let took = format!("{:.3}", entry.seconds);
            let ran = entry
                .calc
                .map_or("-".to_string(), |seconds| format!("{seconds:.3}"));
            let net = network(&entry.client);
            let cells: [&str; 22] = [
                &time,
                &entry.client,
                entry.kind.name(),
                match is_own(&entry.client, own) {
                    true => "1",
                    false => "0",
                },
                &entry.method,
                &status,
                &took,
                &bytes,
                entry.via.name(),
                entry.program.name(),
                entry.ended.name(),
                &ran,
                &entry.target,
                &entry.command,
                &entry.result,
                &entry.agent,
                &entry.referer,
                &entry.origin,
                &entry.language,
                &entry.fetch,
                &entry.proto,
                &net,
            ];
            push_row(&mut out, cells);
        }
        return out;
    }
    let mut heads = ROW_HEADS.to_vec();
    let mut right = vec![false, false, false, true, true, false, true, false, false];
    if options.wide {
        // (the long columns last, the one that tells most at the very end)
        heads.pop();
        heads.extend(WIDE_HEADS);
        heads.push("what");
        right = vec![
            false, false, false, true, true, false, true, false, true, false, false, false, false,
            false, false, false,
        ];
    }
    let cells: Vec<Vec<String>> = shown
        .iter()
        .map(|entry| {
            let mut row = vec![
                stamp(entry.time),
                entry.client.to_string(),
                mark(entry),
                entry.status.to_string(),
                spent(entry.seconds),
                entry.via.name().to_string(),
                ran(entry),
                entry.program.name().to_string(),
            ];
            if options.wide {
                row.extend([
                    entry.bytes.to_string(),
                    or_dash(&entry.proto),
                    or_dash(&entry.fetch),
                    or_dash(&entry.language),
                    or_dash(&entry.referer),
                    or_dash(&entry.origin),
                    or_dash(&entry.agent),
                ]);
            }
            row.push(cut(&what(entry), options.width));
            row
        })
        .collect();
    let order = match options.rows {
        RowSort::Time => "the last by time",
        RowSort::Longest => "the calculations that ran longest",
        RowSort::Slowest => "the replies that took longest",
        RowSort::Size => "the largest replies",
    };
    let mut out = headline(
        shown.len(),
        found.len(),
        found,
        &format!("entries, {order}"),
    );
    out.push_str(&table(&heads, &cells, &right, false));
    out
}

/// The groups of a view with their counts.
fn groups(found: &[&Entry], options: &Options, field: Field) -> String {
    let mut counted: HashMap<String, Group> = HashMap::new();
    for entry in found {
        counted.entry(key(entry, field)).or_default().add(entry);
    }
    let all = counted.len();
    let mut listed: Vec<(String, Group)> = counted.into_iter().collect();
    let order = options.groups.unwrap_or(match field {
        field if field.ordered() => GroupSort::Name,
        Field::Client | Field::Net => GroupSort::Calcs,
        _ => GroupSort::Requests,
    });
    listed.sort_by(|(a_name, a), (b_name, b)| {
        let by = match order {
            GroupSort::Requests => b.requests.cmp(&a.requests),
            GroupSort::Calcs => b.calcs.cmp(&a.calcs).then(b.requests.cmp(&a.requests)),
            GroupSort::Tet => b.tet.cmp(&a.tet),
            GroupSort::Sm => b.sm.cmp(&a.sm),
            GroupSort::Errors => b.errors.cmp(&a.errors),
            GroupSort::Ran => b.ran.total_cmp(&a.ran),
            GroupSort::Longest => b.longest.total_cmp(&a.longest),
            GroupSort::Clients => b.clients.len().cmp(&a.clients.len()),
            GroupSort::Browsers => b.browsers.len().cmp(&a.browsers.len()),
            GroupSort::Days => b.days.len().cmp(&a.days.len()),
            GroupSort::First => a.first.cmp(&b.first),
            GroupSort::Last => b.last.cmp(&a.last),
            GroupSort::Name => std::cmp::Ordering::Equal,
        };
        by.then_with(|| a_name.cmp(b_name))
    });
    let most = match (options.most, options.asked) {
        (most, true) => most,
        (_, false) if field.ordered() => None,
        (_, false) => Some(30),
    };
    if let Some(most) = most {
        listed.truncate(most);
    }
    // A group of clients is one client: its table says what that client
    // is, and where it came from, in the place of how many there are. The
    // columns are told by name, so that a table can do without some.
    let people = matches!(field, Field::Client | Field::Net);
    let brief = options.brief && !options.tsv;
    let name_width = if options.tsv { 0 } else { options.width };
    let mut columns: Vec<&str> = vec![
        "requests",
        "calcs",
        "tet",
        "sm",
        "hit",
        "errors",
        "ran s",
        "longest s",
    ];
    match people {
        true => columns.extend([
            "days", "first", "last", "kind", "browser", "os", "lang", "from", "agent",
        ]),
        false => columns.extend(["clients", "browsers", "days", "first", "last"]),
    }
    columns.retain(|column| match *column {
        // (a day is one day)
        "days" => field != Field::Day,
        "first" | "agent" => !brief,
        "last" => !brief || people,
        "longest s" => !(brief && people),
        _ => true,
    });
    let cell = |group: &Group, column: &str| -> String {
        let agent = group.agent.as_deref().unwrap_or("");
        match column {
            "requests" => group.requests.to_string(),
            "calcs" => group.calcs.to_string(),
            "tet" => group.tet.to_string(),
            "sm" => group.sm.to_string(),
            "hit" => group.hit_share(),
            "errors" => group.errors.to_string(),
            "ran s" => spent(group.ran),
            "longest s" => spent(group.longest),
            "clients" => group.clients.len().to_string(),
            "browsers" => group.browsers.len().to_string(),
            "days" => group.days.len().to_string(),
            "first" => stamp(group.first),
            "last" => stamp(group.last),
            "kind" => group.kind.map_or("-", Kind::name).to_string(),
            "browser" => match agent {
                "" | UNKNOWN => "-".to_string(),
                agent => product(agent),
            },
            "os" => match agent {
                UNKNOWN => "-".to_string(),
                agent => system(agent),
            },
            "lang" => first_language(group.language.as_deref().unwrap_or("")),
            "from" => group.from.as_deref().map_or("-".to_string(), site),
            _ => match agent {
                "" | UNKNOWN => "-".to_string(),
                agent => cut(agent, name_width),
            },
        }
    };
    let mut heads = vec![match field {
        // (a network is a client: the addresses that it has are one)
        Field::Net => "client",
        field => field.name(),
    }];
    heads.extend(columns.iter().copied());
    let mut right = vec![false];
    right.extend(columns.iter().map(|column| {
        !matches!(
            *column,
            "first" | "last" | "kind" | "browser" | "os" | "lang" | "from" | "agent"
        )
    }));
    let cells: Vec<Vec<String>> = listed
        .iter()
        .map(|(name, group)| {
            let mut row = vec![cut(name, name_width)];
            row.extend(columns.iter().map(|column| cell(group, column)));
            row
        })
        .collect();
    if options.tsv {
        return table(&heads, &cells, &right, true);
    }
    // (the name of a group may be long: it stands last, where it can be)
    let long = matches!(
        field,
        Field::Command | Field::Agent | Field::Referer | Field::Origin | Field::Path
    );
    let (heads, cells, right) = match long {
        false => (heads, cells, right),
        true => {
            let turn = |row: Vec<String>| {
                let mut row = row;
                let name = row.remove(0);
                row.push(name);
                row
            };
            let mut heads = heads;
            let name = heads.remove(0);
            heads.push(name);
            let mut right = right;
            right.remove(0);
            right.push(false);
            (heads, cells.into_iter().map(turn).collect(), right)
        }
    };
    let mut out = headline(
        listed.len(),
        all,
        found,
        &format!("groups by {} of {} entries", field.name(), found.len()),
    );
    out.push_str(&table(&heads, &cells, &right, false));
    out
}

/// The view of the journal that the options ask for.
pub fn shown(entries: &[Arc<Entry>], options: &Options, own: &[String]) -> String {
    let found = selected(entries, options, own);
    match options.by {
        Some(field) => groups(&found, options, field),
        None => rows(&found, options, own),
    }
}

/// The counts of the entries of one span of time.
fn span_row(name: &str, found: &[&Entry], since: u64) -> Vec<String> {
    let mut group = Group::default();
    for entry in found.iter().filter(|entry| entry.time >= since) {
        group.add(entry);
    }
    vec![
        name.to_string(),
        group.requests.to_string(),
        group.clients.len().to_string(),
        group.browsers.len().to_string(),
        group.calcs.to_string(),
        group.tet.to_string(),
        group.sm.to_string(),
        group.hit_share(),
        group.errors.to_string(),
        spent(group.ran),
    ]
}

/// The overview: what there was in the last hour, day, week and month, and
/// the views that say most, each with its first lines.
pub fn summary(
    entries: &[Arc<Entry>],
    options: &Options,
    own: &[String],
    now: u64,
    title: &str,
) -> String {
    // (an overview is of the others unless it is told otherwise)
    let options = Options {
        own: Some(options.own.unwrap_or(Own::Without)),
        ..options.clone()
    };
    let found = selected(entries, &options, own);
    let mine = entries
        .iter()
        .filter(|entry| is_own(&entry.client, own))
        .count();
    let mut out = format!("{title}\n");
    out.push_str(&match (entries.first(), entries.last()) {
        (Some(first), Some(last)) => format!(
            "the journal has {} entries, from {} to {}\n",
            entries.len(),
            stamp(first.time),
            stamp(last.time)
        ),
        _ => "the journal has no entries\n".to_string(),
    });
    let whose = "of this machine and of the owner's addresses (TET_WEB_OWN)";
    let are = match mine {
        1 => "1 of the entries is".to_string(),
        count => format!("{count} of the entries are"),
    };
    out.push_str(&match (options.own, mine) {
        (_, 0) => format!("none of the entries is {whose}\n"),
        (Some(Own::With), _) => format!("{are} {whose}: counted\n"),
        (Some(Own::Only), _) => format!("{are} {whose}: only they are counted\n"),
        _ => format!("{are} {whose}: left out, own=1 counts them\n"),
    });
    let day = now - now % 86_400;
    let spans = [
        ("the last hour", now.saturating_sub(3_600)),
        ("today (UTC)", day),
        ("the last 24 hours", now.saturating_sub(86_400)),
        ("the last 7 days", now.saturating_sub(7 * 86_400)),
        ("the last 30 days", now.saturating_sub(30 * 86_400)),
        ("all", 0),
    ];
    let cells: Vec<Vec<String>> = spans
        .iter()
        .map(|(name, since)| span_row(name, &found, *since))
        .collect();
    out.push('\n');
    out.push_str(&table(
        &[
            "", "requests", "clients", "browsers", "calcs", "tet", "sm", "hit", "errors", "ran s",
        ],
        &cells,
        &[false, true, true, true, true, true, true, true, true, true],
        false,
    ));
    let part = |out: &mut String, title: &str, text: String| {
        out.push_str(&format!("\n== {title}\n"));
        // (without the line that says what the view shows)
        out.push_str(text.split_once('\n').map_or("", |(_, rest)| rest));
    };
    // (the tables of an overview are brief: each has a view with all)
    let options = Options {
        brief: true,
        ..options
    };
    let with = |change: &dyn Fn(&mut Options)| {
        let mut changed = Options {
            width: 70,
            ..options.clone()
        };
        change(&mut changed);
        changed
    };
    let fortnight: Vec<&Entry> = found
        .iter()
        .copied()
        .filter(|entry| entry.time >= day.saturating_sub(13 * 86_400))
        .collect();
    part(
        &mut out,
        "by day, the last 14 (by=day)",
        groups(&fortnight, &options, Field::Day),
    );
    part(
        &mut out,
        "what sent the requests (by=kind)",
        groups(&found, &options, Field::Kind),
    );
    part(
        &mut out,
        "the browsers and the other programs (by=browser)",
        groups(
            &found,
            &with(&|options| (options.most, options.asked) = (Some(8), true)),
            Field::Browser,
        ),
    );
    part(
        &mut out,
        "the systems that they say they run on (by=os)",
        groups(
            &found,
            &with(&|options| (options.most, options.asked) = (Some(8), true)),
            Field::Os,
        ),
    );
    part(
        &mut out,
        "the 10 clients with the most calculations (/users)",
        groups(
            &found,
            &with(&|options| (options.most, options.asked) = (Some(10), true)),
            Field::Net,
        ),
    );
    let calculations: Vec<&Entry> = found
        .iter()
        .copied()
        .filter(|entry| entry.via != Via::None)
        .collect();
    part(
        &mut out,
        "the 10 calculations asked for most often (by=command&calcs=1)",
        groups(
            &calculations,
            &with(&|options| (options.most, options.asked) = (Some(10), true)),
            Field::Command,
        ),
    );
    part(
        &mut out,
        "the 10 calculations that ran longest (sort=longest)",
        rows(
            &found,
            &with(&|options| {
                (options.most, options.asked, options.rows) = (Some(10), true, RowSort::Longest);
            }),
            own,
        ),
    );
    let referred: Vec<&Entry> = found
        .iter()
        .copied()
        .filter(|entry| elsewhere(&entry.referer))
        .collect();
    part(
        &mut out,
        "the other sites that requests came from (by=referer)",
        groups(
            &referred,
            &with(&|options| (options.most, options.asked) = (Some(10), true)),
            Field::Referer,
        ),
    );
    out
}

/// An entry of the cache for its views.
#[derive(Clone, Debug, PartialEq)]
pub struct Kept {
    pub program: Program,
    /// How often the outcome was found.
    pub hits: u64,
    /// How long the program ran for it: of an outcome that the time limit
    /// stopped, that limit. `None` for an outcome without a time.
    pub seconds: Option<f64>,
    pub bytes: usize,
    /// When it was kept and when it was found last.
    pub made: u64,
    pub last: u64,
    /// The entry as the listing of the cache has it.
    pub line: String,
}

/// The order of the entries of the cache in a table.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CacheSort {
    /// The ones found most often first.
    Hits,
    /// The ones that took longest to calculate first.
    Longest,
    /// The largest first.
    Size,
    /// The ones kept last first.
    New,
    /// The ones kept first first.
    Old,
    /// The ones found last first.
    Used,
    /// The ones that saved most first: their time, as often as they were
    /// found.
    Saved,
}

/// The options of a view of the cache.
#[derive(Clone, Debug, PartialEq)]
pub struct CacheOptions {
    pub stats: bool,
    pub sort: CacheSort,
    pub most: Option<usize>,
    pub program: Option<Program>,
    pub min: Option<f64>,
    pub tsv: bool,
    pub width: usize,
}

impl CacheOptions {
    pub fn parse(query: &[(String, String)]) -> Result<CacheOptions, String> {
        let mut options = CacheOptions {
            stats: false,
            sort: CacheSort::Hits,
            most: Some(50),
            program: None,
            min: None,
            tsv: false,
            width: 120,
        };
        for (name, value) in query {
            let value = value.trim();
            let one_of = |names: &str| format!("{name}={value:?} is not one of {names}");
            match name.as_str() {
                "stats" => options.stats = yes(name, value)?,
                "sort" => {
                    options.sort = match value {
                        "hits" => CacheSort::Hits,
                        "longest" => CacheSort::Longest,
                        "size" => CacheSort::Size,
                        "new" => CacheSort::New,
                        "old" => CacheSort::Old,
                        "used" => CacheSort::Used,
                        "saved" => CacheSort::Saved,
                        _ => return Err(one_of("hits, longest, size, new, old, used, saved")),
                    };
                }
                "top" | "last" | "n" => {
                    options.most = match value {
                        "all" => None,
                        count => Some(
                            count
                                .parse::<usize>()
                                .ok()
                                .filter(|count| *count > 0)
                                .ok_or_else(|| {
                                    format!("{name}={value:?} is neither a number above 0 nor all")
                                })?,
                        ),
                    };
                }
                "program" | "p" => {
                    options.program = Some(
                        Program::named(value)
                            .filter(|program| *program != Program::None)
                            .ok_or_else(|| one_of("tet, sm"))?,
                    );
                }
                "min" => {
                    options.min = Some(
                        value
                            .trim_end_matches('s')
                            .parse::<f64>()
                            .ok()
                            .filter(|seconds| *seconds >= 0.0)
                            .ok_or_else(|| format!("{name}={value:?} is no number of seconds"))?,
                    );
                }
                "format" => {
                    options.tsv = match value {
                        "tsv" => true,
                        "text" | "" => false,
                        _ => return Err(one_of("text, tsv")),
                    };
                }
                "width" => {
                    options.width = value
                        .parse::<usize>()
                        .map_err(|_| format!("{name}={value:?} is no number of characters"))?;
                }
                _ => {
                    return Err(format!(
                        "{name} is no option of the view of the cache: /views lists them"
                    ))
                }
            }
        }
        Ok(options)
    }
}

/// The seconds that an entry saved: its time, for every time that it was
/// found instead of being calculated again.
fn saved(entry: &Kept) -> f64 {
    entry.seconds.unwrap_or(0.0) * entry.hits as f64
}

/// The entries of the cache as a table, in the order and the number that
/// the options ask for.
pub fn cache_table(kept: &[Kept], running: usize, options: &CacheOptions) -> String {
    let mut shown: Vec<&Kept> = kept
        .iter()
        .filter(|entry| {
            options
                .program
                .is_none_or(|program| entry.program == program)
        })
        .filter(|entry| {
            options
                .min
                .is_none_or(|least| entry.seconds.unwrap_or(0.0) >= least)
        })
        .collect();
    let found = shown.len();
    shown.sort_by(|a, b| {
        let by = match options.sort {
            CacheSort::Hits => b.hits.cmp(&a.hits),
            CacheSort::Longest => b
                .seconds
                .unwrap_or(0.0)
                .total_cmp(&a.seconds.unwrap_or(0.0)),
            CacheSort::Size => b.bytes.cmp(&a.bytes),
            CacheSort::New => b.made.cmp(&a.made),
            CacheSort::Old => a.made.cmp(&b.made),
            CacheSort::Used => b.last.cmp(&a.last),
            CacheSort::Saved => saved(b).total_cmp(&saved(a)),
        };
        by.then_with(|| b.last.cmp(&a.last))
            .then_with(|| a.line.cmp(&b.line))
    });
    if let Some(most) = options.most {
        shown.truncate(most);
    }
    let width = if options.tsv { 0 } else { options.width };
    let cells: Vec<Vec<String>> = shown
        .iter()
        .map(|entry| {
            vec![
                entry.hits.to_string(),
                entry.seconds.map_or("-".to_string(), spent),
                spent(saved(entry)),
                entry.bytes.to_string(),
                stamp(entry.made),
                stamp(entry.last),
                cut(&entry.line, width),
            ]
        })
        .collect();
    let heads = [
        "hits",
        "seconds",
        "saved s",
        "bytes",
        "kept",
        "found last",
        "entry",
    ];
    if options.tsv {
        return table(&heads, &cells, &[], true);
    }
    let order = match options.sort {
        CacheSort::Hits => "the ones found most often first",
        CacheSort::Longest => "the ones that took longest first",
        CacheSort::Size => "the largest first",
        CacheSort::New => "the ones kept last first",
        CacheSort::Old => "the ones kept first first",
        CacheSort::Used => "the ones found last first",
        CacheSort::Saved => "the ones that saved most time first",
    };
    let count = if shown.len() == found {
        format!("{found}")
    } else {
        format!("{} of {found}", shown.len())
    };
    let mut out =
        format!("# {count} kept entries, {order}; {running} calculations run now (/running)\n");
    out.push_str(&table(
        &heads,
        &cells,
        &[true, true, true, true, false, false, false],
        false,
    ));
    out
}

/// The counters of the cache since the server started.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheCounts {
    pub hits: u64,
    pub misses: u64,
    pub waits: u64,
    pub dropped: u64,
    pub bytes: usize,
    pub limit: usize,
}

/// The cache in numbers.
pub fn cache_stats(kept: &[Kept], running: usize, counts: &CacheCounts) -> String {
    let asked = counts.hits + counts.misses + counts.waits;
    let share = |part: u64| match asked {
        0 => "-".to_string(),
        asked => format!("{:.1} %", 100.0 * part as f64 / asked as f64),
    };
    let mut out = format!(
        "the cache keeps {} results in {} of {} bytes; {running} calculations run now\n\
         since the server started, of {asked} requests for a calculation:\n\
         \x20 {:>8}  hits    {:>7}  answered from the cache\n\
         \x20 {:>8}  misses  {:>7}  calculated\n\
         \x20 {:>8}  waits   {:>7}  waited for a calculation that already ran\n\
         {} kept results were dropped for room\n\n",
        kept.len(),
        counts.bytes,
        counts.limit,
        counts.hits,
        share(counts.hits),
        counts.misses,
        share(counts.misses),
        counts.waits,
        share(counts.waits),
        counts.dropped,
    );
    // (not `sum`: of nothing that is a zero with a minus sign)
    let total = |parts: &mut dyn Iterator<Item = f64>| parts.fold(0.0, |sum, part| sum + part);
    let row = |name: &str, entries: Vec<&Kept>| {
        let seconds = total(&mut entries.iter().map(|entry| entry.seconds.unwrap_or(0.0)));
        let longest = entries
            .iter()
            .map(|entry| entry.seconds.unwrap_or(0.0))
            .fold(0.0, f64::max);
        vec![
            name.to_string(),
            entries.len().to_string(),
            entries
                .iter()
                .map(|entry| entry.bytes)
                .sum::<usize>()
                .to_string(),
            entries
                .iter()
                .map(|entry| entry.hits)
                .sum::<u64>()
                .to_string(),
            entries
                .iter()
                .filter(|entry| entry.hits > 0)
                .count()
                .to_string(),
            spent(seconds),
            spent(total(&mut entries.iter().map(|entry| saved(entry)))),
            spent(longest),
        ]
    };
    let of = |program: Program| {
        kept.iter()
            .filter(|entry| entry.program == program)
            .collect()
    };
    let cells = vec![
        row("tet", of(Program::Tet)),
        row("sm", of(Program::Sm)),
        row("all", kept.iter().collect()),
    ];
    out.push_str(&table(
        &[
            "program",
            "kept",
            "bytes",
            "hits",
            "found again",
            "calculated s",
            "saved s",
            "longest s",
        ],
        &cells,
        &[false, true, true, true, true, true, true, true],
        false,
    ));
    out.push_str(
        "\nhits: how often the kept results were found; found again: how many of them\n\
         were found at all; calculated s: the time that the programs ran for what is\n\
         kept; saved s: the time that the hits did not take again (the time of each\n\
         result, as often as it was found). What the time limit stopped is kept too,\n\
         with the limit as its time: it would be stopped again, after as long.\n",
    );
    out
}

/// What the views are and what they take.
pub const HELP: &str = "\
The views of tet-web: what everybody asked for, and from where. Who is
shown them is the setting TET_WEB_VIEWS. masked (the default): everybody;
a request that does not come from this machine itself sees the addresses
of the clients cut short (an IPv4 address without its last byte, an IPv6
address by its first 48 bits, the owner's as 0.0.0.0), a calculation that
still runs without its numbers (who knows them can stop it), and a page of
this site that a request came from without its query. open: everybody, as
this machine sees them. local: this machine alone, never through the proxy.

  /summary      the overview: the last hour, day, week, month; by day; what
                sent the requests, with which programs and systems; the
                clients, the calculations and the other sites that lead
                here, each with its first lines
  /log          the requests, one a line: the last 50
  /log?by=F     the requests in groups with their counts. F is one of
                client, net (an IPv6 address by its first 64 bits), day,
                hour (of the day, UTC), program, func (tet, ate, ssrt,
                pen, plog, proot, lzer, lzinv),
                command, agent (the User-Agent), kind, browser (the
                program that the agent names, without its version), os
                (the system that it names), referer, origin, language,
                status, path, outcome, via, proto
  /users        the same as /log?by=net: the clients with the most
                calculations first, with what each of them is; sort= is
                an order of groups here (sort=ran, sort=requests ...)
  /cache        the kept results, one a line; with an option, a table
                with the uses of each entry: sort=hits (found most often),
                longest (took longest to calculate), saved (time times
                hits), size, new, old, used (found last); top=N (50);
                program=tet|sm; min=SECONDS; format=tsv; width=N
  /cache?stats=1  the cache in numbers: what share of the requests it
                answered, what it saved, by program
  /running      the calculations that run now, their age and what is left
                of their time limit
  /views        this text

Which entries (every view of the journal):
  since=T until=T   a date or a time in UTC (2026-11-29, 2026-11-29T14:00),
                    or how long ago (45s, 90m, 24h, 7d)
  program=P         tet, sm or none (pages, files, what was turned away)
  calcs=1           only what has to do with a calculation
  client=A,B        only these clients: whole addresses (203.0.113.7),
                    beginnings of addresses, which end with a . or a :
                    (203.0.113. 2001:db8:1:), networks as the views show
                    them (2001:db8:1:2::/64), or - (nobody's: an end of a
                    calculation whose request is not known)
  not=A,B           not these clients
  own=0             without this machine and the owner's addresses (the
                    setting TET_WEB_OWN); own=only: only those; own=1: all
                    (the overview leaves them out unless it is told own=1;
                    it takes these options and none of the ones below)
  kind=K            browser, maybe (says it is a browser, sends none of
                    the Sec-Fetch headers of one), bot, ai, tool, none (no
                    User-Agent), old (from the log: not known)
  status=S          200, 404, or a class: 4xx, 5xx
  via=V             hit (from the cache), miss (calculated for this
                    request), wait (calculated for an earlier one), done
                    (no request: the end of a calculation), stop (a
                    request to stop a calculation), none
  outcome=O         ok, refused, timeout, busy, failed, running, rejected,
                    stopped (somebody asked to stop it)
  min=SECONDS       only the calculations that ran at least so long
  text=WORDS        only entries that have the text: in the address, the
                    request, the command, the result, the agent, the referer

How they are shown:
  last=N | top=N    how many rows or groups (rows 50, groups 30, days and
                    hours all); all for all of them
  sort=             rows: time (the last ones), longest (the time of the
                    calculation), slowest (the time of the reply), size.
                    Groups: requests, calcs, tet, sm, errors, ran (the
                    seconds that programs ran), longest, clients, browsers,
                    days, first, last, name
  wide=1            rows with the protocol, the Sec-Fetch headers, the
                    language, the referer, the origin and the agent
  brief=1           groups in fewer columns, as the overview has them:
                    without the first entry, and a client without the
                    whole of its agent
  width=N           the most characters of a long column (120; 0: all)
  format=tsv        the fields between tabs, none of them cut, for programs

The columns of a row: the time (UTC); the client; its kind, with a * for
the owner's own; the status; the seconds the reply took; how the request
came to its calculation (via); the seconds the program ran; the program;
and the command with its result, or the request. A row whose via is DONE
is no request: a calculation ended that nobody waited for any more; it has
the client of the request that had started it, and the time that it ran.

The columns of a group: requests; calcs (requests for calculations); tet
and sm of them; hit, the share of them that the cache answered; errors
(what was asked and gave no result: turned away, refused, failed, stopped
at the time limit); ran s, the seconds that programs ran for what the
group started; longest s; clients (different ones, an IPv6 address by its
first 64 bits) and the browsers among them; the days with a request; the
first and the last entry. A client has, in the place of the clients: its
kind, the program and the system that its agent names, its language, the
first other site that it came from, and its agent.

A referer of this site is its path (/?func=tet...), and (this site) where
sites are named: the others are the sites that lead here.

Examples:
  /log?last=100&own=0
  /log?program=sm&calcs=1&last=20&wide=1
  /log?sort=longest&top=20
  /log?by=day&own=0
  /log?by=command&program=tet&since=7d&top=20
  /log?by=referer&own=0
  /users?own=0&top=20&since=24h
  /users?sort=ran
  /cache?sort=hits&top=20
  /cache?sort=longest&program=tet
  /cache?stats=1
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::journal::{Names, Sender};

    const FIREFOX: &str = "Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0";

    /// A journal of a few days: two people, a crawler, a script, the owner.
    fn journal() -> Vec<Arc<Entry>> {
        let mut names = Names::default();
        let day = 1_794_614_400; // 2026-11-14
        let mut entries: Vec<Entry> = Vec::new();
        let mut add = |time: u64,
                       client: &str,
                       target: &str,
                       status: u16,
                       seconds: f64,
                       note: &str,
                       agent: &str,
                       fetch: &str,
                       referer: &str| {
            let sender = Sender {
                agent: agent.to_string(),
                fetch: fetch.to_string(),
                referer: referer.to_string(),
                language: if fetch.is_empty() {
                    ""
                } else {
                    "en-GB,en;q=0.9"
                }
                .to_string(),
                proto: "HTTP/2.0 tls1.3".to_string(),
                ..Sender::default()
            };
            entries.push(Entry::of_request(
                &mut names, time, client, "GET", target, status, seconds, 100, note, &sender,
            ));
        };
        let browser = "same-origin/navigate/document";
        let forum = "https://tetrationforum.org/showthread.php?tid=1830";
        // A person: the page, then three calculations of tet.
        add(
            day + 100,
            "198.51.100.7",
            "/",
            200,
            0.001,
            "",
            FIREFOX,
            "none/navigate/document",
            forum,
        );
        add(
            day + 110,
            "198.51.100.7",
            "/?format=html&func=tet&base=2&height=0.5",
            200,
            0.6,
            "MISS 0.585s tet 20 2 0.5 = 1.4587818160364217007 0",
            FIREFOX,
            browser,
            "/",
        );
        add(
            day + 120,
            "198.51.100.7",
            "/?format=html&func=ate&base=2&value=65536",
            200,
            1.0,
            "MISS 0.996s tet --ate 20 2 65536 = 4.0000000000000000000 0",
            FIREFOX,
            browser,
            "/",
        );
        add(
            day + 130,
            "198.51.100.7",
            "/?format=html&func=tet&base=2&height=6",
            200,
            0.004,
            "MISS 0.005s tet 20 2 6: integer tower at height 6: exponential overflow",
            FIREFOX,
            browser,
            "",
        );
        // Another person, on IPv6 with two addresses of one network, the next day.
        add(
            day + 86_400 + 50,
            "2001:db8:1:2::10",
            "/?format=html&func=tet&base=2&height=0.5",
            200,
            0.0,
            "HIT 0.585s tet 20 2 0.5 = 1.4587818160364217007 0",
            FIREFOX,
            browser,
            "",
        );
        add(day + 86_400 + 60, "2001:db8:1:2:ffff::1", "/sm?format=html&expr=3%5E%5E%5E2", 200, 0.01,
            "MISS 0.008s symbolic-math '3^^^2' = 1 line(s), 0 file(s), with an error: error: expected a number", FIREFOX, browser, "");
        add(
            day + 86_400 + 70,
            "2001:db8:1:2::10",
            "/?format=html&func=ssrt&value=650&height=-0.47",
            200,
            300.0,
            "MISS tet --ssrt 20 650 -0.47: still running after 5 minutes",
            FIREFOX,
            browser,
            "",
        );
        // A crawler that says what it is, one that does not, and a script.
        add(
            day + 86_400 + 500,
            "203.0.113.9",
            "/robots.txt",
            200,
            0.0,
            "",
            "Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)",
            "",
            "",
        );
        add(day + 86_400 + 600, "203.0.113.50", "/sm?format=html&expr=2%5E%5E0.5", 200, 0.0,
            "HIT 2.552s symbolic-math '2^^0.5' = 1 line(s), 0 file(s): 1.4587818160364217", 
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36", "", "");
        add(
            day + 86_400 + 700,
            "192.0.2.77",
            "/?func=ate&base=2&value=65536&format=text",
            200,
            0.0,
            "HIT 0.996s tet --ate 20 2 65536 = 4.0000000000000000000 0",
            "curl/8.11.0",
            "",
            "",
        );
        add(
            day + 86_400 + 710,
            "192.0.2.77",
            "/?func=exp",
            400,
            0.0,
            "rejected: func is tet, ate, slog, sroot or ssrt, not \"exp\"",
            "curl/8.11.0",
            "",
            "",
        );
        // The owner, from home and on the machine itself.
        add(
            day + 86_400 + 800,
            "192.0.2.200",
            "/stats",
            200,
            0.0,
            "",
            FIREFOX,
            browser,
            "",
        );
        add(
            day + 86_400 + 900,
            "127.0.0.1",
            "/status",
            200,
            0.0,
            "",
            "fetch libfetch/2.0",
            "",
            "",
        );
        // The end of the calculation that nobody waited for, six hours on.
        let starter = entries
            .iter()
            .find(|entry| entry.command == "tet --ssrt 20 650 -0.47")
            .cloned();
        entries.push(Entry::of_end(
            &mut names,
            day + 86_400 + 70 + 21_300,
            starter.as_ref(),
            "tet --ssrt 20 650 -0.47",
            504,
            21_600.008,
            ": no result within 6 hours, the limit of this server",
        ));
        // And a line from a log of before: nothing is known of its sender.
        entries.push(
            Entry::of_log_line(
                &mut names,
                "2026-11-13T10:00:00Z 198.51.100.200 GET /?func=tet&base=3&height=2 -> 200 0.004s \
                 MISS 0.004s tet 20 3 2 = 27.000000000000000000 0",
            )
            .unwrap(),
        );
        entries.sort_by_key(|entry| entry.time);
        entries.into_iter().map(Arc::new).collect()
    }

    fn options_of(view: View, query: &str) -> Options {
        let query = crate::http::parse_query(query).unwrap();
        Options::parse(&query, 1_794_614_400 + 2 * 86_400, view).unwrap()
    }

    fn options(query: &str) -> Options {
        options_of(View::Log, query)
    }

    /// The view of the clients, as `/users` has it.
    fn users(entries: &[Arc<Entry>], query: &str, own: &[String]) -> String {
        shown(entries, &options_of(View::Users, query), own)
    }

    fn own() -> Vec<String> {
        vec!["192.0.2.200".to_string()]
    }

    #[test]
    fn what_everybody_is_shown_has_no_whole_address_and_no_numbers_of_what_runs() {
        for (client, shown) in [
            ("203.0.113.77", "203.0.113.0"),
            ("::ffff:203.0.113.77", "203.0.113.0"),
            ("2001:db8:1:2:ffff::1", "2001:db8:1::"),
            ("127.0.0.1", "127.0.0.1"),
            ("::1", "::1"),
            ("-", "-"),
        ] {
            assert_eq!(masked(client), shown, "{client}");
        }
        for (command, shown) in [
            ("tet 20 2 0.5", "tet 20 ..."),
            ("tet --ssrt 20 650 -0.47", "tet --ssrt 20 ..."),
            ("tet --lzer 20 1 2 e", "tet --lzer 20 ..."),
            ("symbolic-math '2^^0.5'", "symbolic-math ..."),
        ] {
            assert_eq!(veiled(command), shown, "{command}");
        }
        let mut journal = journal();
        // (the page of the calculation that runs asked for a file)
        let mut file = Entry::clone(&journal[0]);
        file.referer = "/?format=html&func=ssrt&value=650&height=-0.47".into();
        journal.push(Arc::new(file));
        let running = HashSet::from(["tet --ssrt 20 650 -0.47".to_string()]);
        let (shown, owners) = public(&journal, &own(), &running);
        assert_eq!(owners, [OWNER]);
        assert_eq!(shown.len(), journal.len());
        let all = super::shown(
            &shown,
            &options("last=all&wide=1&own=1&format=tsv"),
            &owners,
        );
        // No whole address but that of the machine itself; the owner is
        // still the owner.
        for whole in ["198.51.100.7", "2001:db8:1:2", "192.0.2.200", "192.0.2.77"] {
            assert!(!all.contains(whole), "{whole}: {all}");
        }
        for cut in ["\t198.51.100.0\t", "\t2001:db8:1::\t", "\t127.0.0.1\t"] {
            assert!(all.contains(cut), "{cut}: {all}");
        }
        assert!(all.contains("\t0.0.0.0\tbrowser\t1\tGET\t200\t"), "{all}");
        // What runs is there without its numbers, in every field; what
        // has ended is whole.
        assert!(!all.contains("650") && !all.contains("-0.47"), "{all}");
        assert!(
            all.contains("\t/?...\ttet --ssrt 20 ...\tstill running after 5 minutes\t"),
            "{all}"
        );
        assert!(
            all.contains("\t\ttet --ssrt 20 ...\tno result within 6 hours"),
            "{all}"
        );
        assert!(all.contains("\t?\t/?...\t"), "{all}");
        assert!(
            all.contains("\ttet 20 2 0.5\t1.4587818160364217007 0\t"),
            "{all}"
        );
        assert!(all.contains("\thttps://tetrationforum.org/showthread.php?tid=1830\t"));
        // Nothing runs: only the addresses and the pages of this site differ.
        let (idle, _) = public(&journal, &own(), &HashSet::new());
        let idle = super::shown(&idle, &options("last=all&own=1&format=tsv"), &owners);
        assert!(idle.contains("\ttet --ssrt 20 650 -0.47\t"), "{idle}");
        assert!(!idle.contains("&value=650&height=-0.47\t\t"), "{idle}");
    }

    #[test]
    fn the_agent_tells_the_kind_of_a_sender() {
        let fetch = "same-origin/navigate/document";
        for (agent, fetch, expected) in [
            (FIREFOX, fetch, Kind::Browser),
            (FIREFOX, "", Kind::Maybe),
            ("Links (2.29; FreeBSD 15.1-RELEASE amd64; LLVM/Clang 19.1; text)", "", Kind::Browser),
            ("Lynx/2.9.2 libwww-FM/2.14 SSL-MM/1.4.1", "", Kind::Browser),
            ("Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)", "", Kind::Bot),
            ("facebookexternalhit/1.1 (+http://www.facebook.com/externalhit_uatext.php)", "", Kind::Bot),
            ("Mozilla/5.0 (compatible; CensysInspect/1.1; +https://about.censys.io/)", "", Kind::Bot),
            ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)", "", Kind::Ai),
            ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko); compatible; ChatGPT-User/1.0; +https://openai.com/bot", "", Kind::Ai),
            ("Mozilla/5.0 (compatible; ClaudeBot/1.0; +claudebot@anthropic.com)", "", Kind::Ai),
            ("Mozilla/5.0 (Linux; Android 5.0) AppleWebKit/537.36 (compatible; Bytespider; spider-feedback@bytedance.com)", "", Kind::Ai),
            ("curl/8.11.0", "", Kind::Tool),
            ("python-requests/2.32.3", "", Kind::Tool),
            ("Go-http-client/2.0", "", Kind::Tool),
            ("fetch libfetch/2.0", "", Kind::Tool),
            ("something of my own", "", Kind::Tool),
            ("", "", Kind::None),
            (UNKNOWN, "", Kind::Old),
        ] {
            assert_eq!(kind(agent, fetch), expected, "{agent}");
        }
        for found in Kind::ALL {
            assert_eq!(Kind::named(found.name()), Some(found));
        }
        assert_eq!(Kind::named("person"), None);
    }

    #[test]
    fn the_agent_names_a_program_and_a_system() {
        for (agent, program, runs_on) in [
            (FIREFOX, "Firefox", "FreeBSD"),
            ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36", "Chrome", "Windows"),
            ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36 Edg/131.0.0.0", "Edge", "Windows"),
            ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/117.0.0.0 Safari/537.36 OPR/103.0.0.0", "Opera", "Windows"),
            ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Safari/605.1.15", "Safari", "macOS"),
            ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/18.1 Mobile/15E148 Safari/604.1", "Safari", "iOS"),
            ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) CriOS/131.0 Mobile/15E148 Safari/604.1", "Chrome", "iOS"),
            ("Mozilla/5.0 (Linux; Android 14; SM-S911B) AppleWebKit/537.36 (KHTML, like Gecko) SamsungBrowser/26.0 Chrome/122.0.0.0 Mobile Safari/537.36", "Samsung Internet", "Android"),
            ("Mozilla/5.0 (Linux; Android 10; K) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Mobile Safari/537.36", "Chrome", "Android"),
            ("Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0", "Firefox", "Linux"),
            ("Mozilla/5.0 (X11; CrOS x86_64 14541.0.0) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36", "Chrome", "ChromeOS"),
            ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) HeadlessChrome/131.0.0.0 Safari/537.36", "HeadlessChrome", "Linux"),
            ("Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)", "Googlebot", "-"),
            ("Mozilla/5.0 AppleWebKit/537.36 (KHTML, like Gecko; compatible; GPTBot/1.2; +https://openai.com/gptbot)", "GPTBot", "-"),
            ("Mozilla/5.0 (Linux; Android 5.0) AppleWebKit/537.36 (compatible; Bytespider; spider-feedback@bytedance.com)", "Bytespider", "Android"),
            ("Mozilla/5.0 (compatible; MSIE 9.0; Windows NT 6.1; Trident/5.0)", "MSIE", "Windows"),
            ("Mozilla/5.0", "Mozilla", "-"),
            ("curl/8.11.0", "curl", "-"),
            ("python-requests/2.32.3", "python-requests", "-"),
            ("Go-http-client/2.0", "Go-http-client", "-"),
            ("fetch libfetch/2.0", "fetch", "-"),
            ("Lynx/2.9.2 libwww-FM/2.14 SSL-MM/1.4.1", "Lynx", "-"),
            ("Links (2.29; FreeBSD 15.1-RELEASE amd64; LLVM/Clang 19.1; text)", "Links", "FreeBSD"),
            ("/odd", "(odd)", "-"),
            ("", "(none)", "-"),
            (UNKNOWN, "(not known)", "(not known)"),
        ] {
            assert_eq!((product(agent), system(agent)), (program.to_string(), runs_on.to_string()), "{agent}");
        }
    }

    #[test]
    fn a_client_is_its_network_and_the_owner_is_known() {
        assert_eq!(network("198.51.100.7"), "198.51.100.7");
        assert_eq!(network("2001:db8:1:2:ffff::1"), "2001:db8:1:2::/64");
        assert_eq!(network("2001:db8:1:2::10"), "2001:db8:1:2::/64");
        assert_eq!(network("::ffff:192.0.2.7"), "192.0.2.7");
        assert_eq!(network("-"), "-");
        let own = vec!["203.0.113.".to_string(), "2001:db8:9:".to_string()];
        for (client, expected) in [
            ("127.0.0.1", true),
            ("::1", true),
            ("::ffff:127.0.0.1", true),
            ("203.0.113.80", true),
            ("198.51.100.80", false),
            ("2001:db8:9:1::5", true),
            ("2001:db8:8:1::5", false),
            ("-", false),
        ] {
            assert_eq!(is_own(client, &own), expected, "{client}");
        }
        assert!(!is_own("203.0.113.80", &[]));
        // A whole address is that address alone, however it is written; a
        // beginning ends with a . or a :, and a network says its bits.
        for (client, named, expected) in [
            ("203.0.113.7", "203.0.113.7", true),
            ("203.0.113.70", "203.0.113.7", false),
            ("203.0.113.77", "203.0.113.7", false),
            ("::ffff:203.0.113.7", "203.0.113.7", true),
            ("2001:db8::7", "2001:db8:0:0:0:0:0:7", true),
            ("2001:DB8::7", "2001:db8::7", true),
            ("2001:db8::70", "2001:db8::7", false),
            ("203.0.113.70", "203.0.113.", true),
            ("203.0.1130.7", "203.0.113.", false),
            ("2001:db8:1:2::5", "2001:db8:1:", true),
            ("2001:db8:10:2::5", "2001:db8:1:", false),
            ("2001:db8:1:2:ffff::1", "2001:db8:1:2::/64", true),
            ("2001:db8:1:3::1", "2001:db8:1:2::/64", false),
            ("2001:db8:1:3::1", "2001:db8:1:2::/63", true),
            ("203.0.113.200", "203.0.113.0/24", true),
            ("198.51.100.1", "203.0.113.0/24", false),
            ("203.0.113.129", "203.0.113.128/25", true),
            ("203.0.113.127", "203.0.113.128/25", false),
            ("203.0.113.7", "203.0.113.7/32", true),
            ("203.0.113.8", "203.0.113.7/32", false),
            ("8.8.8.8", "0.0.0.0/0", true),
            ("2001:db8::1", "::/0", true),
            // (an address of one kind is in no network of the other)
            ("2001:db8::1", "0.0.0.0/0", false),
            ("8.8.8.8", "::/0", false),
            ("-", "-", true),
            ("-", "203.0.113.", false),
            ("żółw", "203.0.113.", false),
            ("?", "0.0.0.0/0", false),
        ] {
            assert_eq!(is_at(client, named), expected, "{client} at {named}");
        }
        for (text, expected) in [
            ("203.0.113.7", Some("203.0.113.7")),
            (" 2001:DB8:1: ", Some("2001:db8:1:")),
            ("203.0.113.", Some("203.0.113.")),
            ("2001:db8:1:2::/64", Some("2001:db8:1:2::/64")),
            ("203.0.113.0/24", Some("203.0.113.0/24")),
            ("::1", Some("::1")),
            ("203.0.113", None),
            ("2001:db8", None),
            ("203.0.113.0/33", None),
            ("2001:db8::/129", None),
            ("203.0.113.0/", None),
            ("203.0.113.0/+8", None),
            ("203.0.113./24", None),
            ("home.", None),
            ("example.org", None),
            (".", None),
            ("", None),
            ("*", None),
        ] {
            assert_eq!(pattern(text).ok().as_deref(), expected, "{text:?}");
        }
    }

    #[test]
    fn the_options_are_those_of_their_view() {
        let journal = journal();
        // The clients are groups: an order is one of groups there.
        let most = users(&journal, "sort=ran&top=1&own=0", &own());
        assert!(
            most.starts_with("# 1 of 6 groups by net of 13 entries, ")
                && most
                    .lines()
                    .nth(2)
                    .unwrap()
                    .starts_with("2001:db8:1:2::/64  "),
            "{most}"
        );
        let asked = users(&journal, "sort=requests&top=1&own=0", &own());
        assert!(
            asked.lines().nth(2).unwrap().starts_with("198.51.100.7  "),
            "{asked}"
        );
        assert_eq!(
            options_of(View::Users, "sort=longest").groups,
            Some(GroupSort::Longest)
        );
        assert_eq!(
            (
                options_of(View::Users, "").by,
                options_of(View::Users, "by=day").by
            ),
            (Some(Field::Net), Some(Field::Day))
        );
        let now = 1_794_614_400 + 2 * 86_400;
        let refused = |view: View, query: &str| {
            Options::parse(&crate::http::parse_query(query).unwrap(), now, view).unwrap_err()
        };
        assert_eq!(
            refused(View::Users, "sort=slowest"),
            "sort=\"slowest\" is not one of requests, calcs, tet, sm, errors, ran, seconds, \
             longest, clients, browsers, days, first, last, name"
        );
        // The rows take the orders of rows, as before.
        assert_eq!(options("sort=longest").rows, RowSort::Longest);
        assert!(refused(View::Log, "sort=ran").starts_with("sort=\"ran\" is not one of time, "));
        // The overview takes what says which entries, and nothing else.
        let selected = options_of(
            View::Summary,
            "since=7d&program=tet&own=1&kind=browser&client=198.51.",
        );
        assert_eq!(
            (selected.program, selected.own, selected.kind),
            (Some(Program::Tet), Some(Own::With), Some(Kind::Browser))
        );
        for name in [
            "by=day",
            "sort=ran",
            "last=5",
            "top=5",
            "n=5",
            "wide=1",
            "brief=1",
            "format=tsv",
            "width=80",
        ] {
            assert_eq!(
                refused(View::Summary, name),
                format!(
                    "{} is no option of the overview, which has its tables as they are: it takes \
                     the options that say which entries (/views lists them)",
                    name.split('=').next().unwrap()
                ),
                "{name}"
            );
        }
    }

    #[test]
    fn the_options_of_a_view_are_read_and_what_is_none_is_said() {
        let now = 1_794_614_400 + 2 * 86_400;
        let read = options(
            "last=20&since=24h&until=2026-11-16&program=sm&client=198.51.,2001:DB8:&not=192.0.2.77&\
             own=0&status=4xx&via=miss&outcome=refused&kind=browser&text=Tower%20AT&calcs=1&min=0.5&\
             wide=1&brief=1&format=tsv&width=80&sort=longest",
        );
        assert_eq!(
            read,
            Options {
                most: Some(20),
                asked: true,
                since: Some(now - 86_400),
                until: Some(1_794_787_200),
                program: Some(Program::Sm),
                clients: vec!["198.51.".into(), "2001:db8:".into()],
                not: vec!["192.0.2.77".into()],
                own: Some(Own::Without),
                status: Some("4".into()),
                via: Some(Via::Miss),
                outcome: Some(Ended::Refused),
                kind: Some(Kind::Browser),
                text: Some("tower at".into()),
                calcs: true,
                min: Some(0.5),
                by: None,
                rows: RowSort::Longest,
                groups: None,
                wide: true,
                brief: true,
                tsv: true,
                width: 80,
            }
        );
        let grouped = options("by=client&sort=ran&top=all&own=only");
        assert_eq!(
            (
                grouped.by,
                grouped.groups,
                grouped.most,
                grouped.asked,
                grouped.own
            ),
            (
                Some(Field::Client),
                Some(GroupSort::Ran),
                None,
                true,
                Some(Own::Only)
            )
        );
        assert_eq!(options(""), Options::default());
        for (query, reason) in [
            ("first=3", "first is no option of a view: /views lists them"),
            ("client=198.51", "client has \"198.51\" is no address (203.0.113.7), no beginning of addresses, which ends with a . or a : (203.0.113. or 2001:db8:1:), and no network (2001:db8:1:2::/64)"),
            ("not=home", "not has \"home\" is no address "),
            ("last=0", "last=\"0\" is neither a number above 0 nor all"),
            ("since=yesterday", "since=\"yesterday\" is no moment: a date or a time as 2026-11-29 or 2026-11-29T14:00 (UTC), or how long ago as 90m, 24h, 7d"),
            ("until=7", "until=\"7\" is no moment: "),
            ("program=maple", "program=\"maple\" is not one of tet, sm, none"),
            ("own=maybe", "own=\"maybe\" is not one of 1, 0, only"),
            ("status=ok", "status=\"ok\" is no status: 200, 404, or a class as 4xx, 5xx"),
            ("via=luck", "via=\"luck\" is not one of hit, miss, wait, done, stop, none"),
            ("outcome=fine", "outcome=\"fine\" is not one of ok, refused, timeout, busy, failed, running, rejected, stopped, none"),
            ("kind=person", "kind=\"person\" is not one of browser, maybe, bot, ai, tool, none, old"),
            ("by=weekday", "by=\"weekday\" is not one of client, net, day, hour, program, func, command, agent, kind, browser, os, referer, origin, language, status, path, outcome, via, proto"),
            ("sort=calcs", "sort=\"calcs\" is not one of time, longest, slowest, size"),
            ("by=day&sort=slowest", "sort=\"slowest\" is not one of requests, calcs, tet, sm, errors, ran, seconds, longest, clients, browsers, days, first, last, name"),
            ("format=json", "format=\"json\" is not one of text, tsv"),
            ("min=long", "min=\"long\" is no number of seconds"),
            ("wide=2", "wide=\"2\" is neither 1 nor 0"),
            ("width=wide", "width=\"wide\" is no number of characters"),
        ] {
            let parsed = crate::http::parse_query(query).unwrap();
            let refused = Options::parse(&parsed, now, View::Log).unwrap_err();
            assert!(refused.starts_with(reason), "{query}: {refused}");
        }
    }

    #[test]
    fn the_rows_of_a_view_are_the_last_requests_or_the_most_of_something() {
        let journal = journal();
        // All of them: the owner's own are marked, and the end of a
        // calculation that nobody waited for is a row of its client.
        assert_eq!(
            shown(&journal, &options("width=60"), &own()),
            r#"# 15 entries, the last by time, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
time                  client                kind       st     took  via     ran  prog  what
2026-11-13T10:00:00Z  198.51.100.200        old       200    0.004  MISS  0.004  tet   tet 20 3 2 = 27.000000000000000000 0
2026-11-14T00:01:40Z  198.51.100.7          browser   200    0.001  -         -  -     GET /
2026-11-14T00:01:50Z  198.51.100.7          browser   200    0.600  MISS  0.585  tet   tet 20 2 0.5 = 1.4587818160364217007 0
2026-11-14T00:02:00Z  198.51.100.7          browser   200    1.000  MISS  0.996  tet   tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-14T00:02:10Z  198.51.100.7          browser   200    0.004  MISS  0.005  tet   tet 20 2 6: integer tower at height 6: exponential overflow
2026-11-15T00:00:50Z  2001:db8:1:2::10      browser   200    0.000  HIT   0.585  tet   tet 20 2 0.5 = 1.4587818160364217007 0
2026-11-15T00:01:00Z  2001:db8:1:2:ffff::1  browser   200    0.010  MISS  0.008  sm    symbolic-math '3^^^2' = 1 line(s), 0 file(s), with an error…
2026-11-15T00:01:10Z  2001:db8:1:2::10      browser   200  300.000  MISS      -  tet   tet --ssrt 20 650 -0.47: still running after 5 minutes
2026-11-15T00:08:20Z  203.0.113.9           bot       200    0.000  -         -  -     GET /robots.txt
2026-11-15T00:10:00Z  203.0.113.50          maybe     200    0.000  HIT   2.552  sm    symbolic-math '2^^0.5' = 1 line(s), 0 file(s): 1.4587818160…
2026-11-15T00:11:40Z  192.0.2.77            tool      200    0.000  HIT   0.996  tet   tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-15T00:11:50Z  192.0.2.77            tool      400    0.000  -         -  -     GET /?func=exp rejected: func is tet, ate, slog, sroot or s…
2026-11-15T00:13:20Z  192.0.2.200           browser*  200    0.000  -         -  -     GET /stats
2026-11-15T00:15:00Z  127.0.0.1             tool*     200    0.000  -         -  -     GET /status
2026-11-15T05:56:10Z  2001:db8:1:2::10      browser   504    21600  DONE  21600  tet   tet --ssrt 20 650 -0.47: no result within 6 hours, the limi…
"#
        );
        let others = shown(&journal, &options("own=0"), &own());
        assert!(others.starts_with("# 13 entries, ") && !others.contains("192.0.2.200"));
        let mine = shown(&journal, &options("own=only"), &own());
        assert!(mine.starts_with("# 2 entries, "), "{mine}");
        // The last ones of a selection.
        assert_eq!(
            shown(&journal, &options("last=2&program=tet&calcs=1"), &own()),
            r#"# 2 of 8 entries, the last by time, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
time                  client            kind      st   took  via     ran  prog  what
2026-11-15T00:11:40Z  192.0.2.77        tool     200  0.000  HIT   0.996  tet   tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-15T05:56:10Z  2001:db8:1:2::10  browser  504  21600  DONE  21600  tet   tet --ssrt 20 650 -0.47: no result within 6 hours, the limit of this server
"#
        );
        // The longest: what ran, the longest first; a result of the cache
        // ran for nobody.
        let longest = shown(&journal, &options("sort=longest&top=3"), &own());
        let lines: Vec<&str> = longest.lines().collect();
        assert!(lines[0].starts_with("# 3 of 15 entries, the calculations that ran longest, "));
        assert!(
            lines[2].contains("  DONE  21600  tet   tet --ssrt 20 650 -0.47: no result"),
            "{longest}"
        );
        assert!(
            lines[3].contains("  MISS  0.996  tet   tet --ate 20 2 65536 = 4.0"),
            "{longest}"
        );
        assert!(
            lines[4].contains("  MISS  0.585  tet   tet 20 2 0.5 = "),
            "{longest}"
        );
        assert_eq!(lines.len(), 5);
        // The slowest reply: the end of a calculation is none.
        assert_eq!(
            shown(&journal, &options("sort=slowest&top=1&calcs=1"), &own()),
            r#"# 1 of 10 entries, the replies that took longest, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
time                  client            kind      st     took  via   ran  prog  what
2026-11-15T00:01:10Z  2001:db8:1:2::10  browser  200  300.000  MISS    -  tet   tet --ssrt 20 650 -0.47: still running after 5 minutes
"#
        );
        let largest = shown(&journal, &options("sort=size&top=2"), &own());
        assert!(largest.starts_with("# 2 of 15 entries, the largest replies, "));
        // A selection.
        let search = shown(&journal, &options("text=TOWER"), &own());
        assert!(search.starts_with("# 1 entries, ") && search.contains("height 6"));
        for (query, count) in [
            ("kind=bot", 1),
            ("kind=maybe", 1),
            ("kind=tool", 3),
            ("kind=old", 1),
            // (the end of a calculation is of the kind of its request)
            ("kind=browser", 9),
            ("outcome=refused", 2),
            ("outcome=timeout", 1),
            ("outcome=rejected", 1),
            ("outcome=running", 1),
            ("via=hit", 3),
            ("via=miss", 6),
            ("via=done", 1),
            ("via=none", 5),
            ("status=4xx", 1),
            ("status=504", 1),
            ("program=sm", 2),
            ("program=none", 5),
            ("client=2001:db8:1:2:", 4),
            ("client=2001:db8:1:2::/64", 4),
            ("client=2001:db8:1:2::10", 3),
            // (a whole address is that address alone)
            ("client=198.51.100.2", 0),
            ("client=198.51.100.200,198.51.100.7", 5),
            ("client=198.51.100.0/24", 5),
            ("not=0.0.0.0/0", 4),
            ("not=198.51.,2001:", 6),
            ("since=2026-11-15", 10),
            ("until=2026-11-15", 5),
            ("since=2026-11-14&until=2026-11-15", 4),
            ("since=24h", 10),
            ("min=0.9", 2),
            // (the requests for calculations, and the end of one)
            ("calcs=1", 10),
            ("calcs=1&own=only", 0),
        ] {
            let found = shown(&journal, &options(query), &own());
            assert!(
                found.starts_with(&format!("# {count} entries, ")),
                "{query}: {found}"
            );
        }
        assert_eq!(
            shown(&journal, &options("client=10.0."), &own()),
            "# 0 entries, the last by time\ntime  client  kind  st  took  via  ran  prog  what\n"
        );
    }

    #[test]
    fn the_wide_rows_and_the_fields_between_tabs_have_what_the_sender_said() {
        let journal = journal();
        assert_eq!(
            shown(
                &journal,
                &options("wide=1&client=198.51.100.7&last=2"),
                &own(),
            ),
            r#"# 2 of 4 entries, the last by time, from 2026-11-14T00:01:40Z to 2026-11-14T00:02:10Z
time                  client        kind      st   took  via     ran  prog  bytes  proto            fetch                          language        referer  origin  agent                                                                    what
2026-11-14T00:02:00Z  198.51.100.7  browser  200  1.000  MISS  0.996  tet     100  HTTP/2.0 tls1.3  same-origin/navigate/document  en-GB,en;q=0.9  /        -       Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0  tet --ate 20 2 65536 = 4.0000000000000000000 0
2026-11-14T00:02:10Z  198.51.100.7  browser  200  0.004  MISS  0.005  tet     100  HTTP/2.0 tls1.3  same-origin/navigate/document  en-GB,en;q=0.9  -        -       Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0  tet 20 2 6: integer tower at height 6: exponential overflow
"#
        );
        // Between tabs: every field, none of them cut; the end of a
        // calculation has what the request that started it said.
        assert_eq!(
            shown(
                &journal,
                &options("format=tsv&client=2001:db8:1:2::10&last=2&calcs=1"),
                &own(),
            ),
            "time\tclient\tkind\town\tmethod\tstatus\ttook\tbytes\tvia\tprogram\toutcome\tran\ttarget\tcommand\tresult\tagent\treferer\torigin\tlanguage\tfetch\tproto\tnet\n2026-11-15T00:01:10Z\t2001:db8:1:2::10\tbrowser\t0\tGET\t200\t300.000\t100\tMISS\ttet\trunning\t-\t/?format=html&func=ssrt&value=650&height=-0.47\ttet --ssrt 20 650 -0.47\tstill running after 5 minutes\tMozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0\t\t\ten-GB,en;q=0.9\tsame-origin/navigate/document\tHTTP/2.0 tls1.3\t2001:db8:1:2::/64\n2026-11-15T05:56:10Z\t2001:db8:1:2::10\tbrowser\t0\tDONE\t504\t21600.008\t0\tDONE\ttet\ttimeout\t21600.008\t\ttet --ssrt 20 650 -0.47\tno result within 6 hours, the limit of this server\tMozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0\t\t\ten-GB,en;q=0.9\tsame-origin/navigate/document\tHTTP/2.0 tls1.3\t2001:db8:1:2::/64\n"
        );
    }

    #[test]
    fn what_a_client_sent_is_no_command_to_the_terminal_that_shows_it() {
        let mut names = Names::default();
        let sender = Sender {
            agent: "evil\u{1b}[2J\u{7}agent".to_string(),
            ..Sender::default()
        };
        let mut entry = Entry::of_request(
            &mut names,
            5,
            "192.0.2.1",
            "GET",
            "/",
            200,
            0.0,
            1,
            "",
            &sender,
        );
        entry.result = "a\u{1b}]0;title\u{7}b\r\nc".to_string();
        let journal = vec![Arc::new(entry)];
        for query in [
            "wide=1",
            "format=tsv",
            "by=agent",
            "by=agent&format=tsv",
            "by=client",
        ] {
            let text = shown(&journal, &options(query), &[]);
            assert!(
                !text.contains(|c: char| c.is_control() && c != '\n' && c != '\t'),
                "{query}: {text:?}"
            );
            assert!(text.contains("evil [2J agent"), "{query}: {text:?}");
        }
    }

    #[test]
    fn the_groups_of_a_view_have_their_counts() {
        let journal = journal();
        // The clients: the one with the most calculations first. The end
        // of a calculation is no request of its client, but it is the time
        // that a program ran for it, and an error when it gave no result.
        assert_eq!(
            users(&journal, "own=0", &own()),
            r#"# 6 groups by net of 13 entries, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
client             requests  calcs  tet  sm   hit  errors  ran s  longest s  days  first                 last                  kind     browser    os       lang   from                        agent
198.51.100.7              4      3    3   0    0%       1  1.586      0.996     1  2026-11-14T00:01:40Z  2026-11-14T00:02:10Z  browser  Firefox    FreeBSD  en-gb  https://tetrationforum.org  Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0
2001:db8:1:2::/64         3      3    2   1   33%       2  21600      21600     1  2026-11-15T00:00:50Z  2026-11-15T05:56:10Z  browser  Firefox    FreeBSD  en-gb  -                           Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0
192.0.2.77                2      1    1   0  100%       1  0.000      0.000     1  2026-11-15T00:11:40Z  2026-11-15T00:11:50Z  tool     curl       -        -      -                           curl/8.11.0
198.51.100.200            1      1    1   0    0%       0  0.004      0.004     1  2026-11-13T10:00:00Z  2026-11-13T10:00:00Z  old      -          -        -      -                           -
203.0.113.50              1      1    0   1  100%       0  0.000      0.000     1  2026-11-15T00:10:00Z  2026-11-15T00:10:00Z  maybe    Chrome     Windows  -      -                           Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36
203.0.113.9               1      0    0   0     -       0  0.000      0.000     1  2026-11-15T00:08:20Z  2026-11-15T00:08:20Z  bot      Googlebot  -        -      -                           Mozilla/5.0 (compatible; Googlebot/2.1; +http://www.google.com/bot.html)
"#
        );
        // A client that came with a browser and with a script is a person:
        // the kind that says most stands, whichever came last.
        let mut names = Names::default();
        let mut mixed = |agents: [&str; 3]| -> String {
            let entries: Vec<Arc<Entry>> = agents
                .iter()
                .enumerate()
                .map(|(at, agent)| {
                    let sender = Sender {
                        agent: agent.to_string(),
                        fetch: "none/navigate/document".to_string(),
                        ..Sender::default()
                    };
                    Arc::new(Entry::of_request(
                        &mut names,
                        5 + at as u64,
                        "192.0.2.1",
                        "GET",
                        "/",
                        200,
                        0.0,
                        1,
                        "",
                        &sender,
                    ))
                })
                .collect();
            let text = shown(&entries, &options("by=client&format=tsv"), &[]);
            let row: Vec<&str> = text.lines().nth(1).unwrap().split('\t').collect();
            format!("{} {}", row[12], row[row.len() - 1])
        };
        assert_eq!(
            mixed(["curl/8.11.0", FIREFOX, "curl/8.11.0"]),
            format!("browser {FIREFOX}")
        );
        assert_eq!(
            mixed([FIREFOX, "curl/8.11.0", "Wget/1.25"]),
            format!("browser {FIREFOX}")
        );
        assert_eq!(mixed(["", "curl/8.11.0", "Wget/1.25"]), "tool Wget/1.25");
        // By network the two addresses of one are one client.
        let nets = shown(
            &journal,
            &options("by=net&own=0&top=1&sort=requests"),
            &own(),
        );
        let lines: Vec<&str> = nets.lines().collect();
        assert!(
            lines[0].starts_with("# 1 of 6 groups by net of 13 entries, "),
            "{nets}"
        );
        assert!(
            lines[2].starts_with("198.51.100.7         4      3  "),
            "{nets}"
        );
        let nets = shown(&journal, &options("by=net&own=0&sort=ran&top=1"), &own());
        assert!(
            nets.lines().nth(2).unwrap().starts_with(
                "2001:db8:1:2::/64         3      3    2   1  33%       2  21600      21600     1  "
            ),
            "{nets}"
        );
        // By day, in the order of the days, all of them.
        assert_eq!(
            shown(&journal, &options("by=day"), &own()),
            r#"# 3 groups by day of 15 entries, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
day         requests  calcs  tet  sm  hit  errors  ran s  longest s  clients  browsers  first                 last
2026-11-13         1      1    1   0   0%       0  0.004      0.004        1         0  2026-11-13T10:00:00Z  2026-11-13T10:00:00Z
2026-11-14         4      3    3   0   0%       1  1.586      0.996        1         1  2026-11-14T00:01:40Z  2026-11-14T00:02:10Z
2026-11-15         9      5    3   2  60%       3  21600      21600        6         2  2026-11-15T00:00:50Z  2026-11-15T05:56:10Z
"#
        );
        // By what sent them.
        assert_eq!(
            shown(&journal, &options("by=kind&own=0"), &own()),
            r#"# 5 groups by kind of 13 entries, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
kind     requests  calcs  tet  sm   hit  errors  ran s  longest s  clients  browsers  days  first                 last
browser         7      6    5   1   17%       3  21602      21600        2         2     2  2026-11-14T00:01:40Z  2026-11-15T05:56:10Z
tool            2      1    1   0  100%       1  0.000      0.000        1         0     1  2026-11-15T00:11:40Z  2026-11-15T00:11:50Z
bot             1      0    0   0     -       0  0.000      0.000        1         0     1  2026-11-15T00:08:20Z  2026-11-15T00:08:20Z
maybe           1      1    0   1  100%       0  0.000      0.000        1         0     1  2026-11-15T00:10:00Z  2026-11-15T00:10:00Z
old             1      1    1   0    0%       0  0.004      0.004        1         0     1  2026-11-13T10:00:00Z  2026-11-13T10:00:00Z
"#
        );
        // By command: what was asked most; the long name stands last.
        assert_eq!(
            shown(&journal, &options("by=command&calcs=1&top=2"), &own()),
            r#"# 2 of 7 groups by command of 10 entries, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
requests  calcs  tet  sm  hit  errors  ran s  longest s  clients  browsers  days  first                 last                  command
       2      2    2   0  50%       0  0.996      0.996        2         1     2  2026-11-14T00:02:00Z  2026-11-15T00:11:40Z  tet --ate 20 2 65536
       2      2    2   0  50%       0  0.585      0.585        2         2     2  2026-11-14T00:01:50Z  2026-11-15T00:00:50Z  tet 20 2 0.5
"#
        );
        // How the requests came to their calculations: the end of one is
        // no request, and nobody's.
        assert_eq!(
            shown(&journal, &options("by=via"), &own()),
            r#"# 4 groups by via of 15 entries, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
via   requests  calcs  tet  sm   hit  errors  ran s  longest s  clients  browsers  days  first                 last
MISS         6      6    5   1    0%       2  1.598      0.996        3         2     3  2026-11-13T10:00:00Z  2026-11-15T00:01:10Z
-            5      0    0   0     -       1  0.000      0.000        5         2     2  2026-11-14T00:01:40Z  2026-11-15T00:15:00Z
HIT          3      3    2   1  100%       0  0.000      0.000        3         1     1  2026-11-15T00:00:50Z  2026-11-15T00:11:40Z
DONE         0      0    0   0     -       1  21600      21600        0         0     0  2026-11-15T05:56:10Z  2026-11-15T05:56:10Z
"#
        );
        // The other fields.
        for (query, first) in [
            ("by=func&calcs=1", "tet           "),
            ("by=program", "tet      "),
            ("by=status", "200     "),
            ("by=outcome&calcs=1", "ok       "),
            ("by=language&own=0", "en-gb     "),
            ("by=hour", "00    "),
            ("by=path", "       9      7    7   0"),
            ("by=proto", "HTTP/2.0 tls1.3  "),
            ("by=origin", "      14      9    7   2"),
            ("by=day&sort=browsers", "2026-11-15  "),
            ("by=browser&own=0", "Firefox             7      6  "),
            ("by=os&own=0", "FreeBSD             7      6  "),
            (
                "by=browser&brief=1",
                "Firefox             8      6    5   1   17%       3  21602      21600        3         3     2",
            ),
            ("by=client&sort=last", "2001:db8:1:2::10  "),
            ("by=client&sort=name", "127.0.0.1  "),
        ] {
            let found = shown(&journal, &options(query), &own());
            assert!(
                found.lines().nth(2).unwrap().starts_with(first),
                "{query}: {found}"
            );
        }
        // Where the requests came from: the other sites stand apart from
        // the pages of this one.
        let referers = shown(&journal, &options("by=referer&own=0"), &own());
        let lines: Vec<&str> = referers.lines().collect();
        assert!(lines[2].ends_with("  -") && lines[2].starts_with("       9  "));
        assert!(lines[3].ends_with("  (this site)") && lines[3].starts_with("       2  "));
        assert!(
            lines[4].ends_with("  https://tetrationforum.org")
                && lines[4].starts_with("       1  "),
            "{referers}"
        );
        let agents = shown(&journal, &options("by=agent&own=0&width=30"), &own());
        assert!(
            agents.contains("  Mozilla/5.0 (X11; FreeBSD amd…\n"),
            "{agents}"
        );
        assert!(agents.contains("  (not known: from the log)\n"));
        // The fields between tabs, none of them cut.
        assert_eq!(
            shown(
                &journal,
                &options("by=agent&own=0&format=tsv&top=1"),
                &own(),
            ),
            "agent\trequests\tcalcs\ttet\tsm\thit\terrors\tran s\tlongest s\tclients\tbrowsers\tdays\tfirst\tlast\nMozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0\t7\t6\t5\t1\t17%\t3\t21602\t21600\t2\t2\t2\t2026-11-14T00:01:40Z\t2026-11-15T05:56:10Z\n"
        );
    }

    #[test]
    fn the_overview_counts_the_others_and_shows_the_first_of_each_view() {
        let journal = journal();
        // (ten minutes after the last entry)
        let now = 1_794_614_400 + 86_400 + 70 + 21_300 + 600;
        let text = summary(
            &journal,
            &options(""),
            &own(),
            now,
            "tet-web abc1234 at 2026-11-15T06:06:10Z",
        );
        // In the last hour nobody asked for anything: a calculation ended.
        assert!(
            text.starts_with(
                r#"tet-web abc1234 at 2026-11-15T06:06:10Z
the journal has 15 entries, from 2026-11-13T10:00:00Z to 2026-11-15T05:56:10Z
2 of the entries are of this machine and of the owner's addresses (TET_WEB_OWN): left out, own=1 counts them

                   requests  clients  browsers  calcs  tet  sm  hit  errors  ran s
the last hour             0        0         0      0    0   0    -       1  21600
today (UTC)               7        4         1      5    3   2  60%       3  21600
the last 24 hours         7        4         1      5    3   2  60%       3  21600
the last 7 days          12        6         2      9    7   2  33%       4  21602
the last 30 days         12        6         2      9    7   2  33%       4  21602
all                      12        6         2      9    7   2  33%       4  21602
"#
            ),
            "{text}"
        );
        for part in [
            "\n== by day, the last 14 (by=day)\nday         requests  calcs  tet  sm  hit  errors  ran s  longest s  clients  browsers\n",
            "\n2026-11-15         7      5    3   2  60%       3  21600      21600        4         1\n",
            "\n== what sent the requests (by=kind)\nkind     requests  ",
            "\nbrowser         7      6    5   1   17%       3  21602      21600        2         2     2\n",
            "\n== the browsers and the other programs (by=browser)\nbrowser      requests  ",
            "\nFirefox             7      6    5   1   17%       3  21602      21600        2         2     2\n",
            "\n(not known)         1      1    1   0    0%       0  0.004      0.004        1         0     1\n",
            "\n== the systems that they say they run on (by=os)\nos           requests  ",
            "\nFreeBSD             7      6    5   1   17%       3  21602      21600        2         2     2\n",
            "\n== the 10 clients with the most calculations (/users)\nclient             requests  calcs  tet  sm   hit  errors  ran s  days  last                  kind     browser    os       lang   from\n",
            "\n2001:db8:1:2::/64         3      3    2   1   33%       2  21600     1  2026-11-15T05:56:10Z  browser  Firefox    FreeBSD  en-gb  -\n",
            "\n203.0.113.9               1      0    0   0     -       0  0.000     1  2026-11-15T00:08:20Z  bot      Googlebot  -        -      -\n",
            "\n== the 10 calculations asked for most often (by=command&calcs=1)\nrequests  calcs  ",
            "\n       1      1    1   0    0%       1  21600      21600        1         1     1  tet --ssrt 20 650 -0.47\n",
            "\n== the 10 calculations that ran longest (sort=longest)\ntime                  client  ",
            "\n== the other sites that requests came from (by=referer)\nrequests  calcs  ",
            "\n       1      0    0   0    -       0  0.000      0.000        1         1     1  https://tetrationforum.org\n",
        ] {
            assert!(text.contains(part), "{part:?} is not in:\n{text}");
        }
        // (the site itself is none of the other sites, and the owner is
        // none of the clients)
        assert!(!text.contains("(this site)") && !text.contains("192.0.2.200"));
        // With the owner's own requests, when that is asked for.
        let with = summary(&journal, &options("own=1"), &own(), now, "t");
        assert!(with.contains(
            "\n2 of the entries are of this machine and of the owner's addresses (TET_WEB_OWN): \
             counted\n"
        ));
        // (the lines of an overview fit a terminal that is not narrow)
        let widest = with.lines().map(|line| line.chars().count()).max();
        assert!(widest.is_some_and(|widest| widest <= 160), "{widest:?}");
        assert!(
            with.contains("\nall                      14        8         3      9    7   2  33%       4  21602\n"),
            "{with}"
        );
        assert!(with.contains("\n192.0.2.200  "));
        let only = summary(&journal, &options("own=only"), &own(), now, "t");
        assert!(only.contains("(TET_WEB_OWN): only they are counted\n"));
        assert!(
            only.contains("\nall                       2        2         1      0    0   0    -       0  0.000\n"),
            "{only}"
        );
        // Where nobody is named as the owner, the machine itself is left out.
        let nobody = summary(&journal, &options(""), &[], now, "t");
        assert!(nobody.contains(
            "\n1 of the entries is of this machine and of the owner's addresses (TET_WEB_OWN): \
             left out, own=1 counts them\n"
        ));
        assert!(
            nobody.contains("\nall                      13        7         3      9  "),
            "{nobody}"
        );
        let empty = summary(&[], &options(""), &own(), now, "t");
        assert!(empty.starts_with(
            "t\nthe journal has no entries\nnone of the entries is of this machine and of the \
             owner's addresses (TET_WEB_OWN)\n"
        ));
    }

    /// What a cache keeps: results of both programs, used differently.
    fn kept() -> Vec<Kept> {
        let entry = |program, hits, seconds, bytes, made, last, line: &str| Kept {
            program,
            hits,
            seconds,
            bytes,
            made,
            last,
            line: line.to_string(),
        };
        let day = 1_794_614_400;
        vec![
            entry(
                Program::Tet,
                12,
                Some(0.585),
                320,
                day,
                day + 5_000,
                "tet 20 2 0.5 = 1.4587818160364217007 0",
            ),
            entry(
                Program::Tet,
                0,
                Some(2_100.25),
                330,
                day + 100,
                day + 100,
                "tet --ssrt 30 650 0.5 = 2.1 0",
            ),
            entry(
                Program::Tet,
                3,
                Some(21_600.0),
                290,
                day + 200,
                day + 9_000,
                "tet 300 2 0.51: no result within 6 hours",
            ),
            entry(
                Program::Tet,
                1,
                None,
                280,
                day + 250,
                day + 260,
                "tet 20 1 1",
            ),
            entry(
                Program::Sm,
                2,
                Some(12.137),
                150_000,
                day + 300,
                day + 400,
                "symbolic-math 'save_jxl(\"z.jxl\", plot4d(zeta(z)))' = 4 line(s), 1 file(s)",
            ),
            entry(
                Program::Sm,
                7,
                Some(0.02),
                400,
                day + 50,
                day + 8_000,
                "symbolic-math 'x^2 = 4' = 2 line(s), 0 file(s): x = -2",
            ),
        ]
    }

    fn cache_options(query: &str) -> CacheOptions {
        CacheOptions::parse(&crate::http::parse_query(query).unwrap()).unwrap()
    }

    #[test]
    fn the_entries_of_the_cache_are_shown_by_their_use() {
        let kept = kept();
        // The ones found most often first: what the time limit stopped
        // saved its whole time with every request that found it.
        assert_eq!(
            cache_table(&kept, 2, &cache_options("sort=hits")),
            r#"# 6 kept entries, the ones found most often first; 2 calculations run now (/running)
hits  seconds  saved s   bytes  kept                  found last            entry
  12    0.585    7.020     320  2026-11-14T00:00:00Z  2026-11-14T01:23:20Z  tet 20 2 0.5 = 1.4587818160364217007 0
   7    0.020    0.140     400  2026-11-14T00:00:50Z  2026-11-14T02:13:20Z  symbolic-math 'x^2 = 4' = 2 line(s), 0 file(s): x = -2
   3    21600    64800     290  2026-11-14T00:03:20Z  2026-11-14T02:30:00Z  tet 300 2 0.51: no result within 6 hours
   2   12.137   24.274  150000  2026-11-14T00:05:00Z  2026-11-14T00:06:40Z  symbolic-math 'save_jxl("z.jxl", plot4d(zeta(z)))' = 4 line(s), 1 file(s)
   1        -    0.000     280  2026-11-14T00:04:10Z  2026-11-14T00:04:20Z  tet 20 1 1
   0     2100    0.000     330  2026-11-14T00:01:40Z  2026-11-14T00:01:40Z  tet --ssrt 30 650 0.5 = 2.1 0
"#
        );
        assert_eq!(
            cache_table(&kept, 2, &cache_options("")),
            cache_table(&kept, 2, &cache_options("sort=hits"))
        );
        assert_eq!(
            cache_table(&kept, 2, &cache_options("sort=longest&top=2")),
            r#"# 2 of 6 kept entries, the ones that took longest first; 2 calculations run now (/running)
hits  seconds  saved s  bytes  kept                  found last            entry
   3    21600    64800    290  2026-11-14T00:03:20Z  2026-11-14T02:30:00Z  tet 300 2 0.51: no result within 6 hours
   0     2100    0.000    330  2026-11-14T00:01:40Z  2026-11-14T00:01:40Z  tet --ssrt 30 650 0.5 = 2.1 0
"#
        );
        // The other orders, by the entry that stands first.
        for (query, first) in [
            ("sort=saved", "tet 300 2 0.51: no result"),
            ("sort=size", "symbolic-math 'save_jxl("),
            ("sort=new", "symbolic-math 'save_jxl("),
            ("sort=old", "tet 20 2 0.5 = "),
            ("sort=used", "tet 300 2 0.51: no result"),
            ("program=sm", "symbolic-math 'x^2 = 4'"),
            (
                "program=tet&sort=longest&min=5",
                "tet 300 2 0.51: no result",
            ),
            ("min=1&sort=old", "tet --ssrt 30 650 0.5 = 2.1 0"),
        ] {
            let text = cache_table(&kept, 0, &cache_options(query));
            let line = text.lines().nth(2).unwrap();
            assert!(
                line.split("Z  ").nth(2).unwrap().starts_with(first),
                "{query}: {text}"
            );
        }
        // A selection, and a long entry cut.
        let found = |query: &str| cache_table(&kept, 0, &cache_options(query));
        assert!(found("program=sm").starts_with("# 2 kept entries, "));
        assert!(found("min=1").starts_with("# 3 kept entries, "));
        assert!(found("program=tet&min=5000&top=all").starts_with("# 1 kept entries, "));
        assert!(found("top=1").starts_with("# 1 of 6 kept entries, "));
        assert!(found("width=30").contains("  symbolic-math 'save_jxl(\"z.jx…\n"));
        assert_eq!(
            found("min=100000"),
            "# 0 kept entries, the ones found most often first; 0 calculations run now (/running)\n\
             hits  seconds  saved s  bytes  kept  found last  entry\n"
        );
        // Between tabs.
        assert_eq!(
            cache_table(&kept, 2, &cache_options("format=tsv&top=1")),
            "hits\tseconds\tsaved s\tbytes\tkept\tfound last\tentry\n12\t0.585\t7.020\t320\t2026-11-14T00:00:00Z\t2026-11-14T01:23:20Z\ttet 20 2 0.5 = 1.4587818160364217007 0\n"
        );
        // What is no option is said.
        for (query, reason) in [
            (
                "sort=age",
                "sort=\"age\" is not one of hits, longest, size, new, old, used, saved",
            ),
            ("top=0", "top=\"0\" is neither a number above 0 nor all"),
            ("program=none", "program=\"none\" is not one of tet, sm"),
            ("program=maple", "program=\"maple\" is not one of tet, sm"),
            ("min=-1", "min=\"-1\" is no number of seconds"),
            ("format=json", "format=\"json\" is not one of text, tsv"),
            ("stats=maybe", "stats=\"maybe\" is neither 1 nor 0"),
            ("width=x", "width=\"x\" is no number of characters"),
            (
                "since=7d",
                "since is no option of the view of the cache: /views lists them",
            ),
        ] {
            let parsed = crate::http::parse_query(query).unwrap();
            assert_eq!(CacheOptions::parse(&parsed).unwrap_err(), reason, "{query}");
        }
        assert!(cache_options("stats").stats && cache_options("stats=1").stats);
        assert!(!cache_options("stats=0").stats && !cache_options("sort=hits").stats);
    }

    #[test]
    fn the_cache_in_numbers_says_what_share_of_the_requests_it_answered() {
        let counts = CacheCounts {
            hits: 30,
            misses: 15,
            waits: 5,
            dropped: 4,
            bytes: 151_620,
            limit: 64 << 20,
        };
        assert_eq!(
            cache_stats(&kept(), 2, &counts),
            r#"the cache keeps 6 results in 151620 of 67108864 bytes; 2 calculations run now
since the server started, of 50 requests for a calculation:
        30  hits     60.0 %  answered from the cache
        15  misses   30.0 %  calculated
         5  waits    10.0 %  waited for a calculation that already ran
4 kept results were dropped for room

program  kept   bytes  hits  found again  calculated s  saved s  longest s
tet         4    1220    16            3         23701    64807      21600
sm          2  150400     9            2        12.157   24.414     12.137
all         6  151620    25            5         23713    64831      21600

hits: how often the kept results were found; found again: how many of them
were found at all; calculated s: the time that the programs ran for what is
kept; saved s: the time that the hits did not take again (the time of each
result, as often as it was found). What the time limit stopped is kept too,
with the limit as its time: it would be stopped again, after as long.
"#
        );
        // A server that was asked nothing yet has no shares.
        let nothing = CacheCounts {
            limit: 64 << 20,
            ..CacheCounts::default()
        };
        assert!(
            cache_stats(&[], 0, &nothing).starts_with(
                r#"the cache keeps 0 results in 0 of 67108864 bytes; 0 calculations run now
since the server started, of 0 requests for a calculation:
         0  hits          -  answered from the cache
         0  misses        -  calculated
         0  waits         -  waited for a calculation that already ran
0 kept results were dropped for room

program  kept  bytes  hits  found again  calculated s  saved s  longest s
tet         0      0     0            0         0.000    0.000      0.000
sm          0      0     0            0         0.000    0.000      0.000
all         0      0     0            0         0.000    0.000      0.000

"#
            ),
            "{}",
            cache_stats(&[], 0, &nothing)
        );
    }

    #[test]
    fn the_help_names_every_option_and_every_field() {
        for (name, _) in Field::ALL {
            assert!(HELP.contains(name), "{name}");
        }
        for name in [
            "since=",
            "until=",
            "program=",
            "calcs=1",
            "client=",
            "not=",
            "own=0",
            "kind=",
            "status=",
            "via=",
            "outcome=",
            "min=",
            "text=",
            "last=N",
            "top=N",
            "sort=",
            "wide=1",
            "width=N",
            "format=tsv",
            "/summary",
            "/log",
            "/users",
            "/cache",
            "/running",
            "/views",
        ] {
            assert!(HELP.contains(name), "{name}");
        }
        for found in Kind::ALL {
            assert!(HELP.contains(found.name()), "{}", found.name());
        }
        assert!(HELP.lines().all(|line| line.chars().count() <= 78));
    }
}

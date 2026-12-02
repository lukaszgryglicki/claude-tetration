//! The server as a process: its page, its API, its cache, its settings and
//! its log, with a shell script in the place of `tet`.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Prints its mode, precision and arguments as the real part and its
/// `TET_MT` as the imaginary part; some first arguments are special.
const FAKE_TET: &str = r#"#!/bin/sh
if [ "$1" = --help ]; then echo 'Usage: tet (a script for the tests)'; exit 0; fi
echo "$*" >> "$0.calls"
[ "$SILENT" = 1 ] && [ "$1" = -q ] || { echo 'not called as expected' >&2; exit 3; }
shift
case "$1" in
    --slog | --ate | --sroot | --ssrt | --pen | --plog | --proot | --lzer | --lzinv) mode=$1; shift ;;
    *) mode=tet ;;
esac
prec=$1; shift
case "$1" in
    slow) echo $$ > "$0.pid"; exec sleep 30 ;;
    wait) sleep 1; printf '%s\n0\n' "$2" ;;
    longer) sleep 5; printf '%s\n0\n' "$2" ;;
    refuse) echo 'a line of progress' >&2
        echo 'error: invalid number "refuse": unknown name refuse' >&2; exit 1 ;;
    usage) exit 2 ;;
    garbage) echo 'one line only' ;;
    crash) kill -KILL $$ ;;
    big) head -c "$2" /dev/zero | tr '\0' 7; printf '\n0\n' ;;
    memory) printf '%s\n0\n' "$(ulimit -v)" ;;
    nice) printf '%s\n0\n' "$(ps -o nice= -p $$ | tr -d ' ')" ;;
    cpu) printf '%s %s\n0\n' "$(ulimit -S -t)" "$(ulimit -H -t)" ;;
    spin) ulimit -S -t 1; while :; do :; done ;;
    *) printf '%s|%s|%s\n%s\n' "$mode" "$prec" "$*" "${TET_MT-serial}" ;;
esac
"#;

/// In the place of `symbolic-math`: answers every line of its input, some
/// of them in a special way, and says how it was called.
const FAKE_SM: &str = r#"#!/bin/sh
case "$1" in
    --help) printf '%s\n' 'Usage: symbolic-math (a script for the tests) <x>' '' \
        'Examples: each line is what follows the name of the program.' '' \
        'Sums and a remark:' "  '1+1' 'x^2=4'  # two inputs" "  -d 40 -n -r '2*3'" '' \
        'Files:' "  'file plot.png'" '      # a picture'; exit 0 ;;
    --functions) echo 'the functions'; exit 0 ;;
    --constants) echo 'the constants'; exit 0 ;;
    --units) echo 'the units'; exit 0 ;;
esac
echo "$*" >> "$0.calls"
echo "options: $*"
status=0
while IFS= read -r line; do
    case "$line" in
        '') ;;
        slow) echo $$ > "$0.pid"; sleep 30 ;;
        tree) sleep 30 & echo $! > "$0.child"; pwd > "$0.where"; echo $$ > "$0.pid"; wait ;;
        cpu) echo "$(ulimit -S -t) $(ulimit -H -t)" ;;
        spin) ulimit -S -t 1; while :; do :; done ;;
        longer) sleep 5; echo 'done' ;;
        fail) echo 'error: no such thing' >&2; status=1 ;;
        'file '*) printf 'BYTES of %s' "${line#file }" > "${line#file }"; echo "saved ${line#file }" ;;
        where) pwd | sed 's|.*/tet-web-sm-[0-9]*/run-[0-9]*-[0-9]*$|a directory of its own|' ;;
        env) env | grep -v -e '^PWD=' -e '^OLDPWD=' -e '^_=' -e '^SHLVL=' | sed 's|=/.*/run-[0-9]*-[0-9]*$|=the directory|' | sort ;;
        crash) kill -KILL $$ ;;
        big) head -c 5000000 /dev/zero | tr '\0' 7; echo ;;
        *) echo "= $line" ;;
    esac
done
exit $status
"#;

static SERVERS: AtomicUsize = AtomicUsize::new(0);

/// One thread at a time writes a script or starts a process. A process that begins while
/// another thread writes a script holds that file open for a moment, and a system refuses
/// to run a program that is open for writing ("Text file busy"); one that begins while the
/// pipes of another are made may keep their ends, and the other is never read to its end.
static PROCESSES: Mutex<()> = Mutex::new(());

/// Starts a process, or runs one to its end.
fn forked<T>(run: impl FnOnce() -> T) -> T {
    let _held = PROCESSES.lock().unwrap_or_else(PoisonError::into_inner);
    run()
}

struct Server {
    directory: PathBuf,
    child: Child,
    address: String,
    /// The lines that the server has written to its log, the first one
    /// included.
    log: Arc<Mutex<Vec<String>>>,
}

struct Reply {
    status: u16,
    head: String,
    body: String,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.head
            .lines()
            .find_map(|line| line.strip_prefix(&format!("{name}: ")))
    }
}

fn fixture_directory() -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "tet-web-test-{}-{}",
        std::process::id(),
        SERVERS.fetch_add(1, Ordering::SeqCst)
    ));
    std::fs::create_dir(&directory).unwrap();
    let _held = PROCESSES.lock().unwrap_or_else(PoisonError::into_inner);
    for (name, script) in [("tet", FAKE_TET), ("sm", FAKE_SM)] {
        let program = directory.join(name);
        std::fs::write(&program, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&program, std::fs::Permissions::from_mode(0o700)).unwrap();
        }
    }
    directory
}

fn command(directory: &std::path::Path, settings: &[(&str, &str)]) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_tet-web"));
    for (name, _) in std::env::vars() {
        if name.starts_with("TET_") {
            command.env_remove(name);
        }
    }
    command
        .env("TET_WEB_LISTEN", "127.0.0.1:0")
        .env("TET_WEB_TET", directory.join("tet"))
        .env("TET_WEB_SM", directory.join("sm"))
        .envs(settings.iter().copied())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

impl Server {
    fn start(settings: &[(&str, &str)]) -> Server {
        Self::start_in(fixture_directory(), settings)
    }

    /// Starts the server with the fixtures of a directory, where a test
    /// may have put a settings file.
    fn start_in(directory: PathBuf, settings: &[(&str, &str)]) -> Server {
        let mut child = forked(|| command(&directory, settings).spawn()).unwrap();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        let first = lines.next().map(Result::unwrap).unwrap_or_else(|| {
            let mut said = String::new();
            let _ = child.stderr.take().unwrap().read_to_string(&mut said);
            panic!("the server printed nothing: {said}")
        });
        let address = first
            .split("listening on ")
            .nth(1)
            .and_then(|rest| rest.split(": ").next())
            .unwrap_or_else(|| panic!("no address in {first:?}"))
            .to_string();
        // The log is read so that the server never blocks on it.
        let log = Arc::new(Mutex::new(vec![first]));
        let written = log.clone();
        std::thread::spawn(move || {
            for line in lines.map_while(Result::ok) {
                written.lock().unwrap().push(line);
            }
        });
        Server {
            directory,
            child,
            address,
            log,
        }
    }

    /// A request with more lines in its head, each ending in `\r\n`.
    fn ask(&self, method: &str, target: &str, headers: &str) -> Reply {
        let mut stream = TcpStream::connect(&self.address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(
            stream,
            "{method} {target} HTTP/1.1\r\nHost: test\r\n{headers}\r\n"
        )
        .unwrap();
        let mut text = String::new();
        stream.read_to_string(&mut text).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").expect("no end of the head");
        let status = head
            .split(' ')
            .nth(1)
            .and_then(|code| code.parse().ok())
            .unwrap_or_else(|| panic!("no status in {head:?}"));
        Reply {
            status,
            head: head.to_string(),
            body: body.to_string(),
        }
    }

    fn request(&self, method: &str, target: &str) -> Reply {
        self.ask(method, target, "")
    }

    fn get(&self, target: &str) -> Reply {
        self.request("GET", target)
    }

    /// The command lines with which `tet` was run.
    fn calls(&self) -> Vec<String> {
        std::fs::read_to_string(self.directory.join("tet.calls"))
            .unwrap_or_default()
            .lines()
            .map(str::to_string)
            .collect()
    }

    /// The lines of the log that have `part` in them.
    fn lines_with(&self, part: &str) -> Vec<String> {
        let log = self.log.lock().unwrap();
        log.iter()
            .filter(|line| line.contains(part))
            .cloned()
            .collect()
    }

    /// The line of the log with `part` in it; the server writes it after
    /// its reply, so that it may come a moment later.
    fn logged(&self, part: &str) -> String {
        let started = Instant::now();
        loop {
            if let Some(line) = self.lines_with(part).pop() {
                return line;
            }
            assert!(
                started.elapsed() < Duration::from_secs(10),
                "no {part:?} in the log: {:#?}",
                self.log.lock().unwrap()
            );
            std::thread::sleep(Duration::from_millis(20));
        }
    }

    /// The reply to a request that is answered without any wait: on a busy
    /// machine one of a few tries comes back within half a second.
    fn at_once(&self, target: &str) -> Reply {
        let mut slowest = Duration::ZERO;
        for _ in 0..6 {
            let asked = Instant::now();
            let reply = self.get(target);
            if asked.elapsed() < Duration::from_millis(500) {
                return reply;
            }
            slowest = slowest.max(asked.elapsed());
        }
        panic!("{target}: no reply within half a second (the slowest took {slowest:?})");
    }

    /// Asks until the reply is as wanted, for twenty seconds at most.
    fn until(&self, target: &str, wanted: impl Fn(&Reply) -> bool) -> Reply {
        let started = Instant::now();
        loop {
            let reply = self.get(target);
            if wanted(&reply) {
                return reply;
            }
            assert!(
                started.elapsed() < Duration::from_secs(20),
                "{target}: {} {}",
                reply.status,
                reply.body
            );
            std::thread::sleep(Duration::from_millis(100));
        }
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

/// Whether the process with this id is there. One that has ended and is
/// waited for by nobody is still listed, as `Z`: it is not there any more.
fn runs(pid: &str) -> bool {
    let listed = forked(|| {
        Command::new("ps")
            .args(["-o", "state=", "-p", pid.trim()])
            .stderr(Stdio::null())
            .output()
    })
    .unwrap();
    let state = String::from_utf8_lossy(&listed.stdout).trim().to_string();
    !state.is_empty() && !state.starts_with('Z')
}

/// Whether the process that the script `slow` became is still there.
fn slow_process_runs(server: &Server) -> bool {
    let pid = std::fs::read_to_string(server.directory.join("tet.pid")).unwrap();
    runs(&pid)
}

/// The process id that a script wrote into a file beside itself, once it
/// is there.
fn written_pid(server: &Server, name: &str) -> String {
    let file = server.directory.join(name);
    let started = Instant::now();
    loop {
        match std::fs::read_to_string(&file) {
            Ok(pid) if pid.ends_with('\n') => return pid.trim().to_string(),
            _ => assert!(started.elapsed() < Duration::from_secs(10), "no {name}"),
        }
        std::thread::sleep(Duration::from_millis(20));
    }
}

/// Waits, ten seconds at most, until none of the processes is there.
fn all_gone(pids: &[&str]) -> bool {
    let started = Instant::now();
    while pids.iter().any(|pid| runs(pid)) && started.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(50));
    }
    !pids.iter().any(|pid| runs(pid))
}

/// The guard of a server: the process that it started as `--guard`.
#[cfg(unix)]
fn guard_of(server: &Server) -> String {
    // (each column named by itself: what follows a `=` is its heading)
    let listed = forked(|| {
        Command::new("ps")
            .args(["-ax", "-o", "pid=", "-o", "ppid=", "-o", "command="])
            .output()
    })
    .unwrap();
    let listed = String::from_utf8_lossy(&listed.stdout).into_owned();
    let parent = server.child.id().to_string();
    listed
        .lines()
        .find_map(|line| {
            let mut words = line.split_whitespace();
            let (pid, ppid) = (words.next()?, words.next()?);
            (ppid == parent && line.trim_end().ends_with(" --guard")).then(|| pid.to_string())
        })
        .unwrap_or_else(|| panic!("the server {parent} has no guard:\n{listed}"))
}

const BUSY: &str = "all slots are busy calculating; try again later";

#[test]
fn the_page_and_its_files_are_served() {
    let server = Server::start(&[("TET_WEB_REVISION", "abc1234")]);
    let page = server.get("/");
    assert_eq!(page.status, 200);
    assert_eq!(
        page.header("Content-Type"),
        Some("text/html; charset=utf-8")
    );
    assert!(page.body.starts_with("<!doctype html>") && page.body.contains("<title>tet"));
    let policy = page.header("Content-Security-Policy").unwrap();
    assert!(policy.contains("default-src 'none'") && policy.contains("script-src 'self'"));
    // The page is a form that is sent to this server.
    assert!(policy.contains("form-action 'self'"));
    assert_eq!(page.header("Cache-Control"), Some("no-cache"));
    assert_eq!(page.header("X-Content-Type-Options"), Some("nosniff"));
    assert_eq!(page.header("Connection"), Some("close"));
    // As many calculations at a time as there are processors, four at least.
    let jobs = std::thread::available_parallelism().unwrap().get().max(4);
    for part in [
        "<form id=\"form\" method=\"get\" action=\"/\" novalidate autocomplete=\"off\">"
            .to_string(),
        "name=\"prec\" type=\"number\" min=\"1\" step=\"1\" value=\"20\"".to_string(),
        "<input type=\"radio\" name=\"func\" value=\"tet\" checked>".to_string(),
        "name=\"base\" value=\"2\"".to_string(),
        "name=\"height\" value=\"0.5\"".to_string(),
        "<section id=\"result\"></section>".to_string(),
        "not ready after 2 minutes continues\n    there, for up to 3 hours".to_string(),
        format!("At most {jobs} calculations run\n    at a time"),
        ", revision abc1234.".to_string(),
        // The documentation is a link away.
        "/blob/main/web/README.md\">this page and its API</a>".to_string(),
        "<a href=\"help\">the syntax of the arguments</a>".to_string(),
        // So are the thread about the page and the programs that plot with tet.
        "<a href=\"https://tetrationforum.org/showthread.php?tid=1830\">Tetration online calculator</a>"
            .to_string(),
        "<a href=\"https://github.com/lukaszgryglicki/tet-line\">tet-line</a>".to_string(),
        "<a href=\"https://github.com/lukaszgryglicki/rust-opengl-complex-drawer\">rust-opengl-complex-drawer</a>"
            .to_string(),
    ] {
        assert!(page.body.contains(&part), "{part}\n{}", page.body);
    }
    // A query without a parameter of the API is still the page.
    assert_eq!(server.get("/?utm_source=x").body, page.body);
    for (path, kind, text) in [
        (
            "/app.js",
            "text/javascript; charset=utf-8",
            "encodeURIComponent",
        ),
        ("/style.css", "text/css; charset=utf-8", "font"),
        ("/favicon.svg", "image/svg+xml", "<svg"),
        ("/favicon.ico", "image/svg+xml", "<svg"),
        (
            "/help",
            "text/plain; charset=utf-8",
            "Usage: tet (a script for the tests)",
        ),
        ("/healthz", "text/plain; charset=utf-8", "ok\n"),
        ("/robots.txt", "text/plain; charset=utf-8", "Disallow: /api"),
        (
            "/stats",
            "application/json; charset=utf-8",
            "\"revision\":\"abc1234\"",
        ),
        (
            "/status",
            "text/plain; charset=utf-8",
            "tet-web abc1234: up ",
        ),
    ] {
        let reply = server.get(path);
        assert_eq!(reply.status, 200, "{path}");
        assert_eq!(reply.header("Content-Type"), Some(kind), "{path}");
        assert!(reply.body.contains(text), "{path}: {}", reply.body);
        assert_eq!(
            reply.header("Content-Length"),
            Some(reply.body.len().to_string().as_str())
        );
    }
    assert!(server.get("/stats").body.ends_with(&format!(
        ",\"limits\":{{\"wait_seconds\":120,\"timeout_seconds\":10800,\"jobs\":{jobs}}}}}\n"
    )));
    let status = server.get("/status").body;
    assert!(
        status.ends_with(&format!(
            "\ncalculations: 0 running, at most {jobs} at a time\n\
             cache: kept 0 (0 bytes), hits 0, misses 0, waits 0, dropped 0\n\
             limits: a request waits 2 minutes, a calculation may take 3 hours\n"
        )),
        "{status}"
    );
    let head = server.request("HEAD", "/");
    assert_eq!((head.status, head.body.as_str()), (200, ""));
    assert_eq!(
        head.header("Content-Length"),
        Some(page.body.len().to_string().as_str())
    );
    assert_eq!(server.get("/nothing").status, 404);
    assert_eq!(server.get("/index.html").status, 404);
    let post = server.request("POST", "/");
    assert_eq!(
        (post.status, post.header("Allow")),
        (405, Some("GET, HEAD"))
    );
    // A request head is at most 16 KiB, wherever its end arrives.
    let long = |length: usize| server.get(&format!("/{}", "a".repeat(length)));
    assert_eq!(long(16_000).status, 404);
    for length in [16_400, 17_000, 40_000, 400_000] {
        let refused = long(length);
        assert_eq!(refused.status, 431, "{length}");
        assert_eq!(refused.body, "the request head is too large\n");
    }
    assert!(server.calls().is_empty());
}

#[test]
fn the_api_runs_tet_and_keeps_what_it_computed() {
    let server = Server::start(&[]);
    let first = server.get("/?func=tet&base=2&height=0.5");
    assert_eq!(first.status, 200);
    assert_eq!(
        first.header("Content-Type"),
        Some("application/json; charset=utf-8")
    );
    assert_eq!(first.header("Cache-Control"), Some("no-store"));
    assert_eq!(first.header("Access-Control-Allow-Origin"), Some("*"));
    assert_eq!(first.header("X-Cache"), Some("MISS"));
    assert!(
        first.body.starts_with(
            "{\"func\":\"tet\",\"prec\":20,\"base\":\"2\",\"height\":\"0.5\",\"result\":\"value\",\
             \"re\":\"tet|20|2 0.5\",\"im\":\"serial\",\"seconds\":"
        ),
        "{}",
        first.body
    );
    assert!(first
        .body
        .ends_with(",\"cached\":false,\"command\":\"tet 20 2 0.5\"}\n"));

    // The same computation again, spelled in another order and at /api.
    let again = server.get("/api?height=0.5&prec=20&base=2&func=tet");
    assert_eq!((again.status, again.header("X-Cache")), (200, Some("HIT")));
    assert_eq!(
        again.body,
        first.body.replace("\"cached\":false", "\"cached\":true")
    );
    assert_eq!(server.calls(), ["-q 20 2 0.5"]);

    // A plus is a plus; %2B and %20 are a plus and a space; the text format
    // is what tet printed.
    let text = server.get("/?prec=5&func=ate&base=2&value=1.5+0.5i&format=text");
    assert_eq!(
        text.header("Content-Type"),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(
        (text.status, text.body.as_str()),
        (200, "--ate|5|2 1.5+0.5i\nserial\n")
    );
    let escaped = server.get("/?func=ssrt&value=1%20%2B%202&height=e%5E-e&format=text");
    assert_eq!(escaped.body, "--ssrt|20|1 + 2 e^-e\nserial\n");

    // ate and slog are one function: the second name is answered from the
    // result of the first.
    let slog = server.get("/?prec=5&func=slog&base=2&value=1.5+0.5i&format=text");
    assert_eq!(
        (slog.header("X-Cache"), slog.body.as_str()),
        (Some("HIT"), "--ate|5|2 1.5+0.5i\nserial\n")
    );

    // Four real numbers are another command line, and another entry.
    let four = server.get("/?func=tet&base_re=2&base_im=0&height_re=0.5&height_im=0");
    assert_eq!(four.header("X-Cache"), Some("MISS"));
    assert!(four.body.contains("\"re\":\"tet|20|2 0 0.5 0\""));
    assert!(four
        .body
        .contains("\"base_re\":\"2\",\"base_im\":\"0\",\"height_re\":\"0.5\""));
    assert_eq!(
        server.calls(),
        [
            "-q 20 2 0.5",
            "-q --ate 5 2 1.5+0.5i",
            "-q --ssrt 20 1 + 2 e^-e",
            "-q 20 2 0 0.5 0"
        ]
    );

    let stats = server.get("/stats").body;
    assert!(stats.contains("\"entries\":4") && stats.contains("\"hits\":2"));
    assert!(stats.contains("\"misses\":4") && stats.contains("\"running\":0"));
}

#[test]
fn any_precision_goes_to_tet_and_a_long_result_comes_back_whole() {
    let server = Server::start(&[]);
    // The server has no largest precision of its own.
    let many = server.get("/?prec=123456789&func=tet&base=2&height=3&format=text");
    assert_eq!(
        (many.status, many.body.as_str()),
        (200, "tet|123456789|2 3\nserial\n")
    );
    // A result of two hundred thousand digits.
    let digits = "7".repeat(200_000);
    let long = server.get("/?func=tet&base=big&height=200000");
    assert_eq!(long.status, 200);
    assert!(long
        .body
        .contains(&format!("\"re\":\"{digits}\",\"im\":\"0\"")));
    let text = server.get("/?func=tet&base=big&height=200000&format=text");
    assert_eq!(text.header("X-Cache"), Some("HIT"));
    assert_eq!(text.body, format!("{digits}\n0\n"));
    // The page shows it as well.
    let page = server.get("/?format=html&func=tet&numbers=2&base=big&height=200000");
    assert!(page.body.contains(&format!("<dd id=\"re\">{digits}</dd>")));
    // The log has its beginning and its length.
    let line = server.logged("tet 20 big 200000 = ");
    assert!(
        line.ends_with(&format!(
            "s tet 20 big 200000 = {}...(200000 characters) 0",
            "7".repeat(100)
        )),
        "{line}"
    );
    assert!(line.len() < 400, "{line}");
    // What is longer than the server keeps is said to be so, and not kept.
    for _ in 0..2 {
        let more = server.get("/?func=tet&base=big&height=17000000&format=text");
        assert_eq!(more.header("X-Cache"), Some("MISS"));
        assert_eq!(
            (more.status, more.body.as_str()),
            (
                500,
                "error: the result is longer than the 16 MiB that this server returns\n"
            )
        );
    }
}

#[test]
fn refusals_are_kept_and_failures_are_not() {
    let server = Server::start(&[]);
    for (round, cache) in [(0, "MISS"), (1, "HIT")] {
        let refused = server.get("/?func=tet&base=refuse&height=1");
        assert_eq!(refused.status, 422, "{round}");
        assert_eq!(refused.header("X-Cache"), Some(cache));
        assert!(refused.body.contains(
            "\"error\":\"invalid number \\\"refuse\\\": unknown name refuse\",\"status\":422"
        ));
    }
    let text = server.get("/?func=tet&base=refuse&height=1&format=text");
    assert_eq!(
        (text.status, text.body.as_str()),
        (
            422,
            "error: invalid number \"refuse\": unknown name refuse\n"
        )
    );
    for (word, reason) in [
        ("usage", "unexpected exit code 2"),
        ("garbage", "did not print the two lines of a result"),
        ("crash", "stopped by the system"),
    ] {
        for _ in 0..2 {
            let failed = server.get(&format!("/?func=tet&base={word}&height=1"));
            assert_eq!(failed.status, 500, "{word}");
            assert_eq!(failed.header("X-Cache"), Some("MISS"), "{word}");
            assert!(failed.body.contains(reason), "{word}: {}", failed.body);
        }
    }
    assert_eq!(server.calls().len(), 1 + 3 * 2);

    // Requests that are no computation never reach tet.
    for (target, message) in [
        ("/?base=2&height=3", "func is missing"),
        ("/api", "func is missing"),
        ("/?func=tet&base=2", "func=tet takes base and height"),
        (
            "/?func=tet&base=2&height=3&heigth=4",
            "unknown parameter \\\"heigth\\\"",
        ),
        (
            "/?func=tet&base=2&height=3&base=4",
            "the parameter base is given twice",
        ),
        ("/?func=tet&base=%zz&height=3", "broken escape"),
        (
            "/?func=tet&base=2&height=3&prec=0",
            "prec is the number of digits, a whole number from 1 on, not \\\"0\\\"",
        ),
        (
            "/?func=tet&base=2&height=3&prec=1e3",
            "prec is the number of digits",
        ),
        (
            "/?func=tet&base=2&height=3&format=xml",
            "format is json, text or html, not \\\"xml\\\"",
        ),
        ("/?func=tet&base=--slog&height=3", "base is not a number"),
    ] {
        let reply = server.get(target);
        assert_eq!(reply.status, 400, "{target}");
        assert!(reply.body.starts_with("{\"error\":\""), "{target}");
        assert!(reply.body.contains(message), "{target}: {}", reply.body);
        assert!(reply.body.ends_with(",\"status\":400}\n"), "{target}");
    }
    let text = server.get("/?func=exp&format=text");
    assert_eq!(
        (text.status, text.body.as_str()),
        (
            400,
            "error: func is tet, ate, slog, sroot, ssrt, pen, plog, proot, lzer or lzinv, not \"exp\"\n"
        )
    );
    assert_eq!(server.calls().len(), 7);
}

#[test]
fn a_calculation_ends_at_the_time_limit_and_that_is_kept() {
    let server = Server::start(&[("TET_WEB_TIMEOUT", "1")]);
    let started = Instant::now();
    let reply = server.get("/?func=tet&base=slow&height=1");
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert!(started.elapsed() < Duration::from_secs(10));
    assert_eq!((reply.status, reply.header("X-Cache")), (504, Some("MISS")));
    assert!(reply
        .body
        .contains("\"error\":\"no result within 1 s, the limit of this server"));
    // The process that was computing is gone.
    assert!(!slow_process_runs(&server));
    // It would be stopped again after as long a time: the same request is
    // answered at once, and nothing runs for it.
    let again = server.at_once("/?func=tet&base=slow&height=1&format=text");
    assert_eq!((again.status, again.header("X-Cache")), (504, Some("HIT")));
    assert!(again.body.starts_with("error: no result within 1 s, "));
    assert_eq!(server.calls().len(), 1);
}

#[test]
fn a_calculation_that_takes_longer_continues_and_is_found_again() {
    let server = Server::start(&[("TET_WEB_WAIT", "1")]);
    let target = "/?func=tet&base=longer&height=7";
    // The request waits one of the five seconds that the calculation takes.
    let started = Instant::now();
    let first = server.get(target);
    let waited = started.elapsed();
    assert!(waited >= Duration::from_secs(1) && waited < Duration::from_millis(4500));
    assert_eq!((first.status, first.header("X-Cache")), (202, Some("MISS")));
    assert_eq!(first.header("Cache-Control"), Some("no-store"));
    assert!(
        first.body.starts_with(
            "{\"func\":\"tet\",\"prec\":20,\"base\":\"longer\",\"height\":\"7\",\"running\":true,\
             \"message\":\"the calculation is taking longer than 1 s and continues on this server: \
             ask the same again later for the result; it may take up to 3 hours\",\"status\":202,\
             \"running_seconds\":"
        ),
        "{}",
        first.body
    );
    assert!(first
        .body
        .ends_with(",\"limit_seconds\":10800,\"cached\":false,\"command\":\"tet 20 longer 7\"}\n"));
    // The same request again is answered at once: the calculation is running.
    let second = server.at_once(&format!("{target}&format=text"));
    assert_eq!(
        (second.status, second.header("X-Cache")),
        (202, Some("WAIT"))
    );
    assert!(
        second
            .body
            .starts_with("running: this calculation is already running, for ")
            && second.body.ends_with(
                " now: allow it up to 3 hours to complete and ask the same again for the result\n"
            ),
        "{}",
        second.body
    );
    assert!(server.get("/stats").body.contains("\"running\":1,"));
    assert!(server
        .get("/status")
        .body
        .contains("\ncalculations: 1 running, at most "));
    // When it has ended, its result is there for every request.
    let result = server.until(target, |reply| reply.status != 202);
    assert_eq!(
        (result.status, result.header("X-Cache")),
        (200, Some("HIT"))
    );
    assert!(
        result
            .body
            .contains("\"result\":\"value\",\"re\":\"7\",\"im\":\"0\",\"seconds\":"),
        "{}",
        result.body
    );
    assert!(result.body.contains(",\"cached\":true,"));
    assert_eq!(server.calls(), ["-q 20 longer 7"]);
    // No request waited for its end: the log has it, with the result.
    let done = server.logged(" - DONE ");
    assert!(
        done.contains(" - DONE tet 20 longer 7 -> 200 ") && done.ends_with("s = 7 0"),
        "{done}"
    );
    assert_eq!(server.lines_with(" - DONE ").len(), 1);
    // The request that waited is in the log, and so is the one that got the
    // result. Those that only found the calculation running are not: a
    // page asks like that every few seconds.
    let found = server.logged(" HIT ");
    assert!(
        found.contains(&format!(" 127.0.0.1 GET {target} -> 200 "))
            && found.contains("s HIT ")
            && found.ends_with("s tet 20 longer 7 = 7 0"),
        "{found}"
    );
    let asked = server.lines_with(" GET /?func=tet&base=longer");
    assert_eq!(asked.len(), 2, "{asked:#?}");
    assert!(
        asked[0].contains(&format!(" 127.0.0.1 GET {target} -> 202 "))
            && asked[0].ends_with("s MISS tet 20 longer 7: still running after 1 s"),
        "{}",
        asked[0]
    );
}

#[test]
fn a_calculation_runs_to_its_end_without_its_client() {
    let server = Server::start(&[]);
    let target = "/?func=tet&base=wait&height=5&format=text";
    // The client hangs up without reading the reply.
    let mut stream = TcpStream::connect(&server.address).unwrap();
    write!(stream, "GET {target} HTTP/1.1\r\nHost: test\r\n\r\n").unwrap();
    drop(stream);
    std::thread::sleep(Duration::from_millis(1500));
    let found = server.get(target);
    assert_eq!((found.status, found.body.as_str()), (200, "5\n0\n"));
    assert_eq!(server.calls(), ["-q 20 wait 5"]);
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
#[test]
fn the_calculations_end_with_the_server() {
    let mut server = Server::start(&[("TET_WEB_WAIT", "1")]);
    assert_eq!(server.get("/?func=tet&base=slow&height=1").status, 202);
    assert!(slow_process_runs(&server));
    server.child.kill().unwrap();
    server.child.wait().unwrap();
    let ended = Instant::now();
    while slow_process_runs(&server) && ended.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(!slow_process_runs(&server), "tet outlived the server");
}

/// `symbolic-math` runs `tet` for a tetration. What it started ends with
/// it at the time limit: the limit is the one of the whole calculation.
#[cfg(unix)]
#[test]
fn what_a_calculation_started_ends_with_it_at_the_time_limit() {
    let server = Server::start(&[("TET_WEB_TIMEOUT", "2")]);
    let started = Instant::now();
    let reply = server.get("/sm?expr=tree&format=text");
    assert!(
        started.elapsed() >= Duration::from_secs(2) && started.elapsed() < Duration::from_secs(10)
    );
    assert_eq!(reply.status, 504);
    assert!(reply.body.starts_with("error: no result within 2 s, "));
    let (program, child) = (
        written_pid(&server, "sm.pid"),
        written_pid(&server, "sm.child"),
    );
    assert!(
        all_gone(&[&program, &child]),
        "the program or what it started outlived the limit"
    );
}

/// The server may end at any moment and in any way: stopped, replaced by a
/// new one, ended by the system. Nothing that it was calculating goes on
/// then, and neither does what a calculation had started: the guard of
/// the server ends that, and then itself.
#[cfg(unix)]
#[test]
fn nothing_that_was_calculating_outlives_the_server() {
    let mut server = Server::start(&[("TET_WEB_WAIT", "1")]);
    assert_eq!(server.get("/?func=tet&base=slow&height=1").status, 202);
    assert_eq!(server.get("/sm?expr=tree").status, 202);
    let (tet, program, child) = (
        written_pid(&server, "tet.pid"),
        written_pid(&server, "sm.pid"),
        written_pid(&server, "sm.child"),
    );
    let guard = guard_of(&server);
    for pid in [&tet, &program, &child, &guard] {
        assert!(runs(pid), "{pid} does not run");
    }
    // (ended at once, with no chance to end anything itself)
    server.child.kill().unwrap();
    server.child.wait().unwrap();
    assert!(all_gone(&[&tet]), "tet outlived the server");
    assert!(all_gone(&[&program]), "symbolic-math outlived the server");
    assert!(
        all_gone(&[&child]),
        "what symbolic-math had started outlived the server"
    );
    assert!(all_gone(&[&guard]), "the guard did not end");
    // What the run had on the disk went with it: the directory in which it
    // was writing, and the one of all the runs of that server.
    let run = std::fs::read_to_string(server.directory.join("sm.where")).unwrap();
    let run = std::path::Path::new(run.trim());
    let runs = run.parent().unwrap();
    assert!(
        runs.file_name()
            .unwrap()
            .to_str()
            .unwrap()
            .starts_with("tet-web-sm-")
            && run.starts_with(std::env::temp_dir().canonicalize().unwrap()),
        "{run:?}"
    );
    assert!(!run.exists() && !runs.exists(), "{run:?} is still there");
}

/// The kernel allows a calculation, and each process that it starts, only
/// so much processor time: twice what it can use within the time limit,
/// and a minute. That holds without the server. At that time the kernel
/// ends the process and says why; a little later, ten seconds for each
/// thread, it would end it without a word.
#[cfg(unix)]
#[test]
fn the_kernel_bounds_the_processor_time_of_a_calculation() {
    let processors = std::thread::available_parallelism().unwrap().get() as u64;
    let server = Server::start(&[("TET_WEB_TIMEOUT", "10m"), ("TET_WEB_THREADS", "3")]);
    let tet = server.get("/?func=tet&base=cpu&height=1&format=text");
    let told = 2 * 600 * 3 + 60;
    assert_eq!(tet.body, format!("{told} {}\n0\n", told + 30));
    let program = server.get("/sm?expr=cpu&format=text");
    let told = 2 * 600 * processors + 60;
    assert_eq!(
        program.body,
        format!("options: \n{told} {}\n", told + 10 * processors)
    );
    // One thread, three hours: what a server has that is told nothing.
    let usual = Server::start(&[]);
    let tet = usual.get("/?func=tet&base=cpu&height=1&format=text");
    let told = 2 * 10_800 + 60;
    assert_eq!(tet.body, format!("{told} {}\n0\n", told + 10));
    // A tet that is told 1 as its threads takes every processor.
    let all = Server::start(&[("TET_WEB_TIMEOUT", "10m"), ("TET_WEB_THREADS", "1")]);
    let tet = all.get("/?func=tet&base=cpu&height=1&format=text");
    let told = 2 * 600 * processors + 60;
    assert_eq!(tet.body, format!("{told} {}\n0\n", told + 10 * processors));
}

/// A calculation that the kernel ended for its processor time ran into a
/// limit of the server, and is answered and logged as such, not as a
/// failure. It had less time than the server allows: the same request is
/// calculated again. (Here the calculation lowers its own processor time;
/// on a server that happens when the limit is raised, while a calculation
/// runs, to more than twice what it was.)
#[cfg(unix)]
#[test]
fn a_calculation_that_used_up_its_processor_time_ran_into_the_limit() {
    let server = Server::start(&[]);
    for (target, command) in [
        ("/?func=tet&base=spin&height=1&format=text", "tet 20 spin 1"),
        ("/sm?expr=spin&format=text", "symbolic-math spin"),
    ] {
        for _ in 0..2 {
            let reply = server.get(target);
            assert_eq!(
                (reply.status, reply.header("X-Cache")),
                (504, Some("MISS")),
                "{target}: {}",
                reply.body
            );
            let (limit, rest) = reply
                .body
                .strip_prefix("error: no result within ")
                .and_then(|rest| rest.split_once(" s, "))
                .unwrap_or_else(|| panic!("{target}: {}", reply.body));
            assert!(
                limit.parse::<u64>().is_ok_and(|seconds| seconds < 60)
                    && rest.starts_with("the limit of this server"),
                "{target}: {}",
                reply.body
            );
        }
        // (the line of the log is written after the reply)
        let logged = format!(" MISS {command}: no result within ");
        let started = Instant::now();
        while server.lines_with(&logged).len() < 2 && started.elapsed() < Duration::from_secs(10) {
            std::thread::sleep(Duration::from_millis(20));
        }
        let lines = server.lines_with(&logged);
        assert_eq!(lines.len(), 2, "{lines:#?}");
        assert!(lines[0].contains(" -> 504 "), "{}", lines[0]);
    }
    assert_eq!(server.calls(), ["-q 20 spin 1", "-q 20 spin 1"]);
}

#[test]
fn when_all_slots_are_taken_a_new_calculation_is_turned_away_at_once() {
    let server = Server::start(&[("TET_WEB_JOBS", "2")]);
    let ask =
        |height: u32| server.get(&format!("/?func=tet&base=wait&height={height}&format=text"));
    // Two that take five seconds each hold the slots meanwhile.
    let hold = |height: u32| {
        server.get(&format!(
            "/?func=tet&base=longer&height={height}&format=text"
        ))
    };
    std::thread::scope(|scope| {
        let (first, second) = (scope.spawn(|| hold(1)), scope.spawn(|| hold(2)));
        server.until("/status", |reply| {
            reply
                .body
                .contains("\ncalculations: 2 running, at most 2 at a time\n")
        });
        // There is no queue: the third one is told so without any wait.
        let third = server.at_once("/?func=tet&base=wait&height=3&format=text");
        assert_eq!((third.status, third.header("X-Cache")), (503, Some("MISS")));
        assert_eq!(third.body, format!("error: {BUSY}\n"));
        let json = server.get("/?func=tet&base=wait&height=3");
        assert_eq!(json.status, 503);
        assert!(
            json.body.contains(&format!(
                ",\"error\":\"{BUSY}\",\"status\":503,\"cached\":false,"
            )),
            "{}",
            json.body
        );
        // The page says the same.
        let page = server.get("/?format=html&func=tet&numbers=2&base=wait&height=3");
        assert_eq!(page.status, 200);
        assert!(page.body.contains(&format!(
            "<h2 id=\"result-title\">No result</h2>\n  <p id=\"error\" class=\"error\">{BUSY} \
             (HTTP 503)</p>"
        )));
        for running in [first, second] {
            assert_eq!(running.join().unwrap().status, 200);
        }
    });
    assert_eq!(server.calls().len(), 2);
    let line = server.logged(" -> 503 ");
    assert!(
        line.ends_with(&format!(" MISS tet 20 wait 3: {BUSY}")),
        "{line}"
    );
    // Being turned away is not kept: the same request now runs.
    assert_eq!(ask(3).body, "3\n0\n");
    assert_eq!(server.calls().len(), 3);
}

#[test]
fn identical_requests_in_flight_are_one_computation() {
    let server = Server::start(&[("TET_WEB_JOBS", "4")]);
    let ask = || server.get("/?func=tet&base=wait&height=7&format=text");
    let replies: Vec<Reply> = std::thread::scope(|scope| {
        let asked: Vec<_> = (0..4).map(|_| scope.spawn(ask)).collect();
        asked
            .into_iter()
            .map(|reply| reply.join().unwrap())
            .collect()
    });
    assert!(replies
        .iter()
        .all(|reply| (reply.status, reply.body.as_str()) == (200, "7\n0\n")));
    let count = |cache: &str| {
        replies
            .iter()
            .filter(|reply| reply.header("X-Cache") == Some(cache))
            .count()
    };
    assert_eq!((count("MISS"), count("WAIT")), (1, 3));
    assert_eq!(server.calls(), ["-q 20 wait 7"]);
    assert_eq!(ask().header("X-Cache"), Some("HIT"));
}

#[test]
fn the_cache_is_listed_for_this_machine_when_no_proxy_passed_the_request_on() {
    let server = Server::start(&[("TET_WEB_VIEWS", "local")]);
    let empty = server.get("/cache");
    assert_eq!((empty.status, empty.body.as_str()), (200, ""));
    assert_eq!(
        empty.header("Content-Type"),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(empty.header("Cache-Control"), Some("no-store"));
    assert_eq!(server.get("/?func=slog&base=wait&value=65536").status, 200);
    assert_eq!(server.get("/?func=tet&base=refuse&height=1").status, 422);
    let parts = "/?prec=7&func=ssrt&value_re=1.5&value_im=-2&height_re=pi%20%2B%201&height_im=0";
    assert_eq!(server.get(parts).status, 200);
    // The first one again, under its other name: it is now the one used last.
    let again = server.get("/?func=ate&base=wait&value=65536");
    assert_eq!(again.header("X-Cache"), Some("HIT"));
    // A calculation runs on when its client has gone.
    let mut stream = TcpStream::connect(&server.address).unwrap();
    let slow = "/?func=tet&base=slow&height=0.5";
    write!(stream, "GET {slow} HTTP/1.1\r\nHost: test\r\n\r\n").unwrap();
    drop(stream);
    let listed = server.until("/cache", |reply| reply.body.contains(" running="));
    let lines: Vec<&str> = listed.body.lines().collect();
    assert_eq!(
        lines[..3],
        [
            "f=tet prec=20 base=refuse height=1 \
             error='invalid number \"refuse\": unknown name refuse'",
            "f=ssrt prec=7 base_re='--ssrt|7|1.5 -2 pi + 1 0' base_im=serial \
             height_re='pi + 1' height_im=0 value_re=1.5 value_im=-2",
            "f=ate prec=20 base=wait height=65536 value=65536",
        ],
        "{}",
        listed.body
    );
    let running = lines[3]
        .strip_prefix("f=tet prec=20 base=slow height=0.5 running=")
        .and_then(|rest| rest.strip_suffix('s'))
        .unwrap_or_else(|| panic!("{}", listed.body));
    assert!(running.parse::<u64>().unwrap() < 30, "{running}");
    assert_eq!(lines.len(), 4);
    assert!(listed.body.ends_with("s\n"));
    // A proxy names the client that it speaks for: what it passes on finds
    // nothing at this address, as at any other that is not served.
    let nothing = server.get("/nothing");
    for header in [
        "X-Forwarded-For: 203.0.113.7",
        "x-forwarded-proto: https",
        "X-Forwarded-Host: tet.example",
        "Forwarded: for=203.0.113.7",
        "Via: 1.1 Caddy",
        "X-Real-IP: 203.0.113.7",
    ] {
        let passed = server.ask("GET", "/cache", &format!("{header}\r\n"));
        assert_eq!(
            (passed.status, passed.body.as_str()),
            (404, nothing.body.as_str()),
            "{header}"
        );
    }
    assert_eq!(server.get("/cache/").status, 404);
    // Listing is no use of the cache and starts nothing.
    let status = server.get("/status").body;
    assert!(
        status.contains("\ncalculations: 1 running, at most ")
            && status.contains("\ncache: kept 3 (")
            && status.contains("), hits 1, misses 4, waits 0, dropped 0\n"),
        "{status}"
    );
    // The script of the calculation that still runs may only be starting.
    let started = Instant::now();
    while server.calls().len() < 4 && started.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(20));
    }
    assert_eq!(server.calls().len(), 4);
}

#[test]
fn the_page_is_a_form_that_works_without_a_script() {
    let server = Server::start(&[]);
    // What a browser asks for when the form is sent as it starts.
    let target = "/?format=html&prec=20&func=tet&numbers=2&base=2&height=0.5";
    let page = server.get(target);
    assert_eq!((page.status, page.header("X-Cache")), (200, Some("MISS")));
    assert_eq!(
        page.header("Content-Type"),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(page.header("Cache-Control"), Some("no-cache"));
    assert!(page
        .header("Content-Security-Policy")
        .is_some_and(|policy| policy.contains("form-action 'self'")));
    for part in [
        "<section id=\"result\">\n  <h2 id=\"result-title\">Result: the value</h2>\n",
        "<dt>real part</dt><dd id=\"re\">tet|20|2 0.5</dd>",
        "<dt>imaginary part</dt><dd id=\"im\">serial</dd>",
        "command: <code id=\"command\">tet 20 2 0.5</code><br>",
        "API: <a id=\"api\" href=\"/?prec=20&amp;func=tet&amp;base=2&amp;height=0.5\">",
        // The form is as it was sent.
        "<input type=\"radio\" name=\"func\" value=\"tet\" checked>",
        "name=\"base\" value=\"2\"",
        "name=\"height\" value=\"0.5\"",
    ] {
        assert!(page.body.contains(part), "{part}\n{}", page.body);
    }
    assert!(!page.body.contains("http-equiv") && !page.body.contains("data-running"));
    // The page and the API share what was computed.
    let api = server.get("/?func=tet&base=2&height=0.5&format=text");
    assert_eq!(
        (api.header("X-Cache"), api.body.as_str()),
        (Some("HIT"), "tet|20|2 0.5\nserial\n")
    );
    let again = server.get(target);
    assert_eq!(again.header("X-Cache"), Some("HIT"));
    assert!(again.body.contains(", returned from the cache</span>"));
    assert_eq!(server.calls(), ["-q 20 2 0.5"]);

    // A form writes a space as a plus sign, and a plus sign as an escape.
    let spaced = server
        .get("/?format=html&prec=5&func=ssrt&numbers=2&value=1+%2B+2&height=ate%282%2C+16%29");
    assert!(spaced.body.contains("name=\"value\" value=\"1 + 2\""));
    assert!(spaced.body.contains("name=\"height\" value=\"ate(2, 16)\""));
    assert!(spaced
        .body
        .contains("<dd id=\"re\">--ssrt|5|1 + 2 ate(2, 16)</dd>"));
    assert!(spaced.body.contains(
        "href=\"/?prec=5&amp;func=ssrt&amp;value=1%20%2B%202&amp;height=ate(2%2C%2016)\""
    ));
    assert_eq!(server.calls().len(), 2);

    // Without a script the fields are those of the choice before. The page
    // then has the fields of the new choice, and nothing is computed.
    let switched = server.get("/?format=html&prec=30&func=ate&numbers=2&base=3&height=0.25");
    for part in [
        "<input type=\"radio\" name=\"func\" value=\"ate\" checked>",
        "name=\"prec\" type=\"number\" min=\"1\" step=\"1\" value=\"30\"",
        "name=\"base\" value=\"3\"",
        "name=\"value\" value=\"65536\"",
        "<p id=\"note\" class=\"note\">The fields of the form are now those of the chosen",
    ] {
        assert!(switched.body.contains(part), "{part}\n{}", switched.body);
    }
    assert!(!switched.body.contains("name=\"height\""));
    let parts = server.get("/?format=html&func=tet&numbers=4&base=1.5%2B0.5i&height=3&show=1");
    for name in ["base_re", "base_im", "height_re", "height_im"] {
        assert!(parts.body.contains(&format!("name=\"{name}\"")), "{name}");
    }
    assert!(parts
        .body
        .contains("<input type=\"radio\" name=\"numbers\" value=\"4\" checked>"));
    let four = server
        .get("/?format=html&func=tet&numbers=4&base_re=1.5&base_im=0.5&height_re=1&height_im=0.7");
    assert!(four
        .body
        .contains("<dd id=\"re\">tet|20|1.5 0.5 1 0.7</dd>"));
    assert_eq!(server.calls().len(), 3);

    // What tet refuses and what is no request are said in the page.
    let refused = server.get("/?format=html&func=tet&numbers=2&base=refuse&height=1");
    assert_eq!(refused.status, 200);
    assert!(refused.body.contains(
        "<h2 id=\"result-title\">No result</h2>\n  <p id=\"error\" class=\"error\">invalid number \
         &quot;refuse&quot;: unknown name refuse (HTTP 422)</p>"
    ));
    assert_eq!(server.calls().len(), 4);
    for (target, message) in [
        (
            "/?format=html&prec=0&func=tet&numbers=2&base=2&height=3",
            "prec is the number of digits, a whole number from 1 on, not &quot;0&quot; (HTTP 400)",
        ),
        (
            "/?format=html&func=tet&numbers=2&base=--help&height=3",
            "base is not a number: &quot;--help&quot; (HTTP 400)",
        ),
        (
            "/?format=html&func=tet&base=%zz&height=3",
            "the query has a broken escape in &quot;base=%zz&quot; (HTTP 400)",
        ),
        (
            "/?format=html&func=tet&func=ate",
            "the parameter func is given twice (HTTP 400)",
        ),
    ] {
        let page = server.get(target);
        assert_eq!(page.status, 200, "{target}");
        assert!(page.body.starts_with("<!doctype html>"), "{target}");
        assert!(page.body.contains(message), "{target}: {}", page.body);
    }
    // What was typed stays text.
    let typed = "%3Cscript%3Ealert(1)%3C%2Fscript%3E%22%3E";
    let page = server.get(&format!(
        "/?format=html&func=tet&numbers=2&base={typed}&height=1"
    ));
    assert_eq!(page.body.matches("<script").count(), 1);
    assert!(page
        .body
        .contains("value=\"&lt;script&gt;alert(1)&lt;/script&gt;&quot;&gt;\""));
    assert_eq!(server.calls().len(), 5);
}

#[test]
fn pentation_and_logarithmic_zeration_are_functions_of_the_api_and_of_the_form() {
    let server = Server::start(&[]);
    for (target, printed) in [
        ("/?func=pen&base=e&height=0.5", "--pen|20|e 0.5"),
        (
            "/?func=plog&prec=30&value=65536&base=2",
            "--plog|30|2 65536",
        ),
        ("/?func=proot&value=4&height=2", "--proot|20|4 2"),
        (
            "/?func=pen&base_re=2&base_im=1&height_re=0.5&height_im=-1",
            "--pen|20|2 1 0.5 -1",
        ),
        ("/?func=lzer&x=2&y=3&base=e", "--lzer|20|2 3 e"),
        ("/?func=lzinv&base=2%2Bi&y=3&x=4", "--lzinv|20|4 3 2+i"),
        (
            "/?func=lzer&x_re=1&x_im=2&y_re=3&y_im=-1&base_re=2&base_im=1",
            "--lzer|20|1 2 3 -1 2 1",
        ),
    ] {
        let reply = server.get(&format!("{target}&format=text"));
        assert_eq!(
            (reply.status, reply.body.as_str()),
            (200, format!("{printed}\nserial\n").as_str()),
            "{target}"
        );
    }
    assert_eq!(
        server.calls(),
        [
            "-q --pen 20 e 0.5",
            "-q --plog 30 2 65536",
            "-q --proot 20 4 2",
            "-q --pen 20 2 1 0.5 -1",
            "-q --lzer 20 2 3 e",
            "-q --lzinv 20 4 3 2+i",
            "-q --lzer 20 1 2 3 -1 2 1"
        ]
    );
    let json = server.get("/?func=lzer&x=2&y=3&base=e");
    assert_eq!(json.header("X-Cache"), Some("HIT"));
    assert!(
        json.body.starts_with(
            "{\"func\":\"lzer\",\"prec\":20,\"x\":\"2\",\"y\":\"3\",\"base\":\"e\",\
             \"result\":\"value\",\"re\":\"--lzer|20|2 3 e\","
        ),
        "{}",
        json.body
    );
    assert!(json
        .body
        .ends_with(",\"cached\":true,\"command\":\"tet --lzer 20 2 3 e\"}\n"));
    for (target, message) in [
        (
            "/?func=lzer&x=2&y=3",
            "func=lzer takes x, y and base, or x_re, x_im, y_re, y_im, base_re and base_im",
        ),
        (
            "/?func=pen&base=2&value=3",
            "unknown parameter \\\"value\\\": func=pen takes base and height, or",
        ),
        ("/?func=lzer&x=2&y=--lzinv&base=2", "y is not a number"),
    ] {
        let reply = server.get(target);
        assert_eq!(reply.status, 400, "{target}");
        assert!(reply.body.contains(message), "{target}: {}", reply.body);
    }
    assert_eq!(server.calls().len(), 7);

    // The form: the page starts every function with its fields, without a script too.
    let page = server.get("/");
    for func in [
        "tet", "ate", "ssrt", "pen", "plog", "proot", "lzer", "lzinv",
    ] {
        let radio = format!("<input type=\"radio\" name=\"func\" value=\"{func}\"");
        assert!(page.body.contains(&radio), "{func}");
    }
    assert!(page
        .body
        .contains("<b>Logarithmic zeration is not of that family</b>"));
    assert!(page
        .body
        .contains("is simply <i>a</i>&#8728;<i>b</i> = <i>b</i> + 1, with the\n    inverse"));
    let shown = server.get("/?format=html&func=lzinv&numbers=2&base=7&height=0.5&show=1");
    for part in [
        "<input type=\"radio\" name=\"func\" value=\"lzinv\" checked>",
        "<label for=\"x\">first operand x</label><input type=\"text\" id=\"x\" name=\"x\" value=\"3\" data-key=\"lzinv.x\"",
        "<label for=\"y\">second operand y</label><input type=\"text\" id=\"y\" name=\"y\" value=\"2\"",
        "<label for=\"base\">base b</label><input type=\"text\" id=\"base\" name=\"base\" value=\"7\"",
        "<p id=\"note\" class=\"note\">The fields of the form are now those of the chosen",
        // (below each field: what its number may be)
        "<p class=\"hint domain\">Any complex number but x itself: the result would be the \
         logarithm of 0.</p>",
        "<p class=\"hint domain\">Any complex number but 0 and 1. e is the natural base; with 2 \
         the zeration of x and x is x + 1.</p>",
        "<li data-for=\"pen.base\"><i>base b</i>: <span>At a whole height from -2 on: any base \
         of tet. At other heights: ",
    ] {
        assert!(shown.body.contains(part), "{part}\n{}", shown.body);
    }
    assert!(!shown.body.contains("name=\"height\""));
    assert_eq!(shown.body.matches("<p class=\"hint domain\">").count(), 3);
    let parts = server.get("/?format=html&func=lzer&numbers=4&show=1");
    for (name, value) in [
        ("x_re", "2"),
        ("x_im", "0"),
        ("y_re", "3"),
        ("y_im", "0"),
        ("base_re", "e"),
        ("base_im", "0"),
    ] {
        let field = format!("name=\"{name}\" value=\"{value}\"");
        assert!(parts.body.contains(&field), "{name}\n{}", parts.body);
    }
    assert!(parts
        .body
        .contains("<label for=\"y_im\">second operand y, imaginary part</label>"));
    assert_eq!(server.calls().len(), 7);
    let result = server.get("/?format=html&prec=20&func=lzer&numbers=2&x=2&y=3&base=e");
    for part in [
        "<h2 id=\"result-title\">Result: the value</h2>",
        "<dd id=\"re\">--lzer|20|2 3 e</dd>",
        ", returned from the cache</span>",
        "command: <code id=\"command\">tet --lzer 20 2 3 e</code><br>",
        "API: <a id=\"api\" href=\"/?prec=20&amp;func=lzer&amp;x=2&amp;y=3&amp;base=e\">",
    ] {
        assert!(result.body.contains(part), "{part}\n{}", result.body);
    }
    let pen = server.get("/?format=html&prec=9&func=proot&numbers=2&value=27&height=2");
    for part in [
        "<input type=\"radio\" name=\"func\" value=\"proot\" checked>",
        "<h2 id=\"result-title\">Result: the base</h2>",
        "<dd id=\"re\">--proot|9|27 2</dd>",
        "command: <code id=\"command\">tet --proot 9 27 2</code><br>",
    ] {
        assert!(pen.body.contains(part), "{part}\n{}", pen.body);
    }
    assert_eq!(server.calls().len(), 8);
}

#[test]
fn a_calculation_is_stopped_by_a_request_for_exactly_its_values() {
    let server = Server::start(&[("TET_WEB_WAIT", "1")]);
    let target = "/?func=tet&base=slow&height=1";
    // Nothing runs: nothing is stopped, and nothing is started.
    let none = server.get(&format!("{target}&stop=1"));
    assert_eq!(
        (none.status, none.body.as_str()),
        (
            200,
            "{\"func\":\"tet\",\"prec\":20,\"base\":\"slow\",\"height\":\"1\",\"stopped\":false,\
             \"message\":\"no calculation of exactly these values is running: nothing was \
             stopped\",\"command\":\"tet 20 slow 1\"}\n"
        )
    );
    assert!(server.calls().is_empty());
    assert!(server
        .logged(" STOP ")
        .ends_with("s STOP tet 20 slow 1: nothing to stop"));
    // A calculation of thirty seconds: its request stops waiting after one.
    let started = Instant::now();
    let first = server.get(target);
    assert_eq!((first.status, first.header("X-Cache")), (202, Some("MISS")));
    let pid = written_pid(&server, "tet.pid");
    assert!(runs(&pid));
    // Other values, another precision, another function, another way to
    // write a number: another calculation, and this one runs on.
    for other in [
        "/?func=tet&base=slow&height=2&stop=1",
        "/?func=tet&base=slow&height=1&prec=21&stop=1",
        "/?func=tet&base=slow&height=1.0&stop=1",
        "/?func=pen&base=slow&height=1&stop=1",
        "/?func=tet&base_re=slow&base_im=0&height_re=1&height_im=0&stop=1",
    ] {
        let reply = server.get(other);
        assert_eq!(reply.status, 200, "{other}");
        assert!(
            reply.body.contains("\"stopped\":false"),
            "{other}: {}",
            reply.body
        );
    }
    assert!(runs(&pid));
    assert!(server.get("/stats").body.contains("\"running\":1,"));
    // What is no request to stop is told so, and stops nothing.
    let wrong = server.get(&format!("{target}&stop=yes"));
    assert_eq!(wrong.status, 400);
    assert!(wrong
        .body
        .contains("stop is 1, to stop the calculation of exactly these values, not \\\"yes\\\""));
    assert!(runs(&pid));
    // Exactly its values: it is told to stop, and ends within a moment.
    let stop = server.get(&format!("{target}&format=text&stop=1"));
    assert_eq!(stop.status, 200);
    assert!(
        stop.body
            .starts_with("stopped: the calculation of exactly these values had run for ")
            && stop.body.ends_with(" and was told to stop\n"),
        "{}",
        stop.body
    );
    assert!(all_gone(&[&pid]));
    assert!(started.elapsed() < Duration::from_secs(20));
    assert!(server
        .logged(": told to stop after ")
        .contains(" STOP tet 20 slow 1: told to stop after "));
    // Nobody waited for it any more: its end is a line of the log.
    let done = server.logged(" - DONE tet 20 slow 1 -> 409 ");
    assert!(
        done.ends_with(
            ": the calculation was stopped on request after 1 s; ask again to calculate it"
        ) || done.contains(": the calculation was stopped on request after "),
        "{done}"
    );
    let stats = server.until("/stats", |reply| reply.body.contains("\"running\":0,"));
    assert!(stats.body.contains("\"entries\":0,"), "{}", stats.body);
    // A second request to stop finds nothing, and the same request again
    // calculates anew: what was stopped is not kept.
    let again = server.get(&format!("{target}&stop=1&format=text"));
    assert_eq!(
        again.body,
        "not running: no calculation of exactly these values is running: nothing was stopped\n"
    );
    std::fs::remove_file(server.directory.join("tet.pid")).unwrap();
    let anew = server.get(target);
    assert_eq!((anew.status, anew.header("X-Cache")), (202, Some("MISS")));
    let second = written_pid(&server, "tet.pid");
    assert_ne!(second, pid);

    // A request that waits for the calculation gets the answer that it was stopped.
    std::fs::remove_file(server.directory.join("tet.pid")).unwrap();
    let waiting = {
        let address = server.address.clone();
        std::thread::spawn(move || {
            let mut stream = TcpStream::connect(&address).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(60)))
                .unwrap();
            write!(
                stream,
                "GET /?func=tet&base=slow&height=5 HTTP/1.1\r\nHost: test\r\n\r\n"
            )
            .unwrap();
            let mut text = String::new();
            stream.read_to_string(&mut text).unwrap();
            text
        })
    };
    // (the two that run now: the one asked for anew, and this one, once
    // its program has begun)
    server.until("/stats", |reply| reply.body.contains("\"running\":2,"));
    let third = written_pid(&server, "tet.pid");
    let stopped = server.until("/?func=tet&base=slow&height=5&stop=1", |reply| {
        reply.body.contains("\"stopped\":true")
    });
    assert!(
        stopped.body.contains("\"running_seconds\":"),
        "{}",
        stopped.body
    );
    let reply = waiting.join().unwrap();
    assert!(reply.starts_with("HTTP/1.1 409 "), "{reply}");
    assert!(
        reply.contains(
            "\"error\":\"the calculation was stopped on request after 0 s; ask again to calculate \
             it\",\"status\":409,"
        ),
        "{reply}"
    );
    assert!(all_gone(&[&third]));

    // The page: the button sends the form with stop=1, with or without a script.
    let page = server.get("/?format=html&prec=20&func=tet&numbers=2&base=slow&height=1&stop=1");
    assert_eq!(page.status, 200);
    for part in [
        "<h2 id=\"result-title\">Stopped</h2>",
        "<p id=\"note\" class=\"note\">The calculation of exactly these values had run for ",
        " and was told to stop.</p>",
        "command: <code id=\"command\">tet 20 slow 1</code>",
        "name=\"base\" value=\"slow\"",
        "<button id=\"stop\" type=\"submit\" name=\"stop\" value=\"1\">Stop</button>",
    ] {
        assert!(page.body.contains(part), "{part}\n{}", page.body);
    }
    assert!(!page.body.contains("http-equiv") && !page.body.contains("data-running"));
    assert!(all_gone(&[&second]));
    let nothing = server.get("/?format=html&prec=20&func=tet&numbers=2&base=slow&height=1&stop=1");
    assert!(nothing
        .body
        .contains("<h2 id=\"result-title\">Nothing to stop</h2>"));
    // The fields of another choice: they are shown, and nothing is stopped or made.
    let fields = server.get("/?format=html&func=ate&numbers=2&base=slow&height=1&stop=1");
    assert!(fields
        .body
        .contains("The fields of the form are now those of the chosen"));

    // The other program.
    let run = server.get("/sm?expr=slow");
    assert_eq!(run.status, 202);
    let pid = written_pid(&server, "sm.pid");
    assert!(runs(&pid));
    let other = server.get("/sm?expr=slow&digits=40&stop=1");
    assert!(other.body.contains("\"stopped\":false"), "{}", other.body);
    assert!(runs(&pid));
    let stop = server.get("/sm?expr=slow&stop=1");
    assert_eq!(stop.status, 200);
    assert!(
        stop.body.starts_with(
            "{\"expr\":\"slow\",\"mode\":\"both\",\"domain\":\"complex\",\"stopped\":true,"
        ),
        "{}",
        stop.body
    );
    assert!(stop
        .body
        .ends_with(",\"command\":\"symbolic-math slow\"}\n"));
    assert!(all_gone(&[&pid]));
    let page = server.get("/sm?format=html&expr=slow&digits=&mode=both&domain=complex&stop=1");
    assert!(page
        .body
        .contains("<h2 id=\"sm-title\">Nothing to stop</h2>"));
    assert_eq!(server.calls().len(), 3);
}

#[test]
fn the_page_of_a_calculation_that_still_runs_asks_again() {
    let server = Server::start(&[("TET_WEB_WAIT", "1")]);
    let target = "/?format=html&prec=20&func=tet&numbers=2&base=longer&height=7";
    let started = Instant::now();
    let first = server.get(target);
    assert!(started.elapsed() >= Duration::from_secs(1));
    assert_eq!((first.status, first.header("X-Cache")), (200, Some("MISS")));
    for part in [
        // Without scripts the browser asks again, or its user does; with
        // them the script of the page does.
        "<noscript><meta http-equiv=\"refresh\" content=\"5; url=/?format=html&amp;prec=20&amp;\
         func=tet&amp;numbers=2&amp;base=longer&amp;height=7&amp;again=1\"></noscript>\n<title>",
        "<section id=\"result\" data-running=\"5\">\n  <h2 id=\"result-title\">Still calculating</h2>",
        "<p id=\"note\" class=\"note\">The calculation is taking longer than 1 s and continues on \
         this server: ask the same again later for the result; it may take up to 3 hours. This \
         page asks again every 5 seconds; in a browser that does not, follow the link.</p>",
        "<p id=\"again\"><a href=\"/?format=html&amp;prec=20&amp;func=tet&amp;numbers=2&amp;\
         base=longer&amp;height=7&amp;again=1\">Ask again now</a> or <a id=\"stop-link\" \
         href=\"/?format=html&amp;prec=20&amp;func=tet&amp;numbers=2&amp;base=longer&amp;height=7&amp;\
         stop=1\">stop this calculation</a></p>",
        "command: <code id=\"command\">tet 20 longer 7</code>",
    ] {
        assert!(first.body.contains(part), "{part}\n{}", first.body);
    }
    // The page asks again at the address that it was given for that, and
    // gets the next one.
    let second = server.at_once(&format!("{target}&again=1"));
    assert_eq!(second.header("X-Cache"), Some("WAIT"));
    assert!(second
        .body
        .contains("class=\"note\">This calculation is already running, for "));
    assert_eq!(
        second.body.matches("&amp;height=7&amp;again=2\"").count(),
        2
    );
    let result = server.until(target, |reply| !reply.body.contains("data-running"));
    assert!(
        result.body.contains("<dd id=\"re\">7</dd>"),
        "{}",
        result.body
    );
    assert!(!result.body.contains("http-equiv") && !result.body.contains("id=\"again\""));
    assert_eq!(server.calls(), ["-q 20 longer 7"]);
}

#[test]
fn the_log_tells_what_was_asked_and_what_was_returned() {
    let server = Server::start(&[]);
    let banner = server.logged(" tet-web listening on ");
    let jobs = std::thread::available_parallelism().unwrap().get().max(4);
    assert!(
        banner.contains(&format!(" tet-web listening on {}: tet=", server.address))
            && banner.ends_with(&format!(
                " revision=\"\"; a request waits 2 minutes, a calculation may take 3 hours, {jobs} \
                 at a time, threads of one tet: one, its memory: unlimited, its niceness: that of \
                 the server"
            )),
        "{banner}"
    );
    let target = "/?prec=20&func=ate&base=2&value=65536";
    server.get(target);
    let line = server.logged(" MISS ");
    let (time, rest) = line.split_once(' ').unwrap();
    // 2026-11-14T08:15:00Z
    assert_eq!((time.len(), &time[10..11], &time[19..]), (20, "T", "Z"));
    assert!(
        rest.starts_with(&format!("127.0.0.1 GET {target} -> 200 0."))
            && rest.contains("s MISS 0.")
            && rest.ends_with("s tet --ate 20 2 65536 = --ate|20|2 65536 serial"),
        "{line}"
    );
    // The proxy on the machine names the client that it speaks for.
    server.ask("GET", target, "X-Forwarded-For: 203.0.113.9, 10.0.0.1\r\n");
    let line = server.logged(" HIT ");
    assert!(
        line.contains(&format!(" 203.0.113.9 GET {target} -> 200 0."))
            && line.ends_with("s tet --ate 20 2 65536 = --ate|20|2 65536 serial"),
        "{line}"
    );
    // The page of a form is a request for a calculation like any other.
    server.get("/?format=html&func=ssrt&numbers=2&value=16&height=3");
    let line = server.logged(" tet --ssrt 20 16 3 = ");
    assert!(
        line.contains(" GET /?format=html&func=ssrt&numbers=2&value=16&height=3 -> 200 ")
            && line.ends_with(" = --ssrt|20|16 3 serial"),
        "{line}"
    );
    // What tet refused, and what never reached it.
    server.get("/?func=tet&base=refuse&height=1");
    let line = server.logged(" -> 422 ");
    assert!(
        line.ends_with("s tet 20 refuse 1: invalid number \"refuse\": unknown name refuse"),
        "{line}"
    );
    server.get("/?func=exp");
    let line = server.logged(" -> 400 ");
    assert!(
        line.ends_with("s rejected: func is tet, ate, slog, sroot, ssrt, pen, plog, proot, lzer or lzinv, not \"exp\""),
        "{line}"
    );
    // Another request has its line without more.
    server.get("/healthz");
    let line = server.logged(" GET /healthz ");
    let (_, took) = line.split_once(" GET /healthz -> 200 ").unwrap();
    let seconds = took
        .strip_suffix('s')
        .and_then(|took| took.parse::<f64>().ok());
    assert!(seconds.is_some(), "{line}");
}

#[test]
fn the_settings_file_is_read_again_when_it_changes() {
    let directory = fixture_directory();
    let file = directory.join("tet-web.conf");
    std::fs::write(&file, "# The limits.\nTET_WEB_TIMEOUT=1h\nTET_WEB_WAIT=1\n").unwrap();
    // The file is above the environment.
    let server = Server::start_in(
        directory,
        &[
            ("TET_WEB_CONFIG", file.to_str().unwrap()),
            ("TET_WEB_TIMEOUT", "50"),
            ("TET_WEB_JOBS", "3"),
        ],
    );
    let limits = |server: &Server| {
        let status = server.get("/status").body;
        let (_, limits) = status.rsplit_once("\nlimits: ").unwrap();
        limits.trim_end().to_string()
    };
    let hour = "a request waits 1 s, a calculation may take 1 hour";
    assert_eq!(limits(&server), hour);
    assert!(server
        .logged(" tet-web listening on ")
        .contains(&format!("; {hour}, 3 at a time, ")));
    let target = "/?func=tet&base=slow&height=1&format=text";
    assert_eq!(server.get(target).status, 202);
    assert!(slow_process_runs(&server));

    // A lower limit ends the calculation that runs beyond it, without a
    // restart of the server.
    std::fs::write(&file, "TET_WEB_TIMEOUT=2\nTET_WEB_WAIT=1\n").unwrap();
    let stopped = server.until(target, |reply| reply.status != 202);
    assert_eq!(
        (stopped.status, stopped.body.as_str()),
        (
            504,
            "error: no result within 2 s, the limit of this server; tet itself has no limit: \
             build it and run the command\n"
        )
    );
    assert!(!slow_process_runs(&server));
    let line = server.logged(" - SETTINGS ");
    assert!(
        line.ends_with(
            " - SETTINGS a request waits 1 s, a calculation may take 2 s, 3 at a time, threads \
             of one tet: one, its memory: unlimited, its niceness: that of the server"
        ),
        "{line}"
    );
    assert_eq!(
        limits(&server),
        "a request waits 1 s, a calculation may take 2 s"
    );
    assert!(server
        .get("/stats")
        .body
        .contains("\"limits\":{\"wait_seconds\":1,\"timeout_seconds\":2,\"jobs\":3}"));
    // What the limit stopped is kept.
    assert_eq!(server.get(target).header("X-Cache"), Some("HIT"));
    assert_eq!(server.calls().len(), 1);

    // A file that cannot be read as settings changes nothing, and the log
    // says why.
    std::fs::write(&file, "TET_WEB_TIMEOUT=soon\n").unwrap();
    let line = server.logged(" - SETTINGS not changed: ");
    assert!(
        line.contains(&format!(
            " - SETTINGS not changed: {}: TET_WEB_TIMEOUT=\"soon\" is not a time",
            file.display()
        )),
        "{line}"
    );
    assert_eq!(
        limits(&server),
        "a request waits 1 s, a calculation may take 2 s"
    );

    // With a higher limit the calculation may end: what was stopped below
    // it is asked for again.
    std::fs::write(
        &file,
        "TET_WEB_TIMEOUT=1h\nTET_WEB_WAIT=1\nTET_WEB_JOBS=5\n",
    )
    .unwrap();
    let started = Instant::now();
    while limits(&server) != hour {
        assert!(started.elapsed() < Duration::from_secs(10));
        std::thread::sleep(Duration::from_millis(100));
    }
    assert!(server
        .get("/status")
        .body
        .contains("\ncalculations: 0 running, at most 5 at a time\n"));
    let again = server.get(target);
    assert_eq!((again.status, again.header("X-Cache")), (202, Some("MISS")));
    assert_eq!(server.calls().len(), 2);
    assert!(slow_process_runs(&server));
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
#[test]
fn a_child_gets_its_threads_and_its_memory_limit() {
    let server = Server::start(&[("TET_WEB_THREADS", "3"), ("TET_WEB_MEMORY_MB", "512")]);
    let threads = server.get("/?func=tet&base=2&height=3&format=text");
    assert_eq!(threads.body, "tet|20|2 3\n3\n");
    // The address space in kilobytes.
    let memory = server.get("/?func=tet&base=memory&height=1&format=text");
    assert_eq!(memory.body, "524288\n0\n");
    // Without the setting the limit is the one that the server has itself.
    let own = forked(|| Command::new("sh").args(["-c", "ulimit -v"]).output()).unwrap();
    let own = String::from_utf8_lossy(&own.stdout).trim().to_string();
    let free = Server::start(&[]);
    let memory = free.get("/?func=tet&base=memory&height=1&format=text");
    assert_eq!(memory.body, format!("{own}\n0\n"));
}

#[cfg(any(target_os = "linux", target_os = "freebsd"))]
#[test]
fn a_child_is_nicer_than_the_server_when_that_is_asked() {
    let own = forked(|| {
        Command::new("ps")
            .args(["-o", "nice=", "-p", &std::process::id().to_string()])
            .output()
    })
    .unwrap();
    let own: i32 = String::from_utf8_lossy(&own.stdout).trim().parse().unwrap();
    let ask = |server: &Server| server.get("/?func=tet&base=nice&height=1&format=text");
    assert_eq!(ask(&Server::start(&[])).body, format!("{own}\n0\n"));
    // The niceness is the one asked for, unless the server is nicer already.
    let nicer = Server::start(&[("TET_WEB_NICE", "7")]);
    assert_eq!(ask(&nicer).body, format!("{}\n0\n", own.max(7)));
}

#[test]
fn settings_that_cannot_work_end_the_server_at_once() {
    let directory = fixture_directory();
    let file = directory.join("bad.conf");
    std::fs::write(&file, "TET_WEB_TIMEOUT=3h\nTET_WEB_LISTEN=0.0.0.0:80\n").unwrap();
    let file = file.to_str().unwrap().to_string();
    let named = format!("{file}: line 2: TET_WEB_LISTEN is not a setting of this file");
    for (settings, reason) in [
        (
            &[("TET_WEB_TET", "/nonexistent/tet")][..],
            "could not be run",
        ),
        (&[("TET_WEB_JOBS", "0")], "TET_WEB_JOBS must be at least 1"),
        (&[("TET_WEB_WAIT", "0")], "TET_WEB_WAIT=\"0\" is not a time"),
        (&[("TET_WEB_NICE", "21")], "TET_WEB_NICE is at most 20"),
        (
            &[("TET_WEB_TIMEOUT", "soon")],
            "TET_WEB_TIMEOUT=\"soon\" is not a time: a whole number of seconds, at least 1, or \
             of minutes, hours or days as in 90m, 3h, 2d",
        ),
        (
            &[("TET_WEB_CACHE_MB", "much")],
            "TET_WEB_CACHE_MB=\"much\" is not a valid value",
        ),
        (&[("TET_WEB_CONFIG", file.as_str())], named.as_str()),
        (&[("TET_WEB_LISTEN", "nowhere")], "cannot listen on nowhere"),
    ] {
        let output = forked(|| command(&directory, settings).output()).unwrap();
        assert_eq!(output.status.code(), Some(1), "{settings:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.starts_with("tet-web: ") && stderr.contains(reason),
            "{stderr}"
        );
    }
    let usage = forked(|| command(&directory, &[]).arg("--help").output()).unwrap();
    assert_eq!(usage.status.code(), Some(2));
    let usage = String::from_utf8_lossy(&usage.stdout);
    assert!(usage.starts_with("Usage: tet-web") && usage.contains("TET_WEB_CONFIG"));
    let _ = std::fs::remove_dir_all(&directory);
}

/// The command lines with which the script in the place of `symbolic-math`
/// was run.
fn sm_calls(server: &Server) -> Vec<String> {
    std::fs::read_to_string(server.directory.join("sm.calls"))
        .unwrap_or_default()
        .lines()
        .map(str::to_string)
        .collect()
}

/// The name that a reply of the API gives to its run.
fn run_id(body: &str) -> String {
    body.split("\"id\":\"")
        .nth(1)
        .and_then(|rest| rest.split('"').next())
        .unwrap_or_else(|| panic!("no id in {body}"))
        .to_string()
}

#[test]
fn symbolic_math_runs_on_its_inputs_and_what_it_printed_is_kept() {
    let server = Server::start(&[]);
    let first = server.get("/sm?expr=1%2B1%0Ax^2=4&digits=40&mode=numeric&domain=real");
    assert_eq!(first.status, 200, "{}", first.body);
    assert_eq!(
        first.header("Content-Type"),
        Some("application/json; charset=utf-8")
    );
    assert_eq!(first.header("X-Cache"), Some("MISS"));
    assert_eq!(first.header("Cache-Control"), Some("no-store"));
    for part in [
        "{\"expr\":\"1+1\\nx^2=4\",\"digits\":40,\"mode\":\"numeric\",\"domain\":\"real\",",
        "\"output\":\"options: -d 40 -n -r\\n= 1+1\\n= x^2=4\\n\",\"files\":[],\"ok\":true,",
        ",\"cached\":false,\"command\":\"symbolic-math -d 40 -n -r 1+1 'x^2=4'\"}\n",
    ] {
        assert!(first.body.contains(part), "{part}\n{}", first.body);
    }
    // The same again is not run again; a plus sign is a plus sign.
    let again = server.get("/sm?expr=1+1%0Ax^2=4&digits=40&mode=numeric&domain=real&format=text");
    assert_eq!((again.status, again.header("X-Cache")), (200, Some("HIT")));
    assert_eq!(again.body, "options: -d 40 -n -r\n= 1+1\n= x^2=4\n");
    assert_eq!(sm_calls(&server), ["-d 40 -n -r"]);
    // Without options; the lines of a form end with \r\n.
    let plain = server.get("/sm?expr=a%0D%0A%0D%0Ab%20c%0D%0A&format=text");
    assert_eq!(plain.body, "options: \n= a\n= b c\n");
    // An error of an input stands among the results, and the status says so.
    let failed = server.get("/sm?expr=one%0Afail%0Atwo");
    assert_eq!(failed.status, 422);
    assert!(failed.body.contains(
        "\"output\":\"options: \\n= one\\nerror: no such thing\\n= two\\n\",\"files\":[],\"ok\":false,\"status\":422,"
    ));
    assert_eq!(
        server.get("/sm?expr=one%0Afail%0Atwo&format=text").body,
        "options: \n= one\nerror: no such thing\n= two\n"
    );
    // The run has a directory of its own and an environment of its own.
    let own = server.get("/sm?expr=where%0Aenv&format=text");
    let lines: Vec<&str> = own.body.lines().collect();
    assert_eq!(lines[1], "a directory of its own", "{}", own.body);
    assert_eq!(lines[2], "HOME=the directory");
    assert!(lines[3].starts_with("PATH=") && lines[3].ends_with(":/usr/local/bin:/usr/bin:/bin"));
    assert_eq!(
        &lines[4..],
        ["SYMBOLIC_MATH_SANDBOX=48", "TMPDIR=the directory"]
    );
    let line = server.logged("fail%0Atwo -> 422 ");
    assert!(line.contains(" MISS "), "{line}");
    assert!(
        line.ends_with(
            "symbolic-math one fail two = 4 line(s), 0 file(s), with an error: options: "
        ),
        "{line}"
    );
    // The cache of the server lists the runs next to the numbers of tet.
    let cache = server.ask("GET", "/cache", "").body;
    assert!(
        cache.contains("f=symbolic-math -d 40 -n -r expr='1+1; x^2=4' lines=3 files=0\n"),
        "{cache}"
    );
}

#[test]
fn the_files_of_a_run_are_served() {
    let server = Server::start(&[]);
    let run = server.get("/sm?expr=file%20plot.png%0Afile%20data.csv%0Afile%20walk.jxl");
    assert_eq!(run.status, 200, "{}", run.body);
    let id = run_id(&run.body);
    assert_eq!(id.len(), 32);
    assert!(
        run.body.contains(&format!(
            "\"files\":[{{\"name\":\"data.csv\",\"bytes\":17,\"url\":\"/sm/file/{id}/data.csv\"}},\
         {{\"name\":\"plot.png\",\"bytes\":17,\"url\":\"/sm/file/{id}/plot.png\"}},\
         {{\"name\":\"walk.jxl\",\"bytes\":17,\"url\":\"/sm/file/{id}/walk.jxl\"}}]"
        )),
        "{}",
        run.body
    );
    let picture = server.get(&format!("/sm/file/{id}/plot.png"));
    assert_eq!(
        (picture.status, picture.body.as_str()),
        (200, "BYTES of plot.png")
    );
    assert_eq!(picture.header("Content-Type"), Some("image/png"));
    assert_eq!(picture.header("Content-Disposition"), None);
    assert_eq!(picture.header("X-Content-Type-Options"), Some("nosniff"));
    let download = server.get(&format!("/sm/file/{id}/plot.png?download=1"));
    assert_eq!(
        download.header("Content-Disposition"),
        Some("attachment; filename=\"plot.png\"")
    );
    let other = server.get(&format!("/sm/file/{id}/walk.jxl"));
    assert_eq!(other.header("Content-Type"), Some("image/jxl"));
    let data = server.get(&format!("/sm/file/{id}/data.csv"));
    assert_eq!(
        data.header("Content-Type"),
        Some("text/plain; charset=utf-8")
    );
    let output = server.get(&format!("/sm/output/{id}"));
    assert_eq!(output.status, 200);
    assert_eq!(
        output.body,
        "options: \nsaved plot.png\nsaved data.csv\nsaved walk.jxl\n"
    );
    assert_eq!(
        output.header("Content-Disposition"),
        Some(format!("attachment; filename=\"symbolic-math-{}.txt\"", &id[..8]).as_str())
    );
    // What is not there: another run, another file, a name that is no name.
    for path in [
        format!("/sm/file/{id}/none.png"),
        format!("/sm/file/{id}/.output"),
        format!("/sm/file/{id}/..%2Ftet"),
        format!("/sm/file/{}/plot.png", "0".repeat(32)),
        "/sm/file/".to_string(),
        "/sm/output/nothing".to_string(),
    ] {
        let reply = server.get(&path);
        assert_eq!(reply.status, 404, "{path}");
        assert!(
            reply.body.starts_with("this run is not kept any more"),
            "{path}"
        );
    }
    // The page shows the pictures and has the files to download.
    let page = server.get("/sm?format=html&expr=file+plot.png%0D%0Afile+data.csv%0D%0Afile+walk.jxl&digits=&mode=both&domain=complex");
    assert_eq!((page.status, page.header("X-Cache")), (200, Some("HIT")));
    for part in [
        "<h2 id=\"sm-title\">Result</h2>".to_string(),
        "<pre id=\"sm-output\">options: \nsaved plot.png\nsaved data.csv\nsaved walk.jxl\n</pre>".to_string(),
        format!("<li><a href=\"/sm/file/{id}/data.csv?download=1\">data.csv</a> (file, 17 bytes)</li>"),
        format!("<li><a href=\"/sm/file/{id}/plot.png?download=1\">plot.png</a> (PNG picture, 17 bytes)\n      <img class=\"picture\" src=\"/sm/file/{id}/plot.png\" alt=\"plot.png\"></li>"),
        format!("<a href=\"/sm/file/{id}/walk.jxl?download=1\">walk.jxl</a> (JPEG XL picture; few browsers show this format: download it, 17 bytes)</li>"),
        format!("<a id=\"sm-download\" href=\"/sm/output/{id}\">Download the output</a> as a text file"),
        "command: <code id=\"sm-command\">symbolic-math &#39;file plot.png&#39; &#39;file data.csv&#39; &#39;file walk.jxl&#39;</code>".to_string(),
        "returned from the cache".to_string(),
        // The form of tet is on the page as it starts.
        "<form id=\"form\" method=\"get\" action=\"/\" novalidate autocomplete=\"off\">".to_string(),
        "<section id=\"result\"></section>".to_string(),
    ] {
        assert!(page.body.contains(&part), "{part}\n{}", page.body);
    }
    assert_eq!(sm_calls(&server).len(), 1);
}

#[test]
fn the_page_has_the_form_of_symbolic_math_and_its_help() {
    let server = Server::start(&[]);
    let page = server.get("/");
    for part in [
        "<section class=\"tool\" id=\"tet\">",
        "<section class=\"tool\" id=\"sm\">",
        "<form id=\"sm-form\" method=\"get\" action=\"/sm\" novalidate autocomplete=\"off\">",
        "<textarea id=\"expr\" name=\"expr\" rows=\"7\" spellcheck=\"false\" autocapitalize=\"off\">x^2 - 5x + 6 = 0\nintegrate(x^2*e^(-x), x, 0, inf)\nN(pi, 50)</textarea>",
        "<input id=\"digits\" name=\"digits\" type=\"number\" min=\"1\" step=\"1\" value=\"\"",
        "<input type=\"radio\" name=\"mode\" value=\"both\" checked>",
        "<input type=\"radio\" name=\"domain\" value=\"complex\" checked>",
        "<button id=\"sm-calculate\" type=\"submit\">Calculate</button>",
        "<section id=\"sm-result\"></section>",
        "<a class=\"example\" href=\"/sm?format=html&amp;expr=x%5E2%20-%205x%20%2B%206%20%3D%200%0Asin(x)%20%3D%200%0Ax%5E5%20%2B%20x%20%3D%20i\">solve</a>",
        "<a href=\"sm/help\">the full help of <code>symbolic-math --help</code></a>",
        "<a href=\"https://github.com/lukaszgryglicki/symbolic-math\">symbolic-math</a> (AGPL-3.0)",
    ] {
        assert!(page.body.contains(part), "{part}\n{}", page.body);
    }
    // The address of the other program alone is the page too.
    assert_eq!(server.get("/sm").body, page.body);
    // The form as a browser without scripts sends it, with other choices.
    let sent = server.get("/sm?format=html&expr=2*3&digits=50&mode=exact&domain=quaternion");
    for part in [
        "<textarea id=\"expr\" name=\"expr\" rows=\"7\" spellcheck=\"false\" autocapitalize=\"off\">2*3</textarea>",
        "name=\"digits\" type=\"number\" min=\"1\" step=\"1\" value=\"50\"",
        "<input type=\"radio\" name=\"mode\" value=\"exact\" checked>",
        "<input type=\"radio\" name=\"domain\" value=\"quaternion\" checked>",
        "<pre id=\"sm-output\">options: -d 50 -e -q\n= 2*3\n</pre>",
        "API: <a id=\"sm-api\" href=\"/sm?expr=2*3&amp;digits=50&amp;mode=exact&amp;domain=quaternion\">/sm?expr=2*3&amp;digits=50&amp;mode=exact&amp;domain=quaternion</a>",
    ] {
        assert!(sent.body.contains(part), "{part}\n{}", sent.body);
    }
    // What is no run is said on the page, with the status of the API.
    let refused = server.get("/sm?format=html&expr=1&digits=many");
    assert_eq!(refused.status, 200);
    assert!(refused.body.contains(
        "<p id=\"sm-error\" class=\"error\">digits is a whole number from 1 to 1000000, not &quot;many&quot; (HTTP 400)</p>"
    ));
    let empty = server.get("/sm?format=html&expr=&digits=");
    assert!(empty.body.contains("<section id=\"sm-result\"></section>"));
    for (path, kind, text) in [
        (
            "/sm/help",
            "text/html; charset=utf-8",
            "<pre>Usage: symbolic-math (a script for the tests) &lt;x&gt;\n\nExamples: each line",
        ),
        (
            "/sm/help.txt",
            "text/plain; charset=utf-8",
            "Usage: symbolic-math (a script for the tests) <x>\n",
        ),
        (
            "/sm/functions",
            "text/plain; charset=utf-8",
            "the functions\n",
        ),
        (
            "/sm/constants",
            "text/plain; charset=utf-8",
            "the constants\n",
        ),
        ("/sm/units", "text/plain; charset=utf-8", "the units\n"),
    ] {
        let reply = server.get(path);
        assert_eq!(reply.status, 200, "{path}");
        assert_eq!(reply.header("Content-Type"), Some(kind), "{path}");
        assert!(reply.body.contains(text), "{path}: {}", reply.body);
    }
    // Every line of examples of the help is a link that runs it: on a page
    // of their own, which the page of the programs shows in a frame.
    for part in [
        "<details id=\"sm-all\">\n<summary>All 3 lines of examples of the help, under 2 headings (a click runs a line)</summary>",
        "<iframe id=\"sm-all-frame\" src=\"/sm/examples\" loading=\"lazy\" title=\"All the examples of the help of symbolic-math\"></iframe>",
    ] {
        assert!(page.body.contains(part), "{part}\n{}", page.body);
    }
    assert!(page
        .header("Content-Security-Policy")
        .is_some_and(|policy| policy.contains("frame-src 'self'")
            && policy.contains("frame-ancestors 'none'")));
    let examples = server.get("/sm/examples");
    assert_eq!(examples.status, 200);
    assert_eq!(
        examples.header("Content-Type"),
        Some("text/html; charset=utf-8")
    );
    assert_eq!(
        examples.header("Content-Security-Policy"),
        Some("default-src 'none'; style-src 'self'; img-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'self'")
    );
    for part in [
        "<summary>Sums and a remark <small>(2)</small></summary>",
        "<li><a class=\"example\" target=\"_top\" href=\"/sm?format=html&amp;expr=1%2B1%0Ax%5E2%3D4#sm-result\">1+1; x^2=4</a> <small>two inputs</small></li>",
        "<li><a class=\"example\" target=\"_top\" href=\"/sm?format=html&amp;expr=2*3&amp;digits=40&amp;mode=numeric&amp;domain=real#sm-result\">-d 40 -n -r 2*3</a></li>",
        "<summary>Files <small>(1)</small></summary>",
        "<li><a class=\"example\" target=\"_top\" href=\"/sm?format=html&amp;expr=file%20plot.png#sm-result\">file plot.png</a> <small>a picture</small></li>",
    ] {
        assert!(examples.body.contains(part), "{part}\n{}", examples.body);
    }
    // Such a link is the form as a browser without scripts sends it.
    let ran = server.get("/sm?format=html&expr=2*3&digits=40&mode=numeric&domain=real");
    assert!(
        ran.body
            .contains("<pre id=\"sm-output\">options: -d 40 -n -r\n= 2*3\n</pre>"),
        "{}",
        ran.body
    );
    for (target, message) in [
        ("/sm?expr=", "expr is empty"),
        ("/sm?digits=5", "expr is missing"),
        (
            "/sm?expr=1&digits=0",
            "digits is a whole number from 1 to 1000000",
        ),
        ("/sm?expr=1&mode=fast", "mode is both, numeric or exact"),
        ("/sm?expr=1&base=2", "unknown parameter \\\"base\\\""),
        ("/sm?expr=%ZZ", "broken escape"),
    ] {
        let reply = server.get(target);
        assert_eq!(reply.status, 400, "{target}");
        assert!(reply.body.contains(message), "{target}: {}", reply.body);
    }
    assert_eq!(sm_calls(&server), ["-d 50 -e -q", "-d 40 -n -r"]);
}

#[test]
fn a_run_of_symbolic_math_ends_at_the_time_limit_and_continues_when_it_takes_longer() {
    let server = Server::start(&[("TET_WEB_TIMEOUT", "1")]);
    let started = Instant::now();
    let reply = server.get("/sm?expr=slow&format=text");
    assert!(
        started.elapsed() >= Duration::from_secs(1) && started.elapsed() < Duration::from_secs(10)
    );
    assert_eq!((reply.status, reply.header("X-Cache")), (504, Some("MISS")));
    assert!(reply.body.starts_with("error: no result within 1 s, "));
    let pid = std::fs::read_to_string(server.directory.join("sm.pid")).unwrap();
    assert!(!runs(&pid));
    drop(server);
    let server = Server::start(&[("TET_WEB_WAIT", "1")]);
    let first = server.get("/sm?expr=longer");
    assert_eq!((first.status, first.header("X-Cache")), (202, Some("MISS")));
    assert!(
        first.body.contains("\"running\":true")
            && first.body.contains("\"command\":\"symbolic-math longer\"")
    );
    let page = server.get("/sm?format=html&expr=longer&digits=&mode=both&domain=complex");
    for part in [
        "<h2 id=\"sm-title\">Still calculating</h2>",
        "<section id=\"sm-result\" data-running=\"5\">",
        "<noscript><meta http-equiv=\"refresh\" content=\"5; url=/sm?format=html&amp;expr=longer&amp;digits=&amp;mode=both&amp;domain=complex&amp;again=1\"></noscript>",
        "<p id=\"sm-again\"><a href=\"/sm?format=html&amp;expr=longer&amp;digits=&amp;mode=both&amp;domain=complex&amp;again=1\">Ask again now</a> or <a id=\"sm-stop-link\" href=\"/sm?format=html&amp;expr=longer&amp;digits=&amp;mode=both&amp;domain=complex&amp;stop=1\">stop this calculation</a></p>",
    ] {
        assert!(page.body.contains(part), "{part}\n{}", page.body);
    }
    let done = server.until("/sm?expr=longer&format=text", |reply| reply.status == 200);
    assert_eq!(done.body, "options: \ndone\n");
    assert_eq!(sm_calls(&server), [""]);
    // A run that the system stopped, and one that prints without end
    // (either may take longer than the second that a request waits).
    let crashed = server.until("/sm?expr=crash", |reply| reply.status != 202);
    assert_eq!(crashed.status, 500);
    assert!(
        crashed
            .body
            .contains("symbolic-math was stopped by the system"),
        "{}",
        crashed.body
    );
    let big = server.until("/sm?expr=big&format=text", |reply| reply.status != 202);
    assert_eq!(big.status, 200);
    assert!(
        big.body.len() < 4_300_000
            && big.body.ends_with(
                "\nnote: the output is longer than the 4 MiB that this server returns\n"
            )
    );
}

#[test]
fn without_symbolic_math_the_page_says_so() {
    let directory = fixture_directory();
    let mut command = command(&directory, &[]);
    command.env_remove("TET_WEB_SM").env("PATH", &directory);
    let mut child = forked(|| command.spawn()).unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let first = lines.next().expect("the server printed nothing").unwrap();
    assert!(first.contains(" symbolic-math=none "), "{first}");
    let address = first
        .split("listening on ")
        .nth(1)
        .and_then(|rest| rest.split(": ").next())
        .unwrap()
        .to_string();
    let server = Server {
        directory,
        child,
        address,
        log: Arc::new(Mutex::new(vec![first])),
    };
    let reply = server.get("/sm?expr=1");
    assert_eq!(reply.status, 503);
    assert!(reply
        .body
        .contains("symbolic-math is not installed on this server"));
    let page = server.get("/sm?format=html&expr=1");
    assert!(page.body.contains(
        "<p id=\"sm-error\" class=\"error\">symbolic-math is not installed on this server (HTTP 503)</p>"
    ));
    assert_eq!(server.get("/sm/help").status, 503);
    assert_eq!(server.get("/sm/examples").status, 503);
    assert!(!server.get("/").body.contains("sm-all"));
    // tet works as ever.
    assert_eq!(
        server.get("/?func=tet&base=2&height=3&format=text").body,
        "tet|20|2 3\nserial\n"
    );
}

/// What `/stats` says was counted, without the day the counting began.
fn counted(server: &Server) -> String {
    let stats = server.get("/stats").body;
    let (_, counted) = stats
        .split_once("\"counted\":{\"since\":\"")
        .unwrap_or_else(|| panic!("nothing counted in {stats}"));
    let (since, rest) = counted.split_once("\",").unwrap();
    // 2026-11-14T08:15:00Z
    assert_eq!((since.len(), &since[10..11], &since[19..]), (20, "T", "Z"));
    let (counted, _) = rest.split_once("},\"limits\":").unwrap();
    counted.to_string()
}

#[test]
fn the_requests_for_calculations_and_their_clients_are_counted_and_kept_in_a_file() {
    let kept = std::env::temp_dir().join(format!("tet-web-test-counter-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&kept);
    std::fs::create_dir(&kept).unwrap();
    let file = kept.join("counter");
    let settings = [("TET_WEB_COUNTER", file.to_str().unwrap())];
    let server = Server::start(&settings);
    assert_eq!(
        counted(&server),
        "\"tet\":0,\"symbolic_math\":0,\"clients\":0,\"tet_clients\":0,\
         \"symbolic_math_clients\":0,\"more_clients\":false"
    );
    let page = server.get("/").body;
    let (_, sentence) = page.split_once("<p id=\"counted\">Counted since ").unwrap();
    assert!(
        sentence[10..].starts_with(
            ": 0 requests to <code>tet</code> and 0 to <code>symbolic-math</code>, from 0 \
             different clients.</p>"
        ),
        "{sentence}"
    );
    let from = |address: &str| format!("X-Forwarded-For: {address}\r\n");
    // A calculation, the same one again from the cache, and the page of a form.
    let tet = "/?func=tet&base=2&height=3";
    assert_eq!(server.ask("GET", tet, &from("203.0.113.5")).status, 200);
    let status = server.get("/status").body;
    assert!(
        status.lines().nth(1).unwrap().ends_with(
            "Z: 1 request to tet from 1 client, 0 to symbolic-math from 0, 1 client in all"
        ),
        "{status}"
    );
    assert_eq!(
        server
            .ask("GET", tet, &from("203.0.113.5, 10.0.0.1"))
            .status,
        200
    );
    let form = "/?format=html&func=ssrt&numbers=2&value=16&height=3";
    assert_eq!(server.ask("GET", form, &from("203.0.113.9")).status, 200);
    // The other program, at its API and as the page of its form.
    assert_eq!(
        server
            .ask("GET", "/sm?expr=1%2B1", &from("203.0.113.9"))
            .status,
        200
    );
    let form = "/sm?format=html&expr=2&digits=&mode=both&domain=complex";
    assert_eq!(server.ask("GET", form, &from("198.51.100.7")).status, 200);
    // Two addresses of one network of IPv6 are one client; a request that no proxy
    // passed on comes from this machine.
    assert_eq!(server.ask("GET", tet, &from("2001:db8:1:2::1")).status, 200);
    assert_eq!(
        server.ask("GET", tet, &from("2001:db8:1:2:3:4:5:6")).status,
        200
    );
    assert_eq!(server.get("/sm?expr=3").status, 200);
    // What tet refuses was asked of it; what never reached a program was not, and
    // neither were the pages, the files and the counters themselves.
    assert_eq!(
        server
            .ask(
                "GET",
                "/?func=tet&base=refuse&height=1",
                &from("203.0.113.5")
            )
            .status,
        422
    );
    assert_eq!(
        server.ask("GET", "/?func=exp", &from("192.0.2.200")).status,
        400
    );
    assert_eq!(
        server.ask("GET", "/sm?expr=", &from("192.0.2.201")).status,
        400
    );
    for other in [
        "/",
        "/sm",
        "/healthz",
        "/stats",
        "/status",
        "/style.css",
        "/sm/help.txt",
    ] {
        assert_eq!(
            server.ask("GET", other, &from("192.0.2.202")).status,
            200,
            "{other}"
        );
    }
    let expected = "\"tet\":6,\"symbolic_math\":3,\"clients\":5,\"tet_clients\":3,\
                    \"symbolic_math_clients\":3,\"more_clients\":false";
    assert_eq!(counted(&server), expected);
    let status = server.get("/status").body;
    let line = status.lines().nth(1).unwrap();
    assert!(
        line.starts_with("counted since 20")
            && line.ends_with(
                "Z: 6 requests to tet from 3 clients, 3 to symbolic-math from 3, 5 clients in all"
            ),
        "{status}"
    );
    let page = server.get("/").body;
    assert!(
        page.contains(
            ": 6 requests to <code>tet</code> and 3 to <code>symbolic-math</code>, from 5 \
             different clients.</p>"
        ),
        "{page}"
    );
    // The file is written a few seconds after a count has changed: the counts and
    // hashes of the clients, no address.
    let started = Instant::now();
    let text = loop {
        match std::fs::read_to_string(&file) {
            Ok(text) if text.contains("\ntet 6\nsm 3\n") => break text,
            _ => {
                assert!(
                    started.elapsed() < Duration::from_secs(30),
                    "the file was not written"
                );
                std::thread::sleep(Duration::from_millis(200));
            }
        }
    };
    assert!(text.starts_with("tet-web counter 1\nsince "), "{text}");
    assert_eq!(text.matches("\nclient ").count(), 5, "{text}");
    for address in ["203.0.113", "198.51.100", "2001", "127.0.0.1"] {
        assert!(!text.contains(address), "{text}");
    }
    // Another server with the same file goes on where this one ended, and knows
    // its clients again.
    drop(server);
    let server = Server::start(&settings);
    assert_eq!(counted(&server), expected);
    assert_eq!(
        server.ask("GET", "/sm?expr=5", &from("203.0.113.5")).status,
        200
    );
    assert_eq!(server.ask("GET", tet, &from("192.0.2.77")).status, 200);
    assert_eq!(
        counted(&server),
        "\"tet\":7,\"symbolic_math\":4,\"clients\":6,\"tet_clients\":4,\
         \"symbolic_math_clients\":4,\"more_clients\":false"
    );
    drop(server);
    // A file that is not understood is set aside; the log says so, and the server runs.
    std::fs::write(&file, "something else\n").unwrap();
    let server = Server::start(&settings);
    let line = server.logged(" - COUNTER ");
    assert!(
        line.contains("is not understood") && line.ends_with("counter.unread"),
        "{line}"
    );
    assert!(counted(&server).starts_with("\"tet\":0,\"symbolic_math\":0,\"clients\":0,"));
    assert_eq!(
        std::fs::read_to_string(kept.join("counter.unread")).unwrap(),
        "something else\n"
    );
    drop(server);
    let _ = std::fs::remove_dir_all(&kept);
}

/// A directory that is not the one of a server, which goes with it: for a
/// file that another server reads again.
fn kept_directory(name: &str) -> PathBuf {
    let kept = std::env::temp_dir().join(format!("tet-web-test-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&kept);
    std::fs::create_dir(&kept).unwrap();
    kept
}

/// The rows of a view between tabs, each as its fields by the names of the
/// first line.
fn fields(body: &str) -> Vec<std::collections::HashMap<String, String>> {
    let mut lines = body.lines();
    let heads: Vec<&str> = lines.next().unwrap_or("").split('\t').collect();
    lines
        .map(|line| {
            let cells: Vec<&str> = line.split('\t').collect();
            assert_eq!(cells.len(), heads.len(), "{line:?}");
            heads
                .iter()
                .zip(cells)
                .map(|(head, cell)| (head.to_string(), cell.to_string()))
                .collect()
        })
        .collect()
}

const FIREFOX: &str = "Mozilla/5.0 (X11; FreeBSD amd64; rv:140.0) Gecko/20100101 Firefox/140.0";

/// The head of a request that a proxy passed on for a browser.
fn browser(address: &str) -> String {
    format!(
        "X-Forwarded-For: {address}\r\nUser-Agent: {FIREFOX}\r\nAccept-Language: pl,en;q=0.7\r\n\
         Sec-Fetch-Site: same-origin\r\nSec-Fetch-Mode: navigate\r\nSec-Fetch-Dest: document\r\n\
         X-Request-Proto: HTTP/2.0\r\nX-Request-Tls: tls1.3\r\n"
    )
}

/// What a few clients ask of a server whose views the tests look at: a
/// person who comes from another site, a script, a crawler that says it
/// is a browser, and the owner.
fn asked_by_a_few(server: &Server) {
    let person = browser("203.0.113.5");
    let from = |page: &str| format!("{person}Referer: {page}\r\n");
    let page = server.ask("GET", "/", &from("https://forum.example/thread?id=7"));
    assert_eq!(page.status, 200);
    let form = "/?format=html&func=tet&numbers=2&base=2&height=3";
    assert_eq!(server.ask("GET", form, &from("https://test/")).status, 200);
    let script = "X-Forwarded-For: 198.51.100.9\r\nUser-Agent: curl/8.11.0\r\n";
    let again = server.ask("GET", "/?func=tet&base=2&height=3", script);
    assert_eq!((again.status, again.header("X-Cache")), (200, Some("HIT")));
    assert_eq!(server.ask("GET", "/?func=exp", script).status, 400);
    let crawler = format!("X-Forwarded-For: 2001:db8:1:2::9\r\nUser-Agent: {FIREFOX}\r\n");
    assert_eq!(server.ask("GET", "/sm?expr=1%2B1", &crawler).status, 200);
    assert_eq!(
        server.ask("GET", "/stats", &browser("192.0.2.44")).status,
        200
    );
}

#[test]
fn the_journal_has_what_the_senders_said_of_themselves() {
    let kept = kept_directory("journal");
    let file = kept.join("journal");
    let settings = [
        ("TET_WEB_JOURNAL", file.to_str().unwrap()),
        ("TET_WEB_OWN", "192.0.2."),
    ];
    let server = Server::start(&settings);
    assert_eq!(
        server.logged(" - JOURNAL "),
        format!(
            "{} - JOURNAL {}: 0 entries read",
            &server.logged(" - JOURNAL ")[..20],
            file.display()
        )
    );
    asked_by_a_few(&server);
    let others = server.get("/log?format=tsv&own=0");
    assert_eq!(others.status, 200);
    assert_eq!(
        others.header("Content-Type"),
        Some("text/plain; charset=utf-8")
    );
    assert_eq!(others.header("Cache-Control"), Some("no-store"));
    let rows = fields(&others.body);
    assert_eq!(rows.len(), 5, "{}", others.body);
    let of = |row: usize, names: &[&str]| -> Vec<String> {
        names.iter().map(|name| rows[row][*name].clone()).collect()
    };
    // The page: who asked, with what, in which language, and from where.
    assert_eq!(
        of(
            0,
            &[
                "client", "kind", "own", "method", "status", "via", "program", "outcome", "ran",
                "target", "command", "agent", "referer", "language", "fetch", "proto", "net",
            ]
        ),
        [
            "203.0.113.5",
            "browser",
            "0",
            "GET",
            "200",
            "-",
            "-",
            "-",
            "-",
            "/",
            "",
            FIREFOX,
            "https://forum.example/thread?id=7",
            "pl,en;q=0.7",
            "same-origin/navigate/document",
            "HTTP/2.0 tls1.3",
            "203.0.113.5",
        ]
    );
    assert!(rows[0]["bytes"].parse::<u64>().unwrap() > 1000);
    assert_eq!(rows[0]["time"].len(), 20);
    // The calculation of its form: a page of this site is its path.
    assert_eq!(
        of(
            1,
            &["client", "kind", "status", "via", "program", "outcome", "target", "command"]
        ),
        [
            "203.0.113.5",
            "browser",
            "200",
            "MISS",
            "tet",
            "ok",
            "/?format=html&func=tet&numbers=2&base=2&height=3",
            "tet 20 2 3",
        ]
    );
    assert_eq!(of(1, &["result", "referer"]), ["tet|20|2 3 serial", "/"]);
    assert!(rows[1]["ran"].parse::<f64>().is_ok(), "{:?}", rows[1]);
    // The script found what the person had asked for; then it asked for
    // what is no calculation.
    assert_eq!(
        of(
            2,
            &["client", "kind", "via", "program", "outcome", "agent", "referer", "fetch", "proto"]
        ),
        [
            "198.51.100.9",
            "tool",
            "HIT",
            "tet",
            "ok",
            "curl/8.11.0",
            "",
            "",
            ""
        ]
    );
    assert_eq!(
        of(3, &["status", "via", "program", "outcome", "result"]),
        [
            "400",
            "-",
            "-",
            "rejected",
            "func is tet, ate, slog, sroot, ssrt, pen, plog, proot, lzer or lzinv, not \"exp\"",
        ]
    );
    // What says it is a browser and sends none of the headers of one.
    assert_eq!(
        of(4, &["client", "kind", "via", "program", "outcome", "net"]),
        [
            "2001:db8:1:2::9",
            "maybe",
            "MISS",
            "sm",
            "ok",
            "2001:db8:1:2::/64",
        ]
    );
    assert!(rows[4]["command"].starts_with("symbolic-math "));
    assert!(
        rows[4]["result"].starts_with("2 line(s), 0 file(s): options:"),
        "{:?}",
        rows[4]
    );
    // The owner's own, and those of the machine itself, are marked.
    let mine = fields(&server.get("/log?format=tsv&own=only").body);
    let whose: Vec<(&str, &str, &str)> = mine
        .iter()
        .map(|row| {
            (
                row["client"].as_str(),
                row["own"].as_str(),
                row["target"].as_str(),
            )
        })
        .collect();
    assert_eq!(
        whose,
        [
            ("192.0.2.44", "1", "/stats"),
            ("127.0.0.1", "1", "/log?format=tsv&own=0"),
        ]
    );
    // The file has every entry as a line, for its owner alone.
    let text = std::fs::read_to_string(&file).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines[0], "tet-web journal 1");
    assert_eq!(lines.len(), 9, "{text}");
    assert!(lines[3].contains("\tHIT\ttet\tok\t") && lines[3].ends_with("\tcurl/8.11.0\t\t\t\t\t"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(&file).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
    // Another server goes on from the file: the views do not begin anew.
    drop(server);
    let server = Server::start(&settings);
    assert!(
        server
            .logged(" - JOURNAL ")
            .ends_with(&format!("{}: 8 entries read", file.display())),
        "{}",
        server.logged(" - JOURNAL ")
    );
    let again = server.get("/log?format=tsv&own=0").body;
    assert_eq!(again, others.body);
    assert_eq!(server.get("/?func=tet&base=2&height=4").status, 200);
    let all = fields(&server.get("/log?format=tsv").body);
    // (the eight of before, the view above, and the calculation)
    assert_eq!(all.len(), 10);
    assert_eq!(all[9]["command"], "tet 20 2 4");
    let _ = std::fs::remove_dir_all(&kept);
}

#[test]
fn the_views_say_who_asked_for_what_and_are_for_this_machine_alone_where_that_is_set() {
    let server = Server::start(&[("TET_WEB_OWN", "192.0.2."), ("TET_WEB_VIEWS", "local")]);
    asked_by_a_few(&server);
    // The clients, the ones with the most calculations first.
    let users = fields(&server.get("/users?format=tsv&own=0").body);
    let of = |row: usize, names: &[&str]| -> Vec<String> {
        names.iter().map(|name| users[row][*name].clone()).collect()
    };
    let columns = [
        "client", "requests", "calcs", "tet", "sm", "hit", "errors", "days", "kind", "lang",
        "from", "agent",
    ];
    assert_eq!(users.len(), 3);
    assert_eq!(
        of(0, &columns),
        [
            "198.51.100.9",
            "2",
            "1",
            "1",
            "0",
            "100%",
            "1",
            "1",
            "tool",
            "-",
            "-",
            "curl/8.11.0"
        ]
    );
    assert_eq!(
        of(1, &columns),
        [
            "203.0.113.5",
            "2",
            "1",
            "1",
            "0",
            "0%",
            "0",
            "1",
            "browser",
            "pl",
            "https://forum.example",
            FIREFOX,
        ]
    );
    assert_eq!(
        of(2, &columns),
        [
            "2001:db8:1:2::/64",
            "1",
            "1",
            "0",
            "1",
            "0%",
            "0",
            "1",
            "maybe",
            "-",
            "-",
            FIREFOX
        ]
    );
    // In groups: by what sent the requests, and by the calculations.
    let kinds = server.get("/log?by=kind&own=0&format=tsv").body;
    let kinds: Vec<(String, String)> = fields(&kinds)
        .iter()
        .map(|row| (row["kind"].clone(), row["requests"].clone()))
        .collect();
    let named = |kind: &str, count: &str| (kind.to_string(), count.to_string());
    assert_eq!(
        kinds,
        [
            named("browser", "2"),
            named("tool", "2"),
            named("maybe", "1")
        ]
    );
    let commands = server.get("/log?by=command&calcs=1&top=1").body;
    assert!(
        commands.starts_with("# 1 of 2 groups by command of 3 entries, from 20")
            && commands.trim_end().ends_with("Z  tet 20 2 3"),
        "{commands}"
    );
    // The overview is of the others: what the owner and the machine itself
    // asked is left out of it.
    let summary = server.get("/summary").body;
    let lines: Vec<&str> = summary.lines().collect();
    assert!(
        lines[0].starts_with("tet-web at 20") && lines[0].contains("Z, up "),
        "{summary}"
    );
    assert!(
        lines[1].starts_with("the journal has 9 entries, from 20"),
        "{summary}"
    );
    assert_eq!(
        lines[2],
        "4 of the entries are of this machine and of the owner's addresses (TET_WEB_OWN): left \
         out, own=1 counts them"
    );
    assert!(
        summary.contains(
            "\nthe last hour             5        3         1      3    2   1  33%       1  "
        ) && summary.contains(
            "\nall                       5        3         1      3    2   1  33%       1  "
        ),
        "{summary}"
    );
    assert!(summary.contains("\n== the other sites that requests came from (by=referer)\n"));
    assert!(
        summary
            .trim_end()
            .ends_with("        1     1  https://forum.example"),
        "{summary}"
    );
    // The rows for people, with a mark at the owner's own and at those of
    // the machine itself (the test asks with no agent at all).
    let owner = server.get("/log?client=192.0.2.").body;
    let lines: Vec<&str> = owner.lines().collect();
    assert!(
        lines[0].starts_with("# 1 entries, the last by time, from 20"),
        "{owner}"
    );
    assert!(
        lines[2].contains("  192.0.2.44  browser*  200  ") && lines[2].ends_with("  GET /stats"),
        "{owner}"
    );
    let last = server.get("/log?own=only&last=1").body;
    let lines: Vec<&str> = last.lines().collect();
    assert!(
        lines[0].starts_with("# 1 of 6 entries, the last by time, from 20"),
        "{last}"
    );
    assert!(
        lines[2].contains("  127.0.0.1  none*  200  ")
            && lines[2].ends_with("  GET /log?client=192.0.2."),
        "{last}"
    );
    // The cache by the use of its entries, and in numbers.
    let cache = server.get("/cache?sort=hits").body;
    let lines: Vec<&str> = cache.lines().collect();
    assert_eq!(
        lines[0],
        "# 2 kept entries, the ones found most often first; 0 calculations run now (/running)"
    );
    assert!(
        lines[2].starts_with("   1  ") && lines[2].contains("Z  f=tet prec=20 base=2 height=3 "),
        "{cache}"
    );
    assert!(
        lines[3].starts_with("   0  ")
            && lines[3].ends_with("Z  f=symbolic-math expr=1+1 lines=2 files=0"),
        "{cache}"
    );
    let numbers = server.get("/cache?stats=1").body;
    assert!(
        numbers.starts_with("the cache keeps 2 results in ")
            && numbers.contains(
                " bytes; 0 calculations run now\n\
                 since the server started, of 3 requests for a calculation:\n\
                 \x20        1  hits     33.3 %  answered from the cache\n\
                 \x20        2  misses   66.7 %  calculated\n\
                 \x20        0  waits     0.0 %  waited for a calculation that already ran\n\
                 0 kept results were dropped for room\n"
            ),
        "{numbers}"
    );
    // (the listing of before is as it was)
    let listed = server.get("/cache").body;
    assert!(listed.starts_with("f=tet prec=20 base=2 height=3 ") && listed.lines().count() == 2);
    // What runs now, and how long it may.
    let idle = server.get("/running").body;
    assert!(
        idle.starts_with("0 calculations run, at most ")
            && idle.ends_with(" at a time; each may take 3 hours and is stopped then\n"),
        "{idle}"
    );
    let mut stream = TcpStream::connect(&server.address).unwrap();
    let slow = "/?func=tet&base=slow&height=0.5";
    write!(stream, "GET {slow} HTTP/1.1\r\nHost: test\r\n\r\n").unwrap();
    drop(stream);
    let running = server.until("/running", |reply| reply.body.contains(" base=slow "));
    let lines: Vec<&str> = running.body.lines().collect();
    assert!(
        lines[0].starts_with("1 calculation runs, at most "),
        "{}",
        running.body
    );
    assert_eq!(lines[1], "   running        left  client  calculation");
    // (who asked is known when the request has stopped waiting: this one
    // still waits, or rather its server does)
    let cells: Vec<&str> = lines[2].split_whitespace().collect();
    assert_eq!(cells[1], "s", "{}", running.body);
    assert_eq!(
        cells[2..],
        [
            "2",
            "h",
            "59",
            "min",
            "-",
            "f=tet",
            "prec=20",
            "base=slow",
            "height=0.5"
        ],
        "{}",
        running.body
    );
    assert_eq!(lines.len(), 3);
    // What the views are.
    let help = server.get("/views").body;
    assert!(help.starts_with("The views of tet-web: ") && help.contains("\n  /log?by=F  "));
    // An option that is none is said, with the status of a wrong request.
    for (target, reason) in [
        (
            "/log?first=3",
            "first is no option of a view: /views lists them",
        ),
        (
            "/users?by=weekday",
            "by=\"weekday\" is not one of client, net, day, ",
        ),
        ("/summary?since=then", "since=\"then\" is no moment: "),
        (
            "/cache?sort=age",
            "sort=\"age\" is not one of hits, longest, size, new, old, used, saved",
        ),
        (
            "/log?text=%zz",
            "the query has a broken escape in \"text=%zz\"",
        ),
        ("/log?last=1&last=2", "the parameter last is given twice"),
        (
            "/summary?sort=ran",
            "sort is no option of the overview, which has its tables as they are",
        ),
        (
            "/users?sort=slowest",
            "sort=\"slowest\" is not one of requests, calcs, tet, sm, errors, ran, ",
        ),
        (
            "/log?client=203.0.113",
            "client has \"203.0.113\" is no address (203.0.113.7), no beginning of addresses",
        ),
    ] {
        let refused = server.get(target);
        assert_eq!(refused.status, 400, "{target}");
        assert!(
            refused.body.starts_with(&format!("error: {reason}")) && refused.body.ends_with('\n'),
            "{target}: {}",
            refused.body
        );
    }
    // A proxy names the client that it speaks for: what it passes on finds
    // nothing at these addresses, as at any other that is not served.
    let nothing = server.get("/nothing");
    for target in [
        "/log",
        "/log?by=client",
        "/users",
        "/summary",
        "/running",
        "/views",
        "/cache?stats=1",
        "/cache?sort=hits",
    ] {
        for header in ["X-Forwarded-For: 203.0.113.7", "Via: 1.1 Caddy"] {
            let passed = server.ask("GET", target, &format!("{header}\r\n"));
            assert_eq!(
                (passed.status, passed.body.as_str()),
                (404, nothing.body.as_str()),
                "{target} with {header}"
            );
        }
    }
    assert_eq!(server.get("/log/").status, 404);
    // (so the page has no links to them: only to what is for everybody)
    let page = server.get("/").body;
    assert!(
        !page.contains("<a href=\"summary\">") && !page.contains("<a href=\"views\">"),
        "{page}"
    );
    assert!(page.contains("<a href=\"status\">") && page.contains("<a href=\"stats\">"));
    // Looking is no use of the cache and no calculation.
    let status = server.get("/status").body;
    assert!(
        status.contains("), hits 1, misses 3, waits 0, dropped 0\n"),
        "{status}"
    );
    // The clients in other orders: the one whose calculations ran longest,
    // the one that asked most of symbolic-math, and by their names.
    // (the calculation that still runs was started by nobody that is known)
    let ran = fields(&server.get("/users?format=tsv&own=0&sort=ran&top=1").body);
    assert_eq!(ran.len(), 1);
    assert!(
        ["203.0.113.5", "2001:db8:1:2::/64"].contains(&ran[0]["client"].as_str()),
        "{ran:?}"
    );
    let most = fields(&server.get("/users?format=tsv&own=0&sort=sm&top=1").body);
    assert_eq!(most[0]["client"], "2001:db8:1:2::/64");
    let named = fields(&server.get("/users?format=tsv&own=0&sort=name").body);
    let names: Vec<&str> = named.iter().map(|row| row["client"].as_str()).collect();
    // (the last one is the client that the proxy of the lines above named)
    assert_eq!(
        names,
        [
            "198.51.100.9",
            "2001:db8:1:2::/64",
            "203.0.113.5",
            "203.0.113.7"
        ]
    );
    // A client of a table, as the table names it, selects its entries.
    let network = server
        .get("/log?client=2001:db8:1:2::/64,198.51.100.9&own=0")
        .body;
    assert!(network.starts_with("# 3 entries, "), "{network}");
    // (a whole address is that address alone)
    let other = server.get("/log?client=203.0.113.50,198.51.100.90").body;
    assert!(other.starts_with("# 0 entries, "), "{other}");
}

#[test]
fn the_views_are_for_everybody_with_the_addresses_cut_short() {
    let server = Server::start(&[("TET_WEB_OWN", "192.0.2."), ("TET_WEB_WAIT", "1")]);
    asked_by_a_few(&server);
    // What a proxy passes on comes from elsewhere.
    let outside = "X-Forwarded-For: 203.0.113.77\r\n";
    let clients = "/log?by=client&own=1&format=tsv";
    // The machine itself sees the addresses as they are.
    let whole = server.get(clients).body;
    for address in [
        "203.0.113.5",
        "198.51.100.9",
        "192.0.2.44",
        "2001:db8:1:2::9",
    ] {
        assert!(whole.contains(address), "{address}\n{whole}");
    }
    // The others see an IPv4 address without its last byte, an IPv6 one by
    // its first 48 bits, and the owner's as one address that says nothing.
    let cut = server.ask("GET", clients, outside);
    assert_eq!(cut.status, 200);
    for address in [
        "203.0.113.0\t",
        "198.51.100.0\t",
        "2001:db8:1::\t",
        "0.0.0.0\t",
        "127.0.0.1\t",
    ] {
        assert!(cut.body.contains(address), "{address}\n{}", cut.body);
    }
    for address in ["203.0.113.5", "198.51.100.9", "192.0.2.", "2001:db8:1:2"] {
        assert!(!cut.body.contains(address), "{address}\n{}", cut.body);
    }
    // A table for people begins with what was done to it; the owner's
    // requests are still the owner's.
    let summary = server.ask("GET", "/summary", outside).body;
    let lines: Vec<&str> = summary.lines().collect();
    assert_eq!(
        lines[0],
        "# as everybody sees it: the addresses of the clients without their last byte (IPv4) or \
         beyond their first 48 bits (IPv6), the owner's as 0.0.0.0, and without the numbers of \
         the calculations that still run"
    );
    assert!(lines[1].starts_with("tet-web at 20"), "{summary}");
    assert!(
        lines[3].ends_with(
            " of the entries are of this machine and of the owner's addresses (TET_WEB_OWN): \
             left out, own=1 counts them"
        ),
        "{summary}"
    );
    assert_eq!(
        lines[3].split(' ').next(),
        server
            .get("/summary")
            .body
            .lines()
            .nth(2)
            .unwrap()
            .split(' ')
            .next()
    );
    let owner = server
        .ask("GET", "/log?own=only&kind=browser", outside)
        .body;
    assert!(
        owner.contains("  0.0.0.0  browser*  200  ") && owner.contains("  GET /stats"),
        "{owner}"
    );
    for (target, part) in [
        ("/users", "# as everybody sees it: "),
        ("/log", "# as everybody sees it: "),
        ("/log?last=3&text=tet", "  tet 20 2 3 = "),
        ("/views", "The views of tet-web: "),
        ("/cache", "f=tet prec=20 base=2 height=3 "),
        ("/cache?stats=1", "the cache keeps 2 results in "),
        ("/cache?sort=hits", "# 2 kept entries, "),
        ("/running", "0 calculations run, at most "),
    ] {
        for header in [outside, "Via: 1.1 Caddy\r\n"] {
            let shown = server.ask("GET", target, header);
            assert_eq!(shown.status, 200, "{target}");
            assert!(shown.body.contains(part), "{target}: {}", shown.body);
        }
    }
    // The page says where they are.
    let page = server.get("/").body;
    for link in [
        "summary", "log", "users", "cache", "running", "status", "stats", "views",
    ] {
        assert!(page.contains(&format!("<a href=\"{link}\">")), "{link}");
    }
    let robots = server.get("/robots.txt").body;
    assert!(robots.contains("Disallow: /log\n") && robots.contains("Disallow: /summary\n"));

    // A calculation that still runs: the others are not told its numbers,
    // with which anybody could stop it.
    let slow = "/?func=tet&base=slow&height=0.5";
    let first = server.ask("GET", slow, "X-Forwarded-For: 203.0.113.5\r\n");
    assert_eq!(first.status, 202);
    let pid = written_pid(&server, "tet.pid");
    server.logged(": still running after ");
    let own = server.get("/running").body;
    assert!(
        own.contains("  203.0.113.5  f=tet prec=20 base=slow height=0.5"),
        "{own}"
    );
    let seen = server.ask("GET", "/running", outside).body;
    assert!(
        seen.contains("  203.0.113.0  f=tet prec=20 (its numbers are not shown while it runs)"),
        "{seen}"
    );
    let listed = server.ask("GET", "/cache", outside).body;
    assert!(
        listed.contains("\nf=tet prec=20 running=") && listed.contains("f=tet prec=20 base=2 "),
        "{listed}"
    );
    let log = server.ask("GET", "/log?text=still", outside).body;
    assert!(
        log.contains("  tet 20 ...: still running after 1 s"),
        "{log}"
    );
    let fields = server
        .ask("GET", "/log?text=still&format=tsv", outside)
        .body;
    assert!(fields.contains("\t/?...\t"), "{fields}");
    // (what is looked for is looked for in what is shown)
    let sought = server.ask("GET", "/log?text=slow", outside).body;
    assert!(sought.contains("# 0 entries"), "{sought}");
    let by_command = server.ask("GET", "/log?by=command&calcs=1", outside).body;
    for body in [&seen, &listed, &log, &fields, &by_command] {
        assert!(!body.contains("slow"), "{body}");
    }
    assert!(server
        .get("/log?text=still")
        .body
        .contains("tet 20 slow 0.5: still running after 1 s"));
    // Who knows the numbers stops it; what has ended is told to everybody.
    let stop = server.ask("GET", &format!("{slow}&stop=1"), outside);
    assert!(stop.body.contains("\"stopped\":true"), "{}", stop.body);
    assert!(all_gone(&[&pid]));
    server.logged(" - DONE tet 20 slow 0.5 -> 409 ");
    let log = server
        .until("/log?last=6", |reply| reply.body.contains(" DONE "))
        .body;
    assert!(
        log.contains("  tet 20 slow 0.5: the calculation was stopped on request"),
        "{log}"
    );
    let after = server.ask("GET", "/log?text=slow", outside).body;
    assert!(
        after.contains("  tet 20 slow 0.5: still running after 1 s")
            && after.contains("  tet 20 slow 0.5: told to stop after "),
        "{after}"
    );
    let stopped = server
        .ask("GET", "/log?outcome=stopped&format=tsv", outside)
        .body;
    assert_eq!(stopped.lines().count(), 3, "{stopped}");
    assert!(
        stopped.contains("\t409\t")
            && stopped.contains("\t/?func=tet&base=slow&height=0.5&stop=1\t"),
        "{stopped}"
    );
    let stops = server.ask("GET", "/log?via=stop&format=tsv", outside).body;
    assert_eq!(stops.lines().count(), 2, "{stops}");
    assert!(stops.contains("\ttold to stop after "), "{stops}");

    // Everything for everybody, where that is set.
    let open = Server::start(&[("TET_WEB_OWN", "192.0.2."), ("TET_WEB_VIEWS", "open")]);
    asked_by_a_few(&open);
    let shown = open.ask("GET", clients, outside).body;
    assert!(
        shown.contains("\n203.0.113.5\t")
            && shown.contains("\n192.0.2.44\t")
            && shown.contains("\n2001:db8:1:2::9\t"),
        "{shown}"
    );
    assert!(!open.ask("GET", "/summary", outside).body.starts_with('#'));
}

#[test]
fn the_end_of_a_calculation_that_nobody_waited_for_is_an_entry_of_its_client() {
    let server = Server::start(&[("TET_WEB_WAIT", "1")]);
    let person = format!(
        "{}Referer: https://forum.example/\r\n",
        browser("203.0.113.5")
    );
    let first = server.ask("GET", "/?func=tet&base=longer&height=7", &person);
    assert_eq!(first.status, 202);
    // While it runs, the machine can see whose it is.
    let running = server.get("/running").body;
    assert!(
        running.starts_with("1 calculation runs, at most ")
            && running.ends_with("  203.0.113.5  f=tet prec=20 base=longer height=7\n"),
        "{running}"
    );
    server.logged(" - DONE ");
    let ends = server.until("/log?via=done&format=tsv", |reply| {
        reply.body.lines().count() == 2
    });
    let end = &fields(&ends.body)[0];
    let of =
        |names: &[&str]| -> Vec<&str> { names.iter().map(|name| end[*name].as_str()).collect() };
    assert_eq!(
        of(&[
            "client", "kind", "method", "status", "via", "program", "outcome", "target", "command",
            "result", "agent", "referer", "language",
        ]),
        [
            "203.0.113.5",
            "browser",
            "DONE",
            "200",
            "DONE",
            "tet",
            "ok",
            "",
            "tet 20 longer 7",
            "7 0",
            FIREFOX,
            "https://forum.example/",
            "pl,en;q=0.7",
        ]
    );
    let ran: f64 = end["ran"].parse().unwrap();
    assert!((4.5..20.0).contains(&ran), "{ran}");
    // The client asked once; the time of the program is on its account.
    let users = fields(&server.get("/users?format=tsv&own=0").body);
    assert_eq!(users.len(), 1);
    assert_eq!(
        (users[0]["requests"].as_str(), users[0]["calcs"].as_str()),
        ("1", "1")
    );
    let seconds: f64 = users[0]["ran s"].parse().unwrap();
    assert!((4.5..20.0).contains(&seconds), "{seconds}");
    let longest = server.get("/log?sort=longest&top=1&own=0").body;
    assert!(
        longest.lines().nth(2).unwrap().contains("  DONE  ")
            && longest
                .trim_end()
                .ends_with("  tet   tet 20 longer 7 = 7 0"),
        "{longest}"
    );
}

#[test]
fn the_log_of_a_server_of_before_becomes_the_journal_of_this_one() {
    let kept = kept_directory("import");
    let directory = fixture_directory();
    let log = "2026-11-14T07:30:47Z tet-web listening on 127.0.0.1:8080: tet=/usr/local/bin/tet\n\
               2026-11-14T07:30:48Z 127.0.0.1 GET /healthz -> 200 0.000s \n\
               2026-11-14T14:53:49Z 203.0.113.5 GET /?func=ate&base=2&value=65536&format=text -> 200 1.721s \
               MISS 1.721s tet --ate 20 2 65536 = 4.0000000000000000000 0\n\
               2026-11-27T01:59:19Z 2001:db8:1:2::9 GET /?format=html&func=ssrt&value=650&height=-0.47 -> 200 \
               300.001s MISS tet --ssrt 20 650 -0.47: still running after 5 minutes\n\
               Nov 27 03:00:00 ovh newsyslog[42836]: logfile turned over due to size>5000K\n\
               2026-11-27T07:54:19Z - DONE tet --ssrt 20 650 -0.47 -> 504 21600.008s: no result within 6 hours, \
               the limit of this server\n";
    let mut import = forked(|| {
        command(&directory, &[])
            .arg("--import-log")
            .stdin(Stdio::piped())
            .spawn()
    })
    .unwrap();
    import
        .stdin
        .take()
        .unwrap()
        .write_all(log.as_bytes())
        .unwrap();
    let output = import.wait_with_output().unwrap();
    assert!(output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&output.stderr),
        "tet-web: 3 requests and 1 ends of calculations are now lines of a journal; 2 other \
         lines of the log are none\n"
    );
    let journal = String::from_utf8(output.stdout).unwrap();
    assert!(journal.starts_with("tet-web journal 1\n2026-11-14T07:30:48Z\t127.0.0.1\tGET\t200\t"));
    assert_eq!(journal.lines().count(), 5);
    let file = kept.join("journal");
    std::fs::write(&file, &journal).unwrap();
    // A server that begins with that file has the history in its views:
    // nothing is known of the senders, and the end of the calculation that
    // took six hours is that of the client who had asked for it.
    let server = Server::start_in(directory, &[("TET_WEB_JOURNAL", file.to_str().unwrap())]);
    assert!(server.logged(" - JOURNAL ").ends_with(": 4 entries read"));
    let days = server.get("/log?by=day&own=0&format=tsv").body;
    let days: Vec<(String, String, String, String)> = fields(&days)
        .iter()
        .map(|row| {
            (
                row["day"].clone(),
                row["requests"].clone(),
                row["errors"].clone(),
                row["ran s"].clone(),
            )
        })
        .collect();
    let day = |day: &str, requests: &str, errors: &str, ran: &str| {
        (
            day.to_string(),
            requests.to_string(),
            errors.to_string(),
            ran.to_string(),
        )
    };
    assert_eq!(
        days,
        [
            day("2026-11-14", "1", "0", "1.721"),
            day("2026-11-27", "1", "1", "21600")
        ]
    );
    let end = fields(&server.get("/log?via=done&format=tsv").body);
    assert_eq!(
        (
            end[0]["client"].as_str(),
            end[0]["kind"].as_str(),
            end[0]["outcome"].as_str()
        ),
        ("2001:db8:1:2::9", "old", "timeout")
    );
    // What this server is asked now stands after it, with its sender.
    assert_eq!(
        server
            .ask("GET", "/?func=tet&base=2&height=3", &browser("203.0.113.5"))
            .status,
        200
    );
    let user = fields(&server.get("/users?client=203.0.113.5&format=tsv").body);
    assert_eq!(
        (
            user[0]["requests"].as_str(),
            user[0]["days"].as_str(),
            user[0]["kind"].as_str()
        ),
        ("2", "2", "browser")
    );
    assert!(std::fs::read_to_string(&file).unwrap().lines().count() > 6);
    let _ = std::fs::remove_dir_all(&kept);
}

/// What a client sends is as long as the client wants: the journal keeps
/// a bounded part of it, and the server answers as before.
#[test]
fn a_request_that_is_long_is_an_entry_that_is_not() {
    let server = Server::start(&[]);
    let long = "x".repeat(12_000);
    let asked = server.ask(
        "GET",
        &format!("/api?format={long}"),
        &format!(
            "User-Agent: {}\r\nX-Forwarded-For: {}\r\n",
            "a".repeat(900),
            "9".repeat(900)
        ),
    );
    assert_eq!(asked.status, 400);
    let odd = server.ask("QQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQQ", "/", "");
    assert_eq!(odd.status, 405);
    let rows = fields(&server.get("/log?format=tsv").body);
    assert_eq!(rows.len(), 2);
    let count = |row: usize, name: &str| rows[row][name].chars().count();
    assert_eq!(
        (
            count(0, "client"),
            count(0, "result"),
            count(0, "agent"),
            rows[0]["outcome"].as_str()
        ),
        (64, 512, 403, "rejected")
    );
    assert!(count(0, "target") <= 2048, "{}", count(0, "target"));
    assert!(rows[0]["result"].starts_with("format is json, text or html, not \"xxx"));
    assert_eq!(
        (rows[1]["method"].as_str(), rows[1]["status"].as_str()),
        ("QQQQQQQQQQQQQQQ…", "405")
    );
}

//! Running `tet`: a bounded number of computations at a time, each a child
//! process with a deadline, which ends with this server at the latest.
//!
//! Nothing that a computation starts may outlive its time limit. Four
//! things see to that, each for the case that the one before it fails:
//! the server stops the process group of a computation at the limit; the
//! kernel ends a child whose server has ended (Linux, FreeBSD); the guard
//! (`guard.rs`) ends the groups that are left when the server is gone; and
//! the kernel allows a computation, and everything that it starts, only so
//! much processor time (`cpu_cap`).

use std::io::Read;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use crate::api::{Job, Outcome};
use crate::guard::Guard;
use crate::settings::Shared;

/// The most that is kept of what a child writes: about eight million
/// digits for each of the two numbers of a result.
const OUTPUT_LIMIT: usize = 16 << 20;

/// The computations that run. There is no queue: a computation gets a slot
/// at once, or none.
#[derive(Default)]
pub struct Slots {
    taken: AtomicUsize,
}

/// A slot that is given back when it is dropped.
pub struct Slot<'a>(&'a Slots);

impl Slots {
    /// How many computations run.
    pub fn taken(&self) -> usize {
        self.taken.load(Ordering::SeqCst)
    }

    /// A slot, if fewer than `jobs` are taken.
    pub fn take(&self, jobs: usize) -> Option<Slot<'_>> {
        let free = |taken: usize| (taken < jobs).then_some(taken + 1);
        self.taken
            .fetch_update(Ordering::SeqCst, Ordering::SeqCst, free)
            .ok()
            .map(|_| Slot(self))
    }
}

impl Drop for Slot<'_> {
    fn drop(&mut self) {
        self.0.taken.fetch_sub(1, Ordering::SeqCst);
    }
}

#[cfg(unix)]
pub(crate) mod limits {
    //! What the kernel enforces on a child, whatever becomes of this
    //! server: its address space, a lower priority than the server that
    //! has to keep answering, and its end when the server ends.

    use std::io;
    use std::os::raw::c_int;
    use std::os::unix::process::CommandExt;
    use std::process::Command;

    #[repr(C)]
    struct Limit {
        soft: u64,
        hard: u64,
    }

    extern "C" {
        fn setrlimit(resource: c_int, limit: *const Limit) -> c_int;
        fn setpriority(which: c_int, who: c_int, priority: c_int) -> c_int;
    }

    /// `PRIO_PROCESS`, and 0 for the calling process.
    const PROCESS: (c_int, c_int) = (0, 0);
    /// `RLIMIT_CPU` and `RLIMIT_CORE`, on Linux, FreeBSD and macOS.
    const PROCESSOR_TIME: c_int = 0;
    const CORE: c_int = 4;
    /// `SIGKILL`.
    #[cfg(any(target_os = "linux", target_os = "freebsd"))]
    const KILL: c_int = 9;

    /// Asks the kernel to end the calling process, a child that has not
    /// run `tet` yet, as soon as its parent ends: a computation may take
    /// hours, and nobody would stop it or read its result after the server.
    #[cfg(target_os = "freebsd")]
    fn end_with_parent() -> io::Result<()> {
        extern "C" {
            fn procctl(kind: c_int, id: i64, command: c_int, data: *mut c_int) -> c_int;
        }
        /// `P_PID` with the id 0 is the calling process.
        const BY_PID: c_int = 0;
        /// `PROC_PDEATHSIG_CTL`.
        const SIGNAL_AT_END_OF_PARENT: c_int = 11;
        let mut signal = KILL;
        // SAFETY: `procctl` reads the one `int` that `data` points to.
        match unsafe { procctl(BY_PID, 0, SIGNAL_AT_END_OF_PARENT, &mut signal) } {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        }
    }

    #[cfg(target_os = "linux")]
    fn end_with_parent() -> io::Result<()> {
        extern "C" {
            fn prctl(option: c_int, ...) -> c_int;
        }
        /// `PR_SET_PDEATHSIG`. The signal is sent when the thread that
        /// started the child ends: here that thread waits for the child.
        const SIGNAL_AT_END_OF_PARENT: c_int = 1;
        // SAFETY: this option takes one more argument, an `unsigned long`.
        match unsafe { prctl(SIGNAL_AT_END_OF_PARENT, KILL as std::os::raw::c_ulong) } {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        }
    }

    #[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
    fn end_with_parent() -> io::Result<()> {
        Ok(())
    }
    #[cfg(target_os = "linux")]
    const ADDRESS_SPACE: Option<c_int> = Some(9);
    #[cfg(target_os = "freebsd")]
    const ADDRESS_SPACE: Option<c_int> = Some(10);
    #[cfg(not(any(target_os = "linux", target_os = "freebsd")))]
    const ADDRESS_SPACE: Option<c_int> = None;

    /// Whether the address space of a child can be limited here.
    pub fn memory_supported() -> bool {
        ADDRESS_SPACE.is_some()
    }

    /// `cpu`: the seconds of processor time after which the kernel ends
    /// the child, and each process that the child starts: the time at
    /// which it says why (`SIGXCPU`), and the one at which it does not
    /// (`SIGKILL`), for a process that has not ended at the first.
    pub fn apply(
        command: &mut Command,
        memory: Option<u64>,
        nice: Option<i32>,
        cpu: Option<(u64, u64)>,
    ) {
        extern "C" {
            fn getppid() -> c_int;
        }
        let server = std::process::id();
        let set = move |resource: c_int, soft: u64, hard: u64| {
            let limit = Limit { soft, hard };
            // SAFETY: `setrlimit` reads the two words of the struct, whose
            // layout is that of `struct rlimit` on 64-bit Linux and FreeBSD.
            if unsafe { setrlimit(resource, &limit) } == 0 {
                Ok(())
            } else {
                Err(io::Error::last_os_error())
            }
        };
        // SAFETY: the closure runs in the child between fork and exec and
        // only makes system calls, which allocate nothing and take no lock.
        unsafe {
            command.pre_exec(move || {
                end_with_parent()?;
                // A server that ended before the kernel was asked is not
                // noticed any more: `tet` is not started then (`ESRCH`).
                if u32::try_from(getppid()) != Ok(server) {
                    return Err(io::Error::from_raw_os_error(3));
                }
                if let Some(nice) = nice {
                    // Only a higher number is allowed: a child that is nicer
                    // already stays as it is.
                    let _ = setpriority(PROCESS.0, PROCESS.1, nice);
                }
                // A child that the kernel ends leaves no file of its memory.
                let _ = set(CORE, 0, 0);
                if let Some((told, ended)) = cpu {
                    set(PROCESSOR_TIME, told, ended)?;
                }
                match (ADDRESS_SPACE, memory) {
                    (Some(resource), Some(bytes)) => set(resource, bytes, bytes),
                    _ => Ok(()),
                }
            });
        }
    }
}

#[cfg(not(unix))]
pub(crate) mod limits {
    pub fn memory_supported() -> bool {
        false
    }

    pub fn apply(
        _: &mut std::process::Command,
        _: Option<u64>,
        _: Option<i32>,
        _: Option<(u64, u64)>,
    ) {
    }
}

pub use limits::memory_supported;

/// The processor time that the kernel allows a computation which may take
/// `timeout` and runs `threads` threads at a time, in seconds: the time at
/// which it ends the computation and says why, and the time at which it
/// ends it without a word.
///
/// The first is twice what the computation can use within its limit, and a
/// minute. The server stops a computation at its limit long before; this
/// is the bound that holds without the server, and for everything that
/// the computation starts. Twice, because the limit of a computation that
/// runs may still be raised.
///
/// The second is a little later: a kernel that finds a process beyond
/// both ends it without saying why, and it may look only once a second,
/// in which a computation of many threads uses many seconds.
pub(crate) fn cpu_cap(timeout: Duration, threads: u64) -> (u64, u64) {
    /// (more than any time, and a number that every system takes)
    const MOST: u64 = 1 << 62;
    let threads = threads.max(1);
    let told = timeout
        .as_secs()
        .saturating_mul(2)
        .saturating_mul(threads)
        .saturating_add(60)
        .min(MOST);
    let ended = told.saturating_add(threads.saturating_mul(10)).min(MOST);
    (told, ended)
}

/// The processors of this machine.
pub(crate) fn processors() -> u64 {
    std::thread::available_parallelism().map_or(1, |count| count.get() as u64)
}

/// The threads of a `tet` that is told `setting` as its `TET_MT`: one
/// without it, and with 1 as many as there are processors.
pub(crate) fn threads_of(setting: Option<u64>) -> u64 {
    match setting {
        None => 1,
        Some(1) => processors(),
        Some(threads) => threads,
    }
}

/// The child leads a process group of its own, so that it is stopped with
/// everything that it started.
#[cfg(unix)]
pub(crate) fn own_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(not(unix))]
pub(crate) fn own_group(_: &mut Command) {}

/// Ends the child with the processes that it started, and waits for it.
pub(crate) fn stop(child: &mut Child) {
    if let Ok(group) = i32::try_from(child.id()) {
        crate::guard::end_group(group);
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Whether the kernel ended the child because it had used the processor
/// time that it was allowed (`SIGXCPU`, the signal 24 on Linux, FreeBSD
/// and macOS).
#[cfg(unix)]
pub(crate) fn out_of_processor_time(status: &std::process::ExitStatus) -> bool {
    use std::os::unix::process::ExitStatusExt;
    status.signal() == Some(24)
}

#[cfg(not(unix))]
pub(crate) fn out_of_processor_time(_: &std::process::ExitStatus) -> bool {
    false
}

/// The outcome of a computation that the kernel ended for its processor
/// time. That happens to one whose limit was raised, while it ran, to more
/// than twice what it was: it had the time that it ran, which is less than
/// the server allows now, so that the same request is calculated again,
/// with the processor time of the limit of then.
pub(crate) fn out_of_time(started: Instant, settings: &Shared) -> Outcome {
    let ran = started.elapsed().as_secs();
    Outcome::Timeout {
        limit: ran.min(settings.now().timeout.as_secs()),
    }
}

/// Everything a pipe delivers, of which the first sixteen megabytes are
/// kept, and whether there was more.
fn collected(pipe: Option<impl Read + Send + 'static>) -> std::thread::JoinHandle<(Vec<u8>, bool)> {
    std::thread::spawn(move || {
        let mut kept = Vec::new();
        let mut more = false;
        if let Some(pipe) = pipe {
            let mut pipe = pipe.take(OUTPUT_LIMIT as u64);
            let _ = pipe.read_to_end(&mut kept);
            // The rest, if any, is read and dropped so that the child never
            // blocks on a full pipe.
            let rest = std::io::copy(&mut pipe.into_inner(), &mut std::io::sink());
            more = rest.is_ok_and(|bytes| bytes > 0);
        }
        (kept, more)
    })
}

/// How the wait for a child ended.
pub(crate) enum Ending {
    /// The child ended by itself.
    Exited(std::process::ExitStatus),
    /// It still ran at its limit, which is this one.
    Limit(Duration),
    /// Somebody asked to stop it.
    Stopped,
}

/// Waits for the child that was started at `started` while it has run for
/// less than `limit`, which is asked for again and again: it can change.
/// So is `stopped`: whether somebody asked to stop the child.
pub(crate) fn exited(
    child: &mut Child,
    started: Instant,
    limit: impl Fn() -> Duration,
    stopped: &dyn Fn() -> bool,
) -> std::io::Result<Ending> {
    loop {
        if let Some(status) = child.try_wait()? {
            return Ok(Ending::Exited(status));
        }
        if stopped() {
            return Ok(Ending::Stopped);
        }
        let (age, limit) = (started.elapsed(), limit());
        let Some(left) = limit.checked_sub(age).filter(|left| !left.is_zero()) else {
            return Ok(Ending::Limit(limit));
        };
        // The longer a child runs, the more rarely it is looked at: its end
        // is seen within a sixty-fourth of its time, a quarter of a second
        // at most.
        let pause = (age / 64).clamp(Duration::from_micros(500), Duration::from_millis(250));
        std::thread::sleep(pause.min(left));
    }
}

/// How `tet` is run.
pub struct Runner {
    /// The program: a path, or a name for the search path.
    pub tet: String,
}

impl Runner {
    /// Runs `tet` for the job and reads what it printed. The settings are
    /// those of the moment: the threads, the memory and the niceness when
    /// the child starts, the time limit for as long as it runs. `stopped`
    /// says whether somebody asked to stop the calculation: it ends then.
    pub fn run(
        &self,
        job: &Job,
        settings: &Shared,
        guard: &Guard,
        stopped: &dyn Fn() -> bool,
    ) -> Outcome {
        let failed = |message: String| Outcome::Failed { message };
        let now = settings.now();
        let mut command = Command::new(&self.tet);
        command
            .args(job.argv())
            .env("SILENT", "1")
            .env_remove("TET_MT")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(threads) = now.threads {
            command.env("TET_MT", threads.to_string());
        }
        let cpu = cpu_cap(now.timeout, threads_of(now.threads));
        limits::apply(&mut command, now.memory, now.nice, Some(cpu));
        own_group(&mut command);
        let started = Instant::now();
        let mut child = match command.spawn() {
            Ok(child) => child,
            Err(error) => return failed(format!("tet could not be started: {error}")),
        };
        // (until the child has ended and was waited for)
        let _watched = guard.watch(child.id());
        let (stdout, stderr) = (
            collected(child.stdout.take()),
            collected(child.stderr.take()),
        );
        let status = match exited(&mut child, started, || settings.now().timeout, stopped) {
            Ok(Ending::Exited(status)) => status,
            Ok(Ending::Limit(limit)) => {
                stop(&mut child);
                return Outcome::Timeout {
                    limit: limit.as_secs(),
                };
            }
            Ok(Ending::Stopped) => {
                stop(&mut child);
                return Outcome::Stopped {
                    seconds: started.elapsed().as_secs_f64(),
                };
            }
            Err(error) => {
                stop(&mut child);
                return failed(format!("tet could not be waited for: {error}"));
            }
        };
        if out_of_processor_time(&status) {
            return out_of_time(started, settings);
        }
        let seconds = started.elapsed().as_secs_f64();
        let (stdout, more) = stdout.join().unwrap_or_default();
        let (stderr, _) = stderr.join().unwrap_or_default();
        if more {
            return failed(format!(
                "the result is longer than the {} MiB that this server returns",
                OUTPUT_LIMIT >> 20
            ));
        }
        let (stdout, stderr) = (
            String::from_utf8_lossy(&stdout),
            String::from_utf8_lossy(&stderr),
        );
        match status.code() {
            Some(0) => {
                let mut lines = stdout.lines();
                match (lines.next(), lines.next(), lines.next()) {
                    (Some(re), Some(im), None) if !re.is_empty() && !im.is_empty() => {
                        Outcome::Value {
                            re: re.to_string(),
                            im: im.to_string(),
                            seconds,
                        }
                    }
                    _ => failed("tet did not print the two lines of a result".into()),
                }
            }
            Some(1) => {
                let message = stderr
                    .lines()
                    .rev()
                    .find_map(|line| line.strip_prefix("error: "))
                    .unwrap_or("tet failed without a message")
                    .to_string();
                Outcome::Refused { message, seconds }
            }
            Some(code) => failed(format!("tet ended with the unexpected exit code {code}")),
            None => failed(format!(
                "tet was stopped by the system ({status}): it needed more memory than this \
                 server allows, or it was ended by hand"
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_processor_time_of_a_computation_is_twice_what_it_can_use_and_a_minute() {
        let minute = Duration::from_secs(60);
        assert_eq!(cpu_cap(minute, 1), (180, 190));
        assert_eq!(cpu_cap(Duration::from_secs(6 * 3600), 2), (86_460, 86_480));
        assert_eq!(cpu_cap(minute, 16), (1_980, 2_140));
        // (no threads are one, as a computation is at least one)
        assert_eq!(cpu_cap(minute, 0), cpu_cap(minute, 1));
        // A limit beyond any time is a number that every system takes.
        let (told, ended) = cpu_cap(Duration::from_secs(u64::MAX), 64);
        assert_eq!((told, ended), (1 << 62, 1 << 62));
        // A tet that is told nothing runs one thread; one that is told 1
        // takes every processor, and one that is told more takes those.
        assert_eq!(threads_of(None), 1);
        assert_eq!(threads_of(Some(1)), processors());
        assert_eq!(threads_of(Some(3)), 3);
        assert!(processors() >= 1);
    }

    /// The kernel says why it ends a process that has used its processor
    /// time, when the time at which it does so without a word is later:
    /// that is how the server knows a time limit from a failure.
    #[cfg(unix)]
    #[test]
    fn a_child_that_uses_up_its_processor_time_is_ended_and_the_server_knows_why() {
        let mut command = Command::new("/bin/sh");
        command
            .args(["-c", "while :; do :; done"])
            .stdin(Stdio::null());
        let (told, ended) = (1, 11);
        limits::apply(&mut command, None, None, Some((told, ended)));
        let started = Instant::now();
        let mut child = command.spawn().expect("a shell");
        let status = child.wait().expect("the end of the shell");
        assert!(out_of_processor_time(&status), "{status}");
        assert!(started.elapsed() >= Duration::from_millis(900));
        // One that ends by itself, or is ended otherwise, did not.
        let fine = Command::new("/bin/sh").args(["-c", "exit 3"]).status();
        assert!(!out_of_processor_time(&fine.expect("a shell")));
        let killed = Command::new("/bin/sh")
            .args(["-c", "kill -KILL $$"])
            .status();
        assert!(!out_of_processor_time(&killed.expect("a shell")));
    }

    #[test]
    fn slots_are_taken_at_once_or_not_at_all() {
        let slots = Slots::default();
        let first = slots.take(2).unwrap();
        let second = slots.take(2).unwrap();
        assert_eq!(slots.taken(), 2);
        // None is free, and nothing waits for one.
        let started = Instant::now();
        assert!(slots.take(2).is_none());
        assert!(started.elapsed() < Duration::from_millis(100));
        assert_eq!(slots.taken(), 2);
        // The number of slots can change while some are taken.
        let third = slots.take(3).unwrap();
        assert!(slots.take(3).is_none() && slots.take(1).is_none());
        drop(first);
        assert!(slots.take(2).is_none());
        drop((second, third));
        assert_eq!(slots.taken(), 0);
        assert!(slots.take(1).is_some());
        assert!(slots.take(0).is_none());
    }
}

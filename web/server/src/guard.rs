//! The end of the calculations when the server is gone.
//!
//! A calculation ends at its time limit, which the server watches, and
//! where the kernel can be asked it ends a child together with its parent
//! (`run.rs`). Neither reaches what a child has started itself:
//! `symbolic-math` runs `tet`, and a `tet` whose `symbolic-math` ended with
//! the server would go on with nobody left to stop it. So the server has a
//! guard: a small process of its own (`tet-web --guard`) at the other end
//! of a pipe. The server tells it the process group of every calculation
//! that starts and of every one that ends. When the pipe closes, because
//! the server has ended, however that came about, the guard ends the groups
//! that are left, takes away what they left on the disk (the directory in
//! which the runs of `symbolic-math` write), and then ends itself.

use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// Ends every process of a group, at once and without asking it.
#[cfg(unix)]
pub fn end_group(group: i32) {
    extern "C" {
        fn kill(pid: std::os::raw::c_int, signal: std::os::raw::c_int) -> std::os::raw::c_int;
    }
    // (0 and 1 would be the group of the caller and every process there is)
    if group > 1 {
        // SAFETY: a signal to a process group; `kill` takes two integers.
        unsafe {
            kill(-group, 9);
        }
    }
}

#[cfg(not(unix))]
pub fn end_group(_: i32) {}

/// The beginning of the name of a directory that the guard takes away: the
/// one that `sm.rs` gives the directory of its runs, and no other.
pub const SWEPT: &str = "tet-web-sm-";

/// What the guard has to do when the pipe closes.
#[derive(Debug, Default, PartialEq)]
struct Duty {
    /// The process groups to end.
    groups: Vec<i32>,
    /// The directories to take away.
    directories: Vec<PathBuf>,
}

/// Whether the guard takes a directory away: only one that is named whole
/// and as the server names the directory of its runs.
fn swept(directory: &Path) -> bool {
    directory.is_absolute()
        && directory
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name.starts_with(SWEPT) && name.len() > SWEPT.len())
}

/// What the guard does with the lines that it is sent: `+N` is a group to
/// end when the pipe closes, `-N` is one that has ended by itself, and
/// `=PATH` is a directory to take away then.
fn told(duty: &mut Duty, line: &str) {
    let rest = line.get(1..).unwrap_or("");
    let number = rest.trim().parse::<i32>().ok();
    let groups = &mut duty.groups;
    match (line.as_bytes().first(), number) {
        (Some(b'+'), Some(group)) if group > 1 && !groups.contains(&group) => groups.push(group),
        (Some(b'-'), Some(group)) => groups.retain(|known| *known != group),
        (Some(b'='), _) => {
            let directory = PathBuf::from(rest);
            if swept(&directory) && !duty.directories.contains(&directory) {
                duty.directories.push(directory);
            }
        }
        _ => {}
    }
}

/// The guard itself: reads its standard input to the end, ends the groups
/// that it was told of and that are still there, and takes away what the
/// runs of the server left in its directory.
pub fn run() -> ExitCode {
    let mut duty = Duty::default();
    for line in std::io::stdin().lock().lines() {
        match line {
            Ok(line) => told(&mut duty, &line),
            Err(_) => break,
        }
    }
    for group in &duty.groups {
        end_group(*group);
    }
    for directory in &duty.directories {
        // (a process that is ending may write there for a moment more)
        for _ in 0..20 {
            match std::fs::remove_dir_all(directory) {
                Err(error) if error.kind() != std::io::ErrorKind::NotFound => {
                    std::thread::sleep(Duration::from_millis(100));
                }
                _ => break,
            }
        }
    }
    ExitCode::SUCCESS
}

#[cfg(unix)]
mod process {
    use std::io::Write;
    use std::os::unix::process::CommandExt;
    use std::process::{Child, ChildStdin, Command, Stdio};

    /// The guard as a process and the pipe to it.
    pub struct Process {
        child: Child,
        pipe: ChildStdin,
    }

    impl Process {
        /// Starts this program once more, as the guard. It is a process
        /// group of its own, so that what ends the group of the server, as
        /// an interrupt at a terminal does, leaves it there to do its work.
        pub fn start() -> std::io::Result<Process> {
            let mut child = Command::new(std::env::current_exe()?)
                .arg("--guard")
                .stdin(Stdio::piped())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .process_group(0)
                .spawn()?;
            match child.stdin.take() {
                Some(pipe) => Ok(Process { child, pipe }),
                None => Err(std::io::Error::other("the guard has no pipe")),
            }
        }

        pub fn tell(&mut self, line: &str) -> std::io::Result<()> {
            self.pipe.write_all(line.as_bytes())?;
            self.pipe.flush()
        }
    }

    impl Drop for Process {
        fn drop(&mut self) {
            // A guard that is not told anything any more has ended, or ends
            // when the pipe goes with this value: it is not left a zombie.
            let _ = self.child.try_wait();
        }
    }
}

#[cfg(not(unix))]
mod process {
    pub struct Process;

    impl Process {
        pub fn start() -> std::io::Result<Process> {
            Err(std::io::Error::other("there is no guard on this system"))
        }

        pub fn tell(&mut self, _: &str) -> std::io::Result<()> {
            Ok(())
        }
    }
}

use process::Process;

#[derive(Default)]
struct State {
    process: Option<Process>,
    /// The groups of the calculations that run now.
    groups: Vec<i32>,
    /// The directories that go when the server has ended.
    directories: Vec<PathBuf>,
}

/// The guard as the server sees it.
pub struct Guard {
    state: Mutex<State>,
}

/// A calculation that the guard knows of, until this value is dropped.
pub struct Watched<'a> {
    guard: &'a Guard,
    group: i32,
}

impl Guard {
    /// Starts the guard. Without one the server runs as well: the text
    /// says why there is none.
    pub fn start() -> (Guard, Option<String>) {
        let (process, remark) = match Process::start() {
            Ok(process) => (Some(process), None),
            Err(error) => (
                None,
                Some(format!("the guard could not be started: {error}")),
            ),
        };
        let state = State {
            process,
            ..State::default()
        };
        (
            Guard {
                state: Mutex::new(state),
            },
            remark,
        )
    }

    /// A guard that guards nothing, for a server that needs none.
    #[cfg(test)]
    pub fn none() -> Guard {
        Guard {
            state: Mutex::new(State::default()),
        }
    }

    /// Tells the guard a line. A guard that does not take it has ended: a
    /// new one is started and told every group that runs.
    fn tell(state: &mut State, line: &str) {
        let taken = match &mut state.process {
            Some(process) => process.tell(line).is_ok(),
            None => return,
        };
        if taken {
            return;
        }
        state.process = Process::start().ok();
        if let Some(process) = &mut state.process {
            let mut all: String = state
                .groups
                .iter()
                .map(|group| format!("+{group}\n"))
                .collect();
            for directory in &state.directories {
                all.push_str(&format!("={}\n", directory.display()));
            }
            if process.tell(&all).is_err() {
                state.process = None;
            }
        }
    }

    /// A directory that the runs of the server write in, and that nothing
    /// is left of when the server has ended: the server takes away what a
    /// run wrote when the run ends, and cannot when it ends itself first.
    pub fn clears(&self, directory: &Path) {
        // (a line is a line: a name with one in it is not told)
        if !swept(directory) || directory.to_string_lossy().contains('\n') {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if !state.directories.iter().any(|known| known == directory) {
            state.directories.push(directory.to_path_buf());
            Guard::tell(&mut state, &format!("={}\n", directory.display()));
        }
    }

    /// The process group of a calculation that has just started: the id of
    /// the child that leads it.
    pub fn watch(&self, child: u32) -> Watched<'_> {
        let group = i32::try_from(child).unwrap_or(0);
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if group > 1 {
            state.groups.push(group);
            Guard::tell(&mut state, &format!("+{group}\n"));
        }
        Watched { guard: self, group }
    }

    /// How many calculations the guard knows of.
    #[cfg(test)]
    pub fn watched(&self) -> usize {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .groups
            .len()
    }
}

impl Drop for Watched<'_> {
    fn drop(&mut self) {
        let mut state = self
            .guard
            .state
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(at) = state.groups.iter().position(|group| *group == self.group) {
            state.groups.remove(at);
            Guard::tell(&mut state, &format!("-{}\n", self.group));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_guard_keeps_the_groups_that_have_not_ended() {
        let mut duty = Duty::default();
        for line in [
            "+100", "+200", "+100", "-100", "+300 ", "-999", "+1", "+0", "+-5", "+x", "", "300",
        ] {
            told(&mut duty, line);
        }
        assert_eq!(duty.groups, [200, 300]);
        told(&mut duty, "-200");
        told(&mut duty, "-300");
        assert_eq!(duty, Duty::default());
    }

    #[test]
    fn the_guard_takes_away_the_directory_of_the_runs_and_no_other() {
        let mut duty = Duty::default();
        for line in [
            "=/tmp/tet-web-sm-4242",
            "=/tmp/tet-web-sm-4242",
            "=/var/tmp/with space/tet-web-sm-7",
            // Not the directory of the runs of a server: left alone.
            "=/tmp",
            "=/",
            "=",
            "=/tmp/tet-web-sm-",
            "=/home/somebody",
            "=tet-web-sm-4242",
            "=../tet-web-sm-4242",
            "=/tmp/tet-web-sm-4242/..",
            "+/tmp/tet-web-sm-1",
        ] {
            told(&mut duty, line);
        }
        assert_eq!(
            duty.directories,
            [
                PathBuf::from("/tmp/tet-web-sm-4242"),
                PathBuf::from("/var/tmp/with space/tet-web-sm-7"),
            ]
        );
        assert!(duty.groups.is_empty());
        // A guard that guards nothing is told nothing, and keeps it.
        let guard = Guard::none();
        guard.clears(Path::new("/tmp/tet-web-sm-4242"));
        guard.clears(Path::new("/tmp/tet-web-sm-4242"));
        guard.clears(Path::new("/tmp"));
        let state = guard.state.lock().unwrap();
        assert_eq!(state.directories, [PathBuf::from("/tmp/tet-web-sm-4242")]);
    }

    #[test]
    fn a_server_without_a_guard_runs_its_calculations_all_the_same() {
        let guard = Guard::none();
        let first = guard.watch(4242);
        let second = guard.watch(4243);
        assert_eq!(guard.watched(), 2);
        drop(first);
        assert_eq!(guard.watched(), 1);
        // (no group: nothing to watch, and nothing to forget)
        drop(guard.watch(0));
        drop(guard.watch(1));
        assert_eq!(guard.watched(), 1);
        drop(second);
        assert_eq!(guard.watched(), 0);
    }
}

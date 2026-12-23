//! ★ F8-14b (ruling PH83; the step 1 plan's §3.116 item 3 (c)): THE FILE OF A LAUNCHED SHARD.
//!
//! The launcher gives each shard that it starts one small file of its own, `realm-<node>.pid`, as the shard's standard
//! input. The file carries three things between the two programs, with no question and no time-out:
//!
//! - THE LOCK. The launcher takes the operating system's lock on the open file before the start. The shard holds the same
//!   open file for as long as it runs. So a held lock says that the shard runs, and a free lock says that it ended,
//!   whatever ended it.
//! - THE NUMBER. The shard writes its process number as its first step. So a launcher that starts again finds the number
//!   also where its own record does not name it yet.
//! - THE WORD "closing". The shard writes it at once when it is asked to stop. So the launcher tells a shard that closes a
//!   large store from a shard that hangs.
//!
//! The shard writes through its standard input and never through the file's name, so what it writes stands in the file
//! that the lock belongs to, also where a hand or a cleaner of old files deleted the name.
//!
//! **Example.** The home planet's computer repairs its store, which takes 14 minutes, and the orchestrator starts again in
//! the middle of it. The planet's file is locked, so the planet's computer runs, and nobody starts a second one.

use std::fs::File;
use std::os::fd::AsFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use vd_core::NodeId;

/// The word of the launcher in a shard's environment: "your standard input is your own file". A shard that somebody else
/// starts (a static cluster, a test) has no such word and touches nothing.
pub const LAUNCHED_KEY: &str = "VD_LAUNCHED";

/// The ONE shard program (HR3), as its file is called beside the other programs.
pub const SHARD_PROGRAM: &str = "vd-shard";

/// What a shard writes when it is asked to stop.
const CLOSING: &str = "closing";
/// Longer than the longest text of the file: a number of ten digits, the word and their two end marks.
const TEXT_MAX: usize = 64;

/// The file of the shard `node` in the launcher's directory.
#[must_use]
pub fn own_file_path(workdir: &Path, node: NodeId) -> PathBuf {
    workdir.join(format!("realm-{}.pid", node.0))
}

/// The shard whose file has this name, or `None` where the name is another one's.
#[must_use]
pub fn node_of_own_file(name: &str) -> Option<NodeId> {
    let number = name.strip_prefix("realm-")?.strip_suffix(".pid")?;
    number.parse().ok().map(NodeId)
}

/// What a shard has written into its file.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Said {
    /// Its process number.
    pub pid: Option<u32>,
    /// Whether it was asked to stop and closes.
    pub closing: bool,
}

impl Said {
    /// Read `file` from its start, whatever the position of the open file is.
    ///
    /// # Errors
    /// The system refuses the read.
    pub fn read(file: &File) -> std::io::Result<Said> {
        let mut text = [0_u8; TEXT_MAX];
        let len = file.read_at(&mut text, 0)?;
        Ok(Said::parse(&String::from_utf8_lossy(&text[..len])))
    }

    /// A line counts only with its end mark, so a line that is half written says nothing.
    fn parse(text: &str) -> Said {
        let mut lines = text
            .split_inclusive('\n')
            .filter_map(|line| line.strip_suffix('\n'));
        let pid = lines.next().and_then(|line| line.parse().ok());
        let closing = lines.next() == Some(CLOSING);
        Said { pid, closing }
    }
}

/// Whether a process holds the lock of the open `file`: the shard that the file belongs to runs. An answer that the system
/// does not give reads as yes.
#[must_use]
pub fn held(file: &File) -> bool {
    let free = file.try_lock().is_ok();
    if free {
        let _ = file.unlock();
    }
    !free
}

/// The shard's own end of its file.
pub struct OwnFile {
    file: Option<File>,
}

impl OwnFile {
    /// ★ THE FIRST STEP OF A LAUNCHED SHARD: it writes its process number into its own file. A shard that nobody launched
    /// has no such file, and nothing happens.
    ///
    /// # Errors
    /// The number cannot be written. The shard must end then: the launcher could not stop it after a restart.
    pub fn take(launched: bool) -> Result<OwnFile, String> {
        if !launched {
            return Ok(OwnFile { file: None });
        }
        let file = std::io::stdin()
            .as_fd()
            .try_clone_to_owned()
            .map(File::from)
            .map_err(|e| format!("the launcher's file is not this shard's standard input: {e}"))?;
        write_number(&file)
            .map_err(|e| format!("this shard cannot write its number into its own file: {e}"))?;
        Ok(OwnFile { file: Some(file) })
    }

    /// The shard was asked to stop: it says so at once. A shard that cannot say it is ended as one that hangs.
    pub fn say_closing(&self) {
        let Some(file) = &self.file else {
            return;
        };
        if let Err(error) = write_closing(file) {
            tracing::warn!(%error, "this shard cannot write that it closes; the launcher can end it in the middle of it");
        }
    }
}

/// Write this process's number, whole, at the start of the file.
fn write_number(file: &File) -> std::io::Result<()> {
    file.write_all_at(format!("{}\n", std::process::id()).as_bytes(), 0)
}

/// Write this process's number and the word "closing", whole, at the start of the file.
fn write_closing(file: &File) -> std::io::Result<()> {
    file.write_all_at(format!("{}\n{CLOSING}\n", std::process::id()).as_bytes(), 0)
}

/// What the system says about a process number and a program (the step 1 plan's §3.116 item 8).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Process {
    /// No running process of the program has the number.
    Gone,
    /// One has it, and this is its start as the system counts it. Two equal starts under one number are one process; the
    /// system gives the number of an ended process to another one, and that one has another start.
    Since(u64),
    /// The system does not say. The caller reads it as a process that runs: a shard is given up only on a certain word
    /// (ruling PH52).
    Unsaid,
}

/// The systems keep the first 15 bytes of a program's name beside its process.
const NAME_KEPT: usize = 15;

/// Whether `said`, a process's name as the system keeps it, is the program `program`.
fn is_program(said: &[u8], program: &str) -> bool {
    let kept = program.len().min(NAME_KEPT);
    said == &program.as_bytes()[..kept]
}

/// The process of the program `program` that has the number `pid`.
#[cfg(target_os = "linux")]
#[must_use]
pub fn process_of(pid: u32, program: &str) -> Process {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Ok(stat) => process_in(&stat, program),
        // The second one: the process ended while its line was read.
        Err(error)
            if (error.kind() == std::io::ErrorKind::NotFound)
                | (error.raw_os_error() == Some(libc::ESRCH)) =>
        {
            Process::Gone
        }
        Err(_) => Process::Unsaid,
    }
}

/// Read one line of Linux's `/proc/<pid>/stat`: the number, the program's name in brackets (a name can hold spaces and
/// brackets), the state, and as its field 22 the start in clock ticks after the machine's own start. A process that ended
/// and that nobody has read yet has the state `Z`: it holds no file and no port any more.
#[cfg(any(target_os = "linux", test))]
fn process_in(stat: &str, program: &str) -> Process {
    let Some((head, fields)) = stat.rsplit_once(')') else {
        return Process::Unsaid;
    };
    let name = head.split_once('(').map_or("", |(_, name)| name);
    let mut fields = fields.split_whitespace(); // the state is field 3
    let ended = matches!(fields.next(), Some("Z" | "X"));
    if ended | !is_program(name.as_bytes(), program) {
        return Process::Gone;
    }
    let since = fields.nth(18).and_then(|field| field.parse().ok()); // the 19th field after the state
    since.map_or(Process::Unsaid, Process::Since)
}

/// The process of the program `program` that has the number `pid`.
#[cfg(target_os = "macos")]
#[must_use]
pub fn process_of(pid: u32, program: &str) -> Process {
    let Ok(pid) = libc::c_int::try_from(pid) else {
        return Process::Gone; // no process has such a number
    };
    let mut facts = std::mem::MaybeUninit::<libc::proc_bsdinfo>::zeroed();
    let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int; // 136
    // SAFETY: the system writes at most `size` bytes into `facts`, which has that size and lives through the call.
    let written = unsafe {
        libc::proc_pidinfo(
            pid,
            libc::PROC_PIDTBSDINFO,
            0,
            facts.as_mut_ptr().cast(),
            size,
        )
    };
    if written == size {
        // SAFETY: the system filled all of it, and each field is a number (zeroes before the call).
        let facts = unsafe { facts.assume_init() };
        let name = facts.pbi_comm.map(|letter| letter as u8);
        let name = name.split(|letter| *letter == 0).next().unwrap_or(&[]);
        return if is_program(name, program) {
            Process::Since(facts.pbi_start_tvsec * 1_000_000 + facts.pbi_start_tvusec)
        } else {
            Process::Gone
        };
    }
    if std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
        return Process::Gone; // also a process that ended and that nobody has read yet
    }
    // The system tells the facts of another user's process to nobody, and its program to everybody.
    match program_file(pid) {
        Some(file) if !is_program(file.as_bytes(), program) => Process::Gone,
        _ => Process::Unsaid,
    }
}

/// The name of the file that the process `pid` runs, cut as the system cuts a program's name.
#[cfg(target_os = "macos")]
fn program_file(pid: libc::c_int) -> Option<String> {
    let mut path = [0_u8; libc::PROC_PIDPATHINFO_MAXSIZE as usize];
    // SAFETY: the system writes at most `path.len()` bytes into `path`, which lives through the call.
    let len = unsafe {
        libc::proc_pidpath(
            pid,
            path.as_mut_ptr().cast(),
            libc::PROC_PIDPATHINFO_MAXSIZE as u32,
        )
    };
    let path = path.get(..usize::try_from(len).ok()?)?;
    let file = path.rsplit(|letter| *letter == b'/').next()?;
    let file = String::from_utf8_lossy(&file[..file.len().min(NAME_KEPT)]).into_owned();
    (!file.is_empty()).then_some(file)
}

/// Any other system: the answer is not known.
#[cfg(not(any(target_os = "linux", target_os = "macos")))]
#[must_use]
pub fn process_of(_pid: u32, _program: &str) -> Process {
    Process::Unsaid
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A line counts only with its end mark: a half-written number or word says nothing.
    #[test]
    fn a_shards_words_count_only_with_their_end_marks() {
        let said = |pid, closing| Said { pid, closing };
        assert_eq!(
            [
                "",
                "12",
                "123\n",
                "123\nclosi",
                "123\nclosing\n",
                "x\nclosing\n",
                "\n",
            ]
            .map(Said::parse),
            [
                said(None, false),
                said(None, false),
                said(Some(123), false),
                said(Some(123), false),
                said(Some(123), true),
                said(None, true),
                said(None, false),
            ]
        );
    }

    /// The shard writes at the start of its file and the launcher reads there, whatever the position of the open file is.
    #[test]
    fn a_shards_number_and_its_word_stand_in_its_own_file() {
        let path = std::env::temp_dir().join(format!("vd-own-file-{}", std::process::id()));
        let file = File::options()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
            .expect("the file");
        let me = Some(std::process::id());
        let before = Said::read(&file).expect("an empty file");
        write_number(&file).expect("the number");
        let running = Said::read(&file).expect("the number stands");
        let own = OwnFile {
            file: Some(file.try_clone().expect("a second handle")),
        };
        own.say_closing();
        let closing = Said::read(&file).expect("the word stands");
        std::fs::remove_file(&path).expect("the file goes");
        own.say_closing();
        assert_eq!(
            [
                before,
                running,
                closing,
                Said::read(&file).expect("no name, one file")
            ],
            [
                Said::default(),
                Said {
                    pid: me,
                    closing: false
                },
                Said {
                    pid: me,
                    closing: true
                },
                Said {
                    pid: me,
                    closing: true
                },
            ]
        );
    }

    /// A shard that nobody launched touches nothing.
    #[test]
    fn a_shard_with_no_launcher_has_no_file() {
        let own = OwnFile::take(false).expect("nothing to write");
        own.say_closing();
        assert!(own.file.is_none());
    }

    #[test]
    fn a_files_name_names_its_shard() {
        let path = own_file_path(Path::new("/w"), NodeId(1_007));
        assert_eq!(path, Path::new("/w/realm-1007.pid"));
        assert_eq!(
            [
                "realm-1007.pid",
                "realm-1007.log",
                "realm-x.pid",
                "outbox-1007.redb"
            ]
            .map(node_of_own_file),
            [Some(NodeId(1_007)), None, None, None]
        );
    }

    /// The system names the program and the start of a running process, and says where no process of a program has a
    /// number: also where the process ended and nobody has read its end yet.
    #[test]
    fn a_number_names_the_process_that_has_it_and_its_start() {
        let me = std::env::current_exe().expect("this program");
        let name = me.file_name().expect("its name").to_string_lossy();
        let Process::Since(mine) = process_of(std::process::id(), &name) else {
            panic!("the system names this program {name}");
        };
        let mut child = std::process::Command::new("sleep")
            .arg("60")
            .spawn()
            .expect("a second process");
        let Process::Since(its) = started(child.id()) else {
            panic!("the system names the second process");
        };
        child.kill().expect("its end");
        let begin = std::time::Instant::now();
        while (process_of(child.id(), "sleep") != Process::Gone)
            & (begin.elapsed() < std::time::Duration::from_secs(5))
        {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let unread = process_of(child.id(), "sleep");
        let _ = child.wait();
        assert_eq!(
            [
                process_of(std::process::id(), &name),
                process_of(std::process::id(), "vd-shard"),
                unread,
                process_of(child.id(), "sleep"),
                process_of(u32::MAX, "vd-shard"),
                // The system's own first process: another user's, and another program.
                process_of(1, "vd-shard"),
            ],
            [
                Process::Since(mine),
                Process::Gone,
                Process::Gone,
                Process::Gone,
                Process::Gone,
                Process::Gone,
            ]
        );
        assert!(mine <= its, "the second process started later");
    }

    /// The process `pid` as the program `sleep`, once the system has started that program in it.
    fn started(pid: u32) -> Process {
        let begin = std::time::Instant::now();
        loop {
            let process = process_of(pid, "sleep");
            if (process != Process::Gone) | (begin.elapsed() > std::time::Duration::from_secs(5)) {
                return process;
            }
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }

    /// A line of Linux's `/proc/<pid>/stat`, read on every system: a name with a space and a bracket, a process that ended
    /// and is not read yet, a line that is cut, and a name of more than 15 bytes.
    #[test]
    fn a_line_of_linux_names_the_program_and_the_start() {
        let line = |name: &str, state: &str| {
            format!(
                "4711 ({name}) {state} 1 4711 4711 0 -1 4194560 1 0 0 0 5 6 7 8 20 0 9 0 123456 7 8"
            )
        };
        assert_eq!(
            [
                process_in(&line("vd-shard", "S"), "vd-shard"),
                process_in(&line("a) (b", "R"), "a) (b"),
                process_in(&line("vd-shard", "Z"), "vd-shard"),
                process_in(&line("vd-gateway", "S"), "vd-shard"),
                process_in("4711 (vd-shard) S 1 4711", "vd-shard"),
                process_in("", "vd-shard"),
                process_in(&line("vd-orchestrator", "S"), "vd-orchestrator-of-tomorrow"),
            ],
            [
                Process::Since(123_456),
                Process::Since(123_456),
                Process::Gone,
                Process::Gone,
                Process::Unsaid,
                Process::Unsaid,
                Process::Since(123_456),
            ]
        );
    }
}

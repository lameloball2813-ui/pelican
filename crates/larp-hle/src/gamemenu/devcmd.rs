//! A test channel for working out new features in the running game, on only
//! with `LARP_MENU_DEVCMD=1`: lines in
//! `<LARP_DATA_DIR>\menu-cmd.txt` are run on the title's thread, one file at a
//! time, and what they give goes to the log (`game_menu: cmd ...`). The file is
//! renamed to `menu-cmd.done` when its lines have run.
//!
//! Lines: `native <hash> args..`, `call <rva> args..` (an integer function of
//! the image, win64), `read <addr> <bytes>`, `w32 <addr> <v>`, `w64 <addr> <v>`,
//! `wait <frames>`, `# note`. An argument is a number (`0x..` or decimal),
//! `me` / `second` (a ped's two reference cells), `$r0`..`$r7` (the cells of the
//! last result), `$v0`..`$v9` (saved with `set vN <arg>`), `base`, `pedobj`,
//! `key:<model name>`, `joaat:<name>`, `f:<float>`, `rva:<offset>`.

use std::path::PathBuf;
use std::sync::Mutex;

use super::features::model_key;
use super::game::{self, Ctx};
use super::mem;

struct State {
    lines: Vec<String>,
    next: usize,
    wait: u64,
    r: [u64; 8],
    v: [u64; 10],
}

/// Scratch memory for arguments passed by pointer (`buf`).
static BUF: Mutex<[u64; 64]> = Mutex::new([0; 64]);

static STATE: Mutex<State> = Mutex::new(State { lines: Vec::new(), next: 0, wait: 0, r: [0; 8], v: [0; 10] });

fn file() -> Option<PathBuf> {
    std::env::var_os("LARP_DATA_DIR").map(|d| PathBuf::from(d).join("menu-cmd.txt"))
}

fn say(line: String) {
    tracing::info!(target: "game_menu", "cmd {line}");
}

/// Whether the channel is on: only when `LARP_MENU_DEVCMD=1` is set, so a
/// release never runs a file it finds.
fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("LARP_MENU_DEVCMD").is_ok_and(|v| v.trim() == "1"))
}

/// Whether there is something to run (checked every few frames).
pub fn waiting(frame: u64) -> bool {
    if !enabled() {
        return false;
    }
    let s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    s.next < s.lines.len() || (frame.is_multiple_of(30) && file().is_some_and(|f| f.exists()))
}

/// On the title's thread.
pub fn frame(c: &Ctx, base: usize) {
    let mut s = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if s.next >= s.lines.len() {
        let Some(f) = file() else { return };
        let Ok(text) = std::fs::read_to_string(&f) else { return };
        let _ = std::fs::rename(&f, f.with_extension("done"));
        s.lines = text.lines().map(str::trim).filter(|l| !l.is_empty()).map(str::to_owned).collect();
        s.next = 0;
        s.wait = 0;
        say(format!("file: {} lines", s.lines.len()));
    }
    while s.next < s.lines.len() {
        if s.wait > 0 {
            s.wait -= 1;
            return;
        }
        let line = s.lines[s.next].clone();
        s.next += 1;
        if line.starts_with('#') {
            say(line);
            continue;
        }
        match run(c, base, &mut s, &line) {
            Ok(out) => say(format!("{line} => {out}")),
            Err(why) => say(format!("{line} => ERROR {why}")),
        }
    }
}

fn arg(c: &Ctx, base: usize, s: &State, a: &str, out: &mut Vec<u64>) -> Result<(), String> {
    let num = |t: &str| -> Result<u64, String> {
        let t = t.trim();
        if let Some(h) = t.strip_prefix("0x") {
            u64::from_str_radix(&h.replace('_', ""), 16).map_err(|e| format!("{t}: {e}"))
        } else if let Some(n) = t.strip_prefix('-') {
            n.parse::<i64>().map(|v| (-v) as u64).map_err(|e| format!("{t}: {e}"))
        } else {
            t.parse::<u64>().map_err(|e| format!("{t}: {e}"))
        }
    };
    match a {
        "me" => out.extend(c.ped),
        "second" => {
            let r = c.call(0xDA47_D31E_9BE2_9968, &[])?;
            out.extend([r[0], r[1]]);
        }
        "base" => out.push(base as u64),
        "buf" => out.push(BUF.lock().unwrap_or_else(|e| e.into_inner()).as_ptr() as u64),
        "pedobj" => out.push(c.player_object().unwrap_or(0) as u64),
        _ => {
            if let Some((l, r)) = a.split_once('+') {
                let mut v = Vec::new();
                arg(c, base, s, l, &mut v)?;
                out.push(v.first().copied().unwrap_or(0).wrapping_add(num(r)?));
            } else if let Some(i) = a.strip_prefix("$r") {
                out.push(s.r[i.parse::<usize>().map_err(|e| e.to_string())?.min(7)]);
            } else if let Some(i) = a.strip_prefix("$v") {
                out.push(s.v[i.parse::<usize>().map_err(|e| e.to_string())?.min(9)]);
            } else if let Some(n) = a.strip_prefix("key:") {
                out.push(model_key(n));
            } else if let Some(n) = a.strip_prefix("joaat:") {
                out.push(u64::from(game::joaat(n)));
            } else if let Some(n) = a.strip_prefix("f:") {
                out.push(u64::from(n.parse::<f32>().map_err(|e| e.to_string())?.to_bits()));
            } else if let Some(n) = a.strip_prefix("rva:") {
                out.push(base as u64 + num(n)?);
            } else {
                out.push(num(a)?);
            }
        }
    }
    Ok(())
}

fn args(c: &Ctx, base: usize, s: &State, parts: &[&str]) -> Result<Vec<u64>, String> {
    let mut out = Vec::new();
    for a in parts {
        arg(c, base, s, a, &mut out)?;
    }
    Ok(out)
}

fn run(c: &Ctx, base: usize, s: &mut State, line: &str) -> Result<String, String> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    let (cmd, rest) = parts.split_first().ok_or("empty")?;
    match *cmd {
        "wait" => {
            s.wait = rest.first().and_then(|n| n.parse().ok()).unwrap_or(30);
            Ok(format!("waiting {} frames", s.wait))
        }
        "set" => {
            let i: usize = rest.first().and_then(|v| v.strip_prefix('v')).and_then(|v| v.parse().ok()).ok_or("set vN arg")?;
            let v = args(c, base, s, &rest[1..])?;
            s.v[i.min(9)] = v.first().copied().unwrap_or(0);
            Ok(format!("v{i} = {:#x}", s.v[i.min(9)]))
        }
        "native" => {
            let a = args(c, base, s, rest)?;
            let (hash, a) = a.split_first().ok_or("native <hash> args")?;
            let r = c.call(*hash, a)?;
            s.r[..4].copy_from_slice(&r);
            Ok(format!("{:#x} {:#x} {:#x} {:#x}", r[0], r[1], r[2], r[3]))
        }
        "call" => {
            let a = args(c, base, s, rest)?;
            let (rva, a) = a.split_first().ok_or("call <rva> args")?;
            let mut x = [0u64; 8];
            for (d, v) in x.iter_mut().zip(a) {
                *d = *v;
            }
            let at = if (*rva as usize) < 0x1_0000_0000 { base + *rva as usize } else { *rva as usize };
            // SAFETY: a test of the title's own function, asked for by name in the test file.
            let f: unsafe extern "win64" fn(u64, u64, u64, u64, u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(at) };
            let r = unsafe { f(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7]) };
            s.r[0] = r;
            Ok(format!("{r:#x}"))
        }
        "read" => {
            let a = args(c, base, s, rest)?;
            let at = *a.first().ok_or("read <addr> <bytes>")? as usize;
            let n = a.get(1).copied().unwrap_or(64).min(4096) as usize;
            let b = mem::read_vec(at, n).ok_or("not readable")?;
            for (i, ch) in b.chunks(8).enumerate().take(8) {
                if ch.len() == 8 {
                    s.r[i] = u64::from_le_bytes(ch.try_into().unwrap());
                }
            }
            Ok(b.chunks(8).map(|ch| ch.iter().rev().map(|x| format!("{x:02x}")).collect::<String>()).collect::<Vec<_>>().join(" "))
        }
        "w32" | "w64" => {
            let a = args(c, base, s, rest)?;
            let (at, v) = (*a.first().ok_or("addr")? as usize, *a.get(1).ok_or("value")?);
            let ok = if *cmd == "w32" { mem::write(at, &(v as u32).to_le_bytes()) } else { mem::write(at, &v.to_le_bytes()) };
            Ok(if ok { "written".into() } else { "NOT written".into() })
        }
        _ => Err(format!("unknown command {cmd}")),
    }
}

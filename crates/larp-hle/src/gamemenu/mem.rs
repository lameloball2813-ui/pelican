//! Reads and writes of our own process that fail instead of faulting, for
//! the title's memory the game menu looks at (after mandy's
//! `apps/leonida/src/player.rs` `mem`, GPL-3.0).

unsafe extern "system" {
    fn GetCurrentProcess() -> isize;
    fn ReadProcessMemory(process: isize, address: usize, buffer: *mut u8, size: usize, read: *mut usize) -> i32;
    fn WriteProcessMemory(process: isize, address: usize, buffer: *const u8, size: usize, written: *mut usize) -> i32;
}

/// Fills `out` from `address`; false when any part is not readable.
pub fn read(address: usize, out: &mut [u8]) -> bool {
    if address < 0x10000 {
        return false;
    }
    let mut got = 0usize;
    // SAFETY: a read of our own process into a buffer of `out.len()` bytes.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), address, out.as_mut_ptr(), out.len(), &mut got) };
    ok != 0 && got == out.len()
}

pub fn read_vec(address: usize, len: usize) -> Option<Vec<u8>> {
    let mut data = vec![0u8; len];
    read(address, &mut data).then_some(data)
}

pub fn read_u64(address: usize) -> Option<u64> {
    let mut b = [0u8; 8];
    read(address, &mut b).then(|| u64::from_le_bytes(b))
}

pub fn read_u32(address: usize) -> Option<u32> {
    let mut b = [0u8; 4];
    read(address, &mut b).then(|| u32::from_le_bytes(b))
}

/// Writes `data` at `address`; false when any part is not writable.
pub fn write(address: usize, data: &[u8]) -> bool {
    if address < 0x10000 {
        return false;
    }
    let mut put = 0usize;
    // SAFETY: a write into our own process from a buffer of `data.len()` bytes.
    let ok = unsafe { WriteProcessMemory(GetCurrentProcess(), address, data.as_ptr(), data.len(), &mut put) };
    ok != 0 && put == data.len()
}

/// Three floats at `address`, when they read as a place in a world.
pub fn read_vector(address: usize) -> Option<[f32; 3]> {
    let b = read_vec(address, 12)?;
    let v: [f32; 3] = std::array::from_fn(|i| f32::from_le_bytes(b[i * 4..i * 4 + 4].try_into().unwrap()));
    v.iter().all(|c| c.is_finite() && c.abs() < 1.0e6).then_some(v)
}

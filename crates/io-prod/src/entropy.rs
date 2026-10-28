//! ★ THE OPERATING SYSTEM'S RANDOM SOURCE behind the entropy seam (`vd_sim::io::Entropy`; the weather design WQ8 (a),
//! ruling B131): the production twin of `vd_sim::io::mem::FixedEntropy`. Read by file I/O from the OS's own device — no
//! crate added — once per planet ever, for its weather epoch.

use std::io::Read;

/// The operating system's random device.
const OS_RANDOM_DEVICE: &str = "/dev/urandom";

/// The production entropy source: eight bytes from the OS's random device a draw.
#[derive(Clone, Copy, Debug, Default)]
pub struct OsEntropy;

impl vd_sim::io::Entropy for OsEntropy {
    fn draw_u64(&mut self) -> Option<u64> {
        let mut word = [0u8; 8];
        std::fs::File::open(OS_RANDOM_DEVICE)
            .and_then(|mut device| device.read_exact(&mut word))
            .ok()?;
        Some(u64::from_le_bytes(word))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use vd_sim::io::Entropy;

    #[test]
    fn two_draws_from_the_os_differ() {
        let mut source = OsEntropy;
        let (a, b) = (source.draw_u64(), source.draw_u64());
        assert!(a.is_some() && b.is_some());
        // Two equal 64-bit draws: a chance of one in 2⁶⁴.
        assert_ne!(a, b);
    }
}

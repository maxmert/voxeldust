//! A KTX 2.0 writer for block-compressed 2D array textures with zstd supercompression (Khronos KTX 2.0, §3; the data
//! format descriptor of the Khronos Data Format 1.3, the BC5 and BC7 colour models). Bevy reads the file with its own KTX2
//! loader (the `ktx2` and `zstd_rust` features it carries by default).
//!
//! Layout: the identifier, the header, the index, the level index (one row a mip), the data format descriptor, the
//! key/value data (the writer's name), then the mips' data, each supercompressed, smallest mip first as the format asks.
//! Every mip holds all the array's layers in order.

use std::io::Write as _;

/// `VK_FORMAT_BC5_UNORM_BLOCK`.
pub const BC5_UNORM: u32 = 141;
/// `VK_FORMAT_BC7_UNORM_BLOCK`.
pub const BC7_UNORM: u32 = 145;
/// `VK_FORMAT_BC7_SRGB_BLOCK`.
pub const BC7_SRGB: u32 = 146;

const IDENTIFIER: [u8; 12] = [
    0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A,
];
/// `KHR_DF_MODEL_BC5`, `KHR_DF_MODEL_BC7`.
const MODEL_BC5: u32 = 131;
const MODEL_BC7: u32 = 134;
/// `KHR_DF_PRIMARIES_BT709`; `KHR_DF_TRANSFER_LINEAR`, `KHR_DF_TRANSFER_SRGB`.
const PRIMARIES_BT709: u32 = 1;
const TRANSFER_LINEAR: u32 = 1;
const TRANSFER_SRGB: u32 = 2;
/// The supercompression scheme `KTX_SS_ZSTD`.
const SUPERCOMPRESSION_ZSTD: u32 = 2;

/// The data format descriptor for a format above.
fn dfd(vk_format: u32) -> Result<Vec<u8>, String> {
    // (colour model, transfer, samples as (bit offset, bit length − 1, channel id)).
    let (model, transfer, samples): (u32, u32, &[(u32, u32, u32)]) = match vk_format {
        BC7_SRGB => (MODEL_BC7, TRANSFER_SRGB, &[(0, 127, 0)]),
        BC7_UNORM => (MODEL_BC7, TRANSFER_LINEAR, &[(0, 127, 0)]),
        BC5_UNORM => (MODEL_BC5, TRANSFER_LINEAR, &[(0, 63, 0), (64, 63, 1)]),
        other => return Err(format!("no descriptor for VkFormat {other}")),
    };
    let block_size = 24 + 16 * samples.len() as u32;
    let mut out = Vec::new();
    let mut word = |w: u32| out.extend_from_slice(&w.to_le_bytes());
    word(4 + block_size); // dfdTotalSize
    word(0); // vendorId 0 (Khronos), descriptorType 0 (basic)
    word(2 | (block_size << 16)); // versionNumber 2, descriptorBlockSize
    word(model | (PRIMARIES_BT709 << 8) | (transfer << 16)); // flags 0: straight alpha
    word(3 | (3 << 8)); // texelBlockDimension: 4 × 4 × 1 × 1 (each less one)
    word(16); // bytesPlane0: one 16-byte block
    word(0);
    for &(offset, length, channel) in samples {
        word(offset | (length << 16) | (channel << 24));
        word(0); // samplePosition
        word(0); // sampleLower
        word(u32::MAX); // sampleUpper
    }
    Ok(out)
}

/// The key/value data: the writer's name, padded to four bytes.
fn kvd() -> Vec<u8> {
    let entry = b"KTXwriter\0vd-surface-import\0";
    let mut out = Vec::new();
    out.extend_from_slice(&(entry.len() as u32).to_le_bytes());
    out.extend_from_slice(entry);
    while out.len() % 4 != 0 {
        out.push(0);
    }
    out
}

/// ★ AN ARRAY THIS TOOL WROTE, READ BACK: its side, its layers and each mip's blocks for every layer in order (the zstd
/// undone) — the reused layers of `--reuse`.
///
/// # Errors
/// The file does not read as a KTX 2.0 file with zstd mips.
pub fn read(path: &std::path::Path) -> Result<(u32, u32, Vec<Vec<u8>>), String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let reader =
        ::ktx2::Reader::new(&bytes[..]).map_err(|e| format!("{}: {e:?}", path.display()))?;
    let header = reader.header();
    let mut levels = Vec::new();
    for (k, level) in reader.levels().enumerate() {
        let mut data = Vec::with_capacity(level.uncompressed_byte_length as usize);
        let mut decoder = ruzstd::decoding::StreamingDecoder::new(level.data)
            .map_err(|e| format!("{} mip {k}: {e:?}", path.display()))?;
        std::io::Read::read_to_end(&mut decoder, &mut data)
            .map_err(|e| format!("{} mip {k}: {e}", path.display()))?;
        levels.push(data);
    }
    Ok((header.pixel_width, header.layer_count.max(1), levels))
}

/// Writes a `side` × `side` array of `layers` layers; `levels[k]` is mip `k`'s blocks for every layer in order.
pub fn write(
    path: &std::path::Path,
    vk_format: u32,
    side: u32,
    layers: u32,
    levels: &[Vec<u8>],
) -> Result<(), String> {
    write_rect(path, vk_format, (side, side), layers, levels)
}

/// ★ Writes a `width` × `height` texture (2026-12-13, the packs' textures to BC7: many are not square); `layers` nought for a
/// plain 2D texture (as the packs' own files state it), else an array.
pub fn write_rect(
    path: &std::path::Path,
    vk_format: u32,
    (width, height): (u32, u32),
    layers: u32,
    levels: &[Vec<u8>],
) -> Result<(), String> {
    let dfd = dfd(vk_format)?;
    let kvd = kvd();
    let level_count = levels.len() as u32;
    let header_len = 12 + 9 * 4 + 4 * 4 + 2 * 8;
    let level_index_len = 24 * levels.len();
    let dfd_offset = header_len + level_index_len;
    let kvd_offset = dfd_offset + dfd.len();
    let data_start = kvd_offset + kvd.len();
    let compressed: Vec<Vec<u8>> = levels
        .iter()
        .map(|l| {
            ruzstd::encoding::compress_to_vec(&l[..], ruzstd::encoding::CompressionLevel::Fastest)
        })
        .collect();
    // The smallest mip first in the file; the level index lists mip 0 first.
    let mut offsets = vec![0u64; levels.len()];
    let mut at = data_start as u64;
    for k in (0..levels.len()).rev() {
        offsets[k] = at;
        at += compressed[k].len() as u64;
    }
    let mut out = Vec::with_capacity(at as usize);
    out.extend_from_slice(&IDENTIFIER);
    for w in [
        vk_format,
        1,
        width,
        height,
        0,
        layers,
        1,
        level_count,
        SUPERCOMPRESSION_ZSTD,
    ] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    for w in [
        dfd_offset as u32,
        dfd.len() as u32,
        kvd_offset as u32,
        kvd.len() as u32,
    ] {
        out.extend_from_slice(&w.to_le_bytes());
    }
    out.extend_from_slice(&0u64.to_le_bytes()); // sgdByteOffset
    out.extend_from_slice(&0u64.to_le_bytes()); // sgdByteLength
    for k in 0..levels.len() {
        out.extend_from_slice(&offsets[k].to_le_bytes());
        out.extend_from_slice(&(compressed[k].len() as u64).to_le_bytes());
        out.extend_from_slice(&(levels[k].len() as u64).to_le_bytes());
    }
    out.extend_from_slice(&dfd);
    out.extend_from_slice(&kvd);
    for k in (0..levels.len()).rev() {
        out.extend_from_slice(&compressed[k]);
    }
    let mut file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(&out)
        .map_err(|e| format!("{}: {e}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_reader_bevy_uses_reads_the_written_array() {
        let dir = std::env::temp_dir().join(format!("vd-ktx2-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("a temporary folder");
        let path = dir.join("t.ktx2");
        // 8 × 8, two layers, mips 8, 4, 2, 1: 4, 1, 1, 1 blocks a layer.
        let levels: Vec<Vec<u8>> = [4usize, 1, 1, 1]
            .iter()
            .enumerate()
            .map(|(k, blocks)| vec![k as u8; blocks * 16 * 2])
            .collect();
        write(&path, BC7_SRGB, 8, 2, &levels).expect("written");
        let bytes = std::fs::read(&path).expect("read back");
        let reader = ::ktx2::Reader::new(&bytes[..]).expect("a valid KTX2 file");
        let header = reader.header();
        assert_eq!(header.pixel_width, 8);
        assert_eq!(header.layer_count, 2);
        assert_eq!(header.level_count, 4);
        assert_eq!(
            header.supercompression_scheme,
            Some(::ktx2::SupercompressionScheme::Zstandard)
        );
        for (k, level) in reader.levels().enumerate() {
            assert_eq!(level.uncompressed_byte_length as usize, levels[k].len());
            let raw = ruzstd::decoding::StreamingDecoder::new(level.data).map(|mut d| {
                let mut v = Vec::new();
                std::io::Read::read_to_end(&mut d, &mut v).map(|_| v)
            });
            assert_eq!(
                raw.ok().and_then(Result::ok).as_deref(),
                Some(&levels[k][..])
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }
}

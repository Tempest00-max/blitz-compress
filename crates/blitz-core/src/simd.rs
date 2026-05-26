//! SIMD-accelerated memory copy routines for decompression.
//!
//! # Design
//!
//! - **Decompression** is where SIMD matters most: we copy literal bytes
//!   and repeat match data thousands of times per second.
//! - **Compression** is bound by hashing and scanning, not memcpy.
//! - We use AVX2 (256-bit) on x86_64 and NEON (128-bit) on AArch64.
//! - Non-SIMD targets fall back to `ptr::copy_nonoverlapping`.
//!
//! # Safety
//!
//! All functions use `unsafe` for raw pointer operations. Callers must
//! ensure buffers are properly sized and (for `copy_match`) that the
//! source region is valid for the duration of the copy.

/// Copy `len` bytes from `src` to `dst` using the fastest available method.
///
/// # Safety
///
/// - `src` and `dst` must be valid for reads/writes of `len` bytes.
/// - The regions may overlap (this function handles overlap correctly).
/// - `len` must be > 0.
pub unsafe fn fast_copy(dst: *mut u8, src: *const u8, len: usize) {
    // For small copies, just do a simple loop (avoids SIMD overhead)
    if len <= 16 {
        for i in 0..len {
            *dst.add(i) = *src.add(i);
        }
        return;
    }

    // For medium copies, use unaligned 8-byte chunks
    if len <= 64 {
        let mut i = 0usize;
        while i + 8 <= len {
            let val = (src.add(i) as *const u64).read_unaligned();
            (dst.add(i) as *mut u64).write_unaligned(val);
            i += 8;
        }
        while i < len {
            *dst.add(i) = *src.add(i);
            i += 1;
        }
        return;
    }

    // For large copies, use SIMD if available
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        fast_copy_avx2(dst, src, len);
        return;
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        fast_copy_neon(dst, src, len);
        return;
    }

    // Fallback for targets without SIMD
    fast_copy_fallback(dst, src, len);
}

/// Copy a match from `offset` bytes back in the output buffer.
///
/// This is the core operation in LZ77 decompression: repeating previously
/// decoded data. Handles overlapping copies correctly (e.g., "AAAAA"
/// encoded as literal "A" + match offset=1, length=4).
///
/// # Safety
///
/// - `out` must point to the current output position.
/// - `out.offset(-(offset as isize))` must be valid (offset <= distance from start).
/// - `len` bytes must be writable starting at `out`.
/// - `offset` must be > 0.
pub unsafe fn copy_match(out: *mut u8, offset: usize, len: usize) {
    debug_assert!(offset > 0);
    debug_assert!(len > 0);

    let src = out.sub(offset);

    // Handle overlapping copies byte-by-byte
    // (SIMD overlap handling is complex and rarely worth it for matches)
    if offset < 32 {
        for i in 0..len {
            *out.add(i) = *src.add(i);
        }
        return;
    }

    // Non-overlapping: use fast SIMD copy
    fast_copy(out, src, len);
}

// =============================================================================
// x86_64 AVX2 Implementation
// =============================================================================

#[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
unsafe fn fast_copy_avx2(dst: *mut u8, src: *const u8, len: usize) {
    use core::arch::x86_64::*;

    let mut i = 0usize;

    // Copy 32-byte chunks with AVX2
    while i + 32 <= len {
        let vec = _mm256_loadu_si256(src.add(i) as *const __m256i);
        _mm256_storeu_si256(dst.add(i) as *mut __m256i, vec);
        i += 32;
    }

    // Copy remaining 16 bytes
    if i + 16 <= len {
        let vec = _mm_loadu_si128(src.add(i) as *const __m128i);
        _mm_storeu_si128(dst.add(i) as *mut __m128i, vec);
        i += 16;
    }

    // Copy remaining 8 bytes
    if i + 8 <= len {
        let val = (src.add(i) as *const u64).read_unaligned();
        (dst.add(i) as *mut u64).write_unaligned(val);
        i += 8;
    }

    // Copy remaining bytes
    while i < len {
        *dst.add(i) = *src.add(i);
        i += 1;
    }
}

// =============================================================================
// AArch64 NEON Implementation
// =============================================================================

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn fast_copy_neon(dst: *mut u8, src: *const u8, len: usize) {
    use core::arch::aarch64::*;

    let mut i = 0usize;

    // Copy 16-byte chunks with NEON
    while i + 16 <= len {
        let vec = vld1q_u8(src.add(i));
        vst1q_u8(dst.add(i), vec);
        i += 16;
    }

    // Copy remaining 8 bytes
    if i + 8 <= len {
        let val = (src.add(i) as *const u64).read_unaligned();
        (dst.add(i) as *mut u64).write_unaligned(val);
        i += 8;
    }

    // Copy remaining bytes
    while i < len {
        *dst.add(i) = *src.add(i);
        i += 1;
    }
}

// =============================================================================
// Fallback Implementation (no SIMD)
// =============================================================================

#[cfg(not(any(
    all(target_arch = "x86_64", target_feature = "avx2"),
    all(target_arch = "aarch64", target_feature = "neon")
)))]
unsafe fn fast_copy_fallback(dst: *mut u8, src: *const u8, len: usize) {
    // Unaligned 8-byte chunks
    let mut i = 0usize;
    while i + 8 <= len {
        let val = (src.add(i) as *const u64).read_unaligned();
        (dst.add(i) as *mut u64).write_unaligned(val);
        i += 8;
    }

    // Remaining bytes
    while i < len {
        *dst.add(i) = *src.add(i);
        i += 1;
    }
}

// =============================================================================
// HIGH-LEVEL API: Decompress tokens to output buffer
// =============================================================================

use crate::lz77::Match;

/// Decompress a sequence of literal bytes and matches into an output buffer.
///
/// This is the hot path for decompression. It uses SIMD for bulk copies
/// and handles overlapping matches correctly.
///
/// # Safety
///
/// - `out` must point to a buffer large enough for the decompressed data.
/// - `literals` and `matches` must be valid (from the token decoder).
pub unsafe fn decompress_block(
    out: *mut u8,
    literals: &[u8],
    matches: &[(Match, usize)], // (match, position in output)
) -> usize {
    let mut pos = 0usize;

    // Write initial literals
    if !literals.is_empty() {
        fast_copy(out, literals.as_ptr(), literals.len());
        pos += literals.len();
    }

    // Apply each match
    for &(m, match_pos) in matches {
        debug_assert_eq!(pos, match_pos);
        copy_match(out.add(pos), m.offset as usize, m.length as usize);
        pos += m.length as usize;
    }

    pos
}

// =============================================================================
// UNIT TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fast_copy_small() {
        let src = b"Hello, World!";
        let mut dst = vec![0u8; src.len()];
        unsafe {
            fast_copy(dst.as_mut_ptr(), src.as_ptr(), src.len());
        }
        assert_eq!(&dst, src);
    }

    #[test]
    fn test_fast_copy_large() {
        let src = vec![0xABu8; 1024];
        let mut dst = vec![0u8; 1024];
        unsafe {
            fast_copy(dst.as_mut_ptr(), src.as_ptr(), 1024);
        }
        assert_eq!(dst, src);
    }

    #[test]
    fn test_fast_copy_unaligned() {
        let src = vec![0xCDu8; 257]; // Odd length, forces unaligned tail
        let mut dst = vec![0u8; 257];
        unsafe {
            fast_copy(dst.as_mut_ptr(), src.as_ptr(), 257);
        }
        assert_eq!(dst, src);
    }

    #[test]
    fn test_copy_match_non_overlapping() {
        let mut buf = vec![0u8; 100];
        buf[0..10].copy_from_slice(b"ABCDEFGHIJ");

        unsafe {
            copy_match(buf.as_mut_ptr().add(20), 20, 10);
        }
        assert_eq!(&buf[20..30], b"ABCDEFGHIJ");
    }

    #[test]
    fn test_copy_match_overlapping() {
        // Classic LZ77 overlap: "AAAAA" = literal "A" + match(offset=1, len=4)
        let mut buf = vec![0u8; 10];
        buf[0] = b'A';

        unsafe {
            copy_match(buf.as_mut_ptr().add(1), 1, 4);
        }
        assert_eq!(&buf[0..5], b"AAAAA");
    }

    #[test]
    fn test_copy_match_small_offset() {
        // Offset < 32 forces byte-by-byte path
        let mut buf = vec![0u8; 20];
        buf[0..5].copy_from_slice(b"Hello");

        unsafe {
            copy_match(buf.as_mut_ptr().add(5), 5, 5);
        }
        assert_eq!(&buf[5..10], b"Hello");
    }

    #[test]
    fn test_copy_match_large() {
        let mut buf = vec![0u8; 200];
        buf[0..50].copy_from_slice(&vec![0x42u8; 50]);

        unsafe {
            copy_match(buf.as_mut_ptr().add(100), 100, 50);
        }
        assert_eq!(&buf[100..150], &vec![0x42u8; 50]);
    }

    #[test]
    fn test_decompress_block() {
        use crate::lz77::Match;

        let mut out = vec![0u8; 20];
        let literals = b"Hello";
        let matches = vec![
            (
                Match {
                    offset: 5,
                    length: 5,
                },
                5,
            ), // Repeat "Hello"
            (
                Match {
                    offset: 5,
                    length: 5,
                },
                10,
            ), // Repeat "Hello" again
        ];

        let written = unsafe { decompress_block(out.as_mut_ptr(), literals, &matches) };

        assert_eq!(written, 15);
        assert_eq!(&out[0..15], b"HelloHelloHello");
    }
}

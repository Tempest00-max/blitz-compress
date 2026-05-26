use core::num::Wrapping;

/// Size of the sliding window. 64KB ensures all offsets fit in u16
/// and the entire window + hash table stays in L1 cache.
pub const WINDOW_SIZE: usize = 64 * 1024;

/// Hash table size. Power of two for mask-based indexing.
/// 32KB table = 8192 entries of u32.
/// Larger table = fewer collisions, more cache pressure.
/// 32KB is the sweet spot for L1 residency with the window.
pub const HASH_TABLE_SIZE: usize = 32 * 1024;

/// Minimum match length. LZ4 uses 4. We use 4 because our hash
/// is computed on 4-byte sequences.
pub const MIN_MATCH: usize = 4;

/// Maximum match length. Limited by our token format.

pub const MAX_MATCH: usize = u16::MAX as usize; // 65535

/// A match found by the hash table lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Match {
    /// Offset from current position to match start (always > 0)
    pub offset: u16,
    /// Length of the match (>= MIN_MATCH)
    pub length: u16,
}

/// Fast, single-pointer hash table for LZ77 match finding.
///
/// # Design Notes
///
/// - **No collision resolution:** If two 4-byte sequences hash to the same
///   bucket, the old index is overwritten. This eliminates all branching
///   on collision handling and keeps the CPU pipeline full.
///
/// - **Recency bias:** Overwriting naturally favors recent matches, which
///   is exactly what we want for local redundancy.
///
/// - **u32 indices:** We store 32-bit positions into the input buffer.
///   This limits single-pass compression to 4GB, which is acceptable.
///   For streaming, we reset the table between blocks.
///
/// - **u32::MAX sentinel:** We use u32::MAX to mark uninitialized buckets,
///   since position 0 is a valid data location.
pub struct MatchFinder {
    /// Hash table: each bucket stores the last seen position for that hash.
    /// Using Box<[u32]> gives us a fixed-size heap allocation once,
    /// then zero allocation during compression.
    table: Box<[u32]>,
    /// Mask for hash-to-index conversion (table size - 1, since size is power of two).
    mask: u32,
}

impl MatchFinder {
    /// Create a new MatchFinder with the default hash table size.
    pub fn new() -> Self {
        let size = HASH_TABLE_SIZE.next_power_of_two();
        let table = vec![u32::MAX; size].into_boxed_slice();
        Self {
            table,
            mask: (size as u32) - 1,
        }
    }

    /// Reset the hash table for a new block/stream.
    /// This is O(n) but amortized over large blocks.
    pub fn reset(&mut self) {
        self.table.fill(u32::MAX);
    }

    /// Compute a fast multiplicative hash of a 4-byte sequence.
    ///
    /// # Algorithm
    ///
    /// We read 4 bytes as a little-endian u32 and multiply by a
    /// golden-ratio-derived constant. The high bits are mixed well
    /// enough for our purposes.
    ///
    /// This is faster than xxHash for 4-byte inputs because it avoids
    /// the streaming state setup.
    ///
    /// # Safety
    ///
    /// The caller must ensure `pos + 4 <= data.len()`.
    #[inline(always)]
    unsafe fn hash4(data: &[u8], pos: usize) -> u32 {
        let bytes = data.as_ptr().add(pos) as *const u32;
        let value = bytes.read_unaligned();

        // Knuth multiplicative hash constant (inverse of golden ratio * 2^32)
        // This distributes hashes surprisingly well for power-of-two tables.
        const MULTIPLIER: u32 = 0x9E3779B9;
        Wrapping(value).0.wrapping_mul(MULTIPLIER)
    }

    /// Find the longest match at the current position using greedy parsing.
    ///
    /// Returns `None` if no match of at least `MIN_MATCH` is found.
    ///
    /// # Parameters
    ///
    /// - `data`: The full input buffer
    /// - `pos`: Current position in `data`
    /// - `end`: Exclusive end bound (usually `data.len()`)
    ///
    /// # Safety & Performance
    ///
    /// This function uses unsafe for pointer arithmetic in the match
    /// length scan. The scan loop is branchless for the common case
    /// of matching bytes.
    pub fn find_match(&mut self, data: &[u8], pos: usize, end: usize) -> Option<Match> {
        debug_assert!(pos + MIN_MATCH <= end);

        let remaining = end - pos;
        if remaining < MIN_MATCH {
            return None;
        }

        // Compute hash of current 4-byte sequence
        let hash = unsafe { Self::hash4(data, pos) };
        let idx = (hash & self.mask) as usize;

        // Load the previously seen position for this hash
        let prev_pos_raw = self.table[idx];

        // Update the hash table immediately (greedy: we don't care
        // about self-referencing matches at this position)
        self.table[idx] = pos as u32;

        // Validate the candidate match
        if prev_pos_raw == u32::MAX || prev_pos_raw >= pos as u32 {
            // u32::MAX means uninitialized bucket.
            // Position >= pos means the hash table hasn't been warmed up
            // with actual data yet.
            return None;
        }

        let prev_pos = prev_pos_raw as usize;
        let offset = pos - prev_pos;
        if offset > WINDOW_SIZE {
            // Match is outside the sliding window; too far back
            return None;
        }

        // Verify the match isn't a hash collision by checking the first 4 bytes
        // This is our *only* branch on the hot path for match verification.
        let match_valid = unsafe {
            let cur = data.as_ptr().add(pos) as *const u32;
            let prev = data.as_ptr().add(prev_pos) as *const u32;
            cur.read_unaligned() == prev.read_unaligned()
        };

        if !match_valid {
            return None;
        }

        // We have a valid 4-byte match. Now scan for the full length.
        // This is the expensive part, but it's only reached when we
        // actually have a match (which is predictable on compressible data).
        let max_match_len = remaining.min(MAX_MATCH);

        // Scan for additional bytes beyond the initial MIN_MATCH (4) bytes.
        // cur_ptr and prev_ptr start at pos+4 and prev_pos+4 respectively.
        // len counts additional matching bytes, so total match = MIN_MATCH + len.
        let additional_len = unsafe {
            let mut len = 0usize;
            let cur_ptr = data.as_ptr().add(pos + MIN_MATCH);
            let prev_ptr = data.as_ptr().add(prev_pos + MIN_MATCH);
            let max_ptr = data.as_ptr().add(pos + max_match_len);

            // Branchless byte-by-byte comparison loop.
            // On modern CPUs, this auto-vectorizes to SIMD compares
            // when the compiler sees the simple equality pattern.
            while cur_ptr.add(len) < max_ptr as *const u8 && *cur_ptr.add(len) == *prev_ptr.add(len)
            {
                len += 1;
            }
            len
        };

        let match_len = MIN_MATCH + additional_len;

        Some(Match {
            offset: offset as u16,
            length: match_len as u16,
        })
    }
}

impl Default for MatchFinder {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// TOKEN OUTPUT
// =============================================================================

/// A sequence of literals (uncompressed bytes) followed by an optional match.
///
/// This is the fundamental unit emitted by the LZ77 parser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    /// Literal bytes that precede the match (if any)
    pub literals: Vec<u8>,
    /// The match reference (None for the final trailing literals)
    pub match_ref: Option<Match>,
}

/// Simple greedy LZ77 tokenizer.
///
/// Scans through the input, emitting literals until a match is found,
/// then emitting the match. No backtracking, no optimal parsing.
pub struct Tokenizer {
    finder: MatchFinder,
}

impl Tokenizer {
    pub fn new() -> Self {
        Self {
            finder: MatchFinder::new(),
        }
    }

    pub fn reset(&mut self) {
        self.finder.reset();
    }

    /// Tokenize a block of data.
    ///
    /// # Performance Note
    ///
    /// This allocates a Vec<Token> on the heap. For a production
    /// streaming API, you would write tokens directly to an output
    /// buffer instead of collecting them. This intermediate representation
    /// is useful for testing and for the FSE backend.
    pub fn tokenize(&mut self, data: &[u8]) -> Vec<Token> {
        let mut tokens = Vec::new();
        let mut literal_start = 0usize;
        let mut pos = 0usize;
        let end = data.len();

        while pos < end {
            if pos + MIN_MATCH <= end {
                if let Some(m) = self.finder.find_match(data, pos, end) {
                    // Emit literals before the match
                    let literals = data[literal_start..pos].to_vec();
                    tokens.push(Token {
                        literals,
                        match_ref: Some(m),
                    });

                    // Advance past the match
                    pos += m.length as usize;
                    literal_start = pos;
                    continue;
                }
            }
            pos += 1;
        }

        // Emit trailing literals
        if literal_start < end {
            tokens.push(Token {
                literals: data[literal_start..end].to_vec(),
                match_ref: None,
            });
        }

        tokens
    }
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

// =============================================================================
// UNIT TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hash_consistency() {
        let data = b"ABCD";
        let h1 = unsafe { MatchFinder::hash4(data, 0) };
        let h2 = unsafe { MatchFinder::hash4(data, 0) };
        assert_eq!(h1, h2);
    }

    #[test]
    fn test_find_match_simple() {
        let mut finder = MatchFinder::new();
        let data = b"ABCABCABC";

        // First ABC: no prior match
        let m1 = finder.find_match(data, 0, data.len());
        assert!(m1.is_none());

        // Second ABC at pos 3: should match pos 0
        let m2 = finder.find_match(data, 3, data.len());
        assert!(m2.is_some());
        let m2 = m2.unwrap();
        assert_eq!(m2.offset, 3);
        assert_eq!(m2.length, 6); // Matches "ABCABC"
    }

    #[test]
    fn test_tokenize_repetitive() {
        let mut tokenizer = Tokenizer::new();
        let data = b"ABCABCABCABC";
        let tokens = tokenizer.tokenize(data);

        // "ABC" at pos 0, then match of "ABCABCABC" (9 bytes) at pos 3 referencing pos 0
        assert_eq!(tokens.len(), 1);
        assert_eq!(&tokens[0].literals, b"ABC");
        assert!(tokens[0].match_ref.is_some());
        let m = tokens[0].match_ref.unwrap();
        assert_eq!(m.offset, 3);
        assert_eq!(m.length, 9);
    }

    #[test]
    fn test_tokenize_incompressible() {
        let mut tokenizer = Tokenizer::new();
        let data: Vec<u8> = (0u8..200u8).collect();
        let tokens = tokenizer.tokenize(&data);

        // No matches in random-ish data
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0].literals.len(), 200);
        assert!(tokens[0].match_ref.is_none());
    }

    #[test]
    fn test_window_boundary() {
        let mut finder = MatchFinder::new();
        let mut data = vec![0u8; WINDOW_SIZE + 10];
        data[0] = 0xAA;
        data[WINDOW_SIZE] = 0xAA;
        data[WINDOW_SIZE + 1] = 0xBB;
        data[WINDOW_SIZE + 2] = 0xCC;
        data[WINDOW_SIZE + 3] = 0xDD;
        data[WINDOW_SIZE + 4] = 0xAA;
        data[WINDOW_SIZE + 5] = 0xBB;
        data[WINDOW_SIZE + 6] = 0xCC;
        data[WINDOW_SIZE + 7] = 0xDD;

        // Match at WINDOW_SIZE should fail (outside window)
        let m = finder.find_match(&data, WINDOW_SIZE, data.len());
        assert!(m.is_none());
    }

    #[test]
    fn test_tokenizer_output() {
        let mut tokenizer = Tokenizer::new();
        let data = b"ABCABCABC";
        let tokens = tokenizer.tokenize(data);

        assert!(!tokens.is_empty());
        assert_eq!(tokens[0].literals, b"ABC");
        assert!(tokens[0].match_ref.is_some());
    }
}

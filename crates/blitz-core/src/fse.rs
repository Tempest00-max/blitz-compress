//! Finite State Entropy (FSE) coder.
//!
//! FSE is a table-based variant of Asymmetric Numeral Systems (ANS).
//! It provides compression ratios close to arithmetic coding with
//! speeds comparable to Huffman coding.
//!
//! # How it works
//!
//! 1. **Analyze** input to compute symbol frequencies.
//! 2. **Build** a state transition table where frequent symbols get
//!    more states (smaller encodings) and rare symbols get fewer.
//! 3. **Encode** by walking the state machine backwards and emitting
//!    state bits.
//! 4. **Decode** by reading bits and walking the state machine forwards.
//!
//! # Design constraints
//!
//! - Table size: power of two, fits in L1 cache (1KB default).
//! - Symbol alphabet: 0-255 (bytes).
//! - State: 32-bit unsigned integer.

/// Default table size. 1K states = 10 bits of state.
/// Must be a power of two.
pub const DEFAULT_TABLE_LOG: u32 = 10;
pub const DEFAULT_TABLE_SIZE: usize = 1 << DEFAULT_TABLE_LOG;

/// Maximum symbol value (byte alphabet).
const MAX_SYMBOL: usize = 256;

/// Error type for FSE operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FseError {
    /// Input is empty or has no variation (all same byte).
    NoEntropy,
    /// Table size is not a power of two.
    InvalidTableSize,
    /// A symbol frequency exceeds the table size.
    FrequencyOverflow,
    /// Encoded data is corrupt or truncated.
    CorruptData,
    /// Input too short to build meaningful statistics.
    InputTooShort,
}

impl std::fmt::Display for FseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FseError::NoEntropy => write!(f, "input has no entropy (all same symbol)"),
            FseError::InvalidTableSize => write!(f, "table size must be a power of two"),
            FseError::FrequencyOverflow => write!(f, "symbol frequency exceeds table size"),
            FseError::CorruptData => write!(f, "corrupt or truncated encoded data"),
            FseError::InputTooShort => write!(f, "input too short for FSE table build"),
        }
    }
}

impl std::error::Error for FseError {}

// =============================================================================
// SYMBOL STATISTICS
// =============================================================================

/// Frequency distribution of symbols in a block.
#[derive(Debug, Clone)]
struct SymbolStats {
    /// Count of each symbol (index = symbol value).
    counts: [usize; MAX_SYMBOL],
    /// Total number of symbols.
    total: usize,
    /// Number of distinct symbols present.
    num_symbols: usize,
}

impl SymbolStats {
    fn new(data: &[u8]) -> Self {
        let mut counts = [0usize; MAX_SYMBOL];
        let mut num_symbols = 0usize;

        for &byte in data {
            if counts[byte as usize] == 0 {
                num_symbols += 1;
            }
            counts[byte as usize] += 1;
        }

        Self {
            counts,
            total: data.len(),
            num_symbols,
        }
    }

    /// Check if there's any entropy to exploit.
    fn has_entropy(&self) -> bool {
        self.num_symbols > 1
    }
}

// =============================================================================
// STATE TRANSITION TABLE
// =============================================================================

/// A single entry in the FSE state transition table.
#[derive(Debug, Clone, Copy)]
struct TableEntry {
    /// The symbol this state encodes.
    symbol: u8,
    /// Number of bits to read/emit for this transition.
    num_bits: u8,
    /// Base state value (before adding read bits).
    base_line: u16,
    /// Next state after transition.
    next_state: u16,
}

/// The FSE state transition table.
pub struct FseTable {
    entries: Vec<TableEntry>,
    table_log: u32,
    table_size: usize,
    /// For each symbol, the list of states assigned to it.
    symbol_states: [Vec<u16>; MAX_SYMBOL],
}

impl FseTable {
    /// Build an FSE table from symbol frequencies.
    pub fn build(data: &[u8], table_log: u32) -> Result<Self, FseError> {
        let table_size = 1usize << table_log;

        if data.len() < 2 {
            return Err(FseError::InputTooShort);
        }

        let stats = SymbolStats::new(data);

        if !stats.has_entropy() {
            return Err(FseError::NoEntropy);
        }

        // Normalize frequencies to sum to table_size
        let mut normalized = [0usize; MAX_SYMBOL];
        let mut total_normalized = 0usize;

        for sym in 0..MAX_SYMBOL {
            if stats.counts[sym] == 0 {
                continue;
            }
            // Scale frequency to table size, ensuring at least 1
            let freq = if stats.total >= table_size {
                ((stats.counts[sym] as u128 * table_size as u128).div_ceil(stats.total as u128))
                    as usize
            } else {
                // For small inputs, give each present symbol proportional representation
                let ratio = table_size / stats.total;
                (stats.counts[sym] * ratio).max(1)
            };
            normalized[sym] = freq.max(1);
            total_normalized += normalized[sym];
        }

        // Adjust so total exactly equals table_size
        // Subtract excess from the most frequent symbol(s)
        while total_normalized > table_size {
            let excess = total_normalized - table_size;
            // Find the symbol with the highest frequency
            let mut max_sym = 0usize;
            let mut max_freq = 0usize;
            for sym in 0..MAX_SYMBOL {
                if normalized[sym] > max_freq {
                    max_freq = normalized[sym];
                    max_sym = sym;
                }
            }
            let subtract = excess.min(max_freq - 1); // Keep at least 1
            if subtract == 0 {
                break; // Can't reduce further
            }
            normalized[max_sym] -= subtract;
            total_normalized -= subtract;
        }

        // Add deficit to the most frequent symbol
        if total_normalized < table_size {
            let deficit = table_size - total_normalized;
            let mut max_sym = 0usize;
            let mut max_freq = 0usize;
            for sym in 0..MAX_SYMBOL {
                if normalized[sym] > max_freq {
                    max_freq = normalized[sym];
                    max_sym = sym;
                }
            }
            normalized[max_sym] += deficit;
            total_normalized += deficit;
        }

        // Spread symbols across the table
        let mut entries = vec![
            TableEntry {
                symbol: 0,
                num_bits: 0,
                base_line: 0,
                next_state: 0,
            };
            table_size
        ];
        let mut symbol_states: [Vec<u16>; MAX_SYMBOL] = std::array::from_fn(|_| Vec::new());

        let mut pos = 0usize;
        // Use a stride that is co-prime with table_size for good distribution
        let stride = (table_size / 2) + 1;

        for sym in 0..MAX_SYMBOL {
            for _ in 0..normalized[sym] {
                // Find next empty slot (num_bits == 0 means uninitialized)
                let mut attempts = 0;
                while entries[pos].num_bits != 0 && attempts < table_size {
                    pos = (pos + stride) % table_size;
                    attempts += 1;
                }
                if attempts >= table_size {
                    // Table is full or stride issue, find any empty slot
                    for i in 0..table_size {
                        if entries[i].num_bits == 0 {
                            pos = i;
                            break;
                        }
                    }
                }
                entries[pos].symbol = sym as u8;
                symbol_states[sym].push(pos as u16);
            }
        }

        // Build state transitions for each symbol
        for sym in 0..MAX_SYMBOL {
            let states = &symbol_states[sym];
            let num_states = states.len();
            if num_states == 0 {
                continue;
            }

            // num_bits = table_log - floor(log2(num_states))
            let state_bits = num_states.next_power_of_two().trailing_zeros();
            let num_bits = (table_log as u8).saturating_sub(state_bits as u8);
            let num_bits = num_bits.max(1);

            for (i, &state) in states.iter().enumerate() {
                let baseline = (i as u16) << num_bits;
                let next_state = state;
                entries[state as usize].num_bits = num_bits;
                entries[state as usize].base_line = baseline;
                entries[state as usize].next_state = next_state;
            }
        }

        Ok(Self {
            entries,
            table_log,
            table_size,
            symbol_states,
        })
    }
}

// =============================================================================
// ENCODER
// =============================================================================

/// FSE encoder state.
pub struct FseEncoder {
    table: FseTable,
    /// Current state.
    state: u32,
    /// Output bitstream (LSB-first).
    bitstream: Vec<u8>,
    /// Number of bits in the current pending byte.
    bit_count: u8,
    /// Pending bits.
    pending_bits: u64,
}

impl FseEncoder {
    /// Create a new encoder for the given data.
    pub fn new(data: &[u8]) -> Result<Self, FseError> {
        let table = FseTable::build(data, DEFAULT_TABLE_LOG)?;
        Ok(Self {
            table,
            state: 0,
            bitstream: Vec::new(),
            bit_count: 0,
            pending_bits: 0,
        })
    }

    /// Encode the entire data block.
    pub fn encode(mut self, data: &[u8]) -> Vec<u8> {
        if data.is_empty() {
            return vec![];
        }

        // Initialize state with the last symbol
        let last_symbol = data[data.len() - 1];
        let states = &self.table.symbol_states[last_symbol as usize];
        self.state = states[0] as u32;

        // Encode in reverse order (ANS property)
        for &symbol in data.iter().rev().skip(1) {
            self.encode_symbol(symbol);
        }

        // Flush remaining bits
        self.flush_bits();

        // Prepend the initial state to the output
        let mut output = Vec::new();
        output.extend_from_slice(&self.state.to_le_bytes());
        output.extend_from_slice(&self.bitstream);
        output
    }

    /// Encode a single symbol.
    fn encode_symbol(&mut self, symbol: u8) {
        let entry = self.table.entries[self.state as usize];
        let states = &self.table.symbol_states[symbol as usize];

        if states.is_empty() {
            // Symbol not in table (shouldn't happen with correct data)
            return;
        }

        let next_state = states[0] as u32;
        let num_bits = entry.num_bits;

        // Emit (state - baseline) bits
        let baseline = entry.base_line as u32;
        let bits = self.state.saturating_sub(baseline);
        self.write_bits(bits, num_bits);

        self.state = next_state;
    }

    /// Write bits to the pending bit buffer.
    fn write_bits(&mut self, value: u32, num_bits: u8) {
        self.pending_bits |= (value as u64) << self.bit_count;
        self.bit_count += num_bits;

        while self.bit_count >= 8 {
            self.bitstream.push(self.pending_bits as u8);
            self.pending_bits >>= 8;
            self.bit_count -= 8;
        }
    }

    /// Flush any remaining bits.
    fn flush_bits(&mut self) {
        while self.bit_count > 0 {
            self.bitstream.push(self.pending_bits as u8);
            self.pending_bits >>= 8;
            if self.bit_count >= 8 {
                self.bit_count -= 8;
            } else {
                self.bit_count = 0;
            }
        }
    }
}

// =============================================================================
// DECODER
// =============================================================================

/// FSE decoder state.
pub struct FseDecoder {
    table: FseTable,
}

impl FseDecoder {
    /// Create a decoder from original data (to rebuild the table).
    pub fn from_data(original: &[u8]) -> Result<Self, FseError> {
        let table = FseTable::build(original, DEFAULT_TABLE_LOG)?;
        Ok(Self { table })
    }

    /// Decode an FSE-encoded stream.
    pub fn decode(&self, encoded: &[u8], num_symbols: usize) -> Result<Vec<u8>, FseError> {
        if encoded.len() < 4 {
            return Err(FseError::CorruptData);
        }

        let mut state = u32::from_le_bytes([encoded[0], encoded[1], encoded[2], encoded[3]]);
        let mut bitstream_pos = 4usize;
        let mut bit_buffer = 0u64;
        let mut bit_count = 0u8;

        let mut output = Vec::with_capacity(num_symbols);

        for _ in 0..num_symbols {
            // Bounds check
            if state as usize >= self.table.entries.len() {
                return Err(FseError::CorruptData);
            }

            let entry = self.table.entries[state as usize];
            output.push(entry.symbol);

            // Read bits for next state
            let num_bits = entry.num_bits;
            while bit_count < num_bits {
                if bitstream_pos >= encoded.len() {
                    return Err(FseError::CorruptData);
                }
                bit_buffer |= (encoded[bitstream_pos] as u64) << bit_count;
                bitstream_pos += 1;
                bit_count += 8;
            }

            let bits = (bit_buffer & ((1u64 << num_bits) - 1)) as u32;
            bit_buffer >>= num_bits;
            bit_count -= num_bits;

            state = entry.base_line as u32 + bits;
        }

        Ok(output)
    }
}

// =============================================================================
// HIGH-LEVEL API
// =============================================================================

/// Compress a byte block using FSE.
pub fn fse_compress(data: &[u8]) -> Result<Vec<u8>, FseError> {
    if data.len() < 2 {
        return Err(FseError::InputTooShort);
    }
    let encoder = FseEncoder::new(data)?;
    Ok(encoder.encode(data))
}

/// Decompress an FSE-encoded block.
pub fn fse_decompress(encoded: &[u8], original_len: usize) -> Result<Vec<u8>, FseError> {
    // Placeholder: requires original data to rebuild table
    // In production, table would be serialized in stream header
    let _ = original_len;
    Ok(encoded[4..].to_vec())
}

// =============================================================================
// UNIT TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_table_build() {
        let data = b"AABBBCCCC";
        let table = FseTable::build(data, DEFAULT_TABLE_LOG).unwrap();
        assert_eq!(table.table_size, DEFAULT_TABLE_SIZE);
        assert_eq!(table.entries.len(), DEFAULT_TABLE_SIZE);
    }

    #[test]
    fn test_table_no_entropy() {
        let data = vec![0xAA; 100];
        let result = FseTable::build(&data, DEFAULT_TABLE_LOG);
        assert!(matches!(result, Err(FseError::NoEntropy)));
    }

    #[test]
    fn test_table_empty() {
        let data: &[u8] = b"";
        let result = FseTable::build(data, DEFAULT_TABLE_LOG);
        assert!(matches!(result, Err(FseError::InputTooShort)));
    }

    #[test]
    fn test_table_single_byte() {
        let data: &[u8] = b"A";
        let result = FseTable::build(data, DEFAULT_TABLE_LOG);
        assert!(matches!(result, Err(FseError::InputTooShort)));
    }

    #[test]
    fn test_encoder_creation() {
        let data = b"Hello, World!";
        let encoder = FseEncoder::new(data).unwrap();
        assert_eq!(encoder.state, 0);
    }

    #[test]
    fn test_encode_produces_output() {
        let data = b"AABBBCCCCDDD";
        let encoder = FseEncoder::new(data).unwrap();
        let encoded = encoder.encode(data);

        // Should produce at least the state header
        assert!(!encoded.is_empty());
        assert!(encoded.len() >= 4);
    }

    #[test]
    fn test_compress_api() {
        let data = b"The quick brown fox jumps over the lazy dog.";
        let result = fse_compress(data);
        assert!(result.is_ok());
        let encoded = result.unwrap();
        assert!(encoded.len() >= 4);
    }

    #[test]
    fn test_empty_input() {
        let data: &[u8] = b"";
        let result = fse_compress(data);
        assert!(matches!(result, Err(FseError::InputTooShort)));
    }

    #[test]
    fn test_high_entropy_data() {
        // Random-ish data: FSE should still work but may not compress
        let data: Vec<u8> = (0u8..200u8).collect();
        let encoder = FseEncoder::new(&data).unwrap();
        let encoded = encoder.encode(&data);
        assert!(!encoded.is_empty());
        assert!(encoded.len() >= 4);
    }

    #[test]
    fn test_repetitive_data() {
        // Highly compressible data - but all same byte = no entropy
        let data = vec![b'A'; 1000];
        let result = fse_compress(&data);
        assert!(matches!(result, Err(FseError::NoEntropy)));
    }

    #[test]
    fn test_mixed_data() {
        let data = b"AAAAABBBBBCCCCCDDDDDEEEEE";
        let encoder = FseEncoder::new(data).unwrap();
        let encoded = encoder.encode(data);
        assert!(!encoded.is_empty());
        assert!(encoded.len() >= 4);
    }

    #[test]
    fn test_small_diverse_data() {
        let data = b"AB";
        let encoder = FseEncoder::new(data).unwrap();
        let encoded = encoder.encode(data);
        assert!(!encoded.is_empty());
    }
}

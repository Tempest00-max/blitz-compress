//! Byte-aligned token encoder/decoder for LZ77 output.
//!
//! # Format
//!
//! Each token is encoded as:
//!
//! ```text
//! [Token Header: 1 byte]
//!   - bits[7:4]: Literal Length base (0-15)
//!   - bits[3:0]: Match Length base (0-15)
//!
//! [Literal Length Extension: 0-N bytes]  (if literal base == 15)
//! [Literals: variable bytes]
//!
//! [Match Offset: 2 bytes, little-endian]  (only if match present)
//!
//! [Match Length Extension: 0-N bytes]  (if match base == 15)
//! ```
//!
//! # Extension Encoding
//!
//! If a base value is 15, we read additional bytes and sum them.
//! Reading stops at the first byte < 255. This is identical to LZ4's
//! variable-length encoding and avoids multi-byte length headers for
//! the common case of short literals/matches.
//!
//! # Design Rationale
//!
//! - Byte-aligned: No bit-shifting during decode, maximizing throughput.
//! - Little-endian offset: Matches x86 native format, no byte swap.
//! - Offset always 2 bytes: Even for the last token (no match), we could
//!   omit it, but keeping a fixed structure simplifies the decoder's
//!   inner loop. We instead write offset=0 for the final token.

use crate::lz77::{Match, Token};

/// Minimum match length that the format encodes.
/// Matches < 4 are impossible (our hash is on 4 bytes).
const MATCH_LEN_OFFSET: usize = 4;

/// Sentinel value indicating "more bytes follow" in length extension.
const EXTENSION_SENTINEL: u8 = 255;

/// Maximum value representable in a 4-bit nibble.
const NIBBLE_MAX: usize = 15;

/// Error type for decoding failures.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecodeError {
    /// Input ended before a complete token could be read.
    UnexpectedEof,
    /// A length extension ran away (too many bytes or overflow).
    LengthOverflow,
    /// An offset of zero was found where a valid match was expected.
    InvalidOffset,
    /// A match length was decoded that is smaller than MIN_MATCH.
    InvalidMatchLength,
}

impl core::fmt::Display for DecodeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            DecodeError::UnexpectedEof => write!(f, "unexpected end of input"),
            DecodeError::LengthOverflow => write!(f, "length extension overflow"),
            DecodeError::InvalidOffset => write!(f, "invalid match offset (zero)"),
            DecodeError::InvalidMatchLength => write!(f, "match length below minimum"),
        }
    }
}

impl std::error::Error for DecodeError {}

// =============================================================================
// ENCODER
// =============================================================================

/// Encodes a sequence of LZ77 tokens into a byte stream.
pub struct TokenEncoder;

impl TokenEncoder {
    /// Encode a single token into the output buffer.
    ///
    /// # Returns
    ///
    /// The number of bytes written.
    pub fn encode_token(token: &Token, out: &mut Vec<u8>) -> usize {
        let start_len = out.len();
        let literal_len = token.literals.len();
        let match_len = token.match_ref.map(|m| m.length as usize).unwrap_or(0);
        let has_match = token.match_ref.is_some();

        // Encode literal length base into high nibble
        let lit_base = literal_len.min(NIBBLE_MAX) as u8;
        // Encode match length base into low nibble (subtract MATCH_LEN_OFFSET)
        let match_base = if match_len >= MATCH_LEN_OFFSET {
            ((match_len - MATCH_LEN_OFFSET).min(NIBBLE_MAX)) as u8
        } else {
            0
        };

        let header = (lit_base << 4) | match_base;
        out.push(header);

        // Literal length extension
        if literal_len >= NIBBLE_MAX {
            Self::write_extension(literal_len - NIBBLE_MAX, out);
        }

        // Literal bytes
        out.extend_from_slice(&token.literals);

        // Match offset (2 bytes, little-endian)
        // For the final token with no match, we write offset=0 as a sentinel.
        let offset = token.match_ref.map(|m| m.offset).unwrap_or(0);
        out.extend_from_slice(&offset.to_le_bytes());

        // Match length extension
        if has_match && match_len >= MATCH_LEN_OFFSET + NIBBLE_MAX {
            Self::write_extension(match_len - MATCH_LEN_OFFSET - NIBBLE_MAX, out);
        }

        out.len() - start_len
    }

    /// Encode a full sequence of tokens.
    pub fn encode(tokens: &[Token]) -> Vec<u8> {
        let mut out = Vec::new();
        // Pre-allocate: rough estimate of 1 byte per input byte worst case
        // (incompressible data + token overhead)
        out.reserve(tokens.len() * 8);
        for token in tokens {
            Self::encode_token(token, &mut out);
        }
        out
    }

    /// Write a length extension value.
    ///
    /// Values >= 255 are encoded as 0xFF + (value - 255), recursively.
    /// This matches LZ4's encoding exactly.
    fn write_extension(mut value: usize, out: &mut Vec<u8>) {
        while value >= EXTENSION_SENTINEL as usize {
            out.push(EXTENSION_SENTINEL);
            value -= EXTENSION_SENTINEL as usize;
        }
        out.push(value as u8);
    }
}

// =============================================================================
// DECODER
// =============================================================================

/// Decodes a byte stream back into LZ77 tokens.
pub struct TokenDecoder;

impl TokenDecoder {
    /// Decode a full byte stream into a vector of tokens.
    ///
    /// # Errors
    ///
    /// Returns `DecodeError` if the input is malformed or truncated.
    pub fn decode(input: &[u8]) -> Result<Vec<Token>, DecodeError> {
        let mut tokens = Vec::new();
        let mut pos = 0usize;

        while pos < input.len() {
            let (token, consumed) = Self::decode_token(input, pos)?;
            pos += consumed;
            tokens.push(token);
        }

        Ok(tokens)
    }

    /// Decode a single token starting at `pos`.
    ///
    /// # Returns
    ///
    /// `(Token, bytes_consumed)` on success.
    fn decode_token(input: &[u8], mut pos: usize) -> Result<(Token, usize), DecodeError> {
        let start = pos;
        let end = input.len();

        if pos >= end {
            return Err(DecodeError::UnexpectedEof);
        }

        // Read header byte
        let header = input[pos];
        pos += 1;

        let lit_base = ((header >> 4) & 0x0F) as usize;
        let match_base = (header & 0x0F) as usize;

        // Decode literal length
        let literal_len = if lit_base == NIBBLE_MAX {
            NIBBLE_MAX + Self::read_extension(input, &mut pos)?
        } else {
            lit_base
        };

        // Read literal bytes
        if pos + literal_len > end {
            return Err(DecodeError::UnexpectedEof);
        }
        let literals = input[pos..pos + literal_len].to_vec();
        pos += literal_len;

        // Read match offset (always 2 bytes)
        if pos + 2 > end {
            return Err(DecodeError::UnexpectedEof);
        }
        let offset = u16::from_le_bytes([input[pos], input[pos + 1]]);
        pos += 2;

        // Decode match length
        let match_len = if match_base == NIBBLE_MAX {
            MATCH_LEN_OFFSET + NIBBLE_MAX + Self::read_extension(input, &mut pos)?
        } else {
            MATCH_LEN_OFFSET + match_base
        };

        // Construct match reference
        let match_ref = if offset == 0 {
            // Final token: no match
            None
        } else {
            if match_len < MATCH_LEN_OFFSET {
                return Err(DecodeError::InvalidMatchLength);
            }
            Some(Match {
                offset,
                length: match_len as u16,
            })
        };

        let consumed = pos - start;
        Ok((
            Token {
                literals,
                match_ref,
            },
            consumed,
        ))
    }

    /// Read a length extension value.
    ///
    /// Advances `pos` past the extension bytes.
    fn read_extension(input: &[u8], pos: &mut usize) -> Result<usize, DecodeError> {
        let end = input.len();
        let mut value = 0usize;
        let mut count = 0usize;

        loop {
            if *pos >= end {
                return Err(DecodeError::UnexpectedEof);
            }
            let byte = input[*pos];
            *pos += 1;
            count += 1;

            // Sanity check: prevent runaway loops on corrupt input
            if count > 300 {
                return Err(DecodeError::LengthOverflow);
            }

            value += byte as usize;
            if byte != EXTENSION_SENTINEL {
                break;
            }
        }

        Ok(value)
    }
}

// =============================================================================
// UNIT TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lz77::{Match, Token};

    #[test]
    fn test_roundtrip_simple() {
        let tokens = vec![Token {
            literals: b"ABC".to_vec(),
            match_ref: Some(Match {
                offset: 3,
                length: 6,
            }),
        }];

        let encoded = TokenEncoder::encode(&tokens);
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert_eq!(tokens, decoded);
    }

    #[test]
    fn test_roundtrip_no_match() {
        let tokens = vec![Token {
            literals: b"Hello, World!".to_vec(),
            match_ref: None,
        }];

        let encoded = TokenEncoder::encode(&tokens);
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert_eq!(tokens, decoded);
    }

    #[test]
    fn test_roundtrip_multiple() {
        let tokens = vec![
            Token {
                literals: b"The quick ".to_vec(),
                match_ref: Some(Match {
                    offset: 10,
                    length: 5,
                }),
            },
            Token {
                literals: b"brown ".to_vec(),
                match_ref: Some(Match {
                    offset: 6,
                    length: 4,
                }),
            },
            Token {
                literals: b"fox jumps over the lazy dog.".to_vec(),
                match_ref: None,
            },
        ];

        let encoded = TokenEncoder::encode(&tokens);
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert_eq!(tokens, decoded);
    }

    #[test]
    fn test_extension_literal_length() {
        // Literal length = 20 (requires extension: 15 + 5)
        let tokens = vec![Token {
            literals: vec![0xAA; 20],
            match_ref: Some(Match {
                offset: 5,
                length: 4,
            }),
        }];

        let encoded = TokenEncoder::encode(&tokens);
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert_eq!(tokens, decoded);
    }

    #[test]
    fn test_extension_match_length() {
        // Match length = 25 (requires extension: 4 + 15 + 6)
        let tokens = vec![Token {
            literals: b"X".to_vec(),
            match_ref: Some(Match {
                offset: 1,
                length: 25,
            }),
        }];

        let encoded = TokenEncoder::encode(&tokens);
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert_eq!(tokens, decoded);
    }

    #[test]
    fn test_empty_input() {
        let encoded: Vec<u8> = vec![];
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_corrupt_truncated() {
        // Just a header, no offset bytes
        let encoded = vec![0x30]; // lit=3, match=0
        let result = TokenDecoder::decode(&encoded);
        assert!(matches!(result, Err(DecodeError::UnexpectedEof)));
    }

    #[test]
    fn test_large_literal_no_extension_needed() {
        // Literal length = 14 (fits in nibble, no extension)
        let tokens = vec![Token {
            literals: vec![0xBB; 14],
            match_ref: Some(Match {
                offset: 100,
                length: 4,
            }),
        }];

        let encoded = TokenEncoder::encode(&tokens);
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert_eq!(tokens, decoded);
    }

    #[test]
    fn test_integration_with_tokenizer() {
        use crate::lz77::Tokenizer;

        let mut tokenizer = Tokenizer::new();
        let data = b"ABCABCABCABC";
        let tokens = tokenizer.tokenize(data);

        let encoded = TokenEncoder::encode(&tokens);
        let decoded = TokenDecoder::decode(&encoded).unwrap();
        assert_eq!(tokens, decoded);
    }
}

//! High-level compression/decompression API.
//!
//! This module ties together the LZ77 tokenizer, token encoder,
//! and SIMD-accelerated decompression into a clean public interface.
//!
//! # Compressed Format
//!
//! ```text
//! [Magic:       4 bytes] "BLTZ"
//! [Version:     1 byte]  0x01
//! [Flags:       1 byte]  Reserved (0x00)
//! [Uncompressed Size: 4 bytes, little-endian u32]
//! [Token Stream: variable]
//! [CRC32:       4 bytes] Checksum of uncompressed data
//! ```
//!
//! Total header: 14 bytes.

use crate::lz77::Tokenizer;
use crate::simd;
use crate::token::{DecodeError, TokenDecoder, TokenEncoder};

const MAGIC: &[u8] = b"BLTZ";
const VERSION: u8 = 0x01;
const HEADER_SIZE: usize = 14;

/// Error type for compression operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompressError {
    /// Input is empty.
    EmptyInput,
    /// Internal tokenization failed.
    TokenizationFailed,
    /// Encoding failed.
    EncodingFailed,
}

impl std::fmt::Display for CompressError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            CompressError::EmptyInput => write!(f, "input is empty"),
            CompressError::TokenizationFailed => write!(f, "tokenization failed"),
            CompressError::EncodingFailed => write!(f, "token encoding failed"),
        }
    }
}

impl std::error::Error for CompressError {}

/// Error type for decompression operations.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DecompressError {
    /// Input is too short to be a valid stream.
    InputTooShort,
    /// Magic number mismatch (not a BLTZ stream).
    InvalidMagic,
    /// Unsupported version.
    UnsupportedVersion,
    /// CRC32 checksum mismatch (data corruption detected).
    CrcMismatch,
    /// Token decoding failed.
    DecodeError(DecodeError),
    /// Decompression produced wrong amount of data.
    SizeMismatch,
}

impl std::fmt::Display for DecompressError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            DecompressError::InputTooShort => write!(f, "input too short"),
            DecompressError::InvalidMagic => write!(f, "invalid magic number"),
            DecompressError::UnsupportedVersion => write!(f, "unsupported format version"),
            DecompressError::CrcMismatch => write!(f, "CRC32 checksum mismatch"),
            DecompressError::DecodeError(e) => write!(f, "decode error: {}", e),
            DecompressError::SizeMismatch => write!(f, "decompressed size mismatch"),
        }
    }
}

impl std::error::Error for DecompressError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            DecompressError::DecodeError(e) => Some(e),
            _ => None,
        }
    }
}

impl From<DecodeError> for DecompressError {
    fn from(e: DecodeError) -> Self {
        DecompressError::DecodeError(e)
    }
}

// =============================================================================
// COMPRESSOR
// =============================================================================

/// High-level compressor.
pub struct Compressor;

impl Compressor {
    /// Compress a byte slice into a BLTZ-encoded stream.
    ///
    /// # Example
    ///
    /// ```
    /// use blitz_core::api::Compressor;
    ///
    /// let data = b"Hello, World! Hello, World!";
    /// let compressed = Compressor::compress(data).unwrap();
    /// ```
    pub fn compress(input: &[u8]) -> Result<Vec<u8>, CompressError> {
        if input.is_empty() {
            return Err(CompressError::EmptyInput);
        }

        // Step 1: Tokenize with LZ77
        let mut tokenizer = Tokenizer::new();
        let tokens = tokenizer.tokenize(input);

        // Step 2: Encode tokens to bytes
        let token_stream = TokenEncoder::encode(&tokens);

        // Step 3: Build header
        let uncompressed_size = input.len() as u32;
        let crc = crc32fast::hash(input);

        let mut output = Vec::with_capacity(HEADER_SIZE + token_stream.len());
        output.extend_from_slice(MAGIC);
        output.push(VERSION);
        output.push(0x00); // Flags
        output.extend_from_slice(&uncompressed_size.to_le_bytes());
        output.extend_from_slice(&token_stream);
        output.extend_from_slice(&crc.to_le_bytes());

        Ok(output)
    }
}

// =============================================================================
// DECOMPRESSOR
// =============================================================================

/// High-level decompressor.
pub struct Decompressor;

impl Decompressor {
    /// Decompress a BLTZ-encoded stream back to original bytes.
    ///
    /// # Example
    ///
    /// ```
    /// use blitz_core::api::{Compressor, Decompressor};
    ///
    /// let data = b"Hello, World! Hello, World!";
    /// let compressed = Compressor::compress(data).unwrap();
    /// let decompressed = Decompressor::decompress(&compressed).unwrap();
    /// assert_eq!(&decompressed, &data[..]);
    /// ```
    pub fn decompress(input: &[u8]) -> Result<Vec<u8>, DecompressError> {
        if input.len() < HEADER_SIZE {
            return Err(DecompressError::InputTooShort);
        }

        // Verify magic
        if &input[0..4] != MAGIC {
            return Err(DecompressError::InvalidMagic);
        }

        // Verify version
        if input[4] != VERSION {
            return Err(DecompressError::UnsupportedVersion);
        }

        // Read uncompressed size
        let uncompressed_size =
            u32::from_le_bytes([input[6], input[7], input[8], input[9]]) as usize;

        // Read CRC32 (last 4 bytes)
        let stored_crc = u32::from_le_bytes([
            input[input.len() - 4],
            input[input.len() - 3],
            input[input.len() - 2],
            input[input.len() - 1],
        ]);

        // Extract token stream (between header and CRC)
        let token_stream = &input[10..input.len() - 4];

        // Decode tokens
        let tokens = TokenDecoder::decode(token_stream)?;

        // Reconstruct output buffer
        let mut output = vec![0u8; uncompressed_size];
        let mut pos = 0usize;

        for token in &tokens {
            // Write literals
            if !token.literals.is_empty() {
                unsafe {
                    simd::fast_copy(
                        output.as_mut_ptr().add(pos),
                        token.literals.as_ptr(),
                        token.literals.len(),
                    );
                }
                pos += token.literals.len();
            }

            // Write match
            if let Some(m) = token.match_ref {
                unsafe {
                    simd::copy_match(
                        output.as_mut_ptr().add(pos),
                        m.offset as usize,
                        m.length as usize,
                    );
                }
                pos += m.length as usize;
            }
        }

        // Verify size
        if pos != uncompressed_size {
            return Err(DecompressError::SizeMismatch);
        }

        // Verify CRC32
        let computed_crc = crc32fast::hash(&output);
        if computed_crc != stored_crc {
            return Err(DecompressError::CrcMismatch);
        }

        Ok(output)
    }
}

// =============================================================================
// UNIT TESTS
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip_simple() {
        let data = b"ABCABCABCABC";
        let compressed = Compressor::compress(data).unwrap();
        let decompressed = Decompressor::decompress(&compressed).unwrap();
        assert_eq!(&decompressed, &data[..]);
    }

    #[test]
    fn test_roundtrip_repetitive() {
        let data = vec![b'X'; 1000];
        let compressed = Compressor::compress(&data).unwrap();
        let decompressed = Decompressor::decompress(&compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_roundtrip_english_text() {
        let data = b"The quick brown fox jumps over the lazy dog. \
                     The quick brown fox jumps over the lazy dog.";
        let compressed = Compressor::compress(data).unwrap();
        let decompressed = Decompressor::decompress(&compressed).unwrap();
        assert_eq!(&decompressed, &data[..]);
    }

    #[test]
    fn test_roundtrip_incompressible() {
        let data: Vec<u8> = (0u8..200u8).collect();
        let compressed = Compressor::compress(&data).unwrap();
        let decompressed = Decompressor::decompress(&compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_empty_input_error() {
        let result = Compressor::compress(b"");
        assert!(matches!(result, Err(CompressError::EmptyInput)));
    }

    #[test]
    fn test_invalid_magic() {
        let mut data = vec![0u8; 20];
        data[0..4].copy_from_slice(b"XXXX");
        let result = Decompressor::decompress(&data);
        assert!(matches!(result, Err(DecompressError::InvalidMagic)));
    }

    #[test]
    fn test_input_too_short() {
        let result = Decompressor::decompress(b"hi");
        assert!(matches!(result, Err(DecompressError::InputTooShort)));
    }

    #[test]
    fn test_compression_reduces_size() {
        let data = b"AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
        let compressed = Compressor::compress(data).unwrap();
        // Highly repetitive data should compress significantly
        assert!(
            compressed.len() < data.len(),
            "compressed ({}) should be smaller than original ({})",
            compressed.len(),
            data.len()
        );
    }

    #[test]
    fn test_large_data_roundtrip() {
        let data = vec![b'A'; 10000];
        let compressed = Compressor::compress(&data).unwrap();
        let decompressed = Decompressor::decompress(&compressed).unwrap();
        assert_eq!(decompressed, data);
    }

    #[test]
    fn test_mixed_content_roundtrip() {
        let mut data = Vec::new();
        data.extend_from_slice(b"Header: some metadata\n");
        data.extend_from_slice(&vec![b'='; 500]);
        data.extend_from_slice(b"\nBody: actual content here\n");
        data.extend_from_slice(&vec![b'-'; 200]);
        data.extend_from_slice(b"\nFooter: end of file\n");

        let compressed = Compressor::compress(&data).unwrap();
        let decompressed = Decompressor::decompress(&compressed).unwrap();
        assert_eq!(decompressed, data);
    }
}

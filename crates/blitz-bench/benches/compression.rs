//! Benchmark harness for Blitz compression engine.
//!
//! Compares Blitz against lz4_flex and zstd on compression ratio and throughput.
//!
//! # Usage
//!
//! ```bash
//! cargo bench --bench compression
//! ```
//!
//! For quick standalone numbers without Criterion overhead:
//! ```bash
//! cargo bench --bench compression -- --quick
//! ```

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::time::Instant;

use blitz_core::api::{Compressor, Decompressor};
use lz4_flex::{compress as lz4_compress, decompress as lz4_decompress};
use zstd::bulk::{compress as zstd_compress, decompress as zstd_decompress};

// =============================================================================
// TEST DATA GENERATORS
// =============================================================================

fn generate_repetitive(size: usize) -> Vec<u8> {
    vec![b'A'; size]
}

fn generate_english_text(size: usize) -> Vec<u8> {
    let sentence = b"The quick brown fox jumps over the lazy dog. ";
    let mut data = Vec::with_capacity(size);
    while data.len() < size {
        data.extend_from_slice(sentence);
    }
    data.truncate(size);
    data
}

fn generate_random(size: usize) -> Vec<u8> {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut data = vec![0u8; size];
    for i in 0..size {
        let mut hasher = DefaultHasher::new();
        i.hash(&mut hasher);
        data[i] = hasher.finish() as u8;
    }
    data
}

fn generate_json_like(size: usize) -> Vec<u8> {
    let pattern = br#"{"id":123,"name":"test","value":42.0,"active":true}"#;
    let mut data = Vec::with_capacity(size);
    while data.len() < size {
        data.extend_from_slice(pattern);
    }
    data.truncate(size);
    data
}

// =============================================================================
// QUICK STANDALONE BENCHMARK
// =============================================================================

fn quick_benchmark() {
    println!("\n=== Blitz Compression Benchmark ===\n");

    let sizes = [10_000, 100_000, 1_000_000];
    let datasets = [
        (
            "Repetitive (all A)",
            generate_repetitive as fn(usize) -> Vec<u8>,
        ),
        (
            "English text",
            generate_english_text as fn(usize) -> Vec<u8>,
        ),
        ("Random bytes", generate_random as fn(usize) -> Vec<u8>),
        ("JSON-like", generate_json_like as fn(usize) -> Vec<u8>),
    ];

    for (name, generator) in &datasets {
        println!("--- {} ---", name);
        for size in &sizes {
            let data = generator(*size);

            // Blitz
            let start = Instant::now();
            let blitz_compressed = Compressor::compress(&data).unwrap();
            let blitz_compress_time = start.elapsed().as_secs_f64();

            let start = Instant::now();
            let _ = Decompressor::decompress(&blitz_compressed).unwrap();
            let blitz_decompress_time = start.elapsed().as_secs_f64();

            let blitz_ratio = data.len() as f64 / blitz_compressed.len() as f64;
            let blitz_compress_mbps = (data.len() as f64 / 1_048_576.0) / blitz_compress_time;
            let blitz_decompress_mbps = (data.len() as f64 / 1_048_576.0) / blitz_decompress_time;

            // lz4
            let start = Instant::now();
            let lz4_compressed = lz4_compress(&data);
            let lz4_compress_time = start.elapsed().as_secs_f64();

            let start = Instant::now();
            let _ = lz4_decompress(&lz4_compressed, data.len()).unwrap();
            let lz4_decompress_time = start.elapsed().as_secs_f64();

            let lz4_ratio = data.len() as f64 / lz4_compressed.len() as f64;
            let lz4_compress_mbps = (data.len() as f64 / 1_048_576.0) / lz4_compress_time;
            let lz4_decompress_mbps = (data.len() as f64 / 1_048_576.0) / lz4_decompress_time;

            // zstd
            let start = Instant::now();
            let zstd_compressed = zstd_compress(&data, 3).unwrap();
            let zstd_compress_time = start.elapsed().as_secs_f64();

            let start = Instant::now();
            let _ = zstd_decompress(&zstd_compressed, data.len()).unwrap();
            let zstd_decompress_time = start.elapsed().as_secs_f64();

            let zstd_ratio = data.len() as f64 / zstd_compressed.len() as f64;
            let zstd_compress_mbps = (data.len() as f64 / 1_048_576.0) / zstd_compress_time;
            let zstd_decompress_mbps = (data.len() as f64 / 1_048_576.0) / zstd_decompress_time;

            println!("  Size: {} KB", size / 1024);
            println!(
                "    Blitz:  ratio={:>6.2}x  compress={:>8.0} MB/s  decompress={:>8.0} MB/s",
                blitz_ratio, blitz_compress_mbps, blitz_decompress_mbps
            );
            println!(
                "    LZ4:    ratio={:>6.2}x  compress={:>8.0} MB/s  decompress={:>8.0} MB/s",
                lz4_ratio, lz4_compress_mbps, lz4_decompress_mbps
            );
            println!(
                "    Zstd:   ratio={:>6.2}x  compress={:>8.0} MB/s  decompress={:>8.0} MB/s",
                zstd_ratio, zstd_compress_mbps, zstd_decompress_mbps
            );
        }
        println!();
    }
}

// =============================================================================
// CRITERION BENCHMARKS
// =============================================================================

fn bench_compression(c: &mut Criterion) {
    let mut group = c.benchmark_group("compression_throughput");

    let sizes = [1024, 10_000, 100_000, 1_000_000];
    let datasets = [
        ("repetitive", generate_repetitive as fn(usize) -> Vec<u8>),
        ("english", generate_english_text as fn(usize) -> Vec<u8>),
        ("random", generate_random as fn(usize) -> Vec<u8>),
        ("json", generate_json_like as fn(usize) -> Vec<u8>),
    ];

    for (name, generator) in &datasets {
        for size in &sizes {
            let data = generator(*size);
            let data_ref = &data;

            group.throughput(Throughput::Bytes(*size as u64));

            group.bench_with_input(
                BenchmarkId::new(format!("blitz_{}", name), size),
                data_ref,
                |b, data| {
                    b.iter(|| {
                        let _ = Compressor::compress(black_box(data));
                    });
                },
            );

            group.bench_with_input(
                BenchmarkId::new(format!("lz4_{}", name), size),
                data_ref,
                |b, data| {
                    b.iter(|| {
                        let _ = lz4_compress(black_box(data));
                    });
                },
            );

            group.bench_with_input(
                BenchmarkId::new(format!("zstd_{}", name), size),
                data_ref,
                |b, data| {
                    b.iter(|| {
                        let _ = zstd_compress(black_box(data), 3);
                    });
                },
            );
        }
    }

    group.finish();
}

fn bench_decompression(c: &mut Criterion) {
    let mut group = c.benchmark_group("decompression_throughput");

    let sizes = [1024, 10_000, 100_000, 1_000_000];
    let datasets = [
        ("repetitive", generate_repetitive as fn(usize) -> Vec<u8>),
        ("english", generate_english_text as fn(usize) -> Vec<u8>),
    ];

    for (name, generator) in &datasets {
        for size in &sizes {
            let data = generator(*size);

            let blitz_compressed = Compressor::compress(&data).unwrap();
            let lz4_compressed = lz4_compress(&data);
            let zstd_compressed = zstd_compress(&data, 3).unwrap();

            group.throughput(Throughput::Bytes(*size as u64));

            group.bench_with_input(
                BenchmarkId::new(format!("blitz_{}", name), size),
                &blitz_compressed,
                |b, compressed| {
                    b.iter(|| {
                        let _ = Decompressor::decompress(black_box(compressed)).unwrap();
                    });
                },
            );

            group.bench_with_input(
                BenchmarkId::new(format!("lz4_{}", name), size),
                &lz4_compressed,
                |b, compressed| {
                    b.iter(|| {
                        let _ = lz4_decompress(black_box(compressed), data.len()).unwrap();
                    });
                },
            );

            group.bench_with_input(
                BenchmarkId::new(format!("zstd_{}", name), size),
                &zstd_compressed,
                |b, compressed| {
                    b.iter(|| {
                        let _ = zstd_decompress(black_box(compressed), data.len()).unwrap();
                    });
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_compression, bench_decompression);
criterion_main!(benches);

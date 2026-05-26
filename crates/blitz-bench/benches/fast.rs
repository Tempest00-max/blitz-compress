//! Fast benchmark for Blitz compression engine.
//!
//! Runs in ~2 minutes. Focuses on the most important comparisons.
//!
//! # Usage
//!
//! ```bash
//! cargo bench --bench fast
//! ```

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use std::time::Instant;

use blitz_core::api::{Compressor, Decompressor};
use lz4_flex::{compress as lz4_compress, decompress as lz4_decompress};
use zstd::bulk::{compress as zstd_compress, decompress as zstd_decompress};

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

fn generate_json_like(size: usize) -> Vec<u8> {
    let pattern = br#"{"id":123,"name":"test","value":42.0,"active":true}"#;
    let mut data = Vec::with_capacity(size);
    while data.len() < size {
        data.extend_from_slice(pattern);
    }
    data.truncate(size);
    data
}

fn bench_compression(c: &mut Criterion) {
    let mut group = c.benchmark_group("compression");
    // Reduce sample count for speed
    group.sample_size(50);

    let sizes = [100_000, 1_000_000];
    let datasets = [
        ("repetitive", generate_repetitive as fn(usize) -> Vec<u8>),
        ("english", generate_english_text as fn(usize) -> Vec<u8>),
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
    let mut group = c.benchmark_group("decompression");
    group.sample_size(50);

    let sizes = [100_000, 1_000_000];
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

fn bench_ratio(c: &mut Criterion) {
    let mut group = c.benchmark_group("ratio");
    group.sample_size(10); // Ratio is deterministic, few samples needed

    let sizes = [100_000, 1_000_000];
    let datasets = [
        ("repetitive", generate_repetitive as fn(usize) -> Vec<u8>),
        ("english", generate_english_text as fn(usize) -> Vec<u8>),
        ("json", generate_json_like as fn(usize) -> Vec<u8>),
    ];

    for (name, generator) in &datasets {
        for size in &sizes {
            let data = generator(*size);

            let blitz_compressed = Compressor::compress(&data).unwrap();
            let lz4_compressed = lz4_compress(&data);
            let zstd_compressed = zstd_compress(&data, 3).unwrap();

            let blitz_ratio = data.len() as f64 / blitz_compressed.len() as f64;
            let lz4_ratio = data.len() as f64 / lz4_compressed.len() as f64;
            let zstd_ratio = data.len() as f64 / zstd_compressed.len() as f64;

            group.bench_with_input(
                BenchmarkId::new(format!("blitz_{}", name), size),
                &blitz_ratio,
                |b, ratio| {
                    b.iter(|| black_box(*ratio));
                },
            );

            group.bench_with_input(
                BenchmarkId::new(format!("lz4_{}", name), size),
                &lz4_ratio,
                |b, ratio| {
                    b.iter(|| black_box(*ratio));
                },
            );

            group.bench_with_input(
                BenchmarkId::new(format!("zstd_{}", name), size),
                &zstd_ratio,
                |b, ratio| {
                    b.iter(|| black_box(*ratio));
                },
            );
        }
    }

    group.finish();
}

criterion_group!(benches, bench_compression, bench_decompression, bench_ratio);
criterion_main!(benches);

//! Blitz Compress CLI
//!
//! Command-line interface for the Blitz compression engine.
//!
//! # Usage
//!
//! ```bash
//! # Compress a file
//! blitz compress input.txt output.blz
//!
//! # Decompress a file
//! blitz decompress output.blz restored.txt
//!
//! # Compress with verbose output
//! blitz compress -v input.txt output.blz
//! ```

use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use blitz_core::api::{Compressor, Decompressor};

use clap::{Parser, Subcommand};

#[derive(Parser)]
#[command(name = "blitz")]
#[command(about = "Blazing-fast lossless compression")]
#[command(version = "0.1.0")]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Compress a file
    Compress {
        /// Input file to compress
        input: PathBuf,
        /// Output file (default: input.blz)
        output: Option<PathBuf>,
        /// Verbose output
        #[arg(short, long)]
        verbose: bool,
    },
    /// Decompress a file
    Decompress {
        /// Input file to decompress
        input: PathBuf,
        /// Output file (default: input without .blz extension)
        output: Option<PathBuf>,
        /// Verbose output
        #[arg(short, long)]
        verbose: bool,
    },
    /// Show compression statistics for a file
    Stats {
        /// Input file to analyze
        input: PathBuf,
    },
}

fn main() {
    let cli = Cli::parse();

    match cli.command {
        Commands::Compress {
            input,
            output,
            verbose,
        } => {
            compress_file(&input, output.as_ref(), verbose);
        }
        Commands::Decompress {
            input,
            output,
            verbose,
        } => {
            decompress_file(&input, output.as_ref(), verbose);
        }
        Commands::Stats { input } => {
            show_stats(&input);
        }
    }
}

fn compress_file(input: &PathBuf, output: Option<&PathBuf>, verbose: bool) {
    let start = Instant::now();

    let data = match fs::read(input) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error reading {}: {}", input.display(), e);
            std::process::exit(1);
        }
    };

    if data.is_empty() {
        eprintln!("Error: input file is empty");
        std::process::exit(1);
    }

    let compressed = match Compressor::compress(&data) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Compression error: {}", e);
            std::process::exit(1);
        }
    };

    let output_path = output.cloned().unwrap_or_else(|| {
        let mut p = input.clone();
        p.set_extension("blz");
        p
    });

    if let Err(e) = fs::write(&output_path, &compressed) {
        eprintln!("Error writing {}: {}", output_path.display(), e);
        std::process::exit(1);
    }

    let elapsed = start.elapsed();
    let ratio = data.len() as f64 / compressed.len() as f64;
    let savings = (1.0 - (compressed.len() as f64 / data.len() as f64)) * 100.0;

    if verbose {
        println!("Compressed: {}", input.display());
        println!("Output:     {}", output_path.display());
        println!("Original:   {} bytes", data.len());
        println!("Compressed: {} bytes", compressed.len());
        println!("Ratio:      {:.2}x", ratio);
        println!("Savings:    {:.1}%", savings);
        println!("Time:       {:.2?}", elapsed);
        println!(
            "Throughput: {:.1} MB/s",
            (data.len() as f64 / 1_048_576.0) / elapsed.as_secs_f64()
        );
    } else {
        println!(
            "{} -> {} ({:.1}% savings, {:.2}x)",
            input.display(),
            output_path.display(),
            savings,
            ratio
        );
    }
}

fn decompress_file(input: &PathBuf, output: Option<&PathBuf>, verbose: bool) {
    let start = Instant::now();

    let data = match fs::read(input) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error reading {}: {}", input.display(), e);
            std::process::exit(1);
        }
    };

    let decompressed = match Decompressor::decompress(&data) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Decompression error: {}", e);
            std::process::exit(1);
        }
    };

    let output_path = output.cloned().unwrap_or_else(|| {
        let mut p = input.clone();
        // Remove .blz extension if present
        if p.extension() == Some(std::ffi::OsStr::new("blz")) {
            p.set_extension("");
        }
        if p.as_os_str().is_empty() {
            p = PathBuf::from("output");
        }
        p
    });

    if let Err(e) = fs::write(&output_path, &decompressed) {
        eprintln!("Error writing {}: {}", output_path.display(), e);
        std::process::exit(1);
    }

    let elapsed = start.elapsed();

    if verbose {
        println!("Decompressed: {}", input.display());
        println!("Output:       {}", output_path.display());
        println!("Size:         {} bytes", decompressed.len());
        println!("Time:         {:.2?}", elapsed);
        println!(
            "Throughput:   {:.1} MB/s",
            (decompressed.len() as f64 / 1_048_576.0) / elapsed.as_secs_f64()
        );
    } else {
        println!(
            "{} -> {} ({} bytes)",
            input.display(),
            output_path.display(),
            decompressed.len()
        );
    }
}

fn show_stats(input: &PathBuf) {
    let data = match fs::read(input) {
        Ok(d) => d,
        Err(e) => {
            eprintln!("Error reading {}: {}", input.display(), e);
            std::process::exit(1);
        }
    };

    if data.len() < 14 {
        println!("{}: too small to be a BLTZ file", input.display());
        return;
    }

    // Check magic
    if &data[0..4] != b"BLTZ" {
        println!("{}: not a BLTZ file", input.display());
        return;
    }

    let version = data[4];
    let uncompressed_size = u32::from_le_bytes([data[6], data[7], data[8], data[9]]) as usize;
    let compressed_size = data.len() - 14; // minus header and CRC
    let ratio = uncompressed_size as f64 / data.len() as f64;
    let savings = (1.0 - (data.len() as f64 / uncompressed_size as f64)) * 100.0;

    println!("File:           {}", input.display());
    println!("Format:         BLTZ v{}", version);
    println!("Original size:  {} bytes", uncompressed_size);
    println!("Compressed:     {} bytes", data.len());
    println!(
        "Overhead:       {} bytes (header + CRC)",
        data.len() - compressed_size
    );
    println!("Ratio:          {:.2}x", ratio);
    println!("Savings:        {:.1}%", savings);
}

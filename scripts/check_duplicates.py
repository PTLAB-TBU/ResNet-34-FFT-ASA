"""
Detect near-duplicate images and data leakage across dataset splits and benchmarks.
Uses perceptual hashing (pHash) and filename matching to detect image overlap between
the training set, SPAI benchmark, and FFT split sets to prevent data leakage.

Usage:
# Run duplicate check with default settings:
python tools/check_duplicates.py

# Run duplicate check with custom sample size and threshold:
python tools/check_duplicates.py --sample 500 --threshold 8

# Run fast check using filename matching only:
python tools/check_duplicates.py --filename-only
"""

import sys
import os
import argparse
import random
import csv
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
from tqdm import tqdm
from imagededup.methods import PHash

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.append(str(PROJECT_ROOT))


# =========================================================================
# PERCEPTUAL HASH (pHash) IMPLEMENTATION
# =========================================================================

def compute_phash(image_path, hash_size=8, highfreq_factor=4):
    """
    Compute perceptual hash (pHash) for an image.
    Uses DCT-based approach for robustness to compression, resizing, etc.
    """
    try:
        img_size = hash_size * highfreq_factor
        img = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            return None
            
        img_resized = cv2.resize(img, (img_size, img_size), interpolation=cv2.INTER_AREA)
        img_float = img_resized.astype(np.float32)
        dct = cv2.dct(img_float)
        
        dct_low = dct[:hash_size, :hash_size]
        med = np.median(dct_low[1:]) # Excluding DC component
        
        phash = (dct_low > med).flatten()
        return phash
        
    except Exception:
        return None

def hash_to_hex(phash):
    """Convert binary hash array to 16-char hex string."""
    bits = ''.join(['1' if b else '0' for b in phash])
    return f"{int(bits, 2):016x}"


# =========================================================================
# FILE SCANNING & DUPLICATE LOGIC
# =========================================================================

def scan_directory(base_path, extensions, max_files=None):
    """Scan directory for files with given extensions."""
    files = []
    base = Path(base_path)
    if not base.exists():
        return files
    
    for root, _, filenames in os.walk(base):
        for f in sorted(filenames):
            if f.lower().endswith(extensions):
                full_path = Path(root) / f
                rel_path = full_path.relative_to(base)
                files.append((str(full_path), str(rel_path)))
                if max_files and len(files) >= max_files:
                    return files
    return files


def check_filename_overlap(datasets):
    """Check for filename overlaps using parent_folder/filename to avoid generic name false positives."""
    stems = {}
    for name, files in datasets.items():
        stems[name] = {}
        for full, rel in files:
            p = Path(rel)
            # Combine parent directory name and filename stem for a more robust unique ID
            unique_name = f"{p.parent.name}/{p.stem}"
            stems[name][unique_name] = full
            
    overlaps = {}
    
    pairs_to_check = [
        ("Training", "SPAI Benchmark"),
        ("FFT Train", "FFT Val"),
        ("FFT Train", "FFT Test"),
        ("FFT Val", "FFT Test")
    ]
    
    for name_a, name_b in pairs_to_check:
        if name_a not in stems or name_b not in stems:
            continue
            
        overlap = set(stems[name_a].keys()) & set(stems[name_b].keys())
        overlaps[f"{name_a} vs {name_b}"] = overlap
        
        print(f"\n  Filename overlap between {name_a} and {name_b}:")
        print(f"    Matching filenames: {len(overlap)}")
        
        if overlap:
            examples = sorted(overlap)[:10]
            print(f"      Examples: {', '.join(examples)} ...")
            
    return overlaps


def run_unified_duplicate_check(datasets_sampled, threshold):
    """
    Computes hashes and finds duplicates for ALL datasets in a single pass.
    Separates the findings ex-post into respective logical comparisons.
    """
    encodings = {}
    
    print("\n  Computing pHashes across all spatial datasets (ignoring .npy)...")
    
    def process_file(item):
        dataset_name, full_path, rel_path = item
        h = compute_phash(full_path)
        if h is not None:
            return f"{dataset_name}|{rel_path}", hash_to_hex(h)
        return None, None

    flat_tasks = []
    for ds_name, files in datasets_sampled.items():
        for full_path, rel_path in files:
            flat_tasks.append((ds_name, full_path, rel_path))

    if not flat_tasks:
        print("    No spatial images found to hash.")
        return {}

    with ThreadPoolExecutor(max_workers=8) as executor:
        for file_id, h_hex in tqdm(executor.map(process_file, flat_tasks), total=len(flat_tasks), desc="    Hashing"):
            if file_id is not None:
                encodings[file_id] = h_hex

    print(f"  Comparing using imagededup BK-tree (threshold={threshold})...")
    phasher = PHash()
    duplicates_dict = phasher.find_duplicates(encoding_map=encodings, max_distance_threshold=threshold)
    
    results = {
        "Training vs SPAI": {"exact": [], "near": []},
        "SPAI Internal": {"exact": [], "near": []},
        "Other Leakage (Cross-dataset)": {"exact": [], "near": []}
    }
    
    seen = set()
    for file1, dups in duplicates_dict.items():
        ds1, path1 = file1.split('|', 1)
        for file2 in dups:
            if isinstance(file2, tuple):
                file2 = file2[0]
                
            pair_id = tuple(sorted([file1, file2]))
            if pair_id in seen or file1 == file2:
                continue
            seen.add(pair_id)
            
            ds2, path2 = file2.split('|', 1)
            
            hash1 = int(encodings[file1], 16)
            hash2 = int(encodings[file2], 16)
            dist = bin(hash1 ^ hash2).count('1')
            
            category = "Other Leakage (Cross-dataset)"
            if set([ds1, ds2]) == {"Training", "SPAI Benchmark"}:
                category = "Training vs SPAI"
            elif ds1 == "SPAI Benchmark" and ds2 == "SPAI Benchmark":
                category = "SPAI Internal"
            elif ds1 == ds2: 
                continue
                
            entry = (f"[{ds1}] {path1}", f"[{ds2}] {path2}", dist)
            if dist == 0:
                results[category]["exact"].append(entry)
            else:
                results[category]["near"].append(entry)
                
    return results


# =========================================================================
# MAIN
# =========================================================================

def main():
    parser = argparse.ArgumentParser(description="Near-duplicate check between datasets.")
    parser.add_argument("--sample", type=int, default=1000,
                        help="Max samples per dataset for pHash comparison (default: 1000, 0=all)")
    parser.add_argument("--threshold", type=int, default=10,
                        help="Hamming distance threshold for near-duplicates (default: 10)")
    parser.add_argument("--filename-only", action="store_true",
                        help="Only check filename overlap (skip pHash, much faster)")
    args = parser.parse_args()
    
    sample_size = args.sample if args.sample > 0 else None
    
    dataset_path = PROJECT_ROOT / "dataset"
    spai_path = PROJECT_ROOT / "SPAI_dataset"
    fft_path = PROJECT_ROOT / "dataset_fft"
    
    print("=" * 70)
    print("NEAR-DUPLICATE CHECK ACROSS ALL DATASETS")
    print("=" * 70)
    
    # 1. Gather all files
    datasets_raw = {
        "Training": scan_directory(dataset_path, ('.png', '.jpg', '.jpeg', '.webp', '.bmp')),
        "SPAI Benchmark": scan_directory(spai_path, ('.png', '.jpg', '.jpeg', '.webp', '.bmp', '.tif', '.tiff')),
        "FFT Train": scan_directory(fft_path / "train", ('.npy',)),
        "FFT Val": scan_directory(fft_path / "val", ('.npy',)),
        "FFT Test": scan_directory(fft_path / "test", ('.npy',))
    }
    
    for name, files in datasets_raw.items():
        print(f"  {name}: {len(files)} files found")
        
    print("\n" + "=" * 70)
    print("PHASE 1: FILENAME OVERLAP CHECK")
    print("=" * 70)
    overlap_results = check_filename_overlap(datasets_raw)
    
    if args.filename_only:
        print("\n[Skipping pHash check (--filename-only mode)]")
        return
        
    # 2. Sample datasets for pHash (strictly ignoring .npy)
    print("\n" + "=" * 70)
    print("PHASE 2: UNIFIED PERCEPTUAL HASH CHECK (SPATIAL IMAGES ONLY)")
    print(f"  Sample size: {sample_size or 'ALL'} per dataset")
    print(f"  Threshold: {args.threshold}")
    print("=" * 70)
    
    datasets_sampled = {}
    random.seed(42)
    for name, files in datasets_raw.items():
        # Exclude .npy from pHash calculation
        img_files = [f for f in files if not f[0].lower().endswith('.npy')]
        if not img_files:
            continue
            
        if sample_size and len(img_files) > sample_size:
            datasets_sampled[name] = random.sample(img_files, sample_size)
        else:
            datasets_sampled[name] = img_files
            
    hash_results = run_unified_duplicate_check(datasets_sampled, args.threshold)
    
    # 3. Summary Report
    print("\n" + "=" * 70)
    print("SUMMARY REPORT")
    print("=" * 70)
    
    total_leakage = 0
    if hash_results:
        for cat, data in hash_results.items():
            print(f"\n  {cat}:")
            print(f"    Exact duplicates: {len(data['exact'])}")
            print(f"    Near-duplicates:  {len(data['near'])}")
            total_leakage += len(data['exact']) + len(data['near'])
            
    if total_leakage == 0:
        print("\n  CONCLUSION: No evidence of data leakage or near-duplicates found.")
    else:
        print("\n  WARNING: Potential duplicates found! Review the detailed logs.")
        
    # 4. Save results to disk
    report_path = PROJECT_ROOT / "results" / "duplicate_check_report.txt"
    csv_path = PROJECT_ROOT / "results" / "leakage_test_results.csv"
    
    os.makedirs(report_path.parent, exist_ok=True)
    
    with open(report_path, 'w', encoding='utf-8') as f:
        f.write("Unified Near-Duplicate Check Report\n")
        f.write("=" * 50 + "\n\n")
        
        if hash_results:
            for cat, data in hash_results.items():
                f.write(f"{cat}:\n")
                f.write(f"  Exact duplicates: {len(data['exact'])}\n")
                f.write(f"  Near-duplicates: {len(data['near'])}\n\n")
                
                for a, b, d in sorted(data['exact'] + data['near'], key=lambda x: x[2]):
                    f.write(f"  [dist={d}] {a} <-> {b}\n")
                f.write("-" * 30 + "\n")
            
    with open(csv_path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Category', 'File_A', 'File_B', 'Distance', 'Match_Type'])
        
        if hash_results:
            for cat, data in hash_results.items():
                for a, b, d in data['exact']:
                    writer.writerow([cat, a, b, d, 'Exact'])
                for a, b, d in data['near']:
                    writer.writerow([cat, a, b, d, 'Near'])
                    
        if total_leakage == 0:
            writer.writerow(['No leakage detected', 'N/A', 'N/A', 'N/A', 'Clean'])
            
    print(f"\n  Report saved to: {report_path}")
    print(f"  CSV report saved to: {csv_path}")


if __name__ == "__main__":
    main()
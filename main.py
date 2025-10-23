#!/usr/bin/env python3
"""
Main controller for YOLO model inference benchmarking
Orchestrates n=1, n=2, n=3 tests and combines results
"""

import sys
import os
import gc
import time
import itertools
import subprocess
import argparse
from typing import Dict, Any, List, Tuple
from datetime import datetime

import pandas as pd


def get_coco_class_names() -> Dict[int, str]:
    """Get COCO dataset class names"""
    return {
        0: 'person', 1: 'bicycle', 2: 'car', 3: 'motorcycle', 4: 'airplane', 
        5: 'bus', 6: 'train', 7: 'truck', 8: 'boat', 9: 'traffic light', 
        10: 'fire hydrant', 11: 'stop sign', 12: 'parking meter', 13: 'bench', 
        14: 'bird', 15: 'cat', 16: 'dog', 17: 'horse', 18: 'sheep', 19: 'cow', 
        20: 'elephant', 21: 'bear', 22: 'zebra', 23: 'giraffe', 24: 'backpack', 
        25: 'umbrella', 26: 'handbag', 27: 'tie', 28: 'suitcase', 29: 'frisbee', 
        30: 'skis', 31: 'snowboard', 32: 'sports ball', 33: 'kite', 34: 'baseball bat', 
        35: 'baseball glove', 36: 'skateboard', 37: 'surfboard', 38: 'tennis racket', 
        39: 'bottle', 40: 'wine glass', 41: 'cup', 42: 'fork', 43: 'knife', 
        44: 'spoon', 45: 'bowl', 46: 'banana', 47: 'apple', 48: 'sandwich', 
        49: 'orange', 50: 'broccoli', 51: 'carrot', 52: 'hot dog', 53: 'pizza', 
        54: 'donut', 55: 'cake', 56: 'chair', 57: 'couch', 58: 'potted plant', 
        59: 'bed', 60: 'dining table', 61: 'toilet', 62: 'tv', 63: 'laptop', 
        64: 'mouse', 65: 'remote', 66: 'keyboard', 67: 'cell phone', 68: 'microwave', 
        69: 'oven', 70: 'toaster', 71: 'sink', 72: 'refrigerator', 73: 'book', 
        74: 'clock', 75: 'vase', 76: 'scissors', 77: 'teddy bear', 78: 'hair drier', 
        79: 'toothbrush'
    }


def run_n1_tests(versions: List[str], sizes: List[str], img_sizes: List[int], 
                test_img_path: str, output_dir: str, iterations: int = 10, 
                warmup_iterations: int = 1):
    """Run all n=1 tests"""
    print("🚀 Starting N=1 Tests")
    print("="*60)
    
    # Create all model configurations
    all_configs = []
    for version in versions:
        for size in sizes:
            for img_size in img_sizes:
                all_configs.append((version, size, img_size))
    
    print(f"單模型設定總數: {len(all_configs)} 種")
    
    results = []
    for idx, config in enumerate(all_configs, 1):
        version, size, img_size = config
        print(f"\n[{idx}/{len(all_configs)}] Testing {version}{size}_{img_size}")
        
        # Prepare output file
        output_file = os.path.join(output_dir, f"n1_{version}{size}_{img_size}.csv")
        
        # Run test_n1.py
        cmd = [
            'python', 'test_n1.py',
            '--version', version,
            '--size', size,
            '--img-size', str(img_size),
            '--test-img', test_img_path,
            '--output-dir', output_dir,
            '--iterations', str(iterations),
            '--warmup-iterations', str(warmup_iterations),
            '--output-file', output_file
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"  ✅ Success: {result.stdout.strip().split('FPS:')[1].split(',')[0].strip()}")
            time.sleep(0.5)
            
            # Load result
            if os.path.exists(output_file):
                df = pd.read_csv(output_file)
                results.append(df)

            
        except subprocess.CalledProcessError as e:
            print(f"  ❌ Failed: {e.stderr}")
            continue
    
    # Combine results
    if results:
        combined_df = pd.concat(results, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()


def run_n2_tests(versions: List[str], sizes: List[str], img_sizes: List[int], 
                test_img_path: str, output_dir: str, iterations: int = 10, 
                warmup_iterations: int = 1):
    """Run all n=2 tests"""
    print("\n🚀 Starting N=2 Tests")
    print("="*60)
    
    # Create all model configurations
    all_configs = []
    for version in versions:
        for size in sizes:
            for img_size in img_sizes:
                all_configs.append((version, size, img_size))
    
    # Create n=2 combinations
    n2_combos = list(itertools.combinations_with_replacement(all_configs, 2))
    print(f"n=2 組合數: {len(n2_combos)}")
    
    results = []
    for idx, combo in enumerate(n2_combos, 1):
        model1_config, model2_config = combo
        v1, s1, img1 = model1_config
        v2, s2, img2 = model2_config
        print(f"\n[{idx}/{len(n2_combos)}] Testing {v1}{s1}_{img1} + {v2}{s2}_{img2}")
        
        # Prepare output file
        output_file = os.path.join(output_dir, f"n2_{v1}{s1}_{img1}_{v2}{s2}_{img2}.csv")
        
        # Run test_n2.py
        cmd = [
            'python', 'test_n2.py',
            '--v1', v1, '--s1', s1, '--img1', str(img1),
            '--v2', v2, '--s2', s2, '--img2', str(img2),
            '--test-img', test_img_path,
            '--output-dir', output_dir,
            '--iterations', str(iterations),
            '--warmup-iterations', str(warmup_iterations),
            '--output-file', output_file
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"  ✅ Success: {result.stdout.strip().split('FPS:')[1].split(',')[0].strip()}")
            
            # Load result
            if os.path.exists(output_file):
                df = pd.read_csv(output_file)
                results.append(df)
            
        except subprocess.CalledProcessError as e:
            print(f"  ❌ Failed: {e.stderr}")
            continue
    
    # Combine results
    if results:
        combined_df = pd.concat(results, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()


def run_n3_tests(versions: List[str], sizes: List[str], img_sizes: List[int], 
                test_img_path: str, output_dir: str, iterations: int = 10, 
                warmup_iterations: int = 1):
    """Run all n=3 tests"""
    print("\n🚀 Starting N=3 Tests")
    print("="*60)
    
    # Create all model configurations
    all_configs = []
    for version in versions:
        for size in sizes:
            for img_size in img_sizes:
                all_configs.append((version, size, img_size))
    
    # Create n=3 combinations
    n3_combos = list(itertools.product(all_configs, repeat=3))
    print(f"n=3 組合數: {len(n3_combos)}")
    
    results = []
    for idx, combo in enumerate(n3_combos, 1):
        model1_config, model2_config, model3_config = combo
        v1, s1, img1 = model1_config
        v2, s2, img2 = model2_config
        v3, s3, img3 = model3_config
        print(f"\n[{idx}/{len(n3_combos)}] Testing {v1}{s1}_{img1} + {v2}{s2}_{img2} + {v3}{s3}_{img3}")
        
        # Prepare output file
        output_file = os.path.join(output_dir, f"n3_{v1}{s1}_{img1}_{v2}{s2}_{img2}_{v3}{s3}_{img3}.csv")
        
        # Run test_n3.py
        cmd = [
            'python', 'test_n3.py',
            '--test-type', 'switching',
            '--v1', v1, '--s1', s1, '--img1', str(img1),
            '--v2', v2, '--s2', s2, '--img2', str(img2),
            '--v3', v3, '--s3', s3, '--img3', str(img3),
            '--test-img', test_img_path,
            '--output-dir', output_dir,
            '--iterations', str(iterations),
            '--warmup-iterations', str(warmup_iterations),
            '--output-file', output_file
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"  ✅ Success: {result.stdout.strip().split('FPS:')[1].split(',')[0].strip()}")
            
            # Load result
            if os.path.exists(output_file):
                df = pd.read_csv(output_file)
                results.append(df)
            
        except subprocess.CalledProcessError as e:
            print(f"  ❌ Failed: {e.stderr}")
            continue
    
    # Combine results
    if results:
        combined_df = pd.concat(results, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()


def run_n3_no_switch_tests(versions: List[str], sizes: List[str], img_sizes: List[int], 
                          test_img_path: str, output_dir: str, iterations: int = 10, 
                          warmup_iterations: int = 1):
    """Run n=3 no-switch tests (same model inference 3 times)"""
    print("\n🚀 Starting N=3 No-Switch Tests")
    print("="*60)
    
    # Create all model configurations
    all_configs = []
    for version in versions:
        for size in sizes:
            for img_size in img_sizes:
                all_configs.append((version, size, img_size))
    
    print(f"單模型設定總數: {len(all_configs)} 種")
    
    results = []
    for idx, config in enumerate(all_configs, 1):
        version, size, img_size = config
        print(f"\n[{idx}/{len(all_configs)}] Testing {version}{size}_{img_size} (3x)")
        
        # Prepare output file
        output_file = os.path.join(output_dir, f"n3_no_switch_{version}{size}_{img_size}.csv")
        
        # Run test_n3.py
        cmd = [
            'python', 'test_n3.py',
            '--test-type', 'no-switch',
            '--version', version,
            '--size', size,
            '--img-size', str(img_size),
            '--test-img', test_img_path,
            '--output-dir', output_dir,
            '--iterations', str(iterations),
            '--warmup-iterations', str(warmup_iterations),
            '--output-file', output_file
        ]
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            print(f"  ✅ Success: {result.stdout.strip().split('FPS:')[1].split(',')[0].strip()}")
            
            # Load result
            if os.path.exists(output_file):
                df = pd.read_csv(output_file)
                results.append(df)
            
        except subprocess.CalledProcessError as e:
            print(f"  ❌ Failed: {e.stderr}")
            continue
    
    # Combine results
    if results:
        combined_df = pd.concat(results, ignore_index=True)
        return combined_df
    else:
        return pd.DataFrame()


def export_results(n1_results: pd.DataFrame, n2_results: pd.DataFrame, 
                  n3_results: pd.DataFrame, n3_no_switch_results: pd.DataFrame,
                  output_dir: str):
    """Export all results to Excel and CSV files"""
    print("\n📊 Exporting Results")
    print("="*60)
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Export individual results
    if not n1_results.empty:
        n1_csv = os.path.join(output_dir, 'n1_results.csv')
        n1_results.to_csv(n1_csv, index=False)
        print(f"✅ N=1 results saved: {n1_csv}")
    
    if not n2_results.empty:
        n2_csv = os.path.join(output_dir, 'n2_results.csv')
        n2_results.to_csv(n2_csv, index=False)
        print(f"✅ N=2 results saved: {n2_csv}")
    
    if not n3_results.empty:
        n3_csv = os.path.join(output_dir, 'n3_results.csv')
        n3_results.to_csv(n3_csv, index=False)
        print(f"✅ N=3 results saved: {n3_csv}")
    
    if not n3_no_switch_results.empty:
        n3_no_switch_csv = os.path.join(output_dir, 'n3_no_switch_results.csv')
        n3_no_switch_results.to_csv(n3_no_switch_csv, index=False)
        print(f"✅ N=3 No-Switch results saved: {n3_no_switch_csv}")
    
    # Export consolidated CSV
    all_results = []
    if not n1_results.empty:
        all_results.append(n1_results)
    if not n2_results.empty:
        all_results.append(n2_results)
    if not n3_results.empty:
        all_results.append(n3_results)
    if not n3_no_switch_results.empty:
        all_results.append(n3_no_switch_results)
    
    if all_results:
        consolidated_df = pd.concat(all_results, ignore_index=True)
        consolidated_csv = os.path.join(output_dir, 'benchmark_consolidated.csv')
        consolidated_df.to_csv(consolidated_csv, index=False)
        print(f"✅ Consolidated results saved: {consolidated_csv}")
        
        # Export Excel
        excel_path = os.path.join(output_dir, 'benchmark_results.xlsx')
        with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
            if not n1_results.empty:
                n1_results.to_excel(writer, sheet_name='N1_Results', index=False)
            if not n2_results.empty:
                n2_results.to_excel(writer, sheet_name='N2_Results', index=False)
            if not n3_results.empty:
                n3_results.to_excel(writer, sheet_name='N3_Results', index=False)
            if not n3_no_switch_results.empty:
                n3_no_switch_results.to_excel(writer, sheet_name='N3_NoSwitch_Results', index=False)
            consolidated_df.to_excel(writer, sheet_name='All_Results', index=False)
        
        print(f"✅ Excel file saved: {excel_path}")
    
    # Print summary
    print(f"\n📈 Results Summary:")
    print(f"  N=1 (single) results: {len(n1_results)}")
    print(f"  N=2 (switching) results: {len(n2_results)}")
    print(f"  N=3 (switching) results: {len(n3_results)}")
    print(f"  N=3 (no-switch) results: {len(n3_no_switch_results)}")
    print(f"  Total results: {len(consolidated_df) if all_results else 0}")


def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(description='YOLO Model Inference Benchmark Controller')
    parser.add_argument('--versions', nargs='+', default=['yolov5', 'yolo11'], 
                       help='YOLO versions to test')
    parser.add_argument('--sizes', nargs='+', default=['n', 's', 'm'], 
                       help='Model sizes to test')
    parser.add_argument('--img-sizes', nargs='+', type=int, default=[224, 512], 
                       help='Image sizes to test')
    parser.add_argument('--test-img', required=True, 
                       help='Path to test image')
    parser.add_argument('--output-dir', default='./test_results', 
                       help='Output directory for results')
    parser.add_argument('--iterations', type=int, default=10, 
                       help='Number of measurement iterations')
    parser.add_argument('--warmup-iterations', type=int, default=1, 
                       help='Number of warmup iterations')
    parser.add_argument('--test-types', nargs='+', choices=['n1', 'n2', 'n3', 'n3-no-switch'], 
                       default=['n1', 'n2', 'n3', 'n3-no-switch'], 
                       help='Types of tests to run')
    
    args = parser.parse_args()
    
    print("🚀 Starting YOLO Benchmark Controller")
    print(f"Versions: {args.versions}")
    print(f"Sizes: {args.sizes}")
    print(f"Image sizes: {args.img_sizes}")
    print(f"Test image: {args.test_img}")
    print(f"Output directory: {args.output_dir}")
    print(f"Measure iterations: {args.iterations}")
    print(f"Warmup iterations: {args.warmup_iterations}")
    print(f"Test types: {args.test_types}")
    
    # Initialize results
    n1_results = pd.DataFrame()
    n2_results = pd.DataFrame()
    n3_results = pd.DataFrame()
    n3_no_switch_results = pd.DataFrame()
    
    try:
        # Run tests based on selected types
        if 'n1' in args.test_types:
            n1_results = run_n1_tests(
                versions=args.versions,
                sizes=args.sizes,
                img_sizes=args.img_sizes,
                test_img_path=args.test_img,
                output_dir=args.output_dir,
                iterations=args.iterations,
                warmup_iterations=args.warmup_iterations
            )
        
        if 'n2' in args.test_types:
            n2_results = run_n2_tests(
                versions=args.versions,
                sizes=args.sizes,
                img_sizes=args.img_sizes,
                test_img_path=args.test_img,
                output_dir=args.output_dir,
                iterations=args.iterations,
                warmup_iterations=args.warmup_iterations
            )
        
        if 'n3' in args.test_types:
            n3_results = run_n3_tests(
                versions=args.versions,
                sizes=args.sizes,
                img_sizes=args.img_sizes,
                test_img_path=args.test_img,
                output_dir=args.output_dir,
                iterations=args.iterations,
                warmup_iterations=args.warmup_iterations
            )
        
        if 'n3-no-switch' in args.test_types:
            n3_no_switch_results = run_n3_no_switch_tests(
                versions=args.versions,
                sizes=args.sizes,
                img_sizes=args.img_sizes,
                test_img_path=args.test_img,
                output_dir=args.output_dir,
                iterations=args.iterations,
                warmup_iterations=args.warmup_iterations
            )
        
        # Export all results
        export_results(n1_results, n2_results, n3_results, n3_no_switch_results, args.output_dir)
        
        print(f"\n🎉 Benchmark completed!")
        
    except Exception as e:
        print(f"❌ Error during benchmark: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
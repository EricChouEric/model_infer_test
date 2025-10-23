#!/usr/bin/env python3
"""
Test script for n=1 model inference benchmarking
Tests single model inference performance on Hailo NPU
"""

import sys
import os
import gc
import time
import argparse
from typing import Dict, Any, List, Tuple, Callable
from datetime import datetime

import cv2
import pandas as pd
import numpy as np

sys.path.insert(0, "./nxva")

from nxva.yolo.yolo import YOLO, YOLOOptions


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


def build_yolo_options(version: str, size: str, img_size: int) -> YOLOOptions:
    """Build YOLOOptions for a specific model configuration"""
    model_name = f"{version}{size}_{img_size}"
    script_dir = os.path.dirname(os.path.abspath(__file__))
    weights_dir = os.path.join(script_dir, "src", "weights", model_name)
    weights_path = os.path.join(weights_dir, f"{model_name}.hef")

    print(f"  🔍 Script dir: {script_dir}")
    print(f"  🔍 Weights path: {weights_path}")

    if os.path.exists(weights_dir):
        print(f"  📂 {weights_dir}:")
        for f in os.listdir(weights_dir):
            p = os.path.join(weights_dir, f)
            print(f"     - {f} ({os.path.getsize(p) if os.path.isfile(p) else 'DIR'} bytes)")

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"HEF not found: {weights_path}")

    stat = os.stat(weights_path)
    print(f"  📄 {weights_path}: {stat.st_size} bytes, mode {oct(stat.st_mode)}, "
          f"modified {time.ctime(stat.st_mtime)}")

    if not os.access(weights_path, os.R_OK):
        raise PermissionError(f"HEF not readable: {weights_path}")
    if stat.st_size == 0:
        raise ValueError(f"HEF empty: {weights_path}")

    with open(weights_path, 'rb') as f:
        if not f.read(16):
            raise ValueError(f"HEF read failed: {weights_path}")
    print(f"  ✅ HEF verified: {weights_path}")

    model_heads = [6] if version == 'yolo11' else [3]
    return YOLOOptions(
        version=version,
        task='detect',
        weights=weights_path,
        size=img_size,
        device='NPU:0',
        model_heads=model_heads,
        conf=0.55,
        iou=0.25,
        nc=80,
        agnostic=False,
        classes=None,
        class_names=get_coco_class_names(),
        fp16=False
    )


def build_yolo(version: str, size: str, img_size: int) -> YOLO:
    """Build YOLO model from options"""
    try:
        # Build options
        options = build_yolo_options(version, size, img_size)
        
        # Create model
        print(f"  🔧 Creating YOLO model for {version}{size}_{img_size}...")
        print('  🚀 Calling YOLO(config=options)...')
        model = YOLO(config=options)
        print('  ✅ YOLO model created successfully')
        return model
    except Exception as e:
        print(f"  ❌ YOLO creation failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def warmup(run_fn: Callable, iterations: int = 1):
    """Run warmup iterations"""
    for _ in range(iterations):
        run_fn()


def measure(run_fn: Callable, times: int = 10) -> Tuple[float, float]:
    """Measure execution time and calculate FPS"""
    times = times or 10
    
    # Warmup
    warmup(run_fn, 1)
    
    # Measure
    start_time = time.time()
    for _ in range(times):
        run_fn()
    end_time = time.time()
    
    elapsed_s = end_time - start_time
    fps = times / elapsed_s
    
    return fps, elapsed_s


def print_progress(n: int, idx: int, total: int, combo_str: str):
    """Print progress information"""
    print(f"[n={n}] {idx}/{total} {combo_str} ...")


def cooldown_if_needed(finished_count: int):
    """Apply cooldown after every 5 completed tests"""
    if finished_count % 5 == 0:
        print("  🧊 Cooling down...")
        time.sleep(2)


def run_n1_test(version: str, size: str, img_size: int, 
                test_img_path: str, output_dir: str, measure_iterations: int = 10, 
                warmup_iterations: int = 1):
    """Run single n=1 test (single model inference)"""
    print(f"STARTING N=1 TEST: {version}{size}_{img_size}")
    print("="*60)
    
    # Load test image
    if not os.path.exists(test_img_path):
        raise FileNotFoundError(f"Test image not found: {test_img_path}")
    
    test_img = cv2.imread(test_img_path)
    if test_img is None:
        raise ValueError(f"Failed to load test image: {test_img_path}")
    
    print(f"  📸 Test image loaded: {test_img.shape}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # Build model
        model = build_yolo(version, size, img_size)
        if model is None:
            print(f"  ❌ Failed to build model: {version}{size}_{img_size}")
            return None
        
        # Define inference function
        def run_inference():
            results = model([test_img])
            return results
        
        # Warmup
        print(f"  🔥 Warmup ({warmup_iterations} iterations)...")
        warmup(run_inference, warmup_iterations)
        
        # Measure performance
        print(f"  ⏱️  Measuring ({measure_iterations} iterations)...")
        fps, elapsed_s = measure(run_inference, measure_iterations)
        
        # Store results
        result = {
            'test_type': 'n1_single',
            'n': 1,
            'model_version': version,
            'model_size': size,
            'model_img_size': img_size,
            'fps': fps,
            'elapsed_s': elapsed_s,
            'iterations': measure_iterations,
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"  ✅ FPS: {fps:.2f}, Time: {elapsed_s:.4f}s")
        
        # Cleanup
        del model
        gc.collect()
        
        return result
        
    except Exception as e:
        print(f"  ❌ Error: {str(e)}")
        return None


def main():
    """Main function with argument parsing"""
    parser = argparse.ArgumentParser(description='N=1 Model Inference Benchmark')
    parser.add_argument('--version', required=True, 
                       help='YOLO version to test (e.g., yolov5, yolo11)')
    parser.add_argument('--size', required=True, 
                       help='Model size to test (e.g., n, s, m)')
    parser.add_argument('--img-size', type=int, required=True, 
                       help='Image size to test (e.g., 224, 512)')
    parser.add_argument('--test-img', required=True, 
                       help='Path to test image')
    parser.add_argument('--output-dir', default='./test_results', 
                       help='Output directory for results')
    parser.add_argument('--iterations', type=int, default=10, 
                       help='Number of measurement iterations')
    parser.add_argument('--warmup-iterations', type=int, default=1, 
                       help='Number of warmup iterations')
    parser.add_argument('--output-file', 
                       help='Output file path for results (CSV format)')
    
    args = parser.parse_args()
    
    print("🚀 Starting N=1 Single Test")
    print(f"Version: {args.version}")
    print(f"Size: {args.size}")
    print(f"Image size: {args.img_size}")
    print(f"Test image: {args.test_img}")
    print(f"Output directory: {args.output_dir}")
    print(f"Measure iterations: {args.iterations}")
    print(f"Warmup iterations: {args.warmup_iterations}")
    
    try:
        result = run_n1_test(
            version=args.version,
            size=args.size,
            img_size=args.img_size,
            test_img_path=args.test_img,
            output_dir=args.output_dir,
            measure_iterations=args.iterations,
            warmup_iterations=args.warmup_iterations
        )
        
        if result is not None:
            print(f"\n🎉 N=1 Test completed successfully!")
            print(f"FPS: {result['fps']:.2f}")
            print(f"Time: {result['elapsed_s']:.4f}s")
            
            # Save result to file if specified
            if args.output_file:
                df = pd.DataFrame([result])
                df.to_csv(args.output_file, index=False)
                print(f"✅ Results saved to: {args.output_file}")
        else:
            print(f"\n❌ N=1 Test failed!")
            sys.exit(1)
        
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""
Test script for n=3 model inference benchmarking
Tests three models with switching on Hailo NPU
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

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(f"HEF not found: {weights_path}")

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
        options = build_yolo_options(version, size, img_size)
        model = YOLO(config=options)
        return model
    except Exception as e:
        print(f"  ❌ YOLO creation failed: {e}")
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


def run_n3_test(v1: str, s1: str, img1: int, v2: str, s2: str, img2: int, 
                v3: str, s3: str, img3: int, test_img_path: str, output_dir: str, 
                measure_iterations: int = 10, warmup_iterations: int = 1):
    """Run single n=3 test (three models with switching)"""
    print(f"STARTING N=3 TEST: {v1}{s1}_{img1} + {v2}{s2}_{img2} + {v3}{s3}_{img3}")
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
        # Check if weight files exist
        weights1 = f"./src/weights/{v1}{s1}_{img1}/{v1}{s1}_{img1}.hef"
        weights2 = f"./src/weights/{v2}{s2}_{img2}/{v2}{s2}_{img2}.hef"
        weights3 = f"./src/weights/{v3}{s3}_{img3}/{v3}{s3}_{img3}.hef"
        
        if not all(os.path.exists(w) for w in [weights1, weights2, weights3]):
            print(f"  ⚠️  Skipping: One or more weight files not found")
            return None
        
        # Build models
        model1 = build_yolo(v1, s1, img1)
        model2 = build_yolo(v2, s2, img2)
        model3 = build_yolo(v3, s3, img3)
        
        if any(m is None for m in [model1, model2, model3]):
            print(f"  ❌ Failed to build one or more models")
            return None
        
        # Define inference function with model switching
        def run_inference():
            results1 = model1([test_img])
            results2 = model2([test_img])
            results3 = model3([test_img])
            return results1, results2, results3
        
        # Warmup
        print(f"  🔥 Warmup ({warmup_iterations} iterations)...")
        warmup(run_inference, warmup_iterations)
        
        # Measure performance
        print(f"  ⏱️  Measuring ({measure_iterations} iterations)...")
        fps, elapsed_s = measure(run_inference, measure_iterations)
        
        # Store results
        result = {
            'test_type': 'n3_switching',
            'n': 3,
            'model1_version': v1,
            'model1_size': s1,
            'model1_img_size': img1,
            'model2_version': v2,
            'model2_size': s2,
            'model2_img_size': img2,
            'model3_version': v3,
            'model3_size': s3,
            'model3_img_size': img3,
            'fps': fps,
            'elapsed_s': elapsed_s,
            'iterations': measure_iterations,
            'timestamp': datetime.now().isoformat()
        }
        
        print(f"  ✅ FPS: {fps:.2f}, Time: {elapsed_s:.4f}s")
        
        # Cleanup
        del model1, model2, model3
        gc.collect()
        
        return result
        
    except Exception as e:
        print(f"  ❌ Error: {str(e)}")
        return None


def run_n3_no_switch_test(version: str, size: str, img_size: int,
                          test_img_path: str, output_dir: str, 
                          measure_iterations: int = 10, warmup_iterations: int = 1):
    """Run single n=3 no-switch test (same model inference 3 times)"""
    print(f"STARTING N=3 NO-SWITCH TEST: {version}{size}_{img_size} (3x)")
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
        
        # Define inference function (same model inference 3 times)
        def run_inference():
            results1 = model([test_img])
            results2 = model([test_img])
            results3 = model([test_img])
            return results1, results2, results3
        
        # Warmup
        print(f"  🔥 Warmup ({warmup_iterations} iterations)...")
        warmup(run_inference, warmup_iterations)
        
        # Measure performance
        print(f"  ⏱️  Measuring ({measure_iterations} iterations)...")
        fps, elapsed_s = measure(run_inference, measure_iterations)
        
        # Store results
        result = {
            'test_type': 'n3_no_switch',
            'n': 3,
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
    parser = argparse.ArgumentParser(description='N=3 Model Inference Benchmark')
    parser.add_argument('--test-type', choices=['switching', 'no-switch'], required=True,
                       help='Type of n=3 test to run')
    
    # For switching test
    parser.add_argument('--v1', help='First model version (for switching test)')
    parser.add_argument('--s1', help='First model size (for switching test)')
    parser.add_argument('--img1', type=int, help='First model image size (for switching test)')
    parser.add_argument('--v2', help='Second model version (for switching test)')
    parser.add_argument('--s2', help='Second model size (for switching test)')
    parser.add_argument('--img2', type=int, help='Second model image size (for switching test)')
    parser.add_argument('--v3', help='Third model version (for switching test)')
    parser.add_argument('--s3', help='Third model size (for switching test)')
    parser.add_argument('--img3', type=int, help='Third model image size (for switching test)')
    
    # For no-switch test
    parser.add_argument('--version', help='Model version (for no-switch test)')
    parser.add_argument('--size', help='Model size (for no-switch test)')
    parser.add_argument('--img-size', type=int, help='Model image size (for no-switch test)')
    
    # Common arguments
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
    
    print("🚀 Starting N=3 Test")
    print(f"Test type: {args.test_type}")
    print(f"Test image: {args.test_img}")
    print(f"Output directory: {args.output_dir}")
    print(f"Measure iterations: {args.iterations}")
    print(f"Warmup iterations: {args.warmup_iterations}")
    
    try:
        if args.test_type == 'switching':
            # Validate switching test arguments
            required_args = ['v1', 's1', 'img1', 'v2', 's2', 'img2', 'v3', 's3', 'img3']
            missing_args = [arg for arg in required_args if not getattr(args, arg)]
            if missing_args:
                print(f"❌ Missing required arguments for switching test: {missing_args}")
                sys.exit(1)
            
            print(f"Model 1: {args.v1}{args.s1}_{args.img1}")
            print(f"Model 2: {args.v2}{args.s2}_{args.img2}")
            print(f"Model 3: {args.v3}{args.s3}_{args.img3}")
            
            result = run_n3_test(
                v1=args.v1, s1=args.s1, img1=args.img1,
                v2=args.v2, s2=args.s2, img2=args.img2,
                v3=args.v3, s3=args.s3, img3=args.img3,
                test_img_path=args.test_img,
                output_dir=args.output_dir,
                measure_iterations=args.iterations,
                warmup_iterations=args.warmup_iterations
            )
            
        elif args.test_type == 'no-switch':
            # Validate no-switch test arguments
            required_args = ['version', 'size', 'img_size']
            missing_args = [arg for arg in required_args if not getattr(args, arg)]
            if missing_args:
                print(f"❌ Missing required arguments for no-switch test: {missing_args}")
                sys.exit(1)
            
            print(f"Model: {args.version}{args.size}_{args.img_size} (3x)")
            
            result = run_n3_no_switch_test(
                version=args.version,
                size=args.size,
                img_size=args.img_size,
                test_img_path=args.test_img,
                output_dir=args.output_dir,
                measure_iterations=args.iterations,
                warmup_iterations=args.warmup_iterations
            )
        
        if result is not None:
            print(f"\n🎉 N=3 Test completed successfully!")
            print(f"FPS: {result['fps']:.2f}")
            print(f"Time: {result['elapsed_s']:.4f}s")
            
            # Save result to file if specified
            if args.output_file:
                df = pd.DataFrame([result])
                df.to_csv(args.output_file, index=False)
                print(f"✅ Results saved to: {args.output_file}")
        else:
            print(f"\n❌ N=3 Test failed!")
            sys.exit(1)
        
    except Exception as e:
        print(f"❌ Error during test: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()

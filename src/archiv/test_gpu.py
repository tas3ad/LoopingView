#!/usr/bin/env python3
"""
GPU Test Script - Verify TensorFlow GPU Usage
"""

import tensorflow as tf
import time

def test_gpu():
    print("=" * 60)
    print("GPU TEST")
    print("=" * 60)
    
    # 1. Check TensorFlow version
    print(f"\nTensorFlow version: {tf.__version__}")
    
    # 2. List physical devices
    print("\n--- Physical Devices ---")
    cpus = tf.config.list_physical_devices('CPU')
    gpus = tf.config.list_physical_devices('GPU')
    
    print(f"CPUs found: {len(cpus)}")
    for cpu in cpus:
        print(f"  - {cpu}")
    
    print(f"GPUs found: {len(gpus)}")
    for gpu in gpus:
        print(f"  - {gpu}")
    
    if not gpus:
        print("\n[WARNING] No GPU detected! TensorFlow will use CPU.")
        print("Check your CUDA/cuDNN installation.")
        return
    
    # 3. Enable memory growth
    print("\n--- Configuring GPU ---")
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print("Memory growth enabled")
    except RuntimeError as e:
        print(f"Error: {e}")
    
    # 4. Check GPU details
    print("\n--- GPU Details ---")
    try:
        from tensorflow.python.client import device_lib
        devices = device_lib.list_local_devices()
        for device in devices:
            if device.device_type == 'GPU':
                print(f"Name: {device.name}")
                print(f"Memory: {device.memory_limit / 1024**3:.2f} GB")
                desc = device.physical_device_desc
                print(f"Description: {desc}")
    except Exception as e:
        print(f"Could not get GPU details: {e}")
    
    # 5. Run sustained GPU stress test (30+ seconds)
    print("\n--- Sustained GPU Stress Test (30+ seconds) ---")
    print("Running continuous matrix operations on GPU...")
    
    # Configuration
    size = 8000  # Large matrices for heavy GPU load
    test_duration = 30  # Minimum seconds to run
    
    with tf.device('/GPU:0'):
        # Warm-up
        print("Warming up GPU...")
        a = tf.random.normal([1000, 1000])
        b = tf.random.normal([1000, 1000])
        _ = tf.matmul(a, b).numpy()
        
        # Sustained stress test
        print(f"\nStarting {test_duration}+ second GPU stress test...")
        print("Monitor GPU usage with: nvidia-smi -l 1")
        print("-" * 50)
        
        start_time = time.time()
        iteration = 0
        total_ops = 0
        
        while (time.time() - start_time) < test_duration:
            iteration += 1
            
            # Create large random matrices each iteration
            a = tf.random.normal([size, size])
            b = tf.random.normal([size, size])
            
            # Multiple operations to keep GPU busy
            c = tf.matmul(a, b)
            d = tf.matmul(c, tf.transpose(b))
            e = tf.nn.relu(d)
            f = tf.reduce_sum(e)
            
            # Force computation to complete
            result = f.numpy()
            total_ops += 4  # 4 ops per iteration
            
            elapsed = time.time() - start_time
            print(f"\rIteration {iteration} | Elapsed: {elapsed:.1f}s | Ops: {total_ops}", end="", flush=True)
        
        total_time = time.time() - start_time
        
    print(f"\n\n{'='*50}")
    print(f"GPU Stress Test Complete!")
    print(f"Duration: {total_time:.2f} seconds")
    print(f"Iterations: {iteration}")
    print(f"Total operations: {total_ops}")
    print(f"Ops/second: {total_ops/total_time:.2f}")
    print(f"{'='*50}")
    
    # Quick CPU comparison for reference
    print("\nRunning quick CPU comparison...")
    with tf.device('/CPU:0'):
        a = tf.random.normal([2000, 2000])
        b = tf.random.normal([2000, 2000])
        
        start = time.time()
        c = tf.matmul(a, b)
        _ = c.numpy()
        cpu_time = time.time() - start
    
    # GPU single op time for comparison
    with tf.device('/GPU:0'):
        a = tf.random.normal([2000, 2000])
        b = tf.random.normal([2000, 2000])
        
        start = time.time()
        c = tf.matmul(a, b)
        _ = c.numpy()
        gpu_time = time.time() - start
    
    speedup = cpu_time / gpu_time if gpu_time > 0 else float('inf')
    print(f"GPU Speedup: {speedup:.2f}x faster than CPU (2000x2000 matrix)")
    
    # 6. Verify GPU is actually being used
    print("\n--- Placement Verification ---")
    with tf.device('/GPU:0'):
        x = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        print(f"Tensor device: {x.device}")
    
    print("\n" + "=" * 60)
    print("GPU TEST COMPLETE")
    print("=" * 60)
    
    if speedup > 1.5:
        print("\n✓ GPU is working correctly!")
    else:
        print("\n⚠ GPU speedup is low. Check your setup.")


if __name__ == "__main__":
    test_gpu()

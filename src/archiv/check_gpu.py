#!/usr/bin/env python3
"""Quick GPU diagnostic script for TensorFlow."""

import sys

print("=" * 60)
print("GPU DIAGNOSTIC FOR TENSORFLOW")
print("=" * 60)

try:
    import tensorflow as tf
    print(f"\n✓ TensorFlow version: {tf.__version__}")
except ImportError as e:
    print(f"\n✗ TensorFlow not installed: {e}")
    sys.exit(1)

# Check if CUDA is built into TensorFlow
print(f"\n✓ TensorFlow built with CUDA: {tf.test.is_built_with_cuda()}")

# List physical devices
print("\n--- Physical Devices ---")
all_devices = tf.config.list_physical_devices()
for device in all_devices:
    print(f"  {device.device_type}: {device.name}")

# Specifically check for GPU
gpus = tf.config.list_physical_devices('GPU')
print(f"\n--- GPU Detection ---")
if gpus:
    print(f"✓ Found {len(gpus)} GPU(s):")
    for gpu in gpus:
        print(f"  - {gpu.name}")
    
    # Try to get GPU details
    try:
        for gpu in gpus:
            details = tf.config.experimental.get_device_details(gpu)
            if details:
                print(f"    Details: {details}")
    except Exception as e:
        print(f"  (Could not get GPU details: {e})")
else:
    print("✗ No GPU detected by TensorFlow")
    print("\nPossible reasons:")
    print("  1. CUDA/cuDNN not installed in WSL")
    print("  2. NVIDIA drivers not configured for WSL")
    print("  3. TensorFlow GPU package not installed")
    print("\nTo fix, try:")
    print("  pip install tensorflow[and-cuda]")
    print("  OR follow: https://www.tensorflow.org/install/pip")

# Test GPU computation
print("\n--- GPU Computation Test ---")
try:
    with tf.device('/GPU:0'):
        a = tf.constant([[1.0, 2.0], [3.0, 4.0]])
        b = tf.constant([[1.0, 1.0], [1.0, 1.0]])
        c = tf.matmul(a, b)
        print(f"✓ GPU computation successful!")
        print(f"  Result: {c.numpy()}")
except RuntimeError as e:
    print(f"✗ GPU computation failed: {e}")
except Exception as e:
    print(f"✗ Error: {e}")

print("\n" + "=" * 60)
print("RECOMMENDATION:")
if gpus:
    print("  Your GPU is ready! Use --times_to_interpolate 4 or 5")
else:
    print("  Running on CPU. Use --times_to_interpolate 2 or 3")
print("=" * 60)

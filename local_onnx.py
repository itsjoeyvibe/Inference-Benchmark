import time
import os
import sys
import torch
import numpy as np
import onnxruntime as ort
from ultralytics import YOLO

# ==========================================
# 1. Model Preparation (Export)
# ==========================================
model_path = 'yolov8n.onnx'

if not os.path.exists(model_path):
    print(f"⚠️ [System] ONNX model not found. Initiating export from PyTorch model...")
    try:
        # Load the Pytorch model
        pt_model = YOLO('yolov8n.pt')

        # Attempt to export
        pt_model.export(format='onnx', dynamic=True, simplify=False, opset=17)
        print(f"✅ [Success] Export complete! {model_path} saved.")
    except Exception as e:
        print(f"❌ [Warning] Export process raised an exception: {e}")

if not os.path.exists(model_path):
    print("❌ [Fatal] Failed to locate or create yolov8n.onnx.")
    print("Please try running: 'yolo export model=yolov8n.pt format=onnx'")
    sys.exit()

# ==========================================
# 2. Load GPU engine
# ==========================================
print(f"\n🔧 Detected Hardware Accelerators: {ort.get_available_providers()}")

providers = []
# 1st: CUDA (RTX 4060) (my GPU)
if 'CUDAExecutionProvider' in ort.get_available_providers():
    providers.append(('CUDAExecutionProvider', {
        'device_id': 0,
        'arena_extend_strategy': 'kNextPowerOfTwo',
        'gpu_mem_limit': 4 * 1024 * 1024 * 1024, # Limit VRAM usage to 4GB
        'cudnn_conv_algo_search': 'EXHAUSTIVE',
        'do_copy_in_default_stream': True,
    }))
# 2nd: CPU
providers.append('CPUExecutionProvider')

print(f"🚀 [Init] Initializing Inference Session with providers: {providers}")

try:
    # Create ONNX Runtime session
    session = ort.InferenceSession(model_path, providers=providers)
    input_name = session.get_inputs()[0].name
except Exception as e:
    print(f"❌ Failed to loading engine: {e}")
    sys.exit()

# ==========================================
# 3. Benchmarking (Latency Measurement)
# ==========================================
# Generate Dummy Data
# Shape: [Batch, Channel, Height, Width] -> 1x3x640x640
dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)

print("\n🔥🔥 Warming up the GPU...")
for _ in range(10):
    session.run(None, {input_name: dummy_input})

print("⏱️ Starting measurement (100 iterations average)...")
start_time = time.time()
for _ in range(100):
    session.run(None, {input_name: dummy_input})
end_time = time.time()

avg_time = (end_time - start_time) / 100 * 1000

print(f"\n=======================================")
print(f"   💻 Model: {model_path}")
print(f"   🚀 Active Provider: {session.get_providers()[0]}")
print(f"   ⚡ Avg Inference Latency: {avg_time:.2f} ms")
print(f"=======================================")
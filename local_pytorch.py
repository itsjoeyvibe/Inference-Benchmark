from ultralytics import YOLO
import time
import torch

# ==========================================
# 1. Device Check (PyTorch)
# ==========================================
if torch.cuda.is_available():
    device = 0 
    device_name = torch.cuda.get_device_name(0)
    device_type = "cuda"
    print(f"\n🔧 [System] Detected GPU: {device_name}")
else:
    device = 'cpu'
    device_name = "CPU"
    device_type = "cpu"
    print("\n⚠️ [System] GPU not detected. Using CPU.")

# ==========================================
# 2. Model Load
# ==========================================
print(f"📦 [Init] Loading PyTorch Model (yolov8n.pt) to {device_name}...")
model = YOLO('yolov8n.pt')

# ==========================================
# 3. Benchmarking
# ==========================================
source = 'https://ultralytics.com/images/zidane.jpg'

print(f"\n🔥🔥 [Warm-up] Warming up on {device_type.upper()}...")
for _ in range(10):
    model.predict(source, device=device, verbose=False)

print("⏱️ [Benchmark] Starting measurement (100 iterations)...")
start_time = time.time()

for _ in range(100):
    model.predict(source, device=device, verbose=False)

end_time = time.time()

avg_time = (end_time - start_time) / 100 * 1000

# ==========================================
# 4. Result Report
# ==========================================
print(f"\n=======================================")
print(f"   💻 Framework: PyTorch (Native)")
print(f"   🚀 Active Device: {device_name}")
print(f"   ⚡ Avg Inference Latency: {avg_time:.2f} ms")
print(f"=======================================")
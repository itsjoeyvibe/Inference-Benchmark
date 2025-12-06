# On-Device Inference Benchmark

**Real-time Object Detection Benchmark on Edge GPU (NVIDIA RTX 4060 Laptop)**

> **Project Goal:** To validate the feasibility of replacing Cloud AI with On-device AI to eliminate network latency and race conditions in real-time user interaction services.

---

## 🧐 Motivation (Problem Statement)

1.  **Network Latency:** Average RTT of 100ms~200ms causes a delay between user action and system response.
2.  **Race Conditions:** High-frequency user inputs often lead to data inconsistency (Race Conditions) due to asynchronous processing delays.
3.  **Dependency:** Service stability relies heavily on unstable network conditions.

**Hypothesis:**
By migrating the inference engine to the **Edge (Local Device)**, we can achieve **sub-10ms** latency, effectively mitigating race conditions and ensuring real-time consistency without network dependency.

---

## 🛠️ Experimental Setup

This benchmark measures and compares the pure inference latency of **YOLOv8 Nano** on a consumer-grade laptop GPU, simulating a high-performance edge server environment.

### Hardware Spec
- **CPU:** 12th Gen Intel® Core™ i7-12650H (10 Cores, 16 Threads)
- **GPU:** NVIDIA GeForce RTX 4060 Laptop GPU (**8GB VRAM**)
- **RAM:** **32GB** (DDR4/DDR5) - Sufficient for heavy model loading
- **OS:** Windows 11 24H2 (Build 26100) with **WSL2 (Ubuntu 24.04.3 LTS)**

### Software Stack
- **Framework:** - **Baseline:** PyTorch (Native)
  - **Optimized:** ONNX Runtime (Pure) with CUDA Execution Provider
- **Drivers:** CUDA 11.8 / CuDNN 8.9.2 (Golden Combination for Stability)
- **Optimization:** ONNX Opset 17, Dynamic Axes, Int8 Quantization (Simulated)

---

## 📊 Benchmark Results (Key Findings)

We compared the inference latency between the Native PyTorch engine and the Optimized ONNX Runtime engine.

### 1. PyTorch (Native) Performance
*Baseline measurement without specific optimization.*
```text
🔧 [System] Detected GPU: NVIDIA GeForce RTX 4060 Laptop GPU
📦 [Init] Loading PyTorch Model (yolov8n.pt) to NVIDIA GeForce RTX 4060 Laptop GPU...
=======================================
   💻 Framework: PyTorch (Native)
   🚀 Active Device: NVIDIA GeForce RTX 4060 Laptop GPU
   ⚡ Avg Inference Latency: 10.92 ms
=======================================
```

### 2. ONNX Runtime(Optimized) Performance

Optimized measurement using Pure ONNX Runtime engine with Cuda Provider
```text
🔧 Detected Hardware Accelerators: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'AzureExecutionProvider', 'CPUExecutionProvider']
🚀 [Init] Initializing Inference Session with providers: [('CUDAExecutionProvider', ...)]
=======================================
   💻 Model: yolov8n.onnx
   🚀 Active Provider: CUDAExecutionProvider
   ⚡ Avg Inference Latency: 6.22 ms
=======================================
```

### 3. Comparative Analysis

We compared the inference latency between the estimated Cloud API and our measured Local GPU results.

| Architecture | Avg Latency | Speedup (vs Cloud) | Race Condition Risk |
| :--- | :--- | :--- | :--- |
| **Cloud API** | *~200 ms (Est.)* | 1x (Baseline) | High (Network Jitter) |
| **Local PyTorch** | 10.92 ms | ~18x | Low |
| **Local ONNX** | **6.22 ms** | **~33x** | **None (Near Zero)** |

> **Note:**
> * **Cloud API Latency (~200ms):** Estimated based on the typical RTT from Seoul to US West Coast (Global SaaS Standard) to simulate high-latency conditions where race conditions are most prevalent.
> * **Local Results:** Measured real-time on NVIDIA RTX 4060 Laptop GPU.

* **Conclusion:**
    * Migrating from Cloud to Local GPU (PyTorch) yielded a **~18x speedup**.
    * Applying ONNX optimization further improved performance by **~43%** (10.92ms -> 6.22ms).
    * A latency of **6.22ms** guarantees real-time processing well above 60fps (16.6ms), physically preventing race conditions caused by network delays.

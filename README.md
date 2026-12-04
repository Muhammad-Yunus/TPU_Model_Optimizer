<div align="center">

# TPU Model Optimizer

**Edge-AI YOLO Quantization, ONNX Inspection & TPU-MLIR Deployment Studio for Sophon SG200X Targets**

[![Target Hardware](https://img.shields.io/badge/Sophon-SG2000%20%2F%20SG2002-10B981?style=for-the-badge&logo=espressif&logoColor=white)](https://github.com/sophgo/tpu-mlir)
[![NPU Target](https://img.shields.io/badge/TPU--MLIR-cv181x%20(1.0%20TOPS)-06B6D4?style=for-the-badge)](https://github.com/sophgo/tpu-mlir)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Web%20WASM-3B82F6?style=for-the-badge&logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Frontend](https://img.shields.io/badge/React%2019-TypeScript%20%7C%20Vite-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev/)
[![Tailwind CSS](https://img.shields.io/badge/Tailwind%20CSS-v4-38BDF8?style=for-the-badge&logo=tailwindcss&logoColor=white)](https://tailwindcss.com/)
[![License](https://img.shields.io/badge/License-Apache--2.0-F59E0B?style=for-the-badge)](./LICENSE)

*Inspect real ONNX protobuf graphs & weight-tensor SQNR in the browser, verify FP32 vs INT8 bounding-box detections via ORT-WASM, tune mixed-precision `qtable` overrides, and export ready-to-compile Docker TPU-MLIR + C++/Python TDL-SDK deployment kits for **Milk-V Duo S (512MB)** and **Seeed Studio reCamera (128MB)**.*

</div>

---

## Visual Overview

<p align="center">
  <img src="docs/flow-canvas.png" alt="TPU Model Optimizer — Flow Canvas & Live Telemetry" width="100%" />
</p>

<table>
  <tr>
    <td width="50%" align="center">
      <img src="docs/structure-inspector.png" alt="Model Structure Inspector — 233 Real ONNX Ops" width="100%" />
      <br />
      <sub><b>Model Structure Inspector</b> — Real parsed ONNX NodeProto DAG (233 ops) vs target <code>cv181x</code> compile plan preview</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/qtable-matrix.png" alt="Mixed-Precision QTable Matrix" width="100%" />
      <br />
      <sub><b>Mixed-Precision QTable Matrix</b> — Per-layer cosine similarity, weight SQNR (dB) &amp; two-way editable <code>qtable</code></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" align="center">
      <img src="docs/hardware-runner.png" alt="Hardware Runner — Live ORT-WASM Inference" width="100%" />
      <br />
      <sub><b>Hardware Runner</b> — Live browser <code>onnxruntime-web</code> WASM FP32 vs INT8 detections &amp; SG200X latency breakdown</sub>
    </td>
    <td width="50%" align="center">
      <img src="docs/code-export.png" alt="Code Export — C++ TDL-SDK & TPU-MLIR Kit" width="100%" />
      <br />
      <sub><b>Code Export &amp; TPU-MLIR Kit</b> — Cross-compile C++ TDL-SDK / Python <code>pymlir</code> boilerplate &amp; Docker <code>compile_tpumlir.sh</code></sub>
    </td>
  </tr>
</table>

---

## Key Capabilities

- **Zero-Server ONNX Protobuf Inspection (`src/engine/onnxParser.ts`):** Directly decodes uploaded or remote `.onnx` binaries in the browser—extracting opset versions, every `NodeProto` (`inputs`, `outputs`, `opType`, weight tensor shapes), and computing real mathematical INT8 `scale`, `zeroPoint`, `SQNR (dB)`, and cosine similarity from `Float32`/`Float16` initializers.
- **Browser YOLO Inference Verification (`src/engine/yoloInference.ts`):** Runs real `onnxruntime-web` WASM inference (single-threaded non-proxy) on uploaded calibration/test images with Ultralytics letterboxing & NMS, rendering side-by-side **FP32 vs INT8 Bounding-Box Diff**.
- **Two-Way Mixed-Precision QTable Matrix:** Auto-promotes sensitive `< 20 dB` SQNR detection-head layers to `BF16`, syncs live text edits back to the matrix, and validates SRAM/ION memory ceilings for **Milk-V Duo S (512MB)** and **Seeed reCamera (128MB)**.
- **Executable TPU-MLIR + TDL-SDK Bundle Export:** Packages `compile_tpumlir.sh` (`model_transform.py`, `run_calibration.py`, `model_deploy.py`), `qtable_<soc>.txt`, `RUN_WITH_DOCKER.txt`, and C++ (`cvi_tdl`) / Python (`tpu_runtime`) edge runner code into a single `.zip`.
- **Context-Aware AI Design Assistant:** Backed by Gemini (`POST /api/assistant`) with live SQNR, SRAM/ION, and mAP context plus one-click actionable optimizations (`PROMOTE_LOW_SQNR_BF16`, `SET_INPUT_320`, `SWITCH_DUO_S`, etc.).

---

## Project Structure

```text
.
├── docs/                              # Documentation screenshots referenced by README
│   ├── flow-canvas.png
│   ├── structure-inspector.png
│   ├── qtable-matrix.png
│   ├── hardware-runner.png
│   └── code-export.png
├── public/
│   └── ort/                           # Self-hosted ONNX Runtime Web WASM & MJS workers
├── scripts/
│   └── setup_wsl.sh                   # One-command WSL2 installer (Node, Docker, TPU-MLIR, Duo SDK)
├── src/
│   ├── components/
│   │   ├── views/
│   │   │   ├── FlowCanvasView.tsx     # Interactive DAG pipeline, ONNX/remote loader & gate
│   │   │   ├── ModelInspectorView.tsx # Real ONNX node browser + compile plan preview
│   │   │   ├── MixedPrecisionView.tsx # Per-layer SQNR matrix & editable qtable
│   │   │   ├── HardwareRunnerView.tsx # ORT-WASM live detection feed & latency monitor
│   │   │   └── CodeExportView.tsx     # C++/Python TDL-SDK & TPU-MLIR bundle customizer
│   │   ├── ActivityRail.tsx
│   │   ├── BoardSpecsModal.tsx
│   │   ├── BottomDrawer.tsx           # BBox Diff (ORT-WASM), SQNR sensitivity bars & CLI log
│   │   ├── LeftSidebar.tsx            # Board selector, TPU-MLIR params, MQTT/UART config
│   │   ├── RightDock.tsx              # Telemetry sparkline, SRAM arena & AI Assistant
│   │   └── TopBar.tsx                 # Target SoC pill, TCP SSH probe & Kit export trigger
│   ├── engine/
│   │   ├── onnxParser.ts              # Pure TypeScript ONNX protobuf parser & weight SQNR math
│   │   ├── yoloInference.ts           # onnxruntime-web WASM letterbox + YOLO NMS engine
│   │   └── mlirSimulation.ts          # SG200X telemetry model, qtable & SDK/Docker generators
│   ├── types/optimizer.ts
│   ├── App.tsx
│   └── index.css
├── server.ts                          # Express + Vite server (/api/assistant, /api/ssh/probe,
│                                      # /api/onnx/kalray-yolov8n, /api/toolchain/status, /ort)
├── metadata.json
├── package.json
└── vite.config.ts
```

---

## App System Architecture

```text
+-----------------------------------------------------------------------------------+
|                        Browser Client (React 19 + TypeScript)                     |
|                                                                                   |
|  [Flow Canvas / Views] ---> [onnxParser.ts]   : Protobuf parse, weight SQNR/scale |
|         |               --> [yoloInference.ts]: ORT-WASM FP32 vs INT8 bbox diff   |
|         |               --> [mlirSimulation.ts]: SG200X RAM/ION/FPS & SDK kit     |
|         v                                                                         |
|      JSZip Export (compile_tpumlir.sh + qtable + C++/Python sdk_app/*.zip)        |
+-----------------------------------------+-----------------------------------------+
                                          | HTTP (/api/* & /ort/*)
+-----------------------------------------v-----------------------------------------+
|                       Express + Vite Server (server.ts :3000)                     |
|                                                                                   |
|  * /ort/*                   -> Serves ORT-WASM .mjs/.wasm cleanly (bypass ?import) |
|  * /api/onnx/kalray-yolov8n -> Proxies HuggingFace Kalray/yolov8n.onnx            |
|  * /api/ssh/probe           -> Real TCP socket latency probe to board IP:22       |
|  * /api/toolchain/status    -> Detects host model_transform.py, docker, ssh, scp  |
|  * /api/assistant           -> Gemini API design optimization advisor             |
+-----------------------------------------+-----------------------------------------+
                                          | Exported TPU-MLIR Kit (.zip)
+-----------------------------------------v-----------------------------------------+
|                 Local Linux / WSL2 Host + Sophon SG200X Hardware                  |
|                                                                                   |
|  [Docker: sophgo/tpuc_dev] compile_tpumlir.sh -> .cvimodel (cv181x INT8/BF16)     |
|           |                                                                       |
|           +--> scp + ssh (192.168.42.1) --> Milk-V Duo S (SG2000) / reCamera      |
+-----------------------------------------------------------------------------------+
```

---

## Tech Stack

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **Frontend UI** | React 19, TypeScript, Vite 8, Tailwind CSS v4, Lucide Icons | 4-zone dark engineering IDE layout & interactive DAG |
| **In-Browser ML** | `onnxruntime-web` (WASM EP), Custom Protobuf Wire Parser | Real ONNX graph inspection, weight SQNR math & YOLO inference |
| **Packaging** | `jszip` | Client-side bundling of TPU-MLIR scripts, `qtable` & SDK code |
| **Backend Server** | Node.js, Express, `tsx`, `@google/genai` | Asset routing, remote ONNX proxy, TCP SSH probe & AI Assistant |
| **Edge Toolchain** | Sophon TPU-MLIR (`sophgo/tpuc_dev`), C++ `cvi_tdl` / Python `tpu_runtime` | Offline `.onnx` $\rightarrow$ `.cvimodel` lowering & on-device execution |

---

## How to Build & Run Locally

### Prerequisites
- **Node.js `>= 20`** (`npm`)
- Optional: a **Gemini API key** for the AI Design Assistant (`GEMINI_API_KEY`)

### 1. One-Command WSL2 Setup (Recommended on Windows WSL2)
Installs Node.js 22, build tools, npm packages, Docker + `sophgo/tpuc_dev`, and Milk-V Duo TDL-SDK repos (`duo-tdl-examples` & `duo-examples`):
```bash
git clone <your-repo-url>
cd <your-repo-dir>
chmod +x scripts/setup_wsl.sh && ./scripts/setup_wsl.sh
```

Or install manually:
```bash
npm install
```

Create `.env` from `.env.example`:
```bash
cp .env.example .env
# Set GEMINI_API_KEY="your_api_key_here"
```

### 2. Development Mode
```bash
npm run dev
# Runs Express + Vite middleware at http://localhost:3000
```

### 3. Production Build & Start
```bash
npm run lint    # Runs tsc --noEmit
npm run build   # Builds frontend bundle into dist/
npm start       # Serves dist/ and /api/* on port 3000
```

---

## How to Deploy to Hardware (Milk-V Duo S / Seeed reCamera)

Because browsers cannot compile binary `.cvimodel` files or access USB-NCM hardware directly from a web page, hardware compilation runs via the exported **TPU-MLIR Kit**:

1. **Inspect & Configure in the Studio:**
   - Upload a local `.onnx` file or click **Fetch Kalray yolov8n** on **The Flow Canvas**.
   - Load representative calibration/test images and verify detections in **HW Runner** / **Bounding-Box Diff**.
   - Select **Milk-V Duo S (`SG2000`, 512MB)** or **Seeed reCamera (`SG2002`, 128MB)**, tune **Input Size** (`320x320` or `416x416` recommended for 128MB RAM), and click **Promote < 20 dB to BF16** in **QTable Matrix**.
   - Approve the **Approval Gate** and click **Export TPU-MLIR Kit** to download `<model>_<soc>_tpumlir_kit.zip`.

2. **Compile `.cvimodel` with Docker (`sophgo/tpuc_dev`):**
   ```bash
   mkdir yolo_deploy && cd yolo_deploy
   unzip ~/Downloads/yolov8n_sg2000_tpumlir_kit.zip
   mkdir -p calib_images
   # Copy your .onnx model (e.g. yolov8n.onnx) and ~100 JPEG/PNG files into calib_images/

   docker run --rm -it -v "$PWD:/workspace" -w /workspace sophgo/tpuc_dev:latest \
     bash -c "source /workspace/tpu-mlir/envsetup.sh || true; bash compile_tpumlir.sh"
   ```
   *(Note: verify node names inside the generated `.mlir` output match `qtable_<soc>.txt` before `model_deploy.py` if your ONNX exporter adds custom prefixes. For legacy 64MB Milk-V Duo `CV1800B`, change `--chip cv181x` to `--chip cv180x` and use `320x320`.)*

3. **Transfer & Run on Milk-V Duo S (`192.168.42.1`):**
   ```bash
   # Copy compiled TPU model to the board
   scp yolov8n_cv181x_int8_bf16.cvimodel root@192.168.42.1:/mnt/data/

   # Cross-compile sdk_app/ with the Sophon RISC-V Musl + TDL-SDK toolchain, then push & run:
   scp sdk_app/yolo_edge_app sdk_app/run.sh root@192.168.42.1:/mnt/data/
   ssh root@192.168.42.1 "cd /mnt/data && chmod +x run.sh && ./run.sh"
   ```

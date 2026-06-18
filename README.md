# NiN-MNIST · Handwritten Digit Recognition

> Train a **Network-in-Network (NiN)** CNN in PyTorch, then run its inference **from scratch in pure C + Win32** — an interactive desktop app where you draw a digit and watch the 0–9 probabilities update in real time.

**English** · [简体中文](./README.zh-CN.md)

<p align="center">
  <img src="assets/demo_3.png" width="32%" alt="recognizing 3"/>
  <img src="assets/demo_7.png" width="32%" alt="recognizing 7"/>
  <img src="assets/demo_8.png" width="32%" alt="recognizing 8"/>
</p>

<p align="center"><i>Hand-drawn 3 / 7 / 8 — predicted at 100% / 100% / 99.9% confidence.</i></p>

---

## ✨ Highlights

- **Zero dependencies on the C side** — only the C standard library and the Win32 API. No PyTorch / ONNX / libtorch at inference time.
- **Operators written from scratch** — `conv2d`, `maxpool2d`, adaptive average pooling and `softmax`, using nothing but multiply-add and `expf`.
- **Real-time inference** — only **40,262** parameters, so a single forward pass runs in milliseconds on the CPU; the prediction updates while you draw.
- **Bit-exact with training** — the C side reuses the exact same `float32` weights and normalization constants (`0.1307 / 0.3081`) as PyTorch.
- **Smooth UX** — a 3×3 weighted brush + line interpolation for natural strokes, and GDI double-buffering to eliminate flicker.

## 🏗️ Architecture

```
┌──────────────┐   weights (.bin)   ┌────────────────────────┐
│   NiN.py     │ ─────────────────▶ │   nin_inference.c       │
│  (PyTorch)   │   40,262 float32   │  (pure C + Win32 GDI)   │
└──────────────┘                    └────────────────────────┘
   train & export                      load weights → forward
                                        → softmax → live UI
```

PyTorch trains the model and exports every weight (in `state_dict` order) as a flat `float32` binary. The C program reads that binary back **in the same order**, runs the forward pass with hand-written operators, and renders the result on an interactive 28×28 canvas.

### The NiN network

Each **NiN block** = one `k×k` convolution + two `1×1` convolutions (each followed by ReLU). The `1×1` convolutions act as a tiny per-pixel MLP for cross-channel fusion; **global average pooling** replaces the fully-connected head.

| Block | in → out | main conv | pad | after | output |
|-------|----------|-----------|-----|-------|--------|
| B1 | 1 → 16  | 3×3 | 0 | MaxPool 3/2 | 16×12×12 |
| B2 | 16 → 32 | 3×3 | 1 | MaxPool 3/2 | 32×5×5  |
| B3 | 32 → 64 | 3×3 | 1 | —           | 64×5×5  |
| B4 | 64 → 10 | 3×3 | 1 | GAP + Softmax | 10    |

## 📂 Project structure

```
NiN_MNIST/
├── NiN.py                     # PyTorch training + weight export
├── nin_inference.c            # Pure C + Win32 inference & UI
├── NiN_weights.bin            # Exported float32 weights (run without retraining)
├── NiN_model.pth              # PyTorch checkpoint
├── nin_inference_详解.md       # Line-by-line C code walkthrough (Chinese)
├── assets/                    # Demo screenshots
├── docs/
│   ├── nin_inference_详解.pdf  # PDF of the walkthrough
│   └── NiN_手写数字识别_汇报.pptx  # Project presentation deck
├── .vscode/                   # Build / debug tasks
└── data/                      # MNIST (auto-downloaded, git-ignored)
```

## 🚀 Build & Run

### 1. (Optional) Train and export weights

`NiN_weights.bin` is already included, so you can skip straight to step 2. To retrain:

```bash
pip install torch torchvision matplotlib
python NiN.py        # trains 15 epochs, writes NiN_model.pth + NiN_weights.bin
```

### 2. Compile the C inference app (Windows)

A GCC toolchain is required — [MSYS2](https://www.msys2.org/) UCRT64 is recommended:

```bash
gcc -O2 nin_inference.c -o nin_inference.exe
```

### 3. Run

Double-click `nin_inference.exe` (keep `NiN_weights.bin` in the same folder).

| Action | Control |
|--------|---------|
| Draw a digit | Left-click + drag on the canvas |
| Clear | Right-click, or press `C` |
| Quit | Press `Esc` |

## 🔧 Technical notes

- **Sequential weight loading** — weights are read with a moving cursor (`get_params`) instead of by name; correctness only requires the C read order to match PyTorch's `state_dict` order.
- **Ping-pong buffers** — two static buffers alternate as input/output between layers, so the forward pass never calls `malloc`.
- **Double buffering** — every frame is drawn to an off-screen memory DC and `BitBlt`-ed to the screen in one shot, removing flicker.

For a full, line-by-line explanation see [`nin_inference_详解.md`](./nin_inference_详解.md).

## 👥 Team — 有训书院

| Member | Responsibility |
|--------|----------------|
| 蒲昕宇 | Core operators & global data layout (`params`, `relu`, …) |
| 张埼琛 | Forward pass `nin_forward` (the four NiN blocks) |
| 娄文轩 | Front-end interaction & rendering (Win32 / canvas / double-buffer) |
| 寇浩尘 | Front-end interaction & rendering (canvas helpers / GDI) |

---

<sub>Course project for C programming. Built with PyTorch + Win32 GDI.</sub>

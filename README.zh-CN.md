# NiN-MNIST · 手写数字识别

> 用 PyTorch 训练一个 **Network-in-Network (NiN)** 卷积网络，再用**纯 C + Win32 从零实现它的前向推理**——做成一个可交互桌面程序：手写数字，实时看到 0–9 的概率分布。

[English](./README.md) · **简体中文**

<p align="center">
  <img src="assets/demo_3.png" width="32%" alt="识别 3"/>
  <img src="assets/demo_7.png" width="32%" alt="识别 7"/>
  <img src="assets/demo_8.png" width="32%" alt="识别 8"/>
</p>

<p align="center"><i>手写 3 / 7 / 8 —— 预测置信度 100% / 100% / 99.9%。</i></p>

---

## ✨ 项目亮点

- **C 端零依赖**——只用 C 标准库 + Win32 API，推理阶段不依赖 PyTorch / ONNX / libtorch。
- **算子从零手写**——`conv2d`、`maxpool2d`、自适应平均池化、`softmax`，仅靠乘加运算和 `expf`。
- **实时推理**——仅 **40,262** 个参数，单次前向毫秒级，边写边出结果。
- **与训练严格一致**——C 端复用完全相同的 `float32` 权重与标准化参数（`0.1307 / 0.3081`）。
- **流畅体验**——3×3 加权笔刷 + 笔画线性插值，GDI 双缓冲消除闪烁。

## 🏗️ 系统架构

```
┌──────────────┐   权重 (.bin)      ┌────────────────────────┐
│   NiN.py     │ ─────────────────▶ │   nin_inference.c       │
│  (PyTorch)   │   40,262 float32   │  (纯 C + Win32 GDI)     │
└──────────────┘                    └────────────────────────┘
    训练并导出                          加载权重 → 前向
                                        → softmax → 实时界面
```

PyTorch 训练模型后，把所有权重按 `state_dict` 顺序导出为平坦的 `float32` 二进制；C 程序**按相同顺序**读回，用手写算子完成前向传播，并在 28×28 交互画板上实时渲染结果。

### NiN 网络结构

每个 **NiN Block** = 一个 `k×k` 卷积 + 两个 `1×1` 卷积（各跟 ReLU）。`1×1` 卷积相当于逐像素的微型 MLP，做跨通道融合；**全局平均池化**替代全连接层。

| Block | 输入 → 输出 | 主卷积 | pad | 之后 | 输出尺寸 |
|-------|------------|--------|-----|------|---------|
| B1 | 1 → 16  | 3×3 | 0 | MaxPool 3/2 | 16×12×12 |
| B2 | 16 → 32 | 3×3 | 1 | MaxPool 3/2 | 32×5×5  |
| B3 | 32 → 64 | 3×3 | 1 | —           | 64×5×5  |
| B4 | 64 → 10 | 3×3 | 1 | GAP + Softmax | 10    |

## 📂 项目结构

```
NiN_MNIST/
├── NiN.py                     # PyTorch 训练 + 权重导出
├── nin_inference.c            # 纯 C + Win32 推理与界面
├── NiN_weights.bin            # 导出的 float32 权重（无需重训即可运行）
├── NiN_model.pth              # PyTorch 模型检查点
├── nin_inference_详解.md       # C 代码逐段详解
├── assets/                    # 演示截图
├── docs/
│   ├── nin_inference_详解.pdf  # 详解 PDF 版
│   └── NiN_手写数字识别_汇报.pptx  # 项目汇报演示文稿
├── .vscode/                   # 编译 / 调试任务
└── data/                      # MNIST（自动下载，已 git 忽略）
```

## 🚀 编译与运行

### 1.（可选）训练并导出权重

仓库已自带 `NiN_weights.bin`，可直接跳到第 2 步。如需重新训练：

```bash
pip install torch torchvision matplotlib
python NiN.py        # 训练 15 轮，生成 NiN_model.pth + NiN_weights.bin
```

### 2. 编译 C 推理程序（Windows）

需要 GCC 工具链，推荐 [MSYS2](https://www.msys2.org/) UCRT64：

```bash
gcc -O2 nin_inference.c -o nin_inference.exe
```

### 3. 运行

双击 `nin_inference.exe`（同目录需有 `NiN_weights.bin`）。

| 操作 | 方式 |
|------|------|
| 书写数字 | 鼠标左键拖拽 |
| 清空画布 | 右键，或按 `C` |
| 退出程序 | 按 `Esc` |

## 🔧 技术要点

- **顺序即契约的权重加载**——用游标 `get_params` 按序取参，而非按名查找；只要 C 端读取顺序与 PyTorch `state_dict` 一致即可。
- **乒乓 Buffer**——两块静态缓冲区在层间交替充当输入/输出，前向全程零 `malloc`。
- **双缓冲**——每帧先画到内存 DC，再用 `BitBlt` 一次性贴屏，彻底消除闪烁。

完整逐段讲解见 [`nin_inference_详解.md`](./nin_inference_详解.md)。

## 👥 小组分工 · 有训书院

| 成员 | 负责模块 |
|------|----------|
| 蒲昕宇 | 核心算子与全局数据配置（`params`、`relu` 等） |
| 张埼琛 | 前向传播 `nin_forward`（4 个 NiN Block） |
| 娄文轩 | 前端交互与可视化（Win32 / 画布 / 双缓冲） |
| 寇浩尘 | 前端交互与可视化（画布辅助 / GDI 绘制） |

---

<sub>C 语言课程设计作品 · 基于 PyTorch + Win32 GDI 构建。</sub>

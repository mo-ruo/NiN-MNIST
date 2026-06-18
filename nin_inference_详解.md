# NiN 手写数字识别 — C 语言推理端代码详解

> 本文档配套 `nin_inference.c`，按模块逐段讲解，适合项目汇报/代码走读使用。

---

## 一、项目整体架构

```
┌──────────────┐     训练权重      ┌──────────────────────┐
│  NiN.py      │ ── .bin 文件 ──▶  │  nin_inference.c     │
│  (PyTorch)   │                   │  (纯 C + Win32 GDI)  │
└──────────────┘                   └──────────────────────┘
                                           │
                                    ┌──────┴──────┐
                                    │ 用户手写输入 │
                                    │ 实时推理输出 │
                                    └─────────────┘
```

**核心思路**：Python 端训练好模型后，将所有权重以 float32 格式导出到二进制文件；C 端从头实现卷积、池化等算子，加载权重后完成前向推理，最终呈现一个可交互的 Windows 桌面手写识别应用。

---

## 二、头文件与宏定义（第 1–24 行）

```c
#include <windows.h>   // Win32 API：窗口、GDI 绘图、消息循环
#include <stdio.h>      // 文件 I/O、sprintf
#include <stdlib.h>     // 通用工具
#include <math.h>       // expf 用于 softmax
#include <string.h>     // memset
```

五个头文件覆盖了本项目的全部需求——不依赖任何第三方库。

### 模型相关宏

```c
#define TOTAL_PARAMS 40262          // 模型总参数量（与 Python 端严格一致）
#define MAX_FEATURE_SIZE (16 * 26 * 26)  // 中间层最大 buffer 大小 = 10816
```

- `TOTAL_PARAMS`：所有权重 + 偏置的总 float 个数，用于校验 .bin 文件大小
- `MAX_FEATURE_SIZE`：推理过程中最大特征图尺寸（16 通道 × 26×26），用作两块乒乓 buffer 的容量

### UI 相关宏

```c
#define PIXEL_SCALE 18      // 画布每个像素放大 18 倍
#define CANVAS_SIZE 28      // MNIST 标准尺寸 28×28
#define CANVAS_PIXELS (28*28)  // = 784
#define BAR_WIDTH 350       // 概率条宽度
#define BAR_HEIGHT 28       // 概率条高度
#define BAR_GAP 12          // 概率条间距
#define WIN_WIDTH 1020      // 窗口总宽
#define WIN_HEIGHT 580      // 窗口总高
```

布局设计：

```
┌──────────────────────────────────────────────────┐
│  (30,30)          504px          (560,30)        │
│  ┌──────────┐                   ┌──────────────┐ │
│  │          │                    │ 0: ████ 85%  │ │
│  │ 28×28    │                    │ 1: ██   12%  │ │
│  │ 画布     │                    │ 2: █     5%  │ │
│  │          │                    │ ...          │ │
│  │504×504px │                    │ 9: █     3%  │ │
│  └──────────┘                   └──────────────┘ │
└──────────────────────────────────────────────────┘
```

---

## 三、全局变量（第 27–33 行）

```c
static float params[TOTAL_PARAMS];   // 存储从 .bin 文件加载的全部权重
static int param_idx = 0;            // 当前读取到的参数索引（每次前向传播前重置为 0）
static float canvas[CANVAS_PIXELS];  // 28×28 画布像素值（0.0 ~ 1.0，灰度）
static float probs[10];              // 10 个类别的 softmax 概率输出
static int is_drawing = 0;           // 鼠标是否处于绘制状态
static int prev_cx = -1, prev_cy = -1;  // 上一帧鼠标所在的像素坐标（用于插值连线）
static HWND hWnd;                    // 主窗口句柄
```

设计要点：
- 全部使用 `static` 限定文件作用域，避免全局命名污染
- `params` 数组是所有卷积核权重和偏置的线性存储——加载时一次性读入，推理时通过 `get_params()` 按顺序取出，与 Python 端 `state_dict` 的迭代顺序完全对齐

---

## 四、权重加载机制（第 36–43 行）

```c
static float *get_params(int count) {
    float *p = &params[param_idx];
    param_idx += count;
    return p;
}

void reset_params() {
    param_idx = 0;
}
```

**核心机制**：所有权重按 Python `state_dict()` 的迭代顺序平坦存储在 `params` 数组中。每次前向传播时：

1. 调用 `reset_params()` 将指针归零
2. 每层通过 `get_params(n)` 索取自己所需的 n 个 float 参数
3. 指针自动后移，下一层取到的是自己的参数

这种设计极其简洁——不需要按名称查找参数，只要**保证 Python 端的存储顺序和 C 端的读取顺序严格一致**即可。

---

## 五、算子实现（第 45–128 行）

### 5.1 ReLU 激活函数

```c
float relu(float x) {
    return x > 0 ? x : 0;
}
```

逐元素操作，不涉及张量维度变换，所以直接在 conv2d 内部逐元素调用。

### 5.2 二维卷积 — `conv2d()`

```c
void conv2d(float *out, const float *in, const float *W, const float *b,
            int in_c, int out_c, int in_h, int in_w,
            int k, int stride, int pad,
            int *out_h, int *out_w)
```

**参数说明**：
| 参数 | 含义 | 示例（第一层） |
|------|------|----------------|
| `in_c` | 输入通道数 | 1（灰度图）|
| `out_c` | 输出通道数 | 16 |
| `in_h, in_w` | 输入高/宽 | 28, 28 |
| `k` | 卷积核大小 | 3 |
| `stride` | 步长 | 1 |
| `pad` | 填充 | 0 |

**输出尺寸公式**：
```
out_h = (in_h + 2*pad - k) / stride + 1
```

**六重循环结构**（由外到内）：

```
对于每个输出通道 oc ─────────────────────┐
  对于每个输出行 oh ──────────────────┐  │
    对于每个输出列 ow ────────────┐   │  │
      sum = bias[oc]              │   │  │
      对于每个输入通道 ic ────┐   │   │  │
        对于每个卷积核行 kh ─┐│   │   │  │
          对于每个卷积核列 kw┘│   │   │  │
            计算 in_val × w_val  │   │  │
            累加到 sum           │   │  │
      out[...] = relu(sum) ──────┘───┘──┘
```

**内存布局**：采用 NCHW 格式（通道优先），索引公式为：
```c
in[ic * in_h * in_w + ih * in_w + iw]    // 输入
W[((oc * in_c + ic) * k + kh) * k + kw]  // 权重
out[oc * out_h * out_w + oh * out_w + ow] // 输出
```

**Padding 处理**：超出输入边界的元素直接跳过（`if (ih >= 0 && ih < in_h && ...)`），相当于 zero-padding。

### 5.3 最大池化 — `maxpool2d()`

```c
void maxpool2d(float *out, const float *in,
               int c, int in_h, int in_w,
               int k, int stride,
               int *out_h, int *out_w)
```

与卷积类似但更简单：每个窗口取最大值而非加权求和。
输出尺寸公式：
```
out_h = (in_h - k) / stride + 1
```

本项目使用 k=3, stride=2，起到**下采样减半**的作用（28→13→6→3）。

### 5.4 自适应平均池化 → 1×1 — `adaptive_avg_pool2d_1x1()`

```c
void adaptive_avg_pool2d_1x1(float *out, const float *in, int c, int h, int w)
{
    float area = (float)(h * w);
    for (int ch = 0; ch < c; ch++) {
        float sum = 0;
        for (int i = 0; i < h * w; i++) {
            sum += in[ch * h * w + i];
        }
        out[ch] = sum / area;   // 全局平均 → 每个通道输出一个标量
    }
}
```

将任意尺寸的特征图（本项目为 10×3×3）压缩为 10 个标量值，替代全连接层的 flatten 操作。

### 5.5 Softmax

```c
void softmax(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];  // 找最大值
    float sum = 0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxv);  // 减去最大值防止 exp 上溢
        sum += x[i];
    }
    for (int i = 0; i < n; i++) x[i] /= sum;  // 归一化 → 概率分布
}
```

采用经典的 **log-sum-exp trick**：先减去最大值再 exp，避免数值溢出。

---

## 六、NiN 前向传播（第 131–221 行）

### 6.1 乒乓 Buffer 设计

```c
static float buf1[MAX_FEATURE_SIZE];  // 中间结果缓冲区 A
static float buf2[MAX_FEATURE_SIZE];  // 中间结果缓冲区 B
```

每次卷积/池化后交换 `in` 和 `out` 指针，避免频繁分配内存：
```c
in = out;  out = (in == buf1) ? buf2 : buf1;
```

### 6.2 网络结构对照

对照 Python 代码，C 端完全还原了 NiN 的四阶段结构：

| Block | 层 | 输入→输出 | 卷积核 | stride/pad | 输出尺寸 |
|-------|-----|-----------|--------|------------|----------|
| **Block 1** | Conv0 | 1→16 | 3×3 | 1/0 | 16×26×26 |
| | Conv1 (1×1) | 16→16 | 1×1 | 1/0 | 16×26×26 |
| | Conv2 (1×1) | 16→16 | 1×1 | 1/0 | 16×26×26 |
| | MaxPool | — | 3×3/2 | — | 16×12×12 |
| **Block 2** | Conv0 | 16→32 | 3×3 | 1/1 | 32×12×12 |
| | Conv1 (1×1) | 32→32 | 1×1 | 1/0 | 32×12×12 |
| | Conv2 (1×1) | 32→32 | 1×1 | 1/0 | 32×12×12 |
| | MaxPool | — | 3×3/2 | — | 32×5×5 |
| **Block 3** | Conv0 | 32→64 | 3×3 | 1/1 | 64×5×5 |
| | Conv1 (1×1) | 64→64 | 1×1 | 1/0 | 64×5×5 |
| | Conv2 (1×1) | 64→64 | 1×1 | 1/0 | 64×5×5 |
| **Block 4** | Conv0 | 64→10 | 3×3 | 1/1 | 10×5×5 |
| | Conv1 (1×1) | 10→10 | 1×1 | 1/0 | 10×5×5 |
| | Conv2 (1×1) | 10→10 | 1×1 | 1/0 | 10×5×5 |
| **Head** | AdaptiveAvgPool | — | — | — | 10 |
| **Output** | Softmax | — | — | — | 10 |

关键细节：
- Block 1 第一个卷积 **padding=0**（因为 MNIST 28×28 周边有余量）
- Block 2/3/4 第一个卷积 **padding=1**（保持尺寸不变）
- 1×1 卷积（Network in Network 的核心）用于**跨通道信息融合**，不改变空间尺寸
- Block 3 后有 Dropout(0.5)，但**推理时 dropout 不生效**（PyTorch 的 `model.eval()` 模式），所以 C 端无需实现

### 6.3 参数数量验证

```
Block 1:
  Conv 1→16 (3×3):  1×16×9 + 16 = 160
  Conv 16→16 (1×1): 16×16×1 + 16 = 272
  Conv 16→16 (1×1): 16×16×1 + 16 = 272
Block 2:
  Conv 16→32 (3×3): 16×32×9 + 32 = 4,640
  Conv 32→32 (1×1): 32×32×1 + 32 = 1,056
  Conv 32→32 (1×1): 32×32×1 + 32 = 1,056
Block 3:
  Conv 32→64 (3×3): 32×64×9 + 64 = 18,496
  Conv 64→64 (1×1): 64×64×1 + 64 = 4,160
  Conv 64→64 (1×1): 64×64×1 + 64 = 4,160
Block 4:
  Conv 64→10 (3×3): 64×10×9 + 10 = 5,770
  Conv 10→10 (1×1): 10×10×1 + 10 = 110
  Conv 10→10 (1×1): 10×10×1 + 10 = 110
────────────────────────────────────────
  合计: 40,262 ✓
```

---

## 七、画布系统（第 224–269 行）

### 7.1 清空与绘画

```c
void clear_canvas() {
    memset(canvas, 0, CANVAS_PIXELS * sizeof(float));
    canvas_is_empty = 1;
}
```

**绘画函数 `paint_pixel(cx, cy)`** 采用 3×3 邻域加权笔刷：
```
    0.3  0.6  0.3
    0.6  1.0  0.6
    0.3  0.6  0.3
```
- 中心权重 1.0，四邻域 0.6，四角 0.3
- 每次叠加 `weight × 0.8`，封顶 1.0
- 模拟了毛笔的自然扩散效果

### 7.2 推理预处理

```c
void update_inference() {
    // 判定画布是否为空
    if (empty) {
        for (int i = 0; i < 10; i++) probs[i] = 0.0f;
    } else {
        float input[CANVAS_PIXELS];
        for (int i = 0; i < CANVAS_PIXELS; i++) {
            input[i] = (canvas[i] - 0.1307f) / 0.3081f;  // MNIST 标准化
        }
        nin_forward(input, probs);
    }
}
```

**关键细节**：使用与 Python 训练时完全一致的标准化参数（均值 0.1307，标准差 0.3081），这是保证推理精度一致的前提。

---

## 八、鼠标交互与笔画插值（第 373–398 行）

```c
void paint_at(int mx, int my) {
    int cx = (mx - CANVAS_X) / PIXEL_SCALE;  // 屏幕坐标 → 画布坐标
    int cy = (my - CANVAS_Y) / PIXEL_SCALE;
    if (cx < 0 || cx >= 28 || cy < 0 || cy >= 28) return;  // 越界保护

    // Bresenham 风格的线段插值
    if (prev_cx >= 0 && prev_cy >= 0 && (cx != prev_cx || cy != prev_cy)) {
        int steps = max(abs(dx), abs(dy));
        for (int s = 0; s <= steps; s++) {
            int ix = prev_cx + (dx * s) / steps;
            int iy = prev_cy + (dy * s) / steps;
            paint_pixel(ix, iy);
        }
    } else {
        paint_pixel(cx, cy);
    }
    update_inference();  // 每次落笔后实时推理
    refresh_window();     // 刷新界面
}
```

**线段插值**：鼠标移动速度较快时，两个采样点之间可能跨越多格像素。用 `max(|dx|,|dy|)` 作为步数做线性插值，确保画出的笔画是连续的，不会出现断点。

---

## 九、Win32 GDI 绘图（第 272–365 行）

### 9.1 画布绘制 — `draw_canvas()`

```c
for (int y = 0; y < 28; y++) {
    for (int x = 0; x < 28; x++) {
        float v = canvas[y * 28 + x];
        int gray = (int)(255 * (1.0f - v));  // 1.0→黑, 0.0→白
        COLORREF col = RGB(gray, gray, gray);
        HBRUSH brush = CreateSolidBrush(col);     // 创建实心画刷
        FillRect(hdc, &r, brush);                  // 填充矩形
        DeleteObject(brush);                        // ★ 释放 GDI 资源
    }
}
```

每个像素是一个 `18×18` 的矩形，逐格 FillRect。最后画一个灰色边框。

### 9.2 概率条绘制 — `draw_bars()`

每个数字 (0–9) 绘制：
1. **标签** — `"0:"`, `"1:"`, ...
2. **灰色背景条** — 固定 350px 宽
3. **彩色填充条** — 长度 × 概率值
   - 绿色 (50,180,50)：概率 > 50%
   - 黄色 (220,180,0)：概率 20–50%
   - 灰色 (150,150,150)：概率 < 20%
4. **边框**
5. **百分比文字** — `"85.3%"`

### 9.3 双缓冲防闪烁 — `WM_PAINT`

```c
HDC hdcMem = CreateCompatibleDC(hdcScreen);           // 1. 创建内存 DC
HBITMAP hbmMem = CreateCompatibleBitmap(hdcScreen, w, h);
HBITMAP hbmOld = SelectObject(hdcMem, hbmMem);

draw_canvas(hdcMem);   // 2. 全部绘制到内存位图
draw_bars(hdcMem);

BitBlt(hdcScreen, 0, 0, w, h, hdcMem, 0, 0, SRCCOPY); // 3. 一次性拷贝到屏幕

SelectObject(hdcMem, hbmOld);  // 4. 清理
DeleteObject(hbmMem);
DeleteDC(hdcMem);
```

**原理**：如果直接在屏幕 DC 上绘制，用户会看到元素逐个出现的闪烁。先在内存中画完整帧再一次性 Blit 到屏幕，彻底消除闪烁。

---

## 十、窗口过程（第 401–485 行）

```c
LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam)
```

| 消息 | 行为 |
|------|------|
| `WM_CREATE` | 清空画布 → 初始化推理 |
| `WM_LBUTTONDOWN` | 进入绘制模式 → `SetCapture()` 捕获鼠标 |
| `WM_MOUSEMOVE` | 若在绘制模式 → 调用 `paint_at()` |
| `WM_LBUTTONUP` | 退出绘制模式 → `ReleaseCapture()` |
| `WM_RBUTTONDOWN` | 清空画布 |
| `WM_KEYDOWN` (C) | 清空画布（同右键） |
| `WM_KEYDOWN` (ESC) | 退出程序 |
| `WM_ERASEBKGND` | 返回 1（阻止系统擦除，由 WM_PAINT 全量绘制） |
| `WM_PAINT` | 双缓冲绘制画布 + 概率条 |
| `WM_DESTROY` | `PostQuitMessage(0)` 退出消息循环 |

`SetCapture()` / `ReleaseCapture()` 的设计确保了：鼠标即使移出窗口边界也能继续绘制，松开后才释放。

---

## 十一、入口点 — WinMain（第 488–546 行）

```c
int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance,
                   LPSTR lpCmdLine, int nCmdShow)
```

流程：

```
加载权重文件
    │
    ├─ 失败 → MessageBox 报错 → 退出
    │
    ▼ 成功
注册窗口类 (WNDCLASSEX)
    │  ├─ lpfnWndProc = WndProc
    │  ├─ hCursor = IDC_CROSS (十字准星光标)
    │  └─ lpszClassName = "NiNCanvas"
    │
    ▼
创建窗口
    │  ├─ 标题: "NiN Handwritten Digit Recognition"
    │  ├─ 禁止最大化 (去掉 WS_MAXIMIZEBOX)
    │  └─ 固定大小
    │
    ▼
显示窗口 → 消息循环 (GetMessage → TranslateMessage → DispatchMessage)
```

消息循环是 Windows GUI 程序的**心脏**——它不断从消息队列取消息并分发给 WndProc 处理，直到收到 `WM_QUIT` 才退出。

---

## 十二、总结：设计亮点

| 亮点 | 说明 |
|------|------|
| **零依赖** | 不依赖 PyTorch/libtorch/ONNX Runtime，仅用 C 标准库 + Win32 API |
| **完全对齐** | 推理精度与 Python 端一致（权重 float32、标准化参数、网络结构全部一致）|
| **乒乓 Buffer** | 两块静态 buffer 交替使用，避免频繁 malloc/free |
| **笔画插值** | 简单的线性插值让手写体验流畅自然 |
| **实时推理** | 每次落笔立即前向传播，延迟极低（模型仅 40K 参数）|
| **双缓冲** | 消除 GDI 绘制闪烁 |
| **代码可读** | 每个 NiN block 结构清晰，与 PyTorch 代码一一对应 |

---

## 十三、演示要点（汇报用）

1. **运行方式**：双击 `nin_inference.exe`（需同目录下有 `NiN_weights.bin`）
2. **操作说明**：
   - 鼠标**左键拖拽**在左侧画布写数字
   - **右键**或按 **C 键**清空画布
   - 按下 **ESC** 退出程序
3. **展示重点**：写一个数字后，右侧概率条实时变化，预测准确率直观可见

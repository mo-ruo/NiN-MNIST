#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

#define TOTAL_PARAMS 40262
#define MAX_FEATURE_SIZE (16 * 26 * 26)

#define PIXEL_SCALE 18
#define CANVAS_SIZE 28
#define CANVAS_PIXELS (CANVAS_SIZE * CANVAS_SIZE)
#define BAR_WIDTH 350
#define BAR_HEIGHT 28
#define BAR_GAP 12
#define WIN_WIDTH 1020
#define WIN_HEIGHT 580

#define CANVAS_X 30
#define CANVAS_Y 30
#define PANEL_X 560
#define PANEL_Y 30

static float params[TOTAL_PARAMS];
static int param_idx = 0;
static float canvas[CANVAS_PIXELS];
static float probs[10];
static int is_drawing = 0;
static int prev_cx = -1, prev_cy = -1;
static HWND hWnd;

static float *get_params(int count) {
    float *p = &params[param_idx];
    param_idx += count;
    return p;
}

void reset_params() {
    param_idx = 0;
}

float relu(float x) {
    return x > 0 ? x : 0;
}

void conv2d(float *out, const float *in, const float *W, const float *b,
            int in_c, int out_c, int in_h, int in_w,
            int k, int stride, int pad,
            int *out_h, int *out_w)
{
    *out_h = (in_h + 2 * pad - k) / stride + 1;
    *out_w = (in_w + 2 * pad - k) / stride + 1;

    for (int oc = 0; oc < out_c; oc++) {
        for (int oh = 0; oh < *out_h; oh++) {
            for (int ow = 0; ow < *out_w; ow++) {
                float sum = b[oc];
                for (int ic = 0; ic < in_c; ic++) {
                    for (int kh = 0; kh < k; kh++) {
                        for (int kw = 0; kw < k; kw++) {
                            int ih = oh * stride + kh - pad;
                            int iw = ow * stride + kw - pad;
                            if (ih >= 0 && ih < in_h && iw >= 0 && iw < in_w) {
                                float in_val = in[ic * in_h * in_w + ih * in_w + iw];
                                float w_val = W[((oc * in_c + ic) * k + kh) * k + kw];
                                sum += in_val * w_val;
                            }
                        }
                    }
                }
                out[oc * (*out_h) * (*out_w) + oh * (*out_w) + ow] = relu(sum);
            }
        }
    }
}

void maxpool2d(float *out, const float *in,
               int c, int in_h, int in_w,
               int k, int stride,
               int *out_h, int *out_w)
{
    *out_h = (in_h - k) / stride + 1;
    *out_w = (in_w - k) / stride + 1;

    for (int ch = 0; ch < c; ch++) {
        for (int oh = 0; oh < *out_h; oh++) {
            for (int ow = 0; ow < *out_w; ow++) {
                float maxv = -1e30f;
                for (int kh = 0; kh < k; kh++) {
                    for (int kw = 0; kw < k; kw++) {
                        int ih = oh * stride + kh;
                        int iw = ow * stride + kw;
                        float v = in[ch * in_h * in_w + ih * in_w + iw];
                        if (v > maxv) maxv = v;
                    }
                }
                out[ch * (*out_h) * (*out_w) + oh * (*out_w) + ow] = maxv;
            }
        }
    }
}

void adaptive_avg_pool2d_1x1(float *out, const float *in, int c, int h, int w)
{
    float area = (float)(h * w);
    for (int ch = 0; ch < c; ch++) {
        float sum = 0;
        for (int i = 0; i < h * w; i++) {
            sum += in[ch * h * w + i];
        }
        out[ch] = sum / area;
    }
}

void softmax(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0;
    for (int i = 0; i < n; i++) {
        x[i] = expf(x[i] - maxv);
        sum += x[i];
    }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

static float buf1[MAX_FEATURE_SIZE];
static float buf2[MAX_FEATURE_SIZE];

void nin_forward(const float *input_1x28x28, float *probs_10)
{
    reset_params();

    float *in = (float *)input_1x28x28;
    float *out = buf1;
    int h = 28, w = 28, c = 1;
    int oh, ow;

    float *b1_w0 = get_params(1 * 16 * 3 * 3);
    float *b1_b0 = get_params(16);
    conv2d(out, in, b1_w0, b1_b0, 1, 16, h, w, 3, 1, 0, &oh, &ow);
    c = 16; h = oh; w = ow;
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b1_w1 = get_params(16 * 16 * 1 * 1);
    float *b1_b1 = get_params(16);
    conv2d(out, in, b1_w1, b1_b1, 16, 16, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b1_w2 = get_params(16 * 16 * 1 * 1);
    float *b1_b2 = get_params(16);
    conv2d(out, in, b1_w2, b1_b2, 16, 16, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    maxpool2d(out, in, c, h, w, 3, 2, &oh, &ow);
    c = 16; h = oh; w = ow;
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b2_w0 = get_params(16 * 32 * 3 * 3);
    float *b2_b0 = get_params(32);
    conv2d(out, in, b2_w0, b2_b0, 16, 32, h, w, 3, 1, 1, &oh, &ow);
    c = 32; h = oh; w = ow;
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b2_w1 = get_params(32 * 32 * 1 * 1);
    float *b2_b1 = get_params(32);
    conv2d(out, in, b2_w1, b2_b1, 32, 32, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b2_w2 = get_params(32 * 32 * 1 * 1);
    float *b2_b2 = get_params(32);
    conv2d(out, in, b2_w2, b2_b2, 32, 32, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    maxpool2d(out, in, c, h, w, 3, 2, &oh, &ow);
    c = 32; h = oh; w = ow;
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b3_w0 = get_params(32 * 64 * 3 * 3);
    float *b3_b0 = get_params(64);
    conv2d(out, in, b3_w0, b3_b0, 32, 64, h, w, 3, 1, 1, &oh, &ow);
    c = 64; h = oh; w = ow;
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b3_w1 = get_params(64 * 64 * 1 * 1);
    float *b3_b1 = get_params(64);
    conv2d(out, in, b3_w1, b3_b1, 64, 64, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b3_w2 = get_params(64 * 64 * 1 * 1);
    float *b3_b2 = get_params(64);
    conv2d(out, in, b3_w2, b3_b2, 64, 64, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b4_w0 = get_params(64 * 10 * 3 * 3);
    float *b4_b0 = get_params(10);
    conv2d(out, in, b4_w0, b4_b0, 64, 10, h, w, 3, 1, 1, &oh, &ow);
    c = 10; h = oh; w = ow;
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b4_w1 = get_params(10 * 10 * 1 * 1);
    float *b4_b1 = get_params(10);
    conv2d(out, in, b4_w1, b4_b1, 10, 10, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    float *b4_w2 = get_params(10 * 10 * 1 * 1);
    float *b4_b2 = get_params(10);
    conv2d(out, in, b4_w2, b4_b2, 10, 10, h, w, 1, 1, 0, &oh, &ow);
    in = out; out = (in == buf1) ? buf2 : buf1;

    adaptive_avg_pool2d_1x1(probs_10, in, c, h, w);
    softmax(probs_10, 10);
}

static int canvas_is_empty = 1;

void clear_canvas() {
    memset(canvas, 0, CANVAS_PIXELS * sizeof(float));
    canvas_is_empty = 1;
}

void paint_pixel(int cx, int cy) {
    for (int dy = -1; dy <= 1; dy++) {
        for (int dx = -1; dx <= 1; dx++) {
            int px = cx + dx;
            int py = cy + dy;
            if (px >= 0 && px < 28 && py >= 0 && py < 28) {
                float weight = (dx == 0 && dy == 0) ? 1.0f :
                               (abs(dx) + abs(dy) == 1) ? 0.6f : 0.3f;
                float val = canvas[py * 28 + px];
                val = val + weight * 0.8f;
                if (val > 1.0f) val = 1.0f;
                canvas[py * 28 + px] = val;
            }
        }
    }
    canvas_is_empty = 0;
}

void update_inference() {
    int empty = 1;
    for (int i = 0; i < CANVAS_PIXELS; i++) {
        if (canvas[i] > 0.0f) {
            empty = 0;
            break;
        }
    }
    canvas_is_empty = empty;

    if (empty) {
        for (int i = 0; i < 10; i++) probs[i] = 0.0f;
    } else {
        float input[CANVAS_PIXELS];
        for (int i = 0; i < CANVAS_PIXELS; i++) {
            input[i] = (canvas[i] - 0.1307f) / 0.3081f;
        }
        nin_forward(input, probs);
    }
}

void draw_canvas(HDC hdc) {
    for (int y = 0; y < 28; y++) {
        for (int x = 0; x < 28; x++) {
            float v = canvas[y * 28 + x];
            int gray = (int)(255 * (1.0f - v));
            if (gray < 0) gray = 0;
            if (gray > 255) gray = 255;
            COLORREF col = RGB(gray, gray, gray);
            HBRUSH brush = CreateSolidBrush(col);
            RECT r = {
                CANVAS_X + x * PIXEL_SCALE,
                CANVAS_Y + y * PIXEL_SCALE,
                CANVAS_X + (x + 1) * PIXEL_SCALE,
                CANVAS_Y + (y + 1) * PIXEL_SCALE
            };
            FillRect(hdc, &r, brush);
            DeleteObject(brush);
        }
    }

    HPEN pen = CreatePen(PS_SOLID, 2, RGB(180, 180, 180));
    HPEN oldpen = (HPEN)SelectObject(hdc, pen);
    HBRUSH oldbrush = (HBRUSH)SelectObject(hdc, GetStockObject(NULL_BRUSH));
    Rectangle(hdc, CANVAS_X, CANVAS_Y,
              CANVAS_X + 28 * PIXEL_SCALE, CANVAS_Y + 28 * PIXEL_SCALE);
    SelectObject(hdc, oldpen);
    SelectObject(hdc, oldbrush);
    DeleteObject(pen);
}

void draw_bars(HDC hdc) {
    HFONT font = CreateFont(18, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                            DEFAULT_QUALITY, DEFAULT_PITCH | FF_SWISS, "Segoe UI");
    HFONT oldfont = (HFONT)SelectObject(hdc, font);

    for (int i = 0; i < 10; i++) {
        int y = PANEL_Y + i * (BAR_HEIGHT + BAR_GAP);

        RECT label_bg = { PANEL_X, y, PANEL_X + 22, y + BAR_HEIGHT };
        FillRect(hdc, &label_bg, (HBRUSH)GetStockObject(WHITE_BRUSH));

        char label[4];
        sprintf(label, "%d:", i);
        SetTextColor(hdc, RGB(0, 0, 0));
        SetBkMode(hdc, TRANSPARENT);
        TextOut(hdc, PANEL_X + 2, y + 4, label, (int)strlen(label));

        RECT bg = { PANEL_X + 26, y, PANEL_X + 26 + BAR_WIDTH, y + BAR_HEIGHT };
        FillRect(hdc, &bg, (HBRUSH)GetStockObject(LTGRAY_BRUSH));

        float p = probs[i];
        int filled = (int)(p * BAR_WIDTH);
        if (filled > BAR_WIDTH) filled = BAR_WIDTH;
        if (filled < 0) filled = 0;

        COLORREF fill_col;
        if (p > 0.5f) fill_col = RGB(50, 180, 50);
        else if (p > 0.2f) fill_col = RGB(220, 180, 0);
        else fill_col = RGB(150, 150, 150);

        if (filled > 0) {
            HBRUSH brush = CreateSolidBrush(fill_col);
            RECT fg = { PANEL_X + 26, y, PANEL_X + 26 + filled, y + BAR_HEIGHT };
            FillRect(hdc, &fg, brush);
            DeleteObject(brush);
        }

        HPEN pen = CreatePen(PS_SOLID, 1, RGB(100, 100, 100));
        HPEN oldpen = (HPEN)SelectObject(hdc, pen);
        HBRUSH oldbrush = (HBRUSH)SelectObject(hdc, GetStockObject(NULL_BRUSH));
        Rectangle(hdc, PANEL_X + 26, y, PANEL_X + 26 + BAR_WIDTH, y + BAR_HEIGHT);
        SelectObject(hdc, oldpen);
        SelectObject(hdc, oldbrush);
        DeleteObject(pen);

        RECT pct_bg = { PANEL_X + 26 + BAR_WIDTH + 8, y,
                        PANEL_X + 26 + BAR_WIDTH + 90, y + BAR_HEIGHT };
        FillRect(hdc, &pct_bg, (HBRUSH)GetStockObject(WHITE_BRUSH));

        char pct[16];
        sprintf(pct, "%.1f%%", p * 100);
        SetTextColor(hdc, RGB(0, 0, 0));
        TextOut(hdc, PANEL_X + 26 + BAR_WIDTH + 10, y + 4, pct, (int)strlen(pct));
    }

    SelectObject(hdc, oldfont);
    DeleteObject(font);
}

void draw_credits(HDC hdc) {
    HFONT font = CreateFontW(16, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE,
                            DEFAULT_CHARSET, OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS,
                            DEFAULT_QUALITY, DEFAULT_PITCH | FF_SWISS, L"Microsoft YaHei");
    HFONT oldfont = (HFONT)SelectObject(hdc, font);
    SetTextColor(hdc, RGB(80, 80, 80));
    SetBkMode(hdc, TRANSPARENT);

    int y = PANEL_Y + 10 * (BAR_HEIGHT + BAR_GAP) + 20;
    TextOutW(hdc, PANEL_X, y, L"有训书院", (int)wcslen(L"有训书院"));

    y += 24;
    TextOutW(hdc, PANEL_X, y, L"蒲昕宇 251840327", (int)wcslen(L"蒲昕宇 251840327"));
    TextOutW(hdc, PANEL_X + 200, y, L"张崎琛 251840191", (int)wcslen(L"张崎琛 251840191"));

    y += 24;
    TextOutW(hdc, PANEL_X, y, L"娄文轩 251840191", (int)wcslen(L"娄文轩 251840191"));
    TextOutW(hdc, PANEL_X + 200, y, L"寇浩尘 251840048", (int)wcslen(L"寇浩尘 251840048"));

    SelectObject(hdc, oldfont);
    DeleteObject(font);
}

void refresh_window() {
    InvalidateRect(hWnd, NULL, FALSE);
    UpdateWindow(hWnd);
}

void paint_at(int mx, int my) {
    int cx = (mx - CANVAS_X) / PIXEL_SCALE;
    int cy = (my - CANVAS_Y) / PIXEL_SCALE;
    if (cx < 0 || cx >= 28 || cy < 0 || cy >= 28) return;

    if (prev_cx >= 0 && prev_cy >= 0 && (cx != prev_cx || cy != prev_cy)) {
        int dx = cx - prev_cx;
        int dy = cy - prev_cy;
        int steps = abs(dx) > abs(dy) ? abs(dx) : abs(dy);
        if (steps < 1) steps = 1;
        for (int s = 0; s <= steps; s++) {
            int ix = prev_cx + (dx * s) / steps;
            int iy = prev_cy + (dy * s) / steps;
            if (ix >= 0 && ix < 28 && iy >= 0 && iy < 28) {
                paint_pixel(ix, iy);
            }
        }
    } else {
        paint_pixel(cx, cy);
    }
    prev_cx = cx;
    prev_cy = cy;

    update_inference();
    refresh_window();
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wParam, LPARAM lParam) {
    switch (msg) {
        case WM_CREATE:
            clear_canvas();
            update_inference();
            return 0;

        case WM_LBUTTONDOWN:
            is_drawing = 1;
            SetCapture(hwnd);
            prev_cx = -1; prev_cy = -1;
            paint_at(LOWORD(lParam), HIWORD(lParam));
            return 0;

        case WM_MOUSEMOVE:
            if (is_drawing) {
                paint_at(LOWORD(lParam), HIWORD(lParam));
            }
            return 0;

        case WM_LBUTTONUP:
            is_drawing = 0;
            ReleaseCapture();
            prev_cx = -1; prev_cy = -1;
            return 0;

        case WM_RBUTTONDOWN:
            clear_canvas();
            update_inference();
            refresh_window();
            return 0;

        case WM_KEYDOWN:
            if (wParam == VK_ESCAPE) {
                PostQuitMessage(0);
            } else if (wParam == 'C' || wParam == 'c') {
                clear_canvas();
                update_inference();
                refresh_window();
            }
            return 0;

        case WM_ERASEBKGND:
            return 1;

        case WM_PAINT: {
            PAINTSTRUCT ps;
            HDC hdcScreen = BeginPaint(hwnd, &ps);

            RECT rc;
            GetClientRect(hwnd, &rc);
            int w = rc.right - rc.left;
            int h = rc.bottom - rc.top;

            HDC hdcMem = CreateCompatibleDC(hdcScreen);
            HBITMAP hbmMem = CreateCompatibleBitmap(hdcScreen, w, h);
            HBITMAP hbmOld = (HBITMAP)SelectObject(hdcMem, hbmMem);

            RECT fillrc = {0, 0, w, h};
            FillRect(hdcMem, &fillrc, (HBRUSH)GetStockObject(WHITE_BRUSH));

            draw_canvas(hdcMem);
            draw_bars(hdcMem);
            draw_credits(hdcMem);

            BitBlt(hdcScreen, 0, 0, w, h, hdcMem, 0, 0, SRCCOPY);

            SelectObject(hdcMem, hbmOld);
            DeleteObject(hbmMem);
            DeleteDC(hdcMem);

            EndPaint(hwnd, &ps);
            return 0;
        }

        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProc(hwnd, msg, wParam, lParam);
}

int WINAPI WinMain(HINSTANCE hInstance, HINSTANCE hPrevInstance,
                   LPSTR lpCmdLine, int nCmdShow)
{
    (void)hPrevInstance;
    (void)lpCmdLine;

    FILE *fp = fopen("NiN_weights.bin", "rb");
    if (!fp) {
        MessageBox(NULL,
            "Cannot open NiN_weights.bin\n\nPlease run 'python NiN.py' first to train and generate weights.",
            "Error", MB_OK | MB_ICONERROR);
        return 1;
    }
    size_t n = fread(params, sizeof(float), TOTAL_PARAMS, fp);
    fclose(fp);
    if (n != TOTAL_PARAMS) {
        char buf[256];
        sprintf(buf, "Parameter count mismatch (expected %d, got %zu)", TOTAL_PARAMS, n);
        MessageBox(NULL, buf, "Warning", MB_OK | MB_ICONWARNING);
    }

    WNDCLASSEX wc = {0};
    wc.cbSize = sizeof(WNDCLASSEX);
    wc.lpfnWndProc = WndProc;
    wc.hInstance = hInstance;
    wc.hCursor = LoadCursor(NULL, IDC_CROSS);
    wc.hbrBackground = (HBRUSH)(COLOR_WINDOW + 1);
    wc.lpszClassName = "NiNCanvas";
    if (!RegisterClassEx(&wc)) {
        MessageBox(NULL, "RegisterClassEx failed", "Error", MB_OK | MB_ICONERROR);
        return 1;
    }

    RECT wr = {0, 0, WIN_WIDTH, WIN_HEIGHT};
    AdjustWindowRect(&wr, WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX, FALSE);
    hWnd = CreateWindowEx(0, "NiNCanvas", "NiN Handwritten Digit Recognition",
                          WS_OVERLAPPEDWINDOW & ~WS_MAXIMIZEBOX,
                          CW_USEDEFAULT, CW_USEDEFAULT,
                          wr.right - wr.left, wr.bottom - wr.top,
                          NULL, NULL, hInstance, NULL);
    if (!hWnd) {
        MessageBox(NULL, "CreateWindow failed", "Error", MB_OK | MB_ICONERROR);
        return 1;
    }

    ShowWindow(hWnd, nCmdShow);
    UpdateWindow(hWnd);

    MSG msg;
    while (GetMessage(&msg, NULL, 0, 0)) {
        TranslateMessage(&msg);
        DispatchMessage(&msg);
    }
    return (int)msg.wParam;
}

#include "vww/vww.h"

#include <cstring>
#include <cmath>
#include <cstdio>

#include "esp_camera.h"
#include "esp_err.h"
#include "esp_log.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "driver/gpio.h"
#include "driver/uart.h"

// USB Serial JTAG (XIAO ESP32S3 monitor usually uses this)
#include "driver/usb_serial_jtag.h"

#define CAMERA_MODEL_XIAO_ESP32S3
#include "vww/camera_pins.h"

#include "vww/NeuralNetwork.h"

// ✅ Controller command types + CMD_START/CMD_CHECK
#include "controller.h"

// Provided by main/main.c so we can notify "done"
extern TaskHandle_t g_controller_handle;

static const char* TAG = "vww_sudoku";

// ================= CONFIG =================
#define GRID_SIZE 4

// 🔒 FIXED BOARD CROP (DO NOT CHANGE)
#define X_LEFT   68
#define X_RIGHT  232   // width = 180

#define Y_TOP    28
#define Y_BOTTOM 192   // height = 180

#define CROP_W (X_RIGHT - X_LEFT)
#define CROP_H (Y_BOTTOM - Y_TOP)

// ================= GLOBAL BUFFERS =================
static uint8_t cropped_gray[CROP_W * CROP_H];
static uint8_t cell_raw[64 * 64];
static uint8_t cell28[28 * 28];

static NeuralNetwork* s_nn = nullptr;
static bool s_camera_ok = false;

// ================= MAX7219 (NO LIB) =================
// Your wiring (you said it's 4/5/6 now):
// DIN -> GPIO4
// CS  -> GPIO5
// CLK -> GPIO6
#define MAX7219_DIN  5
#define MAX7219_CS   6
#define MAX7219_CLK  9

static uint8_t led_fb[8]; // 8x8 framebuffer

static inline void max7219_delay() { asm volatile("nop;nop;nop;nop;"); }

static void max7219_write_byte(uint8_t b) {
  for (int i = 7; i >= 0; i--) {
    gpio_set_level((gpio_num_t)MAX7219_CLK, 0);
    gpio_set_level((gpio_num_t)MAX7219_DIN, (b >> i) & 1);
    max7219_delay();
    gpio_set_level((gpio_num_t)MAX7219_CLK, 1);
    max7219_delay();
  }
}

static void max7219_send(uint8_t reg, uint8_t data) {
  gpio_set_level((gpio_num_t)MAX7219_CS, 0);
  max7219_write_byte(reg);
  max7219_write_byte(data);
  gpio_set_level((gpio_num_t)MAX7219_CS, 1);
}

static void max7219_init() {
  gpio_set_direction((gpio_num_t)MAX7219_DIN, GPIO_MODE_OUTPUT);
  gpio_set_direction((gpio_num_t)MAX7219_CLK, GPIO_MODE_OUTPUT);
  gpio_set_direction((gpio_num_t)MAX7219_CS,  GPIO_MODE_OUTPUT);

  gpio_set_level((gpio_num_t)MAX7219_CS,  1);
  gpio_set_level((gpio_num_t)MAX7219_CLK, 1);

  max7219_send(0x0F, 0x00); // display test off
  max7219_send(0x0C, 0x01); // normal operation
  max7219_send(0x0B, 0x07); // scan limit = 8 rows
  max7219_send(0x09, 0x00); // no decode
  max7219_send(0x0A, 0x08); // brightness 0-15

  for (int i = 1; i <= 8; i++) max7219_send(i, 0x00);
  memset(led_fb, 0, sizeof(led_fb));
}

static void max7219_render() {
  for (int row = 0; row < 8; row++) {
    max7219_send(row + 1, led_fb[row]);
  }
}

static inline void fb_clear() { memset(led_fb, 0, sizeof(led_fb)); }

static inline void fb_set_pixel(int x, int y, bool on) {
  if (x < 0 || x > 7 || y < 0 || y > 7) return;
  uint8_t mask = 1 << (7 - x);
  if (on) led_fb[y] |= mask;
  else    led_fb[y] &= ~mask;
}

static inline void fb_fill_cell_2x2(int r, int c, bool on) {
  int x0 = c * 2;
  int y0 = r * 2;
  fb_set_pixel(x0 + 0, y0 + 0, on);
  fb_set_pixel(x0 + 1, y0 + 0, on);
  fb_set_pixel(x0 + 0, y0 + 1, on);
  fb_set_pixel(x0 + 1, y0 + 1, on);
}

// ================= TEST HELPERS =================
static void light_test_row(int row) {
  fb_clear();

  // Each Sudoku row = 2 LED rows
  int y0 = row * 2;
  int y1 = y0 + 1;

  for (int y = y0; y <= y1; y++) {
    for (int x = 0; x < 8; x++) {
      fb_set_pixel(x, y, true);
    }
  }

  max7219_render();
}


// ------------------------------------------------------------
// PREPROCESS ONE CELL: contrast + resize to 28x28
// (PASTED FROM YOUR FRIEND — DO NOT CHANGE)
// ------------------------------------------------------------
static void preprocess_cell_to_28x28(
    const uint8_t *cell_in,
    int cell_w,
    int cell_h,
    uint8_t *cell_out
) {
    uint8_t minv = 255;
    uint8_t maxv = 0;

    for (int i = 0; i < cell_w * cell_h; i++) {
        uint8_t v = cell_in[i];
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }

    int range = maxv - minv;
    if (range < 30) {
        memset(cell_out, 0, 28 * 28);
        return;
    }

    for (int oy = 0; oy < 28; oy++) {
        for (int ox = 0; ox < 28; ox++) {

            int x0 = (ox * cell_w) / 28;
            int x1 = ((ox + 1) * cell_w) / 28;
            int y0 = (oy * cell_h) / 28;
            int y1 = ((oy + 1) * cell_h) / 28;

            if (x1 <= x0) x1 = x0 + 1;
            if (y1 <= y0) y1 = y0 + 1;

            int sum = 0;
            int count = 0;

            for (int y = y0; y < y1; y++) {
                for (int x = x0; x < x1; x++) {
                    int v = cell_in[y * cell_w + x];
                    int c = (v - minv) * 255 / range;
                    if (c < 0) c = 0;
                    if (c > 255) c = 255;
                    sum += c;
                    count++;
                }
            }

            uint8_t out = sum / count;
            cell_out[oy * 28 + ox] = out;
        }
    }
}

// ------------------------------------------------------------
// Flip vertically (PASTED FROM YOUR FRIEND — DO NOT CHANGE)
// ------------------------------------------------------------
static void flip_vertical(uint8_t *img, int w, int h) {
    for (int y = 0; y < h / 2; y++) {
        for (int x = 0; x < w; x++) {
            int top = y * w + x;
            int bottom = (h - 1 - y) * w + x;

            uint8_t tmp = img[top];
            img[top] = img[bottom];
            img[bottom] = tmp;
        }
    }
}

// ------------------------------------------------------------
// UINT8 → INT8 normalization (PASTED FROM YOUR FRIEND — DO NOT CHANGE)
// ------------------------------------------------------------
static void normalize_uint8_to_int8(
    const uint8_t *in,
    int8_t *out,
    int n,
    int zero_point,
    float scale
) {
    for (int i = 0; i < n; i++) {
        float f = in[i] / 255.0f;
        int q = (int)round(f / scale) + zero_point;
        if (q < -128) q = -128;
        if (q > 127)  q = 127;
        out[i] = (int8_t)q;
    }
}

// ------------------------------------------------------------
// EXTRACT ONE CELL FROM CROPPED BOARD (PASTED FROM YOUR FRIEND — DO NOT CHANGE)
// ------------------------------------------------------------
static void extract_cell(
    const uint8_t *board,
    int board_w,
    int board_h,
    int row,
    int col,
    uint8_t *cell_out,
    int &cell_w,
    int &cell_h
) {
    cell_w = board_w / GRID_SIZE;
    cell_h = board_h / GRID_SIZE;

    int x0 = col * cell_w;
    int y0 = row * cell_h;

    int idx = 0;
    for (int y = 0; y < cell_h; y++) {
        for (int x = 0; x < cell_w; x++) {
            cell_out[idx++] = board[(y0 + y) * board_w + (x0 + x)];
        }
    }
}

// ---------------------- Camera config ----------------------
static camera_config_t MakeCameraConfig() {
    camera_config_t c = {};
    c.ledc_channel = LEDC_CHANNEL_0;
    c.ledc_timer   = LEDC_TIMER_0;

    c.pin_d0 = Y2_GPIO_NUM;
    c.pin_d1 = Y3_GPIO_NUM;
    c.pin_d2 = Y4_GPIO_NUM;
    c.pin_d3 = Y5_GPIO_NUM;
    c.pin_d4 = Y6_GPIO_NUM;
    c.pin_d5 = Y7_GPIO_NUM;
    c.pin_d6 = Y8_GPIO_NUM;
    c.pin_d7 = Y9_GPIO_NUM;

    c.pin_xclk = XCLK_GPIO_NUM;
    c.pin_pclk = PCLK_GPIO_NUM;
    c.pin_vsync = VSYNC_GPIO_NUM;
    c.pin_href  = HREF_GPIO_NUM;
    c.pin_sccb_sda = SIOD_GPIO_NUM;
    c.pin_sccb_scl = SIOC_GPIO_NUM;
    c.pin_pwdn  = PWDN_GPIO_NUM;
    c.pin_reset = RESET_GPIO_NUM;

    c.xclk_freq_hz = 20000000;
    c.pixel_format = PIXFORMAT_GRAYSCALE;
    c.frame_size   = FRAMESIZE_QVGA;
    c.fb_count     = 1;

    c.grab_mode   = CAMERA_GRAB_WHEN_EMPTY;
    c.fb_location = CAMERA_FB_IN_DRAM;
    return c;
}

// ================= 4x4 Sudoku Solver =================
static bool is_valid_4x4(int g[4][4], int r, int c, int val) {
  for (int x = 0; x < 4; x++) if (g[r][x] == val) return false;
  for (int y = 0; y < 4; y++) if (g[y][c] == val) return false;

  int br = (r / 2) * 2;
  int bc = (c / 2) * 2;
  for (int y = br; y < br + 2; y++)
    for (int x = bc; x < bc + 2; x++)
      if (g[y][x] == val) return false;

  return true;
}

static bool solve_4x4(int g[4][4]) {
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      if (g[r][c] == 0) {
        for (int v = 1; v <= 4; v++) {
          if (is_valid_4x4(g, r, c, v)) {
            g[r][c] = v;
            if (solve_4x4(g)) return true;
            g[r][c] = 0;
          }
        }
        return false;
      }
    }
  }
  return true;
}

static void fb_draw_big_x() {
  fb_clear();

  for (int i = 0; i < 8; i++) {
    fb_set_pixel(i, i, true);         // top-left → bottom-right
    fb_set_pixel(7 - i, i, true);     // top-right → bottom-left
  }

  max7219_render();
}


static void log_grid(const char* title, int g[4][4]) {
  ESP_LOGI(TAG, "%s", title);
  for (int r = 0; r < 4; r++) {
    char line[32];
    int pos = 0;
    for (int c = 0; c < 4; c++) {
      int v = g[r][c];
      pos += snprintf(line + pos, sizeof(line) - pos, "%c ",
                      (v == 0) ? '_' : ('0' + v));
    }
    ESP_LOGI(TAG, "%s", line);
  }
}

// ================= State =================
static int g_start_grid[4][4];
static int g_solution[4][4];
static bool g_has_solution = false;

// ================= Capture + Predict Grid =================
static bool CaptureAndPredictGrid(int out_grid[4][4]) {
  if (!s_nn) {
    ESP_LOGE(TAG, "NN not initialized");
    return false;
  }

  camera_fb_t* fb = nullptr;

  fb = esp_camera_fb_get();
  if (fb) esp_camera_fb_return(fb);

  vTaskDelay(pdMS_TO_TICKS(50));
  
  vTaskDelay(pdMS_TO_TICKS(50));

  // Get fresh frame
  for (int tries = 0; tries < 5 && !fb; tries++) {
    fb = esp_camera_fb_get();
    if (!fb) vTaskDelay(pdMS_TO_TICKS(30));
  }

  if (!fb) {
    ESP_LOGE(TAG, "Frame capture failed after retries");
    return false;
  }

  if (fb->format != PIXFORMAT_GRAYSCALE) {
    ESP_LOGE(TAG, "Unexpected format %d (expected GRAYSCALE)", fb->format);
    esp_camera_fb_return(fb);
    return false;
  }

  const uint8_t* img = fb->buf;

  // Crop board (EXACT)
  for (int y = 0; y < CROP_H; y++) {
    for (int x = 0; x < CROP_W; x++) {
      int sx = X_LEFT + x;
      int sy = Y_TOP  + y;
      cropped_gray[y * CROP_W + x] = img[sy * fb->width + sx];
    }
  }

  // Predict each cell
  for (int r = 0; r < GRID_SIZE; r++) {
    for (int c = 0; c < GRID_SIZE; c++) {
      int cell_w, cell_h;
      extract_cell(cropped_gray, CROP_W, CROP_H, r, c, cell_raw, cell_w, cell_h);

      preprocess_cell_to_28x28(cell_raw, cell_w, cell_h, cell28);
      flip_vertical(cell28, 28, 28);

      TfLiteTensor* input = s_nn->getInput();
      normalize_uint8_to_int8(
        cell28,
        input->data.int8,
        28 * 28,
        input->params.zero_point,
        input->params.scale
      );

      if (s_nn->predict() != kTfLiteOk) {
        ESP_LOGE(TAG, "Inference failed at cell r=%d c=%d", r, c);
        esp_camera_fb_return(fb);
        return false;
      }

      int pred = s_nn->getPredictedClass();
      out_grid[GRID_SIZE - 1 - r][c] = pred;  // keep your existing mapping
    }
  }

  esp_camera_fb_return(fb);
  return true;
}

static void display_correct_cells(const int current[4][4], const int solution[4][4]) {
  fb_clear();

  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {

      bool incorrect =
          (current[r][c] != 0) &&           // cell is filled
          (current[r][c] != solution[r][c]); // but wrong

      fb_fill_cell_2x2(r, c, incorrect);
    }
  }

  max7219_render();
}

static void fb_draw_smiley() {
  fb_clear();

  // Eyes
  fb_set_pixel(2, 2, true);
  fb_set_pixel(5, 2, true);

  // Mouth
  fb_set_pixel(2, 5, true);
  fb_set_pixel(3, 6, true);
  fb_set_pixel(4, 6, true);
  fb_set_pixel(5, 5, true);

  max7219_render();
}

static bool board_matches_solution(const int a[4][4], const int b[4][4]) {
  for (int r = 0; r < 4; r++) {
    for (int c = 0; c < 4; c++) {
      if (a[r][c] != b[r][c]) return false;
    }
  }
  return true;
}


static void DoStart() {
  int grid[4][4] = {};

  if (!CaptureAndPredictGrid(grid)) {
    ESP_LOGE(TAG, "START failed: capture/predict");
    return;
  }

  memcpy(g_start_grid, grid, sizeof(grid));
  log_grid("=== START GRID ===", g_start_grid);

  memcpy(g_solution, g_start_grid, sizeof(g_solution));
  bool ok = solve_4x4(g_solution);
  fb_clear();
  max7219_render();
  if (!ok) {
    ESP_LOGE(TAG, "Solver failed: no solution");
    g_has_solution = false;
    fb_clear();
    max7219_render();
    fb_draw_big_x();
    return;
  }

  g_has_solution = true;
  log_grid("=== SOLUTION GRID ===", g_solution);
}

static void DoCheck() {
  if (!g_has_solution) {
    ESP_LOGW(TAG, "CHECK ignored: no solution yet (run START first)");
    return;
  }

  vTaskDelay(pdMS_TO_TICKS(300));

  int current[4][4] = {};
  if (!CaptureAndPredictGrid(current)) {
    ESP_LOGE(TAG, "CHECK failed: capture/predict");
    return;
  }

  log_grid("=== CURRENT GRID ===", current);
  if (board_matches_solution(current, g_solution)) {
    // 🙂 Puzzle solved correctly
    fb_draw_smiley();
  } else {
    // ❌ Show incorrect cells
    display_correct_cells(current, g_solution);
  }
}

static void PrintHelp() {
  ESP_LOGI(TAG, "Commands:");
  ESP_LOGI(TAG, "  START keyword -> capture + solve");
  ESP_LOGI(TAG, "  CHECK keyword -> capture + show correct cells");
}

// ================== vww_init / vww_task ==================
extern "C" esp_err_t vww_init(void) {
  if (s_nn) return ESP_OK;

  camera_config_t cfg = MakeCameraConfig();
  esp_err_t err = esp_camera_init(&cfg);
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "Camera init failed: 0x%x", err);
    s_camera_ok = false;
    return err;
  }
  s_camera_ok = true;

  s_nn = new NeuralNetwork();
  if (!s_nn || !s_nn->getInput() || !s_nn->getOutput()) {
    ESP_LOGE(TAG, "NN init failed");
    delete s_nn;
    s_nn = nullptr;
    return ESP_FAIL;
  }

  // MAX7219 init
  max7219_init();
  fb_clear();
  max7219_render();

  // (Optional) keep your serial installs; harmless even if unused
  uart_driver_install(UART_NUM_0, 256, 0, 0, nullptr, 0);
  usb_serial_jtag_driver_config_t usb_cfg = {};
  usb_cfg.rx_buffer_size = 256;
  usb_cfg.tx_buffer_size = 256;
  usb_serial_jtag_driver_install(&usb_cfg);

  PrintHelp();
  ESP_LOGI(TAG, "Camera + model + MAX7219 initialized");
  return ESP_OK;
}

// ✅ Controller-driven vww_task:
// - waits for notification value (CMD_START or CMD_CHECK)
// - runs DoStart/DoCheck exactly once
// - notifies controller "done"
extern "C" void vww_task(void* param) {
  (void)param;

  ESP_LOGI(TAG, "VWW task started (controller-driven)");

  while (true) {
    // Wait for controller to tell us which mode to run
    uint32_t mode = 0;
    xTaskNotifyWait(0, 0xFFFFFFFF, &mode, portMAX_DELAY);

    // Safety: ensure hardware initialized
    if (!s_camera_ok || !s_nn) {
      ESP_LOGE(TAG, "VWW task called but init not complete (camera_ok=%d nn=%p)",
               (int)s_camera_ok, (void*)s_nn);
    } else {
      if (mode == (uint32_t)CMD_START) {
        ESP_LOGI(TAG, "Mode=CMD_START -> DoStart()");
        DoStart();
      } else if (mode == (uint32_t)CMD_CHECK) {
        ESP_LOGI(TAG, "Mode=CMD_CHECK -> DoCheck()");
        DoCheck();
      } else {
        ESP_LOGW(TAG, "Unknown mode=%lu (expected %d or %d)",
                 (unsigned long)mode, (int)CMD_START, (int)CMD_CHECK);
      }
    }

    // Tell controller we're done so it can resume KWS and suspend us
    if (g_controller_handle) {
      xTaskNotifyGive(g_controller_handle);
    } else {
      ESP_LOGW(TAG, "g_controller_handle is NULL; cannot notify controller done");
    }
  }
}

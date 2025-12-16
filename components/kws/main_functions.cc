/* KWS main_functions.cc
 * - Robust on-device keyword detection without changing the model
 * - START uses consecutive streak (strong keyword)
 * - CHECK uses accumulator (handles short/weak keyword)
 * - Raw debug output every frame
 * - Sends CMD_START / CMD_CHECK to controller
 */

#include "kws/main_functions.h"
#include "audio_provider.h"
#include "command_responder.h"
#include "driver/gpio.h"
#include "driver/ledc.h"

#include "feature_provider.h"
#include "micro_model_settings.h"
#include "model.h"
#include "recognize_commands.h"
#include "oled_display.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "tensorflow/lite/core/c/common.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_log.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"

#include <cstring>
#include <stdio.h>

#include "controller.h"

// ================= HW CONFIG =================
#define BUZZER_GPIO      GPIO_NUM_4
#define LEDC_TIMER       LEDC_TIMER_0
#define LEDC_MODE        LEDC_LOW_SPEED_MODE
#define LEDC_CHANNEL     LEDC_CHANNEL_0
#define LEDC_DUTY_RES    LEDC_TIMER_8_BIT
#define LEDC_DUTY        128
#define FREQ_GO          1000
#define FREQ_STOP        500

namespace {
const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;
TfLiteTensor* model_input = nullptr;
FeatureProvider* feature_provider = nullptr;
RecognizeCommands* recognizer = nullptr;

int32_t previous_time = 0;
constexpr gpio_num_t kIndicatorGpio = GPIO_NUM_21;

// Tensor arena
constexpr int kTensorArenaSize = 50 * 1024;
uint8_t tensor_arena[kTensorArenaSize];

int8_t feature_buffer[kFeatureElementCount];
int8_t* model_input_buffer = nullptr;

// ================= DETECTION TUNING =================

// START (strong): consecutive streak logic
constexpr float kStartThreshold = 0.50f;
constexpr int   kStartStreakNeeded = 3;

// CHECK (weak): accumulator logic (does not require consecutive frames)
// We accumulate "evidence" for CHECK across a short window.
constexpr float kCheckMinFrameScore = 0.42f;      // count frames >= this
constexpr float kCheckAdd = 1.0f;                 // add evidence when frame qualifies
constexpr float kCheckDecay = 0.35f;              // decay per frame (prevents slow buildup)
constexpr float kCheckFireAt = 2.4f;              // fire when evidence reaches this

// Cooldown between triggers (prevents spamming)
constexpr int32_t kCooldownMs = 1200;

// Internal state
int start_streak = 0;
float check_evidence = 0.0f;
int32_t last_trigger_ms = -1000000;
}  // namespace

// ================= CONTROLLER =================
static inline void send_cmd_nonblocking(cmd_t cmd) {
  if (!g_cmd_q) return;
  xQueueSend(g_cmd_q, &cmd, 0);
}

// ================= BUZZER =================
static void buzzer_init() {
  ledc_timer_config_t timer = {
    .speed_mode = LEDC_MODE,
    .duty_resolution = LEDC_DUTY_RES,
    .timer_num = LEDC_TIMER,
    .freq_hz = 1000,
    .clk_cfg = LEDC_AUTO_CLK
  };
  ESP_ERROR_CHECK(ledc_timer_config(&timer));

  ledc_channel_config_t channel = {
    .gpio_num = BUZZER_GPIO,
    .speed_mode = LEDC_MODE,
    .channel = LEDC_CHANNEL,
    .intr_type = LEDC_INTR_DISABLE,
    .timer_sel = LEDC_TIMER,
    .duty = 0,
    .hpoint = 0
  };
  ESP_ERROR_CHECK(ledc_channel_config(&channel));
}

static void buzzer_tone(uint32_t freq, uint32_t ms) {
  ledc_set_freq(LEDC_MODE, LEDC_TIMER, freq);
  ledc_set_duty(LEDC_MODE, LEDC_CHANNEL, LEDC_DUTY);
  ledc_update_duty(LEDC_MODE, LEDC_CHANNEL);
  vTaskDelay(pdMS_TO_TICKS(ms));
  ledc_set_duty(LEDC_MODE, LEDC_CHANNEL, 0);
  ledc_update_duty(LEDC_MODE, LEDC_CHANNEL);
}

// ================= SETUP =================
void kws_setup() {
  model = tflite::GetModel(g_model);
  if (model->version() != TFLITE_SCHEMA_VERSION) {
    MicroPrintf("Model schema mismatch");
    return;
  }

  static tflite::MicroMutableOpResolver<10> resolver;
  resolver.AddConv2D();
  resolver.AddDepthwiseConv2D();
  resolver.AddMaxPool2D();
  resolver.AddAveragePool2D();
  resolver.AddFullyConnected();
  resolver.AddSoftmax();
  resolver.AddReshape();
  resolver.AddQuantize();
  resolver.AddDequantize();
  resolver.AddPad();

  static tflite::MicroInterpreter static_interpreter(
      model, resolver, tensor_arena, kTensorArenaSize);
  interpreter = &static_interpreter;

  if (interpreter->AllocateTensors() != kTfLiteOk) {
    MicroPrintf("AllocateTensors failed");
    return;
  }

  model_input = interpreter->input(0);
  model_input_buffer = tflite::GetTensorData<int8_t>(model_input);

  static FeatureProvider fp(kFeatureElementCount, feature_buffer);
  feature_provider = &fp;

  static RecognizeCommands rc;
  recognizer = &rc;

  gpio_config_t io_conf = {};
  io_conf.mode = GPIO_MODE_OUTPUT;
  io_conf.pin_bit_mask = 1ULL << kIndicatorGpio;
  gpio_config(&io_conf);
  gpio_set_level(kIndicatorGpio, 0);

  buzzer_init();
  buzzer_tone(1000, 80);

  previous_time = 0;
  start_streak = 0;
  check_evidence = 0.0f;
  last_trigger_ms = -1000000;

  MicroPrintf("KWS ready");
}

// ================= MAIN LOOP =================
void kws_run_once() {
  int32_t now = LatestAudioTimestamp();
  int slices = 0;

  if (feature_provider->PopulateFeatureData(previous_time, now, &slices) != kTfLiteOk) return;
  previous_time = now;
  if (slices == 0) return;

  memcpy(model_input_buffer, feature_buffer, kFeatureElementCount);

  if (interpreter->Invoke() != kTfLiteOk) return;

  TfLiteTensor* output = interpreter->output(0);

  const char* label = nullptr;
  float score = 0.0f;
  bool dummy = false;

  if (recognizer->ProcessLatestResults(output, now, &label, &score, &dummy) != kTfLiteOk) {
    return;
  }

  // // Raw debug print
  // MicroPrintf("KWS raw: %s (%.2f) chkE=%.2f st=%d",
  //             label ? label : "null",
  //             score,
  //             (double)check_evidence,
  //             start_streak);

  if (!label) return;

  // Cooldown
  if ((now - last_trigger_ms) < kCooldownMs) {
    start_streak = 0;
    check_evidence = 0.0f;
    return;
  }

  // Ignore non-keywords
  if (!strcmp(label, "unknown") || !strcmp(label, "silence")) {
    // decay check evidence even during unknown to avoid sticky accumulation
    check_evidence = (check_evidence > kCheckDecay) ? (check_evidence - kCheckDecay) : 0.0f;
    start_streak = 0;
    return;
  }

  // ---------- START logic (consecutive) ----------
  if (!strcmp(label, "start") && score >= kStartThreshold) {
    start_streak++;
  } else {
    start_streak = 0;
  }

  // ---------- CHECK logic (accumulator) ----------
  // Always decay a bit each frame so it only triggers on a recent burst.
  check_evidence = (check_evidence > kCheckDecay) ? (check_evidence - kCheckDecay) : 0.0f;

  if (!strcmp(label, "check") && score >= kCheckMinFrameScore) {
    check_evidence += kCheckAdd;
  }

  // Fire START
  if (start_streak >= kStartStreakNeeded) {
    start_streak = 0;
    check_evidence = 0.0f;
    last_trigger_ms = now;

    MicroPrintf("===== START DETECTED ===== score=%.2f", score);
    buzzer_tone(FREQ_GO, 300);
    oled_display_command("START", (uint8_t)(score * 100));
    send_cmd_nonblocking(CMD_START);
    return;
  }

  // Fire CHECK
  if (check_evidence >= kCheckFireAt) {
    start_streak = 0;
    check_evidence = 0.0f;
    last_trigger_ms = now;

    MicroPrintf("===== CHECK DETECTED ===== score=%.2f", score);
    buzzer_tone(FREQ_STOP, 300);
    oled_display_command("CHECK", (uint8_t)(score * 100));
    send_cmd_nonblocking(CMD_CHECK);
    return;
  }
}

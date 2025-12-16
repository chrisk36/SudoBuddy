/* Audio Provider for TensorFlow Lite Micro KWS (ESP32-S3 PDM)
 *
 * Correct implementation:
 * - Captures continuous PDM audio via I2S PDM RX
 * - Stores samples into a PCM circular history buffer
 * - Implements GetAudioSamples(start_ms, duration_ms) correctly (time-indexed)
 * - Returns exactly kMaxAudioSampleSize samples (zero-padded if needed)
 */

#include "audio_provider.h"

#include <cstring>
#include <cstdint>

#include "driver/i2s_pdm.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#include "micro_model_settings.h"

static const char* TAG = "audio_provider";

// -------------------- Constants --------------------
constexpr int kSampleRate = kAudioSampleFrequency;     // 16000
constexpr int kBytesPerSample = sizeof(int16_t);

// Keep 2 seconds of audio history (enough for rolling features)
constexpr int kPcmHistorySamples = kSampleRate * 2;    // 32000 samples

// Chunk size to read from I2S PDM
constexpr int kPdmBytesPerRead = 3200;

// XIAO ESP32-S3 Sense PDM pins
static constexpr gpio_num_t PDM_CLK = GPIO_NUM_42;
static constexpr gpio_num_t PDM_DIN = GPIO_NUM_41;

// -------------------- Globals --------------------

// Circular PCM history
static int16_t g_pcm_history[kPcmHistorySamples];
static volatile uint32_t g_pcm_write_index = 0;   // [0..kPcmHistorySamples)
static volatile uint64_t g_total_pcm_samples = 0; // monotonically increases

// Output buffer returned to FeatureProvider
static int16_t g_audio_output_buffer[kMaxAudioSampleSize];

// Latest timestamp in ms
static volatile int32_t g_latest_audio_timestamp = 0;

// I2S channel + read buffer
static i2s_chan_handle_t g_rx_chan = nullptr;
static uint8_t g_pdm_read_buffer[kPdmBytesPerRead];

// Init flag
static bool g_audio_initialized = false;

// -------------------- I2S PDM init --------------------
static void pdm_init() {
  if (g_rx_chan != nullptr) return;

  i2s_chan_config_t chan_cfg =
      I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
  chan_cfg.dma_desc_num = 6;
  chan_cfg.dma_frame_num = 512;

  ESP_ERROR_CHECK(i2s_new_channel(&chan_cfg, nullptr, &g_rx_chan));

  i2s_pdm_rx_config_t pdm_cfg = {
      .clk_cfg  = I2S_PDM_RX_CLK_DEFAULT_CONFIG(kSampleRate),
      .slot_cfg = I2S_PDM_RX_SLOT_DEFAULT_CONFIG(
          I2S_DATA_BIT_WIDTH_16BIT, I2S_SLOT_MODE_MONO),
      .gpio_cfg = {
          .clk = PDM_CLK,
          .din = PDM_DIN,
          .invert_flags = { .clk_inv = false },
      },
  };

  ESP_ERROR_CHECK(i2s_channel_init_pdm_rx_mode(g_rx_chan, &pdm_cfg));
  ESP_ERROR_CHECK(i2s_channel_enable(g_rx_chan));

  ESP_LOGI(TAG, "PDM initialized (CLK=%d DIN=%d)", PDM_CLK, PDM_DIN);
}

// -------------------- Capture task --------------------
static void CaptureSamples(void* arg) {
  (void)arg;
  pdm_init();
  ESP_LOGI(TAG, "Audio capture task started");

  while (true) {
    size_t bytes_read = 0;

    esp_err_t err = i2s_channel_read(
        g_rx_chan,
        g_pdm_read_buffer,
        sizeof(g_pdm_read_buffer),
        &bytes_read,
        portMAX_DELAY);

    if (err != ESP_OK || bytes_read == 0) {
      continue;
    }

    int samples_read = bytes_read / kBytesPerSample;
    int16_t* samples = reinterpret_cast<int16_t*>(g_pdm_read_buffer);

    for (int i = 0; i < samples_read; ++i) {
      g_pcm_history[g_pcm_write_index] = samples[i];
      g_pcm_write_index = (g_pcm_write_index + 1) % kPcmHistorySamples;
      g_total_pcm_samples++;
    }

    g_latest_audio_timestamp =
        (g_total_pcm_samples * 1000) / kSampleRate;
  }
}

// -------------------- Init recording --------------------
static TfLiteStatus InitAudioRecording() {
  ESP_LOGI(TAG, "Init audio recording (history=%d samples ~ %.2fs)",
           kPcmHistorySamples,
           (float)kPcmHistorySamples / (float)kSampleRate);

  g_pcm_write_index = 0;
  g_total_pcm_samples = 0;
  g_latest_audio_timestamp = 0;

  xTaskCreatePinnedToCore(
      CaptureSamples,
      "CaptureSamples",
      4096,
      nullptr,
      10,
      nullptr,
      1);

  // Wait for audio to start flowing
  int retries = 0;
  while (g_latest_audio_timestamp == 0 && retries < 150) {
    vTaskDelay(pdMS_TO_TICKS(10));
    retries++;
  }

  if (g_latest_audio_timestamp == 0) {
    ESP_LOGE(TAG, "Audio init timeout (no samples)");
    return kTfLiteError;
  }

  ESP_LOGI(TAG, "Audio recording started");
  return kTfLiteOk;
}

// -------------------- Public API --------------------
TfLiteStatus GetAudioSamples(int start_ms, int duration_ms,
                             int* audio_samples_size, int16_t** audio_samples) {
  if (!g_audio_initialized) {
    if (InitAudioRecording() != kTfLiteOk) {
      return kTfLiteError;
    }
    g_audio_initialized = true;
  }

  // Always return exactly kMaxAudioSampleSize samples
  *audio_samples_size = kMaxAudioSampleSize;
  *audio_samples = g_audio_output_buffer;

  // Zero-fill output first (important!)
  memset(g_audio_output_buffer, 0, sizeof(g_audio_output_buffer));

  // How many samples does the caller want? (usually 30ms -> 480 samples)
  const int requested_samples =
      (duration_ms * kSampleRate) / 1000;

  // Convert start time (ms) -> absolute sample index
  uint64_t start_sample =
      (static_cast<uint64_t>(start_ms) * kSampleRate) / 1000;

  // Snapshot counters
  uint64_t total = g_total_pcm_samples;
  uint32_t write_idx = g_pcm_write_index;

  if (start_sample >= total) {
    // Asked for future audio
    return kTfLiteOk;
  }

  // Oldest sample we still have in history
  uint64_t oldest_available =
      (total > kPcmHistorySamples) ? (total - kPcmHistorySamples) : 0;

  // If too old, clamp
  if (start_sample < oldest_available) {
    start_sample = oldest_available;
  }

  int samples_to_copy = requested_samples;
  if (samples_to_copy > kMaxAudioSampleSize) {
    samples_to_copy = kMaxAudioSampleSize;
  }

  // Compute where "oldest_available" lives in circular buffer
  // The buffer contains [oldest_available .. total-1]
  uint32_t base =
      (write_idx + kPcmHistorySamples -
       static_cast<uint32_t>(total - oldest_available)) %
      kPcmHistorySamples;

  // Copy samples
  for (int i = 0; i < samples_to_copy; ++i) {
    uint64_t abs_sample = start_sample + i;
    if (abs_sample >= total) break;

    uint64_t offset = abs_sample - oldest_available;
    uint32_t idx = (base + static_cast<uint32_t>(offset)) % kPcmHistorySamples;

    g_audio_output_buffer[i] = g_pcm_history[idx];
  }

  return kTfLiteOk;
}

int32_t LatestAudioTimestamp() {
  return g_latest_audio_timestamp;
}

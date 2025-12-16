#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/queue.h"

#include "esp_err.h"
#include "esp_log.h"

#include "kws/kws.h"
#include "vww/vww.h"

// Controller queue + cmd_t
#include "controller.h"

static const char *TAG = "multi_tenant";

// Task handles
static TaskHandle_t kws_handle = NULL;
static TaskHandle_t vww_handle = NULL;
static TaskHandle_t controller_handle = NULL;

// Visible to vww_task so it can notify "done"
TaskHandle_t g_controller_handle = NULL;

// ---------------- Task starters ----------------
static void start_kws_task(void) {
  xTaskCreatePinnedToCore(
      kws_task,
      "kws_task",
      8192,
      NULL,
      4,
      &kws_handle,
      0);
}

static void start_vww_task(void) {
  xTaskCreatePinnedToCore(
      vww_task,
      "vww_task",
      12288,
      NULL,
      5,
      &vww_handle,
      1);
}

// ---------------- Controller ----------------
static void controller_task(void *arg) {
  (void)arg;
  ESP_LOGI(TAG, "Controller task started");

  if (!g_cmd_q) {
    ESP_LOGE(TAG, "g_cmd_q is NULL (did you call controller_init?)");
    vTaskDelete(NULL);
    return;
  }

  while (1) {
    cmd_t cmd = CMD_NONE;

    // Wait for KWS command
    if (xQueueReceive(g_cmd_q, &cmd, portMAX_DELAY) != pdTRUE) {
      continue;
    }

    if (cmd != CMD_START && cmd != CMD_CHECK) {
      ESP_LOGW(TAG, "Ignoring unknown cmd=%d", (int)cmd);
      continue;
    }

    ESP_LOGI(TAG, "Received cmd=%d", (int)cmd);

    // 1) Suspend KWS
    if (kws_handle) {
      vTaskSuspend(kws_handle);
      ESP_LOGI(TAG, "KWS suspended");
    }

    // 2) Resume + notify VWW
    if (!vww_handle) {
      ESP_LOGE(TAG, "VWW task handle missing");
      if (kws_handle) vTaskResume(kws_handle);
      continue;
    }

    vTaskResume(vww_handle);
    xTaskNotify(vww_handle, (uint32_t)cmd, eSetValueWithOverwrite);
    ESP_LOGI(TAG, "VWW resumed + notified");

    // 3) Wait for VWW to finish
    ulTaskNotifyTake(pdTRUE, portMAX_DELAY);

    // 4) Suspend VWW, resume KWS
    vTaskSuspend(vww_handle);
    ESP_LOGI(TAG, "VWW suspended");

    vTaskResume(kws_handle);
    ESP_LOGI(TAG, "KWS resumed");
  }
}

// ---------------- app_main ----------------
void app_main(void) {
  ESP_LOGI(TAG, "Booting multi-tenant (KWS <-> VWW)");

  // Queue for KWS → controller
  controller_init();

  // Controller first
  xTaskCreatePinnedToCore(
      controller_task,
      "controller_task",
      4096,
      NULL,
      6,
      &controller_handle,
      0);
  g_controller_handle = controller_handle;

  // KWS
  ESP_LOGI(TAG, "Initializing KWS");
  kws_init();
  start_kws_task();

  // VWW
  ESP_LOGI(TAG, "Initializing VWW");
  esp_err_t err = vww_init();
  if (err != ESP_OK) {
    ESP_LOGE(TAG, "VWW init failed: 0x%x", err);
  } else {
    start_vww_task();
    vTaskSuspend(vww_handle);  // IMPORTANT
    ESP_LOGI(TAG, "VWW initialized and suspended");
  }

  ESP_LOGI(TAG, "System ready: say START or CHECK");
}
#pragma once

#include "freertos/FreeRTOS.h"
#include "freertos/queue.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
  CMD_NONE  = 0,
  CMD_START = 1,
  CMD_CHECK = 2
} cmd_t;

// Global command queue (created in controller_init)
extern QueueHandle_t g_cmd_q;

// Initialize controller infrastructure (queue only)
void controller_init(void);

#ifdef __cplusplus
}
#endif

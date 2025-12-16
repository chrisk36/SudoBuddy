#include "controller.h"

QueueHandle_t g_cmd_q = NULL;

void controller_init(void) {
  g_cmd_q = xQueueCreate(8, sizeof(cmd_t));
}

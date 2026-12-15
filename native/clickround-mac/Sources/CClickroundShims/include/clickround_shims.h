#ifndef CLICKROUND_SHIMS_H
#define CLICKROUND_SHIMS_H

#include <stddef.h>
#include <sys/types.h>

int clickround_shm_open(const char *name, int oflag, mode_t mode);
void clickround_memory_barrier(void);
size_t clickround_pshm_namlen(void);

#endif

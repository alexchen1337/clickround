#include "clickround_shims.h"

#include <fcntl.h>
#include <stdatomic.h>
#include <sys/mman.h>
#ifdef __APPLE__
#include <sys/posix_shm.h>
#endif

int clickround_shm_open(const char *name, int oflag, mode_t mode) {
    return shm_open(name, oflag, mode);
}

void clickround_memory_barrier(void) {
    atomic_thread_fence(memory_order_seq_cst);
}

size_t clickround_pshm_namlen(void) {
#ifdef PSHMNAMLEN
    return (size_t)PSHMNAMLEN;
#else
    return 31;
#endif
}

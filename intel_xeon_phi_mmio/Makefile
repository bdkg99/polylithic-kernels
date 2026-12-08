CC = gcc
ARCH := $(shell uname -m)
ifeq ($(ARCH),x86_64)
  SIMD_FLAGS = -mavx2 -mfma
else
  SIMD_FLAGS =
endif
CFLAGS = -O3 -Wall -Wextra -std=c11 $(SIMD_FLAGS)

all: knc_mmio_driver imci_vector_kernel

knc_mmio_driver: knc_mmio_driver.c knc_imci_driver.c knc_attention_imci.S knc_attention_imci.h
	$(CC) $(CFLAGS) -o knc_mmio_driver knc_mmio_driver.c knc_imci_driver.c knc_attention_imci.S -lm

imci_vector_kernel: imci_vector_kernel.c
	$(CC) $(CFLAGS) -o imci_vector_kernel imci_vector_kernel.c -lm

test: knc_mmio_driver
	./knc_mmio_driver

clean:
	rm -f knc_mmio_driver imci_vector_kernel

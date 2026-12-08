CC = gcc
CFLAGS = -O3 -Wall -Wextra -std=c11

all: k80_dual_gpu_driver

k80_dual_gpu_driver: k80_dual_gpu_driver.c
	$(CC) $(CFLAGS) -o k80_dual_gpu_driver k80_dual_gpu_driver.c -ldl -lm

test: k80_dual_gpu_driver
	./k80_dual_gpu_driver

clean:
	rm -f k80_dual_gpu_driver

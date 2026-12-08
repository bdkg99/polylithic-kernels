CC = gcc
CFLAGS = -O3 -Wall -Wextra -std=c11

all: maxwell_bypass_driver

maxwell_bypass_driver: maxwell_bypass_driver.c
	$(CC) $(CFLAGS) -o maxwell_bypass_driver maxwell_bypass_driver.c -ldl -lm

test: maxwell_bypass_driver
	./maxwell_bypass_driver --ptx maxwell_fused_gemv.ptx

clean:
	rm -f maxwell_bypass_driver

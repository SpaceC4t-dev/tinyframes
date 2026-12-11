# tinyframes: tinyrife (frame interpolation) and tinyesrgan (upscaling), each on the GPU or CPU.
# Needs a C compiler, make and sh.
CC     ?= cc
CFLAGS ?= -O3
B      ?= build
OUT    ?= .
WARN   := -Wall -Wextra -Wshadow -Wformat=2 -Wundef -Wpointer-arith -Wcast-align -Wstrict-prototypes
SAN    := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
INC    := -Isrc/common -isystem third_party   # stb: system headers, so lint checks only our code
# only the cpu.c files are built for AVX2; they check the CPU at run time
CPU    := -march=x86-64-v3 -fopenmp
HDRS   := $(wildcard src/*/*.h third_party/*.h)
COMMON := $(B)/common/common.o $(B)/common/glctx.o
RIFE   := $(B)/rife/main.o $(B)/rife/gl.o $(B)/rife/cpu.o
ESRGAN := $(B)/esrgan/main.o $(B)/esrgan/model.o $(B)/esrgan/gl.o $(B)/esrgan/cpu.o

all: $(OUT)/tinyrife $(OUT)/tinyesrgan

$(OUT)/tinyrife: $(RIFE) $(COMMON)
	$(CC) $(CFLAGS) $^ -o $@ -fopenmp -pthread -ldl -lm
$(OUT)/tinyesrgan: $(ESRGAN) $(COMMON)
	$(CC) $(CFLAGS) $^ -o $@ -fopenmp -pthread -ldl -lm

$(B)/common/%.o: src/common/%.c $(HDRS) | $(B)/common
	$(CC) $(CFLAGS) -pthread $(INC) -c $< -o $@
$(B)/rife/%.o: src/rife/%.c $(HDRS) | $(B)/rife
	$(CC) $(CFLAGS) -pthread $(INC) -Isrc/rife -I$(B)/rife -c $< -o $@
$(B)/rife/cpu.o: src/rife/cpu.c $(HDRS) | $(B)/rife
	$(CC) $(CFLAGS) $(CPU) -pthread $(INC) -Isrc/rife -c $< -o $@
$(B)/esrgan/%.o: src/esrgan/%.c $(HDRS) | $(B)/esrgan
	$(CC) $(CFLAGS) -pthread $(INC) -Isrc/esrgan -I$(B)/esrgan -c $< -o $@
# main.c resizes in parallel (-s 2/3, alpha)
$(B)/esrgan/main.o: src/esrgan/main.c $(HDRS) | $(B)/esrgan
	$(CC) $(CFLAGS) -fopenmp -pthread $(INC) -Isrc/esrgan -c $< -o $@
$(B)/esrgan/cpu.o: src/esrgan/cpu.c $(HDRS) | $(B)/esrgan
	$(CC) $(CFLAGS) $(CPU) -pthread $(INC) -Isrc/esrgan -c $< -o $@
$(B)/rife/gl.o: $(B)/rife/shaders.h
$(B)/esrgan/gl.o: $(B)/esrgan/shaders.h

# each program's GLSL embedded as C strings
$(B)/%/shaders.h: src/%/shaders/* src/common/shaders/* src/common/embed.sh | $(B)/%
	src/common/embed.sh $@ src/$*/shaders src/common/shaders

# --- tests ---

# each command line against a fake backend: file handling and error paths, no model and no GPU
$(B)/rife/fake: src/rife/main.c src/common/common.c tests/rife/fake.c $(HDRS) | $(B)/rife
	$(CC) $(CFLAGS) -pthread $(INC) -Isrc/rife src/rife/main.c src/common/common.c tests/rife/fake.c -o $@ -lm
$(B)/esrgan/fake: src/esrgan/main.c src/common/common.c tests/esrgan/fake.c $(HDRS) | $(B)/esrgan
	$(CC) $(CFLAGS) -pthread $(INC) -Isrc/esrgan src/esrgan/main.c src/common/common.c tests/esrgan/fake.c -o $@ -lm

$(B)/rife/test_kernels: tests/rife/test_kernels.c src/rife/cpu.c $(HDRS) | $(B)/rife
	$(CC) $(CFLAGS) $(CPU) -pthread $(INC) -Isrc/rife $< -o $@ -lm

# the checker is not under test itself
$(B)/pngdiff: tests/pngdiff.c $(HDRS) | $(B)/common
	$(CC) -O2 $(INC) $< -o $@ -lm

# kernel unit tests (no model needed), then end-to-end tests (need ./fetch_models.sh; GPU tests skip without GL 4.3)
test: test-rife test-esrgan
test-rife: $(OUT)/tinyrife $(B)/rife/fake $(B)/rife/test_kernels $(B)/pngdiff
	$(B)/rife/test_kernels
	BUILD=$(B)/rife PNGDIFF=$(B)/pngdiff BIN=$(OUT)/tinyrife tests/rife/run.sh
test-esrgan: $(OUT)/tinyesrgan $(B)/esrgan/fake $(B)/pngdiff
	BUILD=$(B)/esrgan PNGDIFF=$(B)/pngdiff BIN=$(OUT)/tinyesrgan tests/esrgan/run.sh

# the whole test suite again under AddressSanitizer + UBSan
sanitize:
	$(MAKE) B=build/san OUT=build/san CFLAGS='$(SAN)' test

# warnings as errors (no conversion warnings: too noisy for numeric code)
lint: $(B)/rife/shaders.h $(B)/esrgan/shaders.h
	$(CC) $(WARN) -Werror -pthread $(INC) -fsyntax-only src/common/*.c tests/pngdiff.c
	$(CC) $(WARN) -Werror $(CPU) -pthread $(INC) -Isrc/rife -I$(B)/rife -fsyntax-only src/rife/*.c tests/rife/*.c
	$(CC) $(WARN) -Werror $(CPU) -pthread $(INC) -Isrc/esrgan -I$(B)/esrgan -fsyntax-only src/esrgan/*.c tests/esrgan/*.c

$(B)/common $(B)/rife $(B)/esrgan:
	mkdir -p $@

clean:
	rm -rf build tinyrife tinyesrgan

.PHONY: all test test-rife test-esrgan sanitize lint clean

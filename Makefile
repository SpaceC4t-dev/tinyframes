# tinyrife: RIFE v4.6 in C, one binary with a GPU (src/gl.c) and a CPU (src/cpu.c) backend.
# Needs a C compiler, make and sh.
CC     ?= cc
CFLAGS ?= -O3
B      ?= build
BIN    ?= tinyrife
WARN   := -Wall -Wextra -Wshadow -Wformat=2 -Wundef -Wpointer-arith -Wcast-align -Wstrict-prototypes
SAN    := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
INC    := -Isrc -Ithird_party -I$(B)
# only cpu.c is built for AVX2; it checks the CPU at run time
CPU    := -march=x86-64-v3 -fopenmp
HDRS   := $(wildcard src/*.h third_party/*.h)
OBJS   := $(B)/main.o $(B)/common.o $(B)/glctx.o $(B)/gl.o $(B)/cpu.o

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $@ -fopenmp -pthread -ldl -lm

$(B)/%.o: src/%.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) -pthread $(INC) -c $< -o $@
$(B)/cpu.o: src/cpu.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) $(CPU) -pthread $(INC) -c $< -o $@
$(B)/gl.o: $(B)/shaders.h

# GLSL in shaders/ embedded as C strings
$(B)/shaders.h: $(wildcard shaders/*) | $(B)
	shaders/embed.sh $@

# --- tests ---

# the CLI against a fake backend ("interpolation" = linear blend of the two frames): file handling, threading and error
# paths with exactly predictable output, no model and no GPU
$(B)/fake: src/main.c src/common.c tests/fake.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) -pthread $(INC) src/main.c src/common.c tests/fake.c -o $@ -lm

$(B)/test_kernels: tests/test_kernels.c src/cpu.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) $(CPU) -pthread $(INC) $< -o $@ -lm

# the checker is not under test itself
$(B)/pngdiff: tests/pngdiff.c $(HDRS) | $(B)
	$(CC) -O2 $(INC) $< -o $@ -lm

# kernel unit tests (no model needed), then end-to-end tests (need ./fetch_model.sh; GPU tests skip without GL 4.3)
test: $(BIN) $(B)/fake $(B)/test_kernels $(B)/pngdiff
	$(B)/test_kernels
	BUILD=$(B) BIN=./$(BIN) tests/run.sh

# the whole test suite again under AddressSanitizer + UBSan
sanitize:
	$(MAKE) B=build/san BIN=build/san/tinyrife CFLAGS='$(SAN)' test

# warnings as errors (no conversion warnings: too noisy for numeric code)
lint: $(B)/shaders.h
	$(CC) $(WARN) -Werror $(CPU) -pthread $(INC) -fsyntax-only src/*.c tests/*.c

$(B):
	mkdir -p $@

clean:
	rm -rf build $(BIN)

.PHONY: all test sanitize lint clean

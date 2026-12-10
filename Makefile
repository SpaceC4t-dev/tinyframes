# tinyesrgan: Real-ESRGAN in C on OpenGL 4.3 compute shaders. Needs a C compiler, make and sh.
CC     ?= cc
CFLAGS ?= -O3
B      ?= build
BIN    ?= tinyesrgan
WARN   := -Wall -Wextra -Wshadow -Wformat=2 -Wundef -Wpointer-arith -Wcast-align -Wstrict-prototypes
SAN    := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
INC    := -Isrc -Ithird_party -I$(B)
HDRS   := $(wildcard src/*.h third_party/*.h)
OBJS   := $(B)/main.o $(B)/common.o $(B)/glctx.o $(B)/gl.o

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) $(OBJS) -o $@ -pthread -ldl -lm

$(B)/%.o: src/%.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) -pthread $(INC) -c $< -o $@
$(B)/gl.o: $(B)/shaders.h

# GLSL in shaders/ embedded as C strings
$(B)/shaders.h: $(wildcard shaders/*) | $(B)
	shaders/embed.sh $@

# --- tests ---

# the CLI against a fake backend ("upscaling" = nearest 4x): file handling and error paths, no model and no GPU
$(B)/fake: src/main.c src/common.c tests/fake.c $(HDRS) | $(B)
	$(CC) $(CFLAGS) -pthread $(INC) src/main.c src/common.c tests/fake.c -o $@ -lm

# the checker is not under test itself
$(B)/pngdiff: tests/pngdiff.c $(HDRS) | $(B)
	$(CC) -O2 $(INC) $< -o $@ -lm

# end-to-end tests (the model part needs ./fetch_model.sh and a GL 4.3 GPU)
test: $(BIN) $(B)/fake $(B)/pngdiff
	BUILD=$(B) BIN=./$(BIN) tests/run.sh

# the whole test suite again under AddressSanitizer + UBSan
sanitize:
	$(MAKE) B=build/san BIN=build/san/tinyesrgan CFLAGS='$(SAN)' test

lint: $(B)/shaders.h
	$(CC) $(WARN) -Werror -pthread $(INC) -fsyntax-only src/*.c tests/*.c

$(B):
	mkdir -p $@

clean:
	rm -rf build $(BIN)

.PHONY: all test sanitize lint clean

# tinyframes: tinyrife (frame interpolation) and tinyesrgan (upscaling), each on the GPU or CPU.
# Needs a C compiler, make and sh. For Windows, cross-compile with mingw-w64: make CC=x86_64-w64-mingw32-gcc
CC     ?= cc
CFLAGS ?= -O3
B      ?= build
OUT    ?= .
WARN   := -Wall -Wextra -Wshadow -Wformat=2 -Wundef -Wpointer-arith -Wcast-align -Wstrict-prototypes
SAN    := -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer
VERSION ?= $(shell git describe --tags --always --dirty 2>/dev/null || echo dev)
INC    := -Isrc/common -isystem third_party   # stb: system headers, so lint checks only our code
# only the cpu.c files are built for AVX2; they check the CPU at run time
CPU    := -march=x86-64-v3 -fopenmp
HDRS   := $(wildcard src/*/*.h third_party/*.h)
COMMON := $(B)/common/common.o $(B)/common/glctx.o $(B)/common/png.o $(B)/common/video.o
RIFE   := $(B)/rife/main.o $(B)/rife/gl.o $(B)/rife/cpu.o
ESRGAN := $(B)/esrgan/main.o $(B)/esrgan/model.o $(B)/esrgan/gl.o $(B)/esrgan/cpu.o

ifneq ($(findstring mingw,$(shell $(CC) -dumpmachine)),)
PLATFORM := windows-x64
# mingw's own printf: msvcrt's knows neither %zu nor %lld
INC    += -D__USE_MINGW_ANSI_STDIO=1
# Windows: self-contained .exe files (OpenMP, threads and C runtime linked in) with a manifest for UTF-8 paths
EXE    := .exe
LIBS   := -static -lopengl32 -lgdi32 -lshell32 -lm
COMMON += $(B)/common/win.o
WINDRES ?= $(subst gcc,windres,$(CC))
STRIP  ?= $(subst gcc,strip,$(CC))
# GCC spills AVX registers with aligned moves, but Windows aligns the stack to 16 bytes only (GCC bug 54412): have the
# assembler make every vector move unaligned, which costs nothing on AVX2 CPUs
CPU    += -Wa,-muse-unaligned-vector-move
else
PLATFORM := linux-x64
EXE    :=
LIBS   := -ldl -lm
endif
STRIP  ?= strip
# OpenMP when linking; `make OMP=-Wl,-Bstatic,-lgomp,-Bdynamic` links libgomp in, as the release builds do
OMP    ?= -fopenmp

all: $(OUT)/tinyrife$(EXE) $(OUT)/tinyesrgan$(EXE)

$(OUT)/tinyrife$(EXE): $(RIFE) $(COMMON)
	$(CC) $(CFLAGS) $^ -o $@ $(OMP) -pthread $(LIBS)
$(OUT)/tinyesrgan$(EXE): $(ESRGAN) $(COMMON)
	$(CC) $(CFLAGS) $^ -o $@ $(OMP) -pthread $(LIBS)
$(B)/common/win.o: src/common/win.rc src/common/win.manifest | $(B)/common
	$(WINDRES) $< -o $@

$(B)/common/%.o: src/common/%.c $(HDRS) | $(B)/common
	$(CC) $(CFLAGS) -pthread $(INC) -c $< -o $@
$(B)/rife/main.o $(B)/esrgan/main.o: CFLAGS += -DTF_VERSION='"$(VERSION)"'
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
FAKE_COMMON := src/common/common.c src/common/png.c src/common/video.c
$(B)/rife/fake$(EXE): src/rife/main.c $(FAKE_COMMON) tests/rife/fake.c $(HDRS) | $(B)/rife
	$(CC) $(CFLAGS) -pthread $(INC) -Isrc/rife src/rife/main.c $(FAKE_COMMON) tests/rife/fake.c -o $@ $(LIBS)
$(B)/esrgan/fake$(EXE): src/esrgan/main.c $(FAKE_COMMON) tests/esrgan/fake.c $(HDRS) | $(B)/esrgan
	$(CC) $(CFLAGS) -pthread $(INC) -Isrc/esrgan src/esrgan/main.c $(FAKE_COMMON) tests/esrgan/fake.c -o $@ $(LIBS)

# PNG encoder round trips through stb_image
$(B)/test_png$(EXE): tests/test_png.c src/common/png.c $(HDRS) | $(B)/common
	$(CC) $(CFLAGS) $(INC) tests/test_png.c src/common/png.c -o $@ $(LIBS)

$(B)/rife/test_kernels$(EXE): tests/rife/test_kernels.c src/rife/cpu.c $(HDRS) | $(B)/rife
	$(CC) $(CFLAGS) $(CPU) -pthread $(INC) -Isrc/rife $< -o $@ $(LIBS)

# stand-ins for ffmpeg and ffprobe: the video tests put them first on PATH
$(B)/fakeffmpeg/ffmpeg$(EXE): tests/fakeffmpeg/fake.c | $(B)/fakeffmpeg
	$(CC) -O2 $< -o $@
$(B)/fakeffmpeg/ffprobe$(EXE): tests/fakeffmpeg/fake.c | $(B)/fakeffmpeg
	$(CC) -O2 -DPROBE $< -o $@
FAKEFF := $(B)/fakeffmpeg/ffmpeg$(EXE) $(B)/fakeffmpeg/ffprobe$(EXE)

# the checker is not under test itself
$(B)/pngdiff$(EXE): tests/pngdiff.c $(HDRS) | $(B)/common
	$(CC) -O2 $(INC) $< -o $@ $(LIBS)

# kernel unit tests (no model needed), then end-to-end tests (need ./fetch_models.sh; GPU tests skip without GL 4.3)
test: test-png test-rife test-esrgan
test-png: $(B)/test_png$(EXE)
	$(B)/test_png
test-rife: $(OUT)/tinyrife$(EXE) $(B)/rife/fake$(EXE) $(B)/rife/test_kernels$(EXE) $(B)/pngdiff$(EXE) $(FAKEFF)
	$(B)/rife/test_kernels
	BUILD=$(B)/rife FAKEFF=$(B)/fakeffmpeg PNGDIFF=$(B)/pngdiff BIN=$(OUT)/tinyrife tests/rife/run.sh
test-esrgan: $(OUT)/tinyesrgan$(EXE) $(B)/esrgan/fake$(EXE) $(B)/pngdiff$(EXE) $(FAKEFF)
	BUILD=$(B)/esrgan FAKEFF=$(B)/fakeffmpeg PNGDIFF=$(B)/pngdiff BIN=$(OUT)/tinyesrgan tests/esrgan/run.sh

# the whole test suite again under AddressSanitizer + UBSan
sanitize:
	$(MAKE) B=build/san OUT=build/san CFLAGS='$(SAN)' test

# warnings as errors (no conversion warnings: too noisy for numeric code)
lint: $(B)/rife/shaders.h $(B)/esrgan/shaders.h
	$(CC) $(WARN) -Werror -pthread $(INC) -fsyntax-only src/common/*.c tests/pngdiff.c tests/test_png.c
	$(CC) $(WARN) -Werror $(CPU) -pthread $(INC) -Isrc/rife -I$(B)/rife -fsyntax-only src/rife/*.c tests/rife/*.c
	$(CC) $(WARN) -Werror $(CPU) -pthread $(INC) -Isrc/esrgan -I$(B)/esrgan -fsyntax-only src/esrgan/*.c tests/esrgan/*.c
	$(CC) $(WARN) -Werror -fsyntax-only tests/fakeffmpeg/fake.c

# --- release archive: dist/tinyframes-VERSION-linux-x64.tar.gz or -windows-x64.zip, programs and models ---

PKG    := tinyframes-$(VERSION)-$(PLATFORM)
MODELS := rife-v4.6/flownet.bin realesr-animevideov3-x4.bin realesrgan-x4plus.bin realesrgan-x4plus-anime.bin \
          licenses/Practical-RIFE.txt licenses/rife-ncnn-vulkan.txt licenses/Real-ESRGAN.txt
LICS   := third_party/licenses/stb.txt $(if $(EXE),third_party/licenses/winpthreads.txt)

dist: all
	@for f in $(MODELS); do [ -f models/$$f ] || { echo "missing models/$$f: run ./fetch_models.sh"; exit 1; }; done
	rm -rf $(B)/$(PKG) && mkdir -p $(B)/$(PKG)/models/rife-v4.6 $(B)/$(PKG)/models/licenses $(B)/$(PKG)/licenses dist
	cp $(OUT)/tinyrife$(EXE) $(OUT)/tinyesrgan$(EXE) $(B)/$(PKG)/
	$(STRIP) $(B)/$(PKG)/tinyrife$(EXE) $(B)/$(PKG)/tinyesrgan$(EXE)
	for f in $(MODELS); do cp models/$$f $(B)/$(PKG)/models/$$f; done
	cp $(LICS) $(B)/$(PKG)/licenses/
	cp LICENSE $(B)/$(PKG)/LICENSE.txt
	cp docs/release.md $(B)/$(PKG)/README.md
	cp docs/rife.md $(B)/$(PKG)/tinyrife.md
	cp docs/esrgan.md $(B)/$(PKG)/tinyesrgan.md
	rm -f dist/$(PKG).*
	cd $(B) && $(if $(EXE),zip -qr9 $(CURDIR)/dist/$(PKG).zip,tar -czf $(CURDIR)/dist/$(PKG).tar.gz) $(PKG)
	@ls -l dist/$(PKG).*

$(B)/common $(B)/rife $(B)/esrgan $(B)/fakeffmpeg:
	mkdir -p $@

clean:
	rm -rf build dist tinyrife tinyesrgan tinyrife.exe tinyesrgan.exe

.PHONY: all test test-png test-rife test-esrgan sanitize lint clean dist

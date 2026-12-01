# pipr v2 turnkey build and verification Makefile.
# No third-party runtime installation is required.  Builds use a C++20 compiler,
# POSIX shell, pthreads, the system archiver CLIs used as test baselines, and
# macOS system libraries (Accelerate and libarchive) for the shipping product.

ifeq ($(origin CXX),default)
CXX := c++
endif
STRIP ?= strip

BUILD_DIR ?= build
INPUTS_DIR ?= /tmp/pipr2/inputs
TEST_ROOT ?= /tmp/pipr2/pipr_v2_test_make
ACCEL ?= 1
PORTABLE ?= 0
STATIC_ZIP ?= 0

PIPR_VERSION ?= $(shell git describe --tags --match 'v[0-9]*' --dirty 2>/dev/null | sed 's/^v//')
ifeq ($(strip $(PIPR_VERSION)),)
PIPR_VERSION := 0.1.0
endif
PIPR_COMMIT ?= $(shell git rev-parse HEAD 2>/dev/null)
ifeq ($(strip $(PIPR_COMMIT)),)
PIPR_COMMIT := unknown
endif
VERSION_DEFS := -DPIPR_VERSION=\"$(PIPR_VERSION)\" -DPIPR_COMMIT=\"$(PIPR_COMMIT)\"

UNAME_S := $(shell uname -s 2>/dev/null)
UNAME_M := $(shell uname -m 2>/dev/null)

EXEEXT :=
ifeq ($(OS),Windows_NT)
EXEEXT := .exe
endif
ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
EXEEXT := .exe
endif

# libarchive is part of the default Unix build.  Native Windows builds usually
# do not have it, so zip transcoding starts disabled there unless NO_ZIP=0 is
# requested explicitly.
ifeq ($(OS),Windows_NT)
NO_ZIP ?= 1
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
NO_ZIP ?= 1
else
NO_ZIP ?= 0
endif

# Native non-Darwin builds cannot use CryptoKit or Accelerate, so they always
# select the portable cryptographic implementation.  On macOS PORTABLE=1 does
# the same while leaving the default build unchanged.
ifeq ($(UNAME_S),Darwin)
ifneq ($(filter 1 true yes on TRUE YES ON,$(PORTABLE)),)
override PORTABLE := 1
else
override PORTABLE := 0
endif
else
override PORTABLE := 1
endif

ifneq ($(filter 1 true yes on TRUE YES ON,$(NO_ZIP)),)
override NO_ZIP := 1
else
override NO_ZIP := 0
endif

ifeq ($(PORTABLE),1)
override ACCEL := 0
endif

# Probe CPU-specific flags rather than assuming them.  On Apple Silicon this
# selects -mcpu=apple-m1; elsewhere -march=native is used only if the compiler
# can actually compile a probe object with it.  Set ACCEL=0 for portable binaries.
cc-option = $(shell printf 'int main(){return 0;}\n' | $(CXX) -x c++ -std=c++20 $(1) -c -o /dev/null - >/dev/null 2>&1 && echo $(1))
ARCH_FLAGS :=
ACCEL_DEFS :=
ACCEL_LDFLAGS :=
ifeq ($(ACCEL),1)
ifeq ($(UNAME_S),Darwin)
ACCEL_DEFS := -DPIPR_USE_ACCELERATE=1
ACCEL_LDFLAGS := -framework Accelerate
ARCH_FLAGS += -mmacosx-version-min=13.0
ifeq ($(UNAME_M),arm64)
ARCH_FLAGS += $(call cc-option,-mcpu=apple-m1)
endif
endif
ifeq ($(strip $(ARCH_FLAGS)),)
ARCH_FLAGS := $(call cc-option,-march=native)
endif
endif

CRYPTO_DEFS :=
ifeq ($(PORTABLE),1)
CRYPTO_DEFS := -DPIPR_USE_PORTABLE_CRYPTO=1
endif

ZIP_DEFS :=
ZIP_LIBS := -larchive -lz
ifeq ($(STATIC_ZIP),1)
ZIP_LIBS := -Wl,-Bstatic -larchive -lz -llzma -lbz2 -lzstd -lnettle -Wl,-Bdynamic
endif
ifeq ($(NO_ZIP),1)
ZIP_DEFS := -DPIPR_NO_ZIP=1
ZIP_LIBS :=
endif

LTO_FLAG := -flto
ifeq ($(OS),Windows_NT)
LTO_FLAG :=
endif
ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
LTO_FLAG :=
endif

# Codec probability arithmetic is part of the compressed bitstream.  Keep
# multiply/add rounding separate on FMA-capable targets so archives do not
# depend on the producer's floating-point contraction mode.
CXXFLAGS ?= -Os $(LTO_FLAG) -fno-rtti -std=c++20 -pthread -Wall -Wextra
override CXXFLAGS += -ffp-contract=off
CXXFLAGS += $(ARCH_FLAGS) $(ACCEL_DEFS) $(CRYPTO_DEFS) $(ZIP_DEFS) $(VERSION_DEFS)
ASAN_CXXFLAGS = -O1 -g -std=c++20 -pthread -Wall -Wextra -ffp-contract=off $(ARCH_FLAGS) $(ZIP_DEFS) -fsanitize=address,undefined
LDFLAGS ?=
LDFLAGS += $(ACCEL_LDFLAGS)

SWIFTC := /Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swiftc
SWIFT_SDK := /Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
SWIFT_TARGET := $(UNAME_M)-apple-macosx13.0
SWIFT_BRIDGE_LDFLAGS := -framework CryptoKit -framework Foundation -L/usr/lib/swift -lswiftCore -lswiftCoreFoundation -lswiftDarwin -lswiftDispatch -lswiftObjectiveC
ifeq ($(UNAME_S),Darwin)
LDFLAGS += -Wl,-dead_strip
else
CXXFLAGS += -ffunction-sections -fdata-sections
LDFLAGS += -Wl,--gc-sections
endif

# The explicit portable artifact is useful on macOS, where the default pipr
# binary intentionally keeps the CryptoKit bridge.  It intentionally omits CPU
# and Accelerate flags even when the default build uses them.
PORTABLE_CXXFLAGS := $(filter-out $(ARCH_FLAGS) $(ACCEL_DEFS) -DPIPR_USE_PORTABLE_CRYPTO=1,$(CXXFLAGS)) -DPIPR_USE_PORTABLE_CRYPTO=1
PORTABLE_LDFLAGS := $(filter-out $(ACCEL_LDFLAGS),$(LDFLAGS))
CRYPTOKIT_CXXFLAGS := $(filter-out -DPIPR_USE_PORTABLE_CRYPTO=1,$(PORTABLE_CXXFLAGS))
PIPR_ROOT_BIN := pipr$(EXEEXT)
PIPR_CLI := ./pipr$(EXEEXT)
PORTABLE_BIN := $(BUILD_DIR)/pipr-portable$(EXEEXT)
TEST_AESGCM_BIN := $(BUILD_DIR)/test_aesgcm$(EXEEXT)
VERSION_STAMP := $(BUILD_DIR)/pipr_version.stamp

PLATFORM_LIBS :=
ifeq ($(OS),Windows_NT)
PLATFORM_LIBS += -lbcrypt
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
PLATFORM_LIBS += -lbcrypt
endif

# Compiler verified transitive dependencies for the shipping binaries and
# tests. PIPR_DEPS is the union of the CryptoKit and portable cryptography
# variants so either build rebuilds when a shared codec header changes.
PIPR_DEPS := \
	native/pipr_v2.cpp \
	native/exp_fusion.cpp \
	native/exp_lzpfinal.cpp \
	native/exp_fastcm.cpp \
	native/nctr_codec.hpp \
	native/nctr_deflate.hpp \
	native/pipr_aesgcm.hpp \
	native/pipr_bwt.hpp \
	native/pipr_cmx.hpp \
	native/pipr_crypt.hpp \
	native/pipr_filters.hpp \
	native/pipr_gif.hpp \
	native/pipr_hutter.hpp \
	native/pipr_hutter_wrt.hpp \
	native/pipr_idximg.hpp \
	native/pipr_jpeg.hpp \
	native/pipr_lcm.hpp \
	native/pipr_libsais.hpp \
	native/pipr_neural.hpp \
	native/pipr_omp.hpp \
	native/pipr_pcm.hpp \
	native/pipr_pdf_flate.hpp \
	native/pipr_portability.hpp \
	native/pipr_qrecord.hpp \
	native/pipr_raster2d.hpp \
	native/pipr_reccm.hpp \
	native/pipr_scrypt.hpp \
	native/pipr_solid.hpp \
	native/pipr_tcm.hpp \
	native/pipr_varrec.hpp \
	native/pipr_wrt.hpp \
	native/pipr_zip.hpp \
	native/pipr_zip_write.hpp \
	native/pipr_zipfix.hpp \
	native/ppmd_trie.hpp

WASM_DEPS := \
	native/pipr_wasm.cpp \
	native/exp_fusion.cpp \
	native/exp_lzpfinal.cpp \
	native/exp_fastcm.cpp \
	native/nctr_codec.hpp \
	native/nctr_deflate.hpp \
	native/pipr_bwt.hpp \
	native/pipr_cmx.hpp \
	native/pipr_filters.hpp \
	native/pipr_gif.hpp \
	native/pipr_hutter.hpp \
	native/pipr_hutter_wrt.hpp \
	native/pipr_idximg.hpp \
	native/pipr_jpeg.hpp \
	native/pipr_lcm.hpp \
	native/pipr_libsais.hpp \
	native/pipr_neural.hpp \
	native/pipr_omp.hpp \
	native/pipr_pcm.hpp \
	native/pipr_pdf_flate.hpp \
	native/pipr_portability.hpp \
	native/pipr_qrecord.hpp \
	native/pipr_raster2d.hpp \
	native/pipr_reccm.hpp \
	native/pipr_scrypt.hpp \
	native/pipr_solid.hpp \
	native/pipr_tcm.hpp \
	native/pipr_varrec.hpp \
	native/pipr_wrt.hpp \
	native/pipr_zipfix.hpp \
	native/ppmd_trie.hpp

TEST_PIPR_DEPS := \
	native/test_pipr_v2.cpp \
	native/pipr_solid.hpp \
	native/pipr_filters.hpp \
	native/pipr_jpeg.hpp \
	native/pipr_pdf_flate.hpp \
	native/nctr_codec.hpp \
	native/pipr_gif.hpp \
	native/pipr_portability.hpp
TEST_FILTER_DEPS := \
	native/test_filters.cpp \
	native/pipr_filters.hpp \
	native/pipr_jpeg.hpp \
	native/pipr_pdf_flate.hpp \
	native/nctr_codec.hpp \
	native/pipr_gif.hpp
NCTR_TEST_DEPS := native/nctr_test.cpp native/nctr_codec.hpp
TEST_AESGCM_DEPS := native/test_aesgcm.cpp native/pipr_aesgcm.hpp

TEST_BINS := $(BUILD_DIR)/test_filters $(BUILD_DIR)/nctr_test $(BUILD_DIR)/test_pipr_v2

.PHONY: all test test-inputs test-aesgcm test-web asan app dmg clean pipr-portable web
.DELETE_ON_ERROR:

all: pipr

ifneq ($(EXEEXT),)
.PHONY: pipr
pipr: $(PIPR_ROOT_BIN)
endif

ifeq ($(PORTABLE),1)
$(PIPR_ROOT_BIN): $(PIPR_DEPS) $(VERSION_STAMP) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/pipr_v2.cpp -o $@ $(LDFLAGS) $(ZIP_LIBS) $(PLATFORM_LIBS)
	$(STRIP) $@
else
$(PIPR_ROOT_BIN): $(PIPR_DEPS) native/pipr_crypto_bridge.swift $(VERSION_STAMP) | $(BUILD_DIR)
	$(SWIFTC) -Osize -whole-module-optimization -parse-as-library -target $(SWIFT_TARGET) -sdk "$(SWIFT_SDK)" -emit-object native/pipr_crypto_bridge.swift -o $(BUILD_DIR)/pipr_crypto_bridge.o
	$(CXX) $(CXXFLAGS) native/pipr_v2.cpp $(BUILD_DIR)/pipr_crypto_bridge.o -o $@ $(LDFLAGS) $(ZIP_LIBS) $(SWIFT_BRIDGE_LDFLAGS)
	$(STRIP) $@
endif

$(BUILD_DIR):
	mkdir -p $@

.PHONY: FORCE
FORCE:

$(VERSION_STAMP): FORCE | $(BUILD_DIR)
	@printf '%s\n%s\n' '$(PIPR_VERSION)' '$(PIPR_COMMIT)' > $@.tmp
	@if test -r $@ && cmp -s $@.tmp $@; then rm $@.tmp; else mv $@.tmp $@; fi

# The explicit portable artifact is always built without CPU or Accelerate
# flags, independent of the default binary configuration.
$(PORTABLE_BIN): $(PIPR_DEPS) $(VERSION_STAMP) | $(BUILD_DIR)
	$(CXX) $(PORTABLE_CXXFLAGS) native/pipr_v2.cpp -o $@ $(PORTABLE_LDFLAGS) $(ZIP_LIBS) $(PLATFORM_LIBS)
	$(STRIP) $@

pipr-portable: $(PORTABLE_BIN)

ifeq ($(UNAME_S),Darwin)
$(BUILD_DIR)/pipr-cryptokit: $(PIPR_DEPS) native/pipr_crypto_bridge.swift $(VERSION_STAMP) | $(BUILD_DIR)
	$(SWIFTC) -Osize -whole-module-optimization -parse-as-library -target $(SWIFT_TARGET) -sdk "$(SWIFT_SDK)" -emit-object native/pipr_crypto_bridge.swift -o $(BUILD_DIR)/pipr_crypto_bridge_test.o
	$(CXX) $(CRYPTOKIT_CXXFLAGS) native/pipr_v2.cpp $(BUILD_DIR)/pipr_crypto_bridge_test.o -o $@ $(PORTABLE_LDFLAGS) $(ZIP_LIBS) $(SWIFT_BRIDGE_LDFLAGS)
	$(STRIP) $@
endif

# Native test binaries.
$(BUILD_DIR)/test_filters: $(TEST_FILTER_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/test_filters.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/nctr_test: $(NCTR_TEST_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/nctr_test.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_pipr_v2: $(TEST_PIPR_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/test_pipr_v2.cpp -o $@ $(LDFLAGS)

$(TEST_AESGCM_BIN): $(TEST_AESGCM_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/test_aesgcm.cpp -o $@

# macOS app bundle and distributable disk image.
app: pipr
	./app/build-app.sh

dmg: app
	rm -f build/pipr-macos-arm64.dmg
	rm -rf build/dmgroot
	mkdir -p build/dmgroot
	cp -R build/pipr.app build/dmgroot/pipr.app
	ln -s /Applications build/dmgroot/Applications
	diskutil image create from --format ULMO --volumeName pipr build/dmgroot build/pipr-macos-arm64.dmg

test-inputs:
	python3 bench/create_test_inputs.py "$(INPUTS_DIR)"

# Browser decoder build and Node based verification.
web: web/build-wasm.sh $(WASM_DEPS)
	./web/build-wasm.sh

test-web: pipr web
	node web/test_wasm.mjs
	node web/test_web.mjs

# Native unit, security, integration, and round trip verification.
test: pipr $(TEST_BINS) test-inputs
	$(BUILD_DIR)/test_filters
	$(BUILD_DIR)/nctr_test
	$(BUILD_DIR)/test_pipr_v2 $(PIPR_CLI) . $(INPUTS_DIR) $(TEST_ROOT)

ifeq ($(UNAME_S),Darwin)
ifeq ($(PORTABLE),1)
CRYPTOKIT_TEST_DEP := $(BUILD_DIR)/pipr-cryptokit
CRYPTOKIT_TEST_BIN := $(BUILD_DIR)/pipr-cryptokit
else
CRYPTOKIT_TEST_DEP := pipr
CRYPTOKIT_TEST_BIN := $(PIPR_CLI)
endif

test-aesgcm: $(TEST_AESGCM_BIN) $(PORTABLE_BIN) $(CRYPTOKIT_TEST_DEP)
	$(TEST_AESGCM_BIN)
	@set -e; \
	tmpdir=$$(mktemp -d); \
	trap 'rm -rf "$$tmpdir"' EXIT; \
	printf 'portable CryptoKit interoperability test\nsecond line\n' > "$$tmpdir/input.txt"; \
	printf 'pipr-aesgcm-test-password\n' | "$(CRYPTOKIT_TEST_BIN)" c -1 --encrypt --password-stdin -q "$$tmpdir/input.txt" "$$tmpdir/cryptokit.pipr"; \
	printf 'pipr-aesgcm-test-password\n' | "$(PORTABLE_BIN)" d --password-stdin -q "$$tmpdir/cryptokit.pipr" "$$tmpdir/from-cryptokit.txt"; \
	cmp "$$tmpdir/input.txt" "$$tmpdir/from-cryptokit.txt"; \
	printf 'pipr-aesgcm-test-password\n' | "$(PORTABLE_BIN)" c -1 --encrypt --password-stdin -q "$$tmpdir/input.txt" "$$tmpdir/portable.pipr"; \
	printf 'pipr-aesgcm-test-password\n' | "$(CRYPTOKIT_TEST_BIN)" d --password-stdin -q "$$tmpdir/portable.pipr" "$$tmpdir/from-portable.txt"; \
	cmp "$$tmpdir/input.txt" "$$tmpdir/from-portable.txt"; \
	echo "test-aesgcm: CryptoKit and portable encryption interoperability OK"
else
test-aesgcm: $(TEST_AESGCM_BIN) $(PORTABLE_BIN)
	$(TEST_AESGCM_BIN)
	@echo "test-aesgcm: CryptoKit interoperability is unavailable on non-Darwin hosts"
endif

$(BUILD_DIR)/test_filters_asan: $(TEST_FILTER_DEPS) | $(BUILD_DIR)
	$(CXX) $(ASAN_CXXFLAGS) native/test_filters.cpp -o $@ $(LDFLAGS)

asan: $(BUILD_DIR)/test_filters_asan
	$(BUILD_DIR)/test_filters_asan

clean:
	@if [ -z "$(BUILD_DIR)" ] || [ "$(BUILD_DIR)" = "/" ] || \
		[ "$(BUILD_DIR)" = "." ] || [ "$(BUILD_DIR)" = ".." ]; then \
		echo "refusing to clean unsafe BUILD_DIR='$(BUILD_DIR)'" >&2; \
		exit 2; \
	fi
	rm -rf "$(BUILD_DIR)"
	rm -f pipr pipr.exe web/pipr_decoder.js web/pipr_decoder.wasm

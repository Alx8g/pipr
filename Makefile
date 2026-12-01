# pipr build and verification Makefile.
# Native builds use a C++20 compiler, POSIX shell, pthreads, zlib, and
# libarchive unless NO_ZIP=1. macOS product builds also use Xcode system libraries.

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
ZIP_WRITE_PORTABLE ?= 0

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

# libarchive is part of the default Unix build.  Native Windows builds use the
# portable ZIP writer instead, so no archive or compression DLL is needed there.
ifeq ($(OS),Windows_NT)
NO_ZIP ?= 0
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
NO_ZIP ?= 0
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
else ifeq ($(OS),Windows_NT)
ZIP_DEFS := -DPIPR_ZIP_WRITE_PORTABLE=1 -DPIPR_NO_ZIP_READ=1
ZIP_LIBS :=
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
ZIP_DEFS := -DPIPR_ZIP_WRITE_PORTABLE=1 -DPIPR_NO_ZIP_READ=1
ZIP_LIBS :=
endif
ifneq ($(filter 1 true yes on TRUE YES ON,$(ZIP_WRITE_PORTABLE)),)
ifeq ($(NO_ZIP),0)
ZIP_DEFS += -DPIPR_ZIP_WRITE_PORTABLE=1
endif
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
CXXFLAGS ?= -O2 $(LTO_FLAG) -fno-rtti -std=c++20 -pthread -Wall -Wextra -ffp-contract=off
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
PLATFORM_LIBS += -lbcrypt -lshell32
LDFLAGS += -static -static-libgcc -static-libstdc++
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
PLATFORM_LIBS += -lbcrypt -lshell32
LDFLAGS += -static -static-libgcc -static-libstdc++
endif

# Native C++ sources are compiled and linked in one step. Compiler generated
# dependency files keep header and codec includes accurate without a second
# manually maintained manifest.
DEPFLAGS = -MMD -MP

TEST_FILTERS_BIN := $(BUILD_DIR)/test_filters$(EXEEXT)
NCTR_TEST_BIN := $(BUILD_DIR)/nctr_test$(EXEEXT)
TEST_PIPR_BIN := $(BUILD_DIR)/test_pipr_v2$(EXEEXT)
TEST_BINS := $(TEST_FILTERS_BIN) $(NCTR_TEST_BIN) $(TEST_PIPR_BIN)

.DEFAULT_GOAL := all
-include $(wildcard $(BUILD_DIR)/*.d)

.PHONY: all test test-inputs test-aesgcm test-web test-installers asan app dmg clean pipr-portable web
.DELETE_ON_ERROR:

all: pipr

ifneq ($(EXEEXT),)
.PHONY: pipr
pipr: $(PIPR_ROOT_BIN)
endif

ifeq ($(PORTABLE),1)
$(PIPR_ROOT_BIN): native/pipr_v2.cpp $(VERSION_STAMP) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/pipr.d native/pipr_v2.cpp -o $@ $(LDFLAGS) $(ZIP_LIBS) $(PLATFORM_LIBS)
	$(STRIP) $@
else
$(PIPR_ROOT_BIN): native/pipr_v2.cpp native/pipr_crypto_bridge.swift $(VERSION_STAMP) | $(BUILD_DIR)
	$(SWIFTC) -Osize -whole-module-optimization -parse-as-library -target $(SWIFT_TARGET) -sdk "$(SWIFT_SDK)" -emit-object native/pipr_crypto_bridge.swift -o $(BUILD_DIR)/pipr_crypto_bridge.o
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/pipr.d native/pipr_v2.cpp $(BUILD_DIR)/pipr_crypto_bridge.o -o $@ $(LDFLAGS) $(ZIP_LIBS) $(SWIFT_BRIDGE_LDFLAGS)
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
$(PORTABLE_BIN): native/pipr_v2.cpp $(VERSION_STAMP) | $(BUILD_DIR)
	$(CXX) $(PORTABLE_CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/pipr-portable.d native/pipr_v2.cpp -o $@ $(PORTABLE_LDFLAGS) $(ZIP_LIBS) $(PLATFORM_LIBS)
	$(STRIP) $@

pipr-portable: $(PORTABLE_BIN)

ifeq ($(UNAME_S),Darwin)
$(BUILD_DIR)/pipr-cryptokit: native/pipr_v2.cpp native/pipr_crypto_bridge.swift $(VERSION_STAMP) | $(BUILD_DIR)
	$(SWIFTC) -Osize -whole-module-optimization -parse-as-library -target $(SWIFT_TARGET) -sdk "$(SWIFT_SDK)" -emit-object native/pipr_crypto_bridge.swift -o $(BUILD_DIR)/pipr_crypto_bridge_test.o
	$(CXX) $(CRYPTOKIT_CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/pipr-cryptokit.d native/pipr_v2.cpp $(BUILD_DIR)/pipr_crypto_bridge_test.o -o $@ $(PORTABLE_LDFLAGS) $(ZIP_LIBS) $(SWIFT_BRIDGE_LDFLAGS)
	$(STRIP) $@
endif

# Native test binaries.
$(TEST_FILTERS_BIN): native/test_filters.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_filters.d native/test_filters.cpp -o $@ $(LDFLAGS)

$(NCTR_TEST_BIN): native/nctr_test.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/nctr_test.d native/nctr_test.cpp -o $@ $(LDFLAGS)

$(TEST_PIPR_BIN): native/test_pipr_v2.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_pipr_v2.d native/test_pipr_v2.cpp -o $@ $(LDFLAGS) $(PLATFORM_LIBS)

$(TEST_AESGCM_BIN): native/test_aesgcm.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_aesgcm.d native/test_aesgcm.cpp -o $@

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
web: web/build-wasm.sh native/pipr_wasm.cpp $(wildcard native/*.hpp)
	./web/build-wasm.sh

test-web: pipr web
	node web/test_wasm.mjs
	node web/test_web.mjs

# Installer verification uses a local mock HTTP release.  Windows runs the
# PowerShell installer; POSIX hosts run the shell installer.
test-installers:
ifeq ($(OS),Windows_NT)
	PIPR_INSTALLER_KIND=powershell python tests/test_installers.py
else ifneq (,$(filter MINGW% MSYS% CYGWIN%,$(UNAME_S)))
	PIPR_INSTALLER_KIND=powershell python tests/test_installers.py
else
	PIPR_INSTALLER_KIND=shell python3 tests/test_installers.py
endif

# Native unit, security, integration, and round trip verification.
test: pipr $(TEST_BINS) test-inputs
	$(TEST_FILTERS_BIN)
	$(NCTR_TEST_BIN)
	$(TEST_PIPR_BIN) $(PIPR_CLI) . $(INPUTS_DIR) $(TEST_ROOT)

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

$(BUILD_DIR)/test_filters_asan: native/test_filters.cpp | $(BUILD_DIR)
	$(CXX) $(ASAN_CXXFLAGS) $(DEPFLAGS) -MF $(BUILD_DIR)/test_filters_asan.d native/test_filters.cpp -o $@ $(LDFLAGS)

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

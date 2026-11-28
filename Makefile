# pipr v2 turnkey build and verification Makefile.
# No third-party runtime installation is required.  Builds use a C++20 compiler,
# POSIX shell, pthreads, the system archiver CLIs used as test baselines, and
# macOS system libraries (Accelerate and libarchive) for the shipping product.

ifeq ($(origin CXX),default)
CXX := c++
endif

BUILD_DIR ?= build
INPUTS_DIR ?= /tmp/pipr2/inputs
TEST_ROOT ?= /tmp/pipr2/pipr_v2_test_make
ACCEL ?= 1

UNAME_S := $(shell uname -s 2>/dev/null)
UNAME_M := $(shell uname -m 2>/dev/null)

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

CXXFLAGS ?= -Os -flto -fno-rtti -std=c++20 -pthread -Wall -Wextra
CXXFLAGS += $(ARCH_FLAGS) $(ACCEL_DEFS)
ASAN_CXXFLAGS = -O1 -g -std=c++20 -pthread -Wall -Wextra $(ARCH_FLAGS) -fsanitize=address,undefined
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

NATIVE_HEADERS := $(wildcard native/*.hpp)
PIPR_DEPS := native/pipr_v2.cpp native/exp_fusion.cpp native/exp_lzpfinal.cpp native/exp_fastcm.cpp $(NATIVE_HEADERS)
TOOL_DEPS := $(NATIVE_HEADERS)
TEST_PIPR_DEPS := native/test_pipr_v2.cpp native/pipr_solid.hpp
TEST_FILTER_DEPS := native/test_filters.cpp $(NATIVE_HEADERS)
NCTR_TEST_DEPS := native/nctr_test.cpp native/nctr_codec.hpp native/nctr_deflate.hpp

TOOL_BINS := $(BUILD_DIR)/pipr $(BUILD_DIR)/exp_lzpfinal $(BUILD_DIR)/exp_fastcm $(BUILD_DIR)/exp_fusion
TEST_BINS := $(BUILD_DIR)/test_filters $(BUILD_DIR)/nctr_test $(BUILD_DIR)/test_pipr_v2

.PHONY: all tools test asan app dmg clean
.DELETE_ON_ERROR:

all: pipr

pipr: $(PIPR_DEPS) native/pipr_crypto_bridge.swift | $(BUILD_DIR)
	$(SWIFTC) -Osize -whole-module-optimization -parse-as-library -target $(SWIFT_TARGET) -sdk "$(SWIFT_SDK)" -emit-object native/pipr_crypto_bridge.swift -o $(BUILD_DIR)/pipr_crypto_bridge.o
	$(CXX) $(CXXFLAGS) native/pipr_v2.cpp $(BUILD_DIR)/pipr_crypto_bridge.o -o $@ $(LDFLAGS) -larchive -lz $(SWIFT_BRIDGE_LDFLAGS)
	strip $@

$(BUILD_DIR):
	mkdir -p $@

$(BUILD_DIR)/pipr: $(PIPR_DEPS) native/pipr_crypto_bridge.swift | $(BUILD_DIR)
	$(SWIFTC) -Osize -whole-module-optimization -parse-as-library -target $(SWIFT_TARGET) -sdk "$(SWIFT_SDK)" -emit-object native/pipr_crypto_bridge.swift -o $(BUILD_DIR)/pipr_crypto_bridge.o
	$(CXX) $(CXXFLAGS) native/pipr_v2.cpp $(BUILD_DIR)/pipr_crypto_bridge.o -o $@ $(LDFLAGS) -larchive -lz $(SWIFT_BRIDGE_LDFLAGS)
	strip $@

$(BUILD_DIR)/exp_lzpfinal: native/exp_lzpfinal.cpp $(TOOL_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/exp_lzpfinal.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/exp_fastcm: native/exp_fastcm.cpp $(TOOL_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/exp_fastcm.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/exp_fusion: native/exp_fusion.cpp $(TOOL_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/exp_fusion.cpp -o $@ $(LDFLAGS)

tools: $(TOOL_BINS)

$(BUILD_DIR)/test_filters: $(TEST_FILTER_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/test_filters.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/nctr_test: $(NCTR_TEST_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/nctr_test.cpp -o $@ $(LDFLAGS)

$(BUILD_DIR)/test_pipr_v2: $(TEST_PIPR_DEPS) | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) native/test_pipr_v2.cpp -o $@ $(LDFLAGS)

app: pipr
	./app/build-app.sh

dmg: app
	rm -f build/pipr-mvp.dmg
	rm -rf build/dmgroot
	mkdir -p build/dmgroot
	cp -R build/pipr.app build/dmgroot/pipr.app
	ln -s /Applications build/dmgroot/Applications
	diskutil image create from --format ULMO --volumeName pipr build/dmgroot build/pipr-mvp.dmg

test: pipr $(TEST_BINS)
	$(BUILD_DIR)/test_filters
	$(BUILD_DIR)/nctr_test
	$(BUILD_DIR)/test_pipr_v2 ./pipr . $(INPUTS_DIR) $(TEST_ROOT)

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
	rm -f pipr

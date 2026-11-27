#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
make pipr
rm -rf build/AppIcon.iconset
python3 app/make_icon.py build/AppIcon.iconset >/dev/null
if command -v iconutil >/dev/null 2>&1; then
  iconutil -c icns build/AppIcon.iconset -o build/AppIcon.icns
fi
mkdir -p build/pipr.app/Contents/MacOS build/pipr.app/Contents/Resources
SWIFTC=/Applications/Xcode.app/Contents/Developer/Toolchains/XcodeDefault.xctoolchain/usr/bin/swiftc
SDK=/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk
"$SWIFTC" -Osize -whole-module-optimization -lto=llvm-thin -parse-as-library -target arm64-apple-macosx13.0 -sdk "$SDK" \
  app/pipr-app.swift \
  -framework SwiftUI -framework AppKit -framework UniformTypeIdentifiers \
  -o build/pipr.app/Contents/MacOS/pipr-ui
strip build/pipr.app/Contents/MacOS/pipr-ui
cp pipr build/pipr.app/Contents/Resources/pipr
cp app/Info.plist build/pipr.app/Contents/Info.plist
if [ -f build/AppIcon.icns ]; then cp build/AppIcon.icns build/pipr.app/Contents/Resources/AppIcon.icns; fi
chmod +x build/pipr.app/Contents/MacOS/pipr-ui build/pipr.app/Contents/Resources/pipr
if command -v codesign >/dev/null 2>&1; then
  codesign --force --deep --sign - build/pipr.app >/dev/null 2>&1 || true
fi
printf '%s\n' 'build/pipr.app'

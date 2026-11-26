#!/bin/bash
# Builds MacroDSGE.app (a small container app plus the desktop widget) with the
# Command Line Tools' swiftc; Xcode is not needed. Signed ad hoc, for this Mac only.
#
#   widget/build.sh             build into widget/build/
#   widget/build.sh install     build, copy to ~/Applications, register the widget
#   widget/build.sh preview     render the widget faces to widget/build/preview-*.png
#   widget/build.sh uninstall   remove ~/Applications/MacroDSGE.app
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(dirname "$HERE")"
BUILD="$HERE/build"
APP="$BUILD/MacroDSGE.app"
EXT="$APP/Contents/PlugIns/MacroWidget.appex"
DEST="$HOME/Applications/MacroDSGE.app"
SDK="$(xcrun --show-sdk-path)"
SWIFTC=(xcrun swiftc -swift-version 5 -O -target arm64-apple-macos14.0 -sdk "$SDK")
LSREGISTER=/System/Library/Frameworks/CoreServices.framework/Frameworks/LaunchServices.framework/Support/lsregister
BUNDLE_ID=com.zane.macro-dsge
VERSION="$(date +%Y%m%d%H%M)"

case "$PROJECT" in
  "$HOME"/*) OUTPUT_REL="${PROJECT#"$HOME"/}/output" ;;
  *) echo "the project must live under $HOME (the widget's sandbox exception is home-relative)" >&2; exit 1 ;;
esac

info_plist() {  # $1 executable, $2 bundle id, $3 package type, $4 extra keys
  cat <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>zh_CN</string>
  <key>CFBundleDisplayName</key><string>宏观</string>
  <key>CFBundleName</key><string>宏观</string>
  <key>CFBundleExecutable</key><string>$1</string>
  <key>CFBundleIdentifier</key><string>$2</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundlePackageType</key><string>$3</string>
  <key>CFBundleShortVersionString</key><string>1.0</string>
  <key>CFBundleVersion</key><string>$VERSION</string>
  <key>CFBundleSupportedPlatforms</key><array><string>MacOSX</string></array>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>MacroDSGEOutput</key><string>$OUTPUT_REL</string>
$4
</dict>
</plist>
PLIST
}

build() {
  rm -rf "$APP"
  mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources" "$EXT/Contents/MacOS"

  # The entry point must be Foundation's NSExtensionMain, as Xcode links app extensions:
  # it reads the launch arguments chronod passes (the extension type) and then calls the
  # WidgetBundle's main. Entering at main directly traps in ExtensionFoundation at launch,
  # and the widget never shows up in the gallery.
  "${SWIFTC[@]}" -parse-as-library -application-extension \
    -Xlinker -e -Xlinker _NSExtensionMain \
    "$HERE"/Sources/Shared/*.swift "$HERE"/Sources/Widget/*.swift -o "$EXT/Contents/MacOS/MacroWidget"
  "${SWIFTC[@]}" "$HERE"/Sources/Shared/*.swift "$HERE"/Sources/App/*.swift -o "$APP/Contents/MacOS/MacroDSGE"

  info_plist MacroWidget "$BUNDLE_ID.widget" 'XPC!' \
    '  <key>NSExtension</key><dict><key>NSExtensionPointIdentifier</key><string>com.apple.widgetkit-extension</string></dict>' \
    > "$EXT/Contents/Info.plist"
  info_plist MacroDSGE "$BUNDLE_ID" APPL \
    '  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.finance</string>
  <key>NSHighResolutionCapable</key><true/>' > "$APP/Contents/Info.plist"
  plutil -lint -s "$EXT/Contents/Info.plist" "$APP/Contents/Info.plist"

  # Icon
  "${SWIFTC[@]}" "$HERE/tools/MakeIcon/main.swift" -o "$BUILD/make-icon"
  rm -rf "$BUILD/AppIcon.iconset"
  "$BUILD/make-icon" "$BUILD/AppIcon.iconset"
  iconutil -c icns "$BUILD/AppIcon.iconset" -o "$APP/Contents/Resources/AppIcon.icns"

  # The widget is sandboxed (macOS requires it) and may read only the output folder.
  cat > "$BUILD/widget.entitlements" <<ENT
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>com.apple.security.app-sandbox</key><true/>
  <key>com.apple.security.temporary-exception.files.home-relative-path.read-only</key>
  <array><string>/$OUTPUT_REL/</string></array>
</dict>
</plist>
ENT
  codesign --force --sign - --timestamp=none --entitlements "$BUILD/widget.entitlements" "$EXT"
  codesign --force --sign - --timestamp=none "$APP"
  codesign --verify --deep --strict "$APP"
  echo "built $APP"
}

install_app() {
  pkill -x MacroDSGE 2>/dev/null || true
  mkdir -p "$HOME/Applications"
  rm -rf "$DEST"
  ditto "$APP" "$DEST"
  "$LSREGISTER" -f -R -trusted "$DEST"
  pluginkit -a "$DEST/Contents/PlugIns/MacroWidget.appex" 2>/dev/null || true
  # chronod keeps the extension process alive between reloads. One left over from the
  # previous build reports the old CFBundleVersion, chronod rejects its archives
  # ("Bundle version did not match") and the widgets render blank. Make it relaunch.
  # chronod also drops the old build's archives once it notices the new version; reloading
  # before that settles leaves the widgets blank until the next scheduled refresh.
  pkill -x MacroWidget 2>/dev/null || true
  sleep 5
  "$DEST/Contents/MacOS/MacroDSGE" --reload-widgets || true
  echo "installed $DEST"
  echo "add it: right-click the desktop → Edit Widgets → search 宏观"
}

case "${1:-build}" in
  build) build ;;
  install) build; install_app ;;
  preview)
    mkdir -p "$BUILD"
    "${SWIFTC[@]}" "$HERE"/Sources/Shared/*.swift "$HERE/tools/RenderPreview/main.swift" -o "$BUILD/render-preview"
    "$BUILD/render-preview" "$BUILD" ;;
  uninstall)
    pkill -x MacroDSGE 2>/dev/null || true
    pkill -x MacroWidget 2>/dev/null || true
    pluginkit -r "$DEST/Contents/PlugIns/MacroWidget.appex" 2>/dev/null || true
    "$LSREGISTER" -u "$DEST" 2>/dev/null || true
    rm -rf "$DEST"
    echo "removed $DEST" ;;
  *) echo "usage: $0 [build|install|preview|uninstall]" >&2; exit 2 ;;
esac

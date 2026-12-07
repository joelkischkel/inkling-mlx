#!/bin/zsh
# Builds a self-contained Inkling.app (default ~/Applications/Inkling.app) plus a zip to share (dist/Inkling.zip).
# The engine's Python files are copied into the app; Python, packages and the model are fetched on first launch
# (app/bootstrap.sh). Needs the Xcode command line tools (swiftc).
set -e
D=${0:A:h}; A=${D:h}; OUT=${1:-$HOME/Applications/Inkling.app}
rm -rf "$OUT"; mkdir -p "$OUT/Contents/MacOS" "$OUT/Contents/Resources/engine"
swiftc -O -parse-as-library "$D/InklingApp.swift" -o "$OUT/Contents/MacOS/Inkling"
cp "$D/AppIcon.icns" "$OUT/Contents/Resources/"
for f in "$A"/*.py "$A"/*.html "$A/requirements.txt" "$A/bootstrap.sh"; do
  [[ ${f:t} == test_* ]] || cp "$f" "$OUT/Contents/Resources/engine/"
done
cat > "$OUT/Contents/Info.plist" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleName</key><string>Inkling</string>
  <key>CFBundleExecutable</key><string>Inkling</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleIdentifier</key><string>local.inkling.manager</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>1.1</string>
  <key>LSMinimumSystemVersion</key><string>14.0</string>
  <key>LSArchitecturePriority</key><array><string>arm64</string></array>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSAppTransportSecurity</key><dict><key>NSAllowsLocalNetworking</key><true/></dict>
</dict></plist>
EOF
xattr -cr "$OUT"  # Desktop/iCloud extended attributes make codesign fail
codesign --force -s - "$OUT"
mkdir -p "$A/../dist"
ditto -c -k --norsrc --noextattr --noqtn --keepParent "$OUT" "$A/../dist/Inkling.zip"
echo "Built $OUT and ${A:h}/dist/Inkling.zip"

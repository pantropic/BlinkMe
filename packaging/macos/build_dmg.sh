#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
APP_PATH="$ROOT_DIR/dist/BlinkMe.app"
ENTITLEMENTS="$ROOT_DIR/packaging/macos/entitlements.plist"

if [[ -n "${APPLE_DEVELOPER_ID:-}" ]]; then
  SIGN_LABEL="signed"
  find "$APP_PATH" -type f \( -name "*.dylib" -o -name "*.so" -o -perm -111 \) -print0 | \
    xargs -0 -I{} codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$APPLE_DEVELOPER_ID" "{}"
  codesign --force --options runtime --timestamp --entitlements "$ENTITLEMENTS" --sign "$APPLE_DEVELOPER_ID" "$APP_PATH"
  DMG_NAME="BlinkMe-macOS-arm64.dmg"
else
  SIGN_LABEL="unsigned"
  DMG_NAME="BlinkMe-macOS-arm64-unsigned.dmg"
fi

mkdir -p "$ROOT_DIR/dist/dmg_stage"
rm -rf "$ROOT_DIR/dist/dmg_stage/"*
cp -R "$APP_PATH" "$ROOT_DIR/dist/dmg_stage/"
ln -s /Applications "$ROOT_DIR/dist/dmg_stage/Applications"

hdiutil create -volname "BlinkMe" -srcfolder "$ROOT_DIR/dist/dmg_stage" -ov -format UDZO "$ROOT_DIR/dist/$DMG_NAME"

if [[ "$SIGN_LABEL" == "signed" && -n "${APPLE_NOTARY_KEY_PATH:-}" ]]; then
  xcrun notarytool submit "$ROOT_DIR/dist/$DMG_NAME" --key "$APPLE_NOTARY_KEY_PATH" --key-id "$APPLE_NOTARY_KEY_ID" --issuer "$APPLE_NOTARY_ISSUER" --wait
  xcrun stapler staple "$ROOT_DIR/dist/$DMG_NAME"
fi

shasum -a 256 "$ROOT_DIR/dist/$DMG_NAME" > "$ROOT_DIR/dist/$DMG_NAME.sha256"
echo "Built $ROOT_DIR/dist/$DMG_NAME ($SIGN_LABEL)"

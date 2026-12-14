#!/bin/bash
# Reinstall freshly built darktamer artifacts into /Applications/Darktamer.app
# with proper install-name rewriting and ad-hoc signing.
# Replaces the 2026-11-12 22:15 hand-rolled in-place update that shipped
# mixed-generation libs (mtime-skipped rebuild) and unsigned view plugins.
set -euo pipefail

REPO=/Volumes/UNITEK/Documents/Development/darktamer
BUILD=$REPO/build
APP=/Applications/Darktamer.app
RES=$APP/Contents/Resources
BUNDLED_LIBS=$RES/lib
DT_LIB=$RES/lib/darktable

echo "== 1. sync share/darktable data =="
rsync -a "$BUILD/share/darktable/" "$RES/share/darktable/"
# translations live beside the data dir, not inside it: without this the bundle
# keeps the catalogue it shipped with and new strings never appear
if [ -d "$BUILD/share/locale" ]; then
  rsync -a "$BUILD/share/locale/" "$RES/share/locale/"
fi

echo "== 2. copy binaries + libs =="
cp "$BUILD/bin/darktable"        "$APP/Contents/MacOS/darktable-bin"
for b in darktable-cli darktable-chart darktable-cltest darktable-generate-cache darktable-rs-identify darktable-cmstest darktable-mcp darktable-chart; do
  [ -f "$BUILD/bin/$b" ] && [ -f "$APP/Contents/MacOS/$b" ] && cp "$BUILD/bin/$b" "$APP/Contents/MacOS/$b"
done
cp "$BUILD/bin/libdarktable.dylib" "$DT_LIB/libdarktable.dylib"
# plugins: keep bundle subdir layout (plugins/ flat + plugins/imageio + ...)
cd "$BUILD/lib/darktable"
find plugins views -name "*.so" | while read -r f; do
  mkdir -p "$DT_LIB/$(dirname "$f")"
  cp "$f" "$DT_LIB/$f"
done
# drop plugins the build no longer produces. A module removed from the source
# tree leaves its .so behind, and darktable happily loads it: the retired
# `skinmask` iop did exactly that after it was deleted, and its stale code
# fought with the mask elements that replaced it.
find "$DT_LIB/plugins" "$DT_LIB/views" -name "*.so" | while read -r f; do
  rel="${f#$DT_LIB/}"
  if [ ! -f "$BUILD/lib/darktable/$rel" ]; then
    echo "  - stale plugin, removing: $rel"
    rm -f "$f"
  fi
done
cd /

echo "== 3. rewrite install names + rpaths =="
fix_file() {
  local f="$1"
  local dep base
  # deps pointing at homebrew or the build tree -> bundle-relative refs
  while IFS= read -r dep; do
    dep="$(printf '%s' "$dep" | sed 's/ (.*//')"
    case "$dep" in
      /opt/homebrew/*|/Volumes/UNITEK/Documents/Development/darktamer/build/*)
        base="$(basename "$dep")"
        if [ "$base" = "libdarktable.dylib" ]; then
          install_name_tool -change "$dep" "@rpath/libdarktable.dylib" "$f"
        else
          if [ ! -f "$BUNDLED_LIBS/$base" ]; then
            echo "  + new dep, bundling: $base ($dep)"
            cp -L "$dep" "$BUNDLED_LIBS/$base"
          fi
          install_name_tool -change "$dep" "@executable_path/../Resources/lib/$base" "$f"
        fi
        ;;
    esac
  done < <(otool -L "$f" | tail -n +2 | awk '{print $1}')
  # rpaths: drop non-bundle ones, add bundle-relative ones
  local rp
  while IFS= read -r rp; do
    case "$rp" in
      @executable_path/*) ;;
      *) install_name_tool -delete_rpath "$rp" "$f" 2>/dev/null || true ;;
    esac
  done < <(otool -l "$f" | awk '/LC_RPATH/{f=1;next} f&&/path /{print $2; f=0}')
  install_name_tool -add_rpath "@executable_path/../Resources/lib" "$f" 2>/dev/null || true
  install_name_tool -add_rpath "@executable_path/../Resources/lib/darktable" "$f" 2>/dev/null || true
}

for f in "$APP/Contents/MacOS"/darktable-bin "$APP/Contents/MacOS"/darktable-cli \
         "$APP/Contents/MacOS"/darktable-chart "$APP/Contents/MacOS"/darktable-cltest \
         "$APP/Contents/MacOS"/darktable-generate-cache "$APP/Contents/MacOS"/darktable-rs-identify \
         "$APP/Contents/MacOS"/darktable-mcp; do
  [ -f "$f" ] && fix_file "$f"
done
fix_file "$DT_LIB/libdarktable.dylib"
find "$DT_LIB/plugins" "$DT_LIB/views" -name "*.so" | while read -r f; do fix_file "$f"; done

echo "== 4. codesign everything =="
# NO --options runtime: hardened runtime enables library validation, and
# ad-hoc signatures have no team ID, so dyld then refuses the ad-hoc
# libdarktable.dylib ("different Team IDs", macOS 27.3). plain ad-hoc
# (flags 0x2) is what the working bundle carried.
for f in "$APP/Contents/MacOS"/darktable-bin "$APP/Contents/MacOS"/darktable-cli \
         "$APP/Contents/MacOS"/darktable-chart "$APP/Contents/MacOS"/darktable-cltest \
         "$APP/Contents/MacOS"/darktable-generate-cache "$APP/Contents/MacOS"/darktable-rs-identify \
         "$APP/Contents/MacOS"/darktable-mcp; do
  [ -f "$f" ] && codesign --force --sign - -i "$(basename "$f")" "$f"
done
codesign --force --sign - -i libdarktable.dylib "$DT_LIB/libdarktable.dylib"
find "$DT_LIB/plugins" "$DT_LIB/views" -name "*.so" | while read -r f; do
  codesign --force --sign - -i "$(basename "$f")" "$f"
done
# newly bundled third-party libs need a signature too
find "$BUNDLED_LIBS" -maxdepth 1 -type f | while read -r f; do
  codesign -v "$f" 2>/dev/null || codesign --force --sign - -i "$(basename "$f")" "$f"
done
codesign --force --sign - "$APP"

echo "== 5. verify =="
codesign --verify --deep --strict "$APP" && echo "BUNDLE-VERIFY-OK"
# head closes the pipe early; with pipefail that is a SIGPIPE failure, not an
# install failure
"$APP/Contents/MacOS/darktable-bin" --version 2>/dev/null | head -1 || true
echo DONE

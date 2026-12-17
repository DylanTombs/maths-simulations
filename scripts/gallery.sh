#!/usr/bin/env bash
# Turn full renders in media/ into the small looping GIFs used by the README.
#   python -m mathsims render all && scripts/gallery.sh
set -euo pipefail

SRC=${1:-media}
OUT=${2:-docs/media}
WIDTH=${WIDTH:-360}
FPS=${FPS:-12}
LENGTH=${LENGTH:-5}
FFMPEG=${FFMPEG:-ffmpeg}

command -v "$FFMPEG" >/dev/null || { echo "ffmpeg not found; set FFMPEG=/path/to/ffmpeg" >&2; exit 1; }
mkdir -p "$OUT"
shopt -s nullglob
clips=("$SRC"/*.mp4)
[ ${#clips[@]} -gt 0 ] || { echo "no .mp4 files in $SRC" >&2; exit 1; }

for clip in "${clips[@]}"; do
  name=$(basename "$clip" .mp4)
  # Speed the whole clip up to LENGTH seconds, so slow builds (diverging pendulums,
  # merging galaxies) still reach their payoff inside the loop.
  duration=$({ "$FFMPEG" -i "$clip" 2>&1 || true; } | sed -n 's/.*Duration: \([0-9:.]*\).*/\1/p' \
    | awk -F: '{ print $1 * 3600 + $2 * 60 + $3 }')
  speed=$(awk -v d="$duration" -v l="$LENGTH" 'BEGIN { s = d / l; print (s < 1 ? 1 : s) }')
  "$FFMPEG" -v error -y -i "$clip" -vf \
    "setpts=PTS/$speed,fps=$FPS,scale=$WIDTH:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=64[p];[b][p]paletteuse=dither=bayer:bayer_scale=3" \
    "$OUT/$name.gif"
  echo "$OUT/$name.gif $(du -h "$OUT/$name.gif" | cut -f1)"
done

#!/bin/bash
# rec_frames.sh DAT OUT.mp4: play one FightingICE .dat in the patched Replay scene (state forced to the record each
# frame, hitboxes hidden, 16 px HUD font) and encode one back-buffer image per simulation frame at 60 Hz.
set -u
DAT=$1; OUT=$2
S=${WORK:?set WORK to a scratch directory holding fice-rec/ (a copy of FightingICE7.1 without ai/aiData) and rp/classes/ (the patched classes)}
F=$S/fice-rec; FIFO=$S/frames.fifo
export DISPLAY=:77
pgrep -x Xvfb >/dev/null || { (Xvfb :77 -screen 0 960x640x24 > "$S/xvfb.log" 2>&1 &); timeout 3 tail -f /dev/null; }
find "$F/log/replay" -maxdepth 1 -type f -name '*.dat' -delete
cp "$DAT" "$F/log/replay/"
rm -f "$FIFO"; mkfifo "$FIFO"
ffmpeg -loglevel error -y -f rawvideo -pix_fmt rgb24 -s 960x640 -framerate 60 -i "$FIFO" -vf vflip \
  -c:v libx264 -preset veryfast -crf 16 -pix_fmt yuv420p "$OUT" &
FP=$!
cd "$F" || exit 1
java -Doice.frames="$FIFO" -Doice.nohitbox=1 -Doice.hudfont=1 -cp "$S/rp/classes:FightingICE.jar:./lib/*:./lib/lwjgl/*:./lib/lwjgl/natives/linux/amd64/*:${OICE_ROOT:?set OICE_ROOT to the repo root}/third_party/parsson-1.1.7.jar" Main --mute > "$S/rec_java3.log" 2>&1 &
JP=$!
timeout 10 tail -f /dev/null
W=$(xdotool search --onlyvisible --name "" | tail -1)
bright() {
  ffmpeg -loglevel error -f x11grab -video_size 960x640 -i :77 -frames:v 1 -vf crop=30:20:18:105,format=gray -f rawvideo - \
    | od -An -tu1 -v | awk '{for(i=1;i<=NF;i++){s+=$i;n++}} END{print int(s/n)}'
}
hold() { xdotool keydown --window "$W" "$1"; timeout 0.25 tail -f /dev/null; xdotool keyup --window "$W" "$1"; timeout 0.6 tail -f /dev/null; }
for t in 1 2 3 4 5 6; do b=$(bright); [ "$b" -gt 20 ] && break; hold Down; done
if [ "$(bright)" -le 20 ]; then echo "cursor not on REPLAY"; kill -9 "$JP" "$FP"; exit 1; fi
hold z
timeout 1800 tail --pid="$JP" -f /dev/null
kill -9 "$JP" 2>/dev/null
wait "$FP"
grep -E "OICE|Round Duration|finished" "$S/rec_java3.log"
ffprobe -v error -count_frames -select_streams v -show_entries stream=nb_read_frames -of csv=p=0 "$OUT"

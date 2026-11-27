import json, os, subprocess, sys
S = os.environ["WORK"]  # scratch dir with vid/n_game{1,2,3}.mp4 and rec/ck/BlackMamba.jsonl
V, C = f"{S}/vid", f"{S}/cut"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
BREAK = 71
games = [json.loads(l) for l in open(f"{S}/rec/ck/BlackMamba.jsonl")]
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode: print(r.stderr[-2000:]); sys.exit(1)
def esc(t): return t.replace(":", r"\:").replace("'", r"\'").replace(",", r"\,")
def caption(top, bottom):
    return (f"pad=960:700:0:0:color=0x0d1117,"
            f"drawtext=fontfile={BOLD}:text='{esc(top)}':fontcolor=white:fontsize=19:x=16:y=648,"
            f"drawtext=fontfile={FONT}:text='{esc(bottom)}':fontcolor=0xb0b8c0:fontsize=15:x=16:y=675")
WHO = "P1 = our agent (one network, no search)   vs   P2 = BlackMamba (2021 champion)"
# plain: each game whole
parts = []
for g in range(3):
    o = f"{C}/plain_g{g+1}.mp4"
    res = games[g]; rw = res["round_wins"]
    run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{V}/n_game{g+1}.mp4", "-vf",
         caption(WHO, f"Game {g+1} of 3, unedited. Real time, the game's 14-frame delay. Rule fixed before play: the first 3 games of seed 40000."),
         "-c:v", "libx264", "-preset", "slow", "-crf", "25", "-pix_fmt", "yuv420p", o])
    parts.append(o)
open(f"{C}/plain.txt", "w").write("".join(f"file '{p}'\n" for p in parts))
run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{C}/plain.txt", "-c", "copy", f"{C}/plain.mp4"])
# highlights: last 8 s of every round
segs = []
for g in range(3):
    end = 0
    for r, rr in enumerate(games[g]["round_results"]):
        end += BREAK + rr["elapsed_frames"]
        hp = rr["remaining_hps"]; won = hp[0] > hp[1]
        s = max(end - 8 * 60, end - rr["elapsed_frames"])
        o = f"{C}/hl_g{g+1}r{r+1}.mp4"
        top = f"HIGHLIGHTS  ·  Game {g+1}, round {r+1}: {'we win' if won else 'BlackMamba wins'} ({hp[0]} to {hp[1]} HP)"
        run(["ffmpeg", "-loglevel", "error", "-y", "-i", f"{V}/n_game{g+1}.mp4", "-vf",
             f"trim=start_frame={s}:end_frame={end},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration=0.8," +
             caption(top, "The last 8 s of every round, all 9 rounds of games 1-3 (seed 40000), including the one we lost. P1 = us, P2 = BlackMamba."),
             "-c:v", "libx264", "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", o])
        segs.append(o)
open(f"{C}/hl.txt", "w").write("".join(f"file '{p}'\n" for p in segs))
run(["ffmpeg", "-loglevel", "error", "-y", "-f", "concat", "-safe", "0", "-i", f"{C}/hl.txt", "-c", "copy", f"{C}/highlights.mp4"])
# GIFs (480 wide, 25 fps): plain = first 15 s of game 1 after the first break; highlights = the 3 game-ending rounds' last 5 s
def gif(src_filter_inputs, out):
    run(["ffmpeg", "-loglevel", "error", "-y", *src_filter_inputs[0], "-filter_complex", src_filter_inputs[1] +
         ",fps=25,scale=480:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=160[p];[b][p]paletteuse=dither=bayer:bayer_scale=4",
         "-loop", "0", out])
gif(([ "-ss", f"{BREAK/60:.3f}", "-t", "15", "-i", f"{C}/plain_g1.mp4"], "[0:v]null"), f"{C}/plain.gif")
ins, fl = [], ""
for g in range(3):
    ins += ["-ss", "3.5", "-t", "5", "-i", f"{C}/hl_g{g+1}r3.mp4"]
fl = "[0:v][1:v][2:v]concat=n=3:v=1:a=0"
gif((ins, fl), f"{C}/highlights.gif")
print("done")

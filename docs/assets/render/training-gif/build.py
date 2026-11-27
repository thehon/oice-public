import base64, glob, json, os
S = os.environ["WORK"]  # scratch dir holding logos/pf96.png (PufferLib avatar) and anim/anim.js
D = os.environ.get("OICE_ROOT", ".") + "/third_party/FightingICE7.1/data/characters/ZEN/graphics"
def uri(p): return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
sprites = {a: [uri(p) for p in sorted(glob.glob(f"{D}/{a}/*.png"))] for a in ["STAND", "STAND_FB", "STAND_RECOV", "FORWARD_WALK"]}
sprites["PUFFER"] = [uri(f"{S}/logos/pf96.png")]
js = open(f"{S}/anim/anim.js").read()
imgs = "".join(f'<img data-a="{k}" src="{u}">' for k, l in sprites.items() for u in l)
html = f"""<!doctype html><html><head><meta charset="utf-8"><style>html,body{{margin:0;overflow:hidden;background:#0d1117}}#sp{{display:none}}</style></head><body>
<canvas id="c" width="800" height="450"></canvas><div id="sp">{imgs}</div>
<script>const SPR={json.dumps(sprites)};
{js}</script></body></html>"""
open(f"{S}/anim/anim.html", "w").write(html)
print(len(html))

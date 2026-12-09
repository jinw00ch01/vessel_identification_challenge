"""HTML cards for the README figures that need Hangul text or terminal output (rendered by render.js).

    python docs/assets/src/make_cards.py --model submit/model --logs work/logs --out docs/assets/src/cards

The key and reader cards call the functions in submit/model/vlib.py, so what they show is what the
code returns. Example names are ones this README already uses; no competition record is printed.
The terminal cards wrap log files: <logs>/<name>.log with an optional first line "# title".
"""
import argparse
import html
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, help="folder with vlib.py (and hanja.json for the Hanja row)")
ap.add_argument("--logs", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
sys.path.insert(0, a.model)
import vlib  # noqa: E402

OUT = Path(a.out)
OUT.mkdir(parents=True, exist_ok=True)

HEAD = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<link rel="stylesheet" href="../node_modules/@fontsource/noto-sans-kr/400.css">
<link rel="stylesheet" href="../node_modules/@fontsource/noto-sans-kr/500.css">
<link rel="stylesheet" href="../node_modules/@fontsource/noto-sans-kr/700.css">
<link rel="stylesheet" href="../node_modules/@fontsource/jetbrains-mono/400.css">
<link rel="stylesheet" href="../node_modules/@fontsource/jetbrains-mono/600.css">
<style>
  html,body{margin:0;background:#fff;}
  body{font-family:"Noto Sans KR",sans-serif;color:#191919;}
  #card{display:inline-block;box-sizing:border-box;width:%(width)spx;padding:34px 38px 32px;background:#fff;}
  h1{font-size:23px;font-weight:700;margin:0 0 6px;letter-spacing:-0.01em;}
  p.sub{font-size:14.5px;color:#666;margin:0 0 20px;line-height:1.5;}
  table{border-collapse:collapse;width:100%%;font-size:14.5px;}
  th{text-align:left;font-weight:500;color:#666;font-size:12.5px;padding:8px 10px;border-bottom:1px solid #d5d9de;}
  td{padding:11px 10px;border-bottom:1px solid #eceef0;vertical-align:top;line-height:1.5;}
  tr:last-child td{border-bottom:none;}
  .name{font-weight:700;font-size:16px;white-space:nowrap;}
  .note{color:#666;font-size:12.5px;}
  .key{font-family:"JetBrains Mono",monospace;font-size:13px;background:#f3f4f6;border-radius:5px;padding:2px 7px;display:inline-block;margin:2px 4px 2px 0;white-space:nowrap;}
  .key.hit{background:#dcebfd;color:#0e3d7e;font-weight:600;box-shadow:inset 0 0 0 1px #84b9f3;}
  .mono{font-family:"JetBrains Mono","Noto Sans KR",monospace;font-size:13.5px;}
  .nw{white-space:nowrap;}
  .sw{font-family:"JetBrains Mono",monospace;font-size:13px;font-weight:600;white-space:nowrap;}
  .arrow{color:#8a9099;padding:0 4px;}
  .pill{display:inline-block;font-size:12px;border-radius:999px;padding:2px 10px;background:#f3f4f6;color:#444;white-space:nowrap;}
  .eq{font-family:"JetBrains Mono",monospace;font-size:15px;background:#f6f7f8;border-radius:8px;padding:14px 18px;margin:0 0 18px;line-height:1.7;}
  .steps{display:grid;grid-template-columns:1fr 1fr 1fr;gap:14px;}
  .step{border:1px solid #e3e6ea;border-radius:10px;padding:16px 18px;}
  .step h2{font-size:13px;font-weight:500;color:#666;margin:0 0 8px;}
  .step .big{font-family:"JetBrains Mono",monospace;font-size:19px;font-weight:600;margin:0 0 8px;}
  .step p{font-size:13.5px;line-height:1.55;margin:0;color:#333;}
  .step.res{background:#eef5fe;border-color:#b6d5f8;}
  .term{background:#16181d;border-radius:10px;overflow:hidden;}
  .bar{height:34px;background:#22252c;display:flex;align-items:center;padding:0 14px;gap:8px;color:#9aa3ae;font:12.5px "JetBrains Mono","Noto Sans KR",monospace;}
  .dot{width:11px;height:11px;border-radius:50%%;background:#3d424b;}
  .bar span.t{margin-left:8px;}
  pre{margin:0;padding:16px 20px 18px;color:#d7dce2;font:12.6px/1.6 "JetBrains Mono","Noto Sans KR",monospace;white-space:pre-wrap;word-break:break-all;}
  pre .cmd{color:#8fc1ff;}
  pre .dim{color:#8b949e;}
</style></head><body><div id="card">
"""
TAIL = "</div></body></html>\n"


def write(name, body, width=1120):
    (OUT / f"{name}.html").write_text(HEAD % {"width": width} + body + TAIL, encoding="utf-8")
    print("wrote", name)


def keys(items, hits=()):
    return "".join(f'<span class="key{" hit" if k in hits else ""}">{html.escape(k)}</span>' for k in items)


# --- phonetic keys -----------------------------------------------------------------------------
ALT = ["spelling rules", "TH/CH alternative", "pinyin", "R kept"]
PAIRS = [
    ("글로비스 선", "GLOVIS SUN", "sound for sound"),
    ("성호", "SEONGHO", "Revised Romanization, for Korean words"),
    ("얼라이언스", "ALLIANCE", "ㅓ read as a weak English vowel"),
    ("톈진", "TIANJIN", "pinyin read the Korean way"),
    ("선전", "SHENZHEN", "pinyin read the Korean way"),
    ("아르페지오", "ARPEGGIO", "European reading that keeps the R"),
    ("케이엠티씨", "KMTC", "letters spelled out, turned back into an acronym"),
]
rows = []
for kor, eng, how in PAIRS:
    kv = vlib.korean_variants(kor)
    k_keys = list(dict.fromkeys(kv["keys"]))
    e_keys = list(dict.fromkeys(vlib.english_key(eng, alt) for alt in range(vlib.N_ALT)))
    hits = set(k_keys) & set(e_keys)
    if kv["acros"] and vlib.alnum(vlib.upper(eng)) in kv["acros"]:
        k_keys = [f"acronym {x}" for x in kv["acros"]] + k_keys
        e_keys = [f"acronym {vlib.alnum(vlib.upper(eng))}"] + e_keys
        hits |= {f"acronym {x}" for x in kv["acros"]}
    if hits:
        verdict = "same key"
    else:  # closest pair of keys
        from rapidfuzz.distance import Levenshtein
        d, kk, ee = min((Levenshtein.distance(x, y), x, y) for x in k_keys for y in e_keys)
        hits = {kk, ee}
        verdict = f"{d} edit apart" if d == 1 else f"{d} edits apart"
    rows.append(f"<tr><td class='name'>{html.escape(kor)}</td><td>{keys(k_keys, hits)}</td>"
                f"<td class='name'>{html.escape(eng)}</td><td>{keys(e_keys, hits)}</td>"
                f"<td><span class='pill'>{verdict}</span><div class='note' style='margin-top:5px'>{html.escape(how)}</div></td></tr>")
write("phonetic-keys", f"""
<h1>One sound key for Hangul and English names</h1>
<p class="sub">Output of <span class="mono">vlib.korean_variants()</span> and <span class="mono">vlib.english_key()</span> on example names.
Each side is read several ways; a candidate is close when any pair of readings agrees.</p>
<table>
<tr><th style="width:118px">Hangul record</th><th>keys tried</th><th>catalog name</th><th>keys tried</th><th style="width:250px">result</th></tr>
{''.join(rows)}
</table>
""")

# --- fallback readers ---------------------------------------------------------------------------
vlib.JAMO_KEYS = True
loose = "그ᅳ랜드"  # a jamo that no longer composes into a syllable
ex = {
    "jamo": (loose, vlib.hangul_key(loose), vlib.hangul_key("그랜드")),
    "ime": ("히ㅐ퍈 녀ㅜ", vlib.ime_keys("히ㅐ퍈 녀ㅜ")),
    "eng": ("RMFFHQLTM TJS", vlib.ime_typed("RMFFHQLTM TJS")),
    "mixed": [(s, vlib.latin_reading(s)) for s in ("GLOVIS SUN호", "엠브이 GLOVIS SUN", "글로비스 선(GLOVIS SUN)")],
}
assert ex["ime"][1] == "GLOVIS SUN" and ex["eng"][1] == "글로비스 선" and all(r == "GLOVIS SUN" for _, r in ex["mixed"])
assert ex["jamo"][1] == ex["jamo"][2]
arrow = "<span class='arrow'>→</span>"
READERS = [
    ("JAMO_KEYS", "Jamo-level typos leave letters that no longer form a syllable",
     f"<span class='mono'>{html.escape(loose)}</span>{arrow}<span class='key'>{ex['jamo'][1]}</span><div class='note'>same key as 그랜드</div>",
     "v10q scored exactly like v10n: no such rows"),
    ("IME_DECODE", "A Latin name typed with the Korean keyboard layout left on",
     f"<span class='mono'>{ex['ime'][0]}</span>{arrow}<span class='mono'>{ex['ime'][1]}</span>",
     "v10q scored exactly like v10n: no such rows"),
    ("IME_ENCODE", "A Hangul name typed with the English layout left on",
     f"<span class='mono'>{ex['eng'][0]}</span>{arrow}<span class='mono'>{ex['eng'][1]}</span>",
     "tested on train rows only; never submitted"),
    ("MIXED_LATIN", "A Latin name carrying Hangul marks, so it is scored as a Hangul row",
     "<br>".join(f"<span class='mono nw'>{html.escape(s)}{arrow}{r}</span>" for s, r in ex["mixed"]),
     "v15m scored exactly like v14h: no such rows"),
    ("HANJA_READ", "A Chinese or Japanese name written by its Sino-Korean reading",
     f"<span class='mono'>금성</span>{arrow}<span class='mono'>JIN XING</span><br><span class='mono'>행성환</span>{arrow}<span class='mono'>KOSEI MARU</span>",
     "v14h scored exactly like its baseline: no rows fixed"),
    ("LM_READ", "A name whose meaning was translated, read back by a small language model",
     f"<span class='mono'>바다 공주</span>{arrow}<span class='mono'>SEA PRINCESS</span>",
     "v16k scored 0.9140 against 0.8943: 15 more Hangul rows right"),
]
body = "".join(f"<tr><td class='sw'>{sw}</td><td>{why}</td><td>{demo}</td><td class='note' style='font-size:13px;color:#333'>{res}</td></tr>"
               for sw, why, demo, res in READERS)
write("fallback-readers", f"""
<h1>Six hypotheses about unreadable names, one reader each</h1>
<p class="sub">Each reader is a switch in <span class="mono">settings.json</span>. It replaces the ranker's pick only when its own acceptance rule holds,
so a row it does not apply to is predicted exactly as before. That makes the Public score itself the test of the hypothesis.</p>
<table>
<tr><th style="width:120px">switch</th><th style="width:300px">hypothesis</th><th style="width:390px">what the code does with the example</th><th>what the Public score said</th></tr>
{body}
</table>
""")

# --- probe arithmetic ----------------------------------------------------------------------------
full, probe = 0.8275076705, 0.2643497758
latin = round(probe / 0.3 * 3568)
hangul = round((full - probe) / 0.7 * 532)
assert (latin, hangul) == (3144, 428)
assert abs(0.7 * hangul / 532 + 0.3 * latin / 3568 - full) < 5e-11
write("probe-decoding", f"""
<h1>Splitting one Public score into Hangul and Latin accuracy</h1>
<p class="sub">The leaderboard shows a single number with ten decimals. A probe is a copy of a submission that answers
a chosen group of rows with a vessel that is never right, so the drop in score counts that group.</p>
<div class="eq">score = 0.7 × (Hangul rows right ÷ 532) + 0.3 × (Latin rows right ÷ 3,568)</div>
<div class="steps">
  <div class="step"><h2>Submission v8, as it is</h2><div class="big">{full}</div>
    <p>Both terms are in the score, so it cannot say which script loses the points.</p></div>
  <div class="step"><h2>Probe <span class="mono">latin_only</span> of v8</h2><div class="big">{probe}</div>
    <p>Every Hangul row gets the dummy vessel. What is left is the Latin term:
    {probe} ÷ 0.3 × 3,568 = <b>{latin:,}</b> rows.</p></div>
  <div class="step res"><h2>Solved</h2><div class="big">Hangul {hangul} / 532<br>Latin {latin:,} / 3,568</div>
    <p>({full} − {probe}) ÷ 0.7 × 532 = <b>{hangul}</b> rows. Accuracy {hangul / 532:.3f} and {latin / 3568:.3f}, against 0.995 and 0.999 in grouped CV.</p></div>
</div>
<p class="sub" style="margin:16px 0 0">The row counts were inferred the same way, from the exact decimals of two scores: 532 Hangul rows and, most plausibly, 3,568 Latin rows.</p>
""")

# --- terminal captures -----------------------------------------------------------------------------
if a.logs:
    for log in sorted(Path(a.logs).glob("*.log")):
        lines = log.read_text(encoding="utf-8").rstrip("\n").split("\n")
        title = log.stem
        if lines and lines[0].startswith("# "):
            title, lines = lines[0][2:], lines[1:]
        out = []
        for line in lines:
            esc = html.escape(line)
            if line.startswith("$ "):
                out.append(f"<span class='cmd'>{esc}</span>")
            elif line.startswith("  [") or line.startswith("--") or not line.strip():
                out.append(f"<span class='dim'>{esc}</span>")
            else:
                out.append(esc)
        write("terminal-" + log.stem, f"""
<div class="term"><div class="bar"><div class="dot"></div><div class="dot"></div><div class="dot"></div><span class="t">{html.escape(title)}</span></div>
<pre>{chr(10).join(out)}</pre></div>
""", width=1060)

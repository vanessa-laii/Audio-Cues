"""Stage 3. Suggest groups and write one offline page for a person to label.

    python -m step1.listening_page

Groups are suggestions only. A person decides what each clip is.
"""
import argparse
import base64
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from step1 import audio

THRESHOLD = 0.8  # Uncalibrated starting point; only affects page order and hints.


def similarity_matrix(mels):
    n = len(mels)
    s = np.eye(n)
    for i in range(n):
        for j in range(i):
            s[i, j] = s[j, i] = audio.similarity(mels[i], mels[j])
    return s


def group(sim, threshold=THRESHOLD):
    """Complete linkage: every pair in a group is alike, so groups cannot chain."""
    if len(sim) < 2:
        return np.ones(len(sim), dtype=int)
    d = np.clip(1 - sim, 0, None)
    np.fill_diagonal(d, 0)
    return fcluster(linkage(squareform(d, checks=False), "complete"), 1 - threshold, "distance")


def mime(b):
    """Audio type from the first bytes. Links often have the wrong extension."""
    if b[:4] == b"RIFF":
        return "audio/wav"
    if b[:4] == b"OggS":
        return "audio/ogg"
    if b[:4] == b"fLaC":
        return "audio/flac"
    if b[4:8] == b"ftyp":
        return "audio/mp4"
    if b[:4] == b"\x1aE\xdf\xa3":
        return "audio/webm"
    return "audio/mpeg"


PAGE = """<!doctype html><meta charset=utf-8><title>Step 1 listening sheet</title>
<style>body{font:15px system-ui;max-width:1100px;margin:2rem auto;padding:0 1rem}
td,th{padding:.4rem;border-bottom:1px solid #ccc;text-align:left}tr.new td{border-top:3px solid #555}
audio{width:220px;height:32px}</style><h1>Step 1 listening sheet</h1>
<p><b>Private: this page contains the sounds. Do not post it.</b></p>
<p>Play each clip before opening its title, then choose what it is.</p><ul>
<li><b>Sound effect:</b> a short, non-speech sound an editor could add. Laughs, screams and crowd noises count
if there are no words.</li>
<li><b>Music:</b> part of a song or tune. A short sting of a few notes, such as a rimshot or sad trombone,
is a sound effect.</li>
<li><b>Speech:</b> any clear words, even with an effect mixed in.</li>
<li><b>Unsure:</b> use this freely and add a note. Unsure clips are left out of the final list.</li>
<li><b>Names:</b> give two clips the same name only if they are the <b>same recording</b>, even if trimmed, pitched
or lower quality. Two different booms get two names, such as "deep boom" and "metal boom".</li></ul>
<p>Thick lines separate groups the computer thinks sound alike. They can be wrong, and copies can sit in different
groups. When done, replay clips that share a name to check them. Answers are saved in this browser.</p>
<p>Your initials <input id=who> <button id=save>Download labels.csv</button> <span id=left></span></p>
<datalist id=names></datalist><table><tr><th>Group<th>Title<th>Sound<th>What is it?<th>Effect name<th>Notes</tr>
__ROWS__</table><script>
const K='step1-labels',S=JSON.parse(localStorage.getItem(K)||'{}'),rows=[...document.querySelectorAll('tr[data-id]')];
const who=document.getElementById('who');who.value=S.who||'';
function sync(){const names=new Set();let left=0;S.who=who.value;rows.forEach(r=>{const v={};
r.querySelectorAll('[name]').forEach(e=>v[e.name]=e.value.trim());S[r.dataset.id]=v;
if(v.effect)names.add(v.effect);if(!v.kind||(v.kind=='effect'&&!v.effect))left++});
localStorage.setItem(K,JSON.stringify(S));const d=document.getElementById('names');d.replaceChildren(
...[...names].sort().map(n=>{const o=document.createElement('option');o.value=n;return o}));
document.getElementById('left').textContent=left+' left'}
rows.forEach(r=>r.querySelectorAll('[name]').forEach(e=>{e.value=(S[r.dataset.id]||{})[e.name]||''}));
document.addEventListener('change',sync);sync();
document.getElementById('save').onclick=()=>{sync();const q=s=>'"'+String(s).replace(/"/g,'""')+'"';
const t=['clip_id,kind,effect,notes,listener',...rows.map(r=>{const v=S[r.dataset.id];
return [r.dataset.id,v.kind,v.effect,v.notes,S.who].map(q).join(',')})].join('\\n');
const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([t],{type:'text/csv'}));a.download='labels.csv';a.click()};
</script>"""

ROW = """<tr data-id="{id}" class="{cls}"><td>{group}<td><details><summary>show</summary>{title}</details><small>{sec:.1f} s</small>
<td><audio controls preload=none src="data:{mime};base64,{b64}"></audio>
<td><select name=kind><option value="">choose<option value=effect>sound effect<option value=music>music
<option value=speech>speech<option value=unsure>unsure</select><td><input name=effect list=names><td><input name=notes></tr>"""


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="data/step1")
    out = Path(p.parse_args().dir)
    clips = pd.read_csv(out / "clips.csv", dtype={"clip_id": str}, keep_default_na=False)
    mels = [audio.log_mel(audio.decode(out / "audio" / c)) for c in clips["clip_id"]]
    sim = similarity_matrix(mels)
    clips["group"] = group(sim)
    pd.DataFrame(sim, clips["clip_id"], clips["clip_id"]).to_csv(out / "similarity.csv")

    # Groups are ordered by their most played clip.
    clips["best"] = clips.groupby("group")["rank"].transform("min")
    clips = clips.sort_values(["best", "rank"])
    clips["group"] = pd.factorize(clips["group"])[0] + 1
    clips.drop(columns="best").to_csv(out / "suggested_groups.csv", index=False)

    rows, last = [], None
    for r in clips.to_dict("records"):
        body = (out / "audio" / r["clip_id"]).read_bytes()
        rows.append(ROW.format(
            id=r["clip_id"], cls="new" if r["group"] != last else "", group=r["group"],
            title=html.escape(r["title"]), sec=r["decoded_seconds"],
            mime=mime(body), b64=base64.b64encode(body).decode()))
        last = r["group"]
    (out / "listen.html").write_text(PAGE.replace("__ROWS__", "\n".join(rows)), encoding="utf-8")
    print(json.dumps({"clips": len(clips), "suggested_groups": int(clips["group"].max())}))


if __name__ == "__main__":
    main()

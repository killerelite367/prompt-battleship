"""Prompt Battleship: two LLM admirals, one model, different prompts.

Run with:  streamlit run app.py

UI follows a design system generated with the ui-ux-pro-max skill:
style "Dark Mode (OLED)", font pairing "Gaming Bold" (Russo One + Chakra Petch),
plus its accessibility rules (no colour-only meaning, atomic status updates,
visible busy state, 44px targets, reduced motion).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import streamlit as st

from agents import MODELS, HuntTargetBot, LLMPlayer, RandomBot
from battleship import ROWS, SIZE, cell_name
from game import Match, match_from_replay, report_markdown
from prompts import PRESETS

st.set_page_config(page_title="Prompt Battleship", page_icon=":material/anchor:", layout="wide")

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

NAMES = ["Alpha", "Bravo"]
SIDE = ["a", "b"]

ICON_ANCHOR = ('<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" '
               'stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="5" r="3"/><line x1="12" y1="22" x2="12" y2="8"/>'
               '<path d="M5 12H2a10 10 0 0 0 20 0h-3"/></svg>')
ICON_X = ('<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 7l10 10M17 7L7 17" stroke="currentColor" '
          'stroke-width="3.2" stroke-linecap="round"/></svg>')

st.markdown("""
<style>
:root {
  --bg:#0F172A; --card:#1B2336; --muted:#272F42; --mfg:#94A3B8; --line:#334155; --fg:#F8FAFC;
  --ok:#22C55E; --hit:#EF4444; --sunk:#7F1D1D; --a:#F97316; --b:#38BDF8; --water:#15233B; --wline:#22314D;
}
.block-container {padding-top: 3.8rem; max-width: 1280px;}
.stButton button, .stDownloadButton button {min-height: 44px; font-weight: 600;}
.stButton button:focus-visible, .stDownloadButton button:focus-visible {outline: 2px solid var(--fg); outline-offset: 2px;}

/* hero + matchup bar */
.pb-brand {display:flex; align-items:center; gap:.7rem;}
.pb-brand svg {width:38px; height:38px; color:var(--ok); flex:none;}
.pb-brand span {font-family:"Russo One",sans-serif; font-size:clamp(1.9rem,3.4vw,2.6rem); line-height:1.05;}
.pb-tag {color:var(--mfg); margin:.35rem 0 1rem; font-size:1.05rem; max-width:70ch;}
.pb-vs {display:grid; grid-template-columns:minmax(0,1fr) auto minmax(0,1fr); align-items:stretch;
        background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; margin:.2rem 0 1rem;}
.pb-vs .side {padding:.75rem 1rem; min-width:0;}
.pb-vs .side.b {text-align:right;}
.pb-vs .side.a {border-left:5px solid var(--a);} .pb-vs .side.b {border-right:5px solid var(--b);}
.pb-vs .who {font-family:"Russo One",sans-serif; font-size:1.35rem;}
.pb-vs .side.a .who {color:var(--a);} .pb-vs .side.b .who {color:var(--b);}
.pb-vs small {display:block; color:var(--mfg); font-size:.85rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis;}
.pb-vs .mid {display:grid; place-items:center; padding:.5rem 1.2rem; background:var(--muted); text-align:center;}
.pb-vs .mid b {font-family:"Russo One",sans-serif; font-size:1.2rem; letter-spacing:.06em;}
.pb-vs .mid small {white-space:nowrap;}

/* status line */
.pb-status {display:flex; align-items:center; gap:.6rem; padding:.6rem .9rem; border-radius:8px;
            background:var(--muted); font-weight:600; margin-bottom:1rem; min-height:44px;}
.pb-status .dot {width:10px; height:10px; border-radius:50%; background:var(--mfg); flex:none;}
.pb-status.live .dot {background:var(--ok); box-shadow:0 0 0 0 rgba(34,197,94,.6); animation:pb-ping 1.4s infinite;}
.pb-status.win {background:#14532d;} .pb-status.win .dot {background:var(--ok);}

/* player panel */
.pb-head {display:flex; align-items:center; gap:.6rem; flex-wrap:wrap;}
.pb-name {font-family:"Russo One",sans-serif; font-size:1.45rem;}
.pb-chip {font-size:.8rem; padding:3px 10px; border-radius:999px; border:1px solid currentColor; font-weight:600;}
.pb-turn {font-size:.78rem; padding:3px 9px; border-radius:999px; background:var(--ok); color:#0F172A; font-weight:700;}
.pb-model {color:var(--mfg); font-size:.85rem; margin-top:.1rem;}
.side-a .pb-name, .side-a .pb-chip {color:var(--a);} .side-b .pb-name, .side-b .pb-chip {color:var(--b);}
.pb-stats {display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:6px; margin:.7rem 0;}
.pb-stat {background:var(--card); border-radius:8px; padding:.45rem .6rem; border-top:3px solid var(--line);}
.side-a .pb-stat {border-top-color:var(--a);} .side-b .pb-stat {border-top-color:var(--b);}
.pb-stat small {display:block; color:var(--mfg); font-size:.75rem;}
.pb-stat b {font-size:1.15rem; font-variant-numeric:tabular-nums;}
.pb-fleet {display:flex; flex-wrap:wrap; gap:.35rem .9rem; font-size:.82rem; color:var(--mfg); margin-bottom:.55rem;}
.pb-fleet .ship {display:flex; align-items:center; gap:.35rem;}
.pb-fleet .ship.sunk {text-decoration:line-through; opacity:.7;}
.pb-fleet i {display:inline-block; width:11px; height:11px; border-radius:2px; background:var(--muted); border:1px solid var(--line);}
.pb-fleet i.h {background:var(--hit); border-color:var(--hit);}
.pb-label {color:var(--mfg); font-size:.8rem; margin:.1rem 0 .35rem;}

/* board */
.pb-grid {display:grid; grid-template-columns:20px repeat(8,minmax(0,1fr)); gap:3px; max-width:330px;}
.pb-lab {font-size:12px; color:var(--mfg); display:grid; place-items:center;}
.pb-c {aspect-ratio:1; border-radius:5px; background:var(--water); border:1px solid var(--wline); display:grid; place-items:center; color:#fff;}
.pb-c svg {width:70%; height:70%;}
.pb-ship {background:#1E2C46; border:1px dashed #64748B;}
.pb-miss::after {content:""; width:28%; aspect-ratio:1; border-radius:50%; background:var(--mfg);}
.pb-hit {background:var(--hit); border-color:var(--hit);}
.pb-sunk {background:repeating-linear-gradient(45deg,var(--sunk) 0 5px,#991b1b 5px 10px); border-color:#b91c1c; color:#fecaca;}
.pb-last {outline:3px solid var(--fg); outline-offset:-1px; animation:pb-pop .28s ease-out;}

/* thinking / decision box */
.pb-think {background:var(--card); border-left:4px solid var(--line); padding:.75rem .95rem; border-radius:8px;
           min-height:6.2rem; max-height:9.5rem; overflow-y:auto; font-size:.93rem; line-height:1.5; white-space:pre-wrap; margin:.2rem 0 .8rem;}
.side-a .pb-think {border-left-color:var(--a);} .side-b .pb-think {border-left-color:var(--b);}
.pb-think .t {display:block; font-weight:700; font-size:1rem; margin-bottom:.2rem;}
.pb-think .note {color:#FCD34D;}
.pb-think.busy {color:var(--mfg);}
.pb-dots {display:inline-flex; gap:4px; margin-right:.4rem; vertical-align:middle;}
.pb-dots i {width:7px; height:7px; border-radius:50%; background:currentColor; animation:pb-blink 1.2s infinite;}
.pb-dots i:nth-child(2) {animation-delay:.2s;} .pb-dots i:nth-child(3) {animation-delay:.4s;}

/* legend, empty state, winner */
.pb-legend {display:flex; flex-wrap:wrap; gap:.5rem 1.4rem; color:var(--mfg); font-size:.85rem; margin:1rem 0 .4rem;}
.pb-legend span {display:flex; align-items:center; gap:.45rem;}
.pb-legend .pb-c {width:22px; aspect-ratio:1;}
.pb-empty {background:var(--card); border:1px solid var(--line); border-radius:12px; padding:1.4rem 1.5rem;}
.pb-empty h3 {font-family:"Russo One",sans-serif; margin:0 0 .8rem; font-size:1.3rem;}
.pb-steps {display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:12px;}
.pb-steps div {background:var(--muted); border-radius:8px; padding:.8rem .9rem;}
.pb-steps b {display:block; color:var(--ok); font-family:"Russo One",sans-serif; margin-bottom:.2rem;}
.pb-win {border-radius:12px; padding:1.1rem 1.3rem; margin:1.2rem 0 .8rem; background:var(--card); border:1px solid var(--line);}
.pb-win.a {border-left:8px solid var(--a);} .pb-win.b {border-left:8px solid var(--b);}
.pb-win .big {font-family:"Russo One",sans-serif; font-size:clamp(1.4rem,2.6vw,2rem); line-height:1.15;}
.pb-win.a .big span {color:var(--a);} .pb-win.b .big span {color:var(--b);}
.pb-win p {color:var(--mfg); margin:.35rem 0 0;}

@keyframes pb-pop {from {transform:scale(.6);} to {transform:scale(1);}}
@keyframes pb-blink {0%,80%,100% {opacity:.25;} 40% {opacity:1;}}
@keyframes pb-ping {0% {box-shadow:0 0 0 0 rgba(34,197,94,.55);} 100% {box-shadow:0 0 0 9px rgba(34,197,94,0);}}
@media (prefers-reduced-motion: reduce) {*,*::before,*::after {animation:none !important; transition:none !important;}}
@media (max-width: 640px) {.pb-stats {grid-template-columns:repeat(2,minmax(0,1fr));} .pb-vs .mid {padding:.5rem .6rem;}}
</style>
""", unsafe_allow_html=True)


# ---------- helpers ----------
def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def secret_key() -> str:
    try:
        if "NVIDIA_API_KEY" in st.secrets:
            return st.secrets["NVIDIA_API_KEY"]
    except Exception:
        pass
    return os.environ.get("NVIDIA_API_KEY", "")


def board_html(board, last: str | None, reveal: bool, label: str) -> str:
    out = [f'<div class="pb-grid" role="img" aria-label="{esc(label)}"><div></div>']
    out += [f'<div class="pb-lab" aria-hidden="true">{c + 1}</div>' for c in range(SIZE)]
    for r in range(SIZE):
        out.append(f'<div class="pb-lab" aria-hidden="true">{ROWS[r]}</div>')
        for c in range(SIZE):
            sym = board.symbol((r, c))
            cls = {"o": "pb-miss", "X": "pb-hit", "#": "pb-sunk"}.get(sym, "")
            if sym == "." and reveal and board.ship_at((r, c)):
                cls = "pb-ship"
            if last == cell_name(r, c):
                cls += " pb-last"
            mark = ICON_X if sym in "X#" else ""
            out.append(f'<div class="pb-c {cls}" title="{cell_name(r, c)}" aria-hidden="true">{mark}</div>')
    out.append("</div>")
    return "".join(out)


def fleet_html(board) -> str:
    parts = []
    for s in board.ships:
        pips = "".join('<i class="h"></i>' if c in s.hits else "<i></i>" for c in s.cells)
        parts.append(f'<span class="ship{" sunk" if s.sunk else ""}">{esc(s.name)} {pips}</span>')
    return '<div class="pb-fleet" aria-label="Enemy fleet status">' + "".join(parts) + "</div>"


LEGEND = (
    '<div class="pb-legend" aria-label="Legend">'
    '<span><span class="pb-c"></span>Not fired yet</span>'
    '<span><span class="pb-c pb-miss"></span>Miss</span>'
    f'<span><span class="pb-c pb-hit">{ICON_X}</span>Hit</span>'
    f'<span><span class="pb-c pb-sunk">{ICON_X}</span>Sunk ship</span>'
    '<span><span class="pb-c pb-ship"></span>Hidden ship (spectator view)</span>'
    '<span><span class="pb-c pb-last"></span>Latest shot</span>'
    "</div>")


def verdict(mv) -> str:
    return {"miss": "miss", "hit": "HIT", "sunk": f"HIT, sank the {mv['ship']}"}[mv["result"]]


def render(match: Match, slots, reveal: bool, thinking: int | None = None):
    n = len(match.moves)
    # matchup bar
    a, b = match.meta
    slots["vs"].markdown(
        '<div class="pb-vs">'
        f'<div class="side a"><div class="who">Alpha</div><small>{esc(a["strategy"])} · {esc(a.get("model", ""))}</small></div>'
        f'<div class="mid"><div><b>VS</b><small>Shot {n}</small></div></div>'
        f'<div class="side b"><div class="who">Bravo</div><small>{esc(b["strategy"])} · {esc(b.get("model", ""))}</small></div>'
        "</div>", unsafe_allow_html=True)
    # one atomic status message (announced by screen readers without moving focus)
    if match.done:
        cls, text = "win", f"{NAMES[match.winner]} wins after {n} shots in total."
    elif thinking is not None:
        cls, text = "live", f"Shot {n + 1}: {NAMES[thinking]} is choosing a target…"
    elif n:
        mv = match.moves[-1]
        cls, text = ("live" if ss.auto else ""), f"Shot {n}: {NAMES[mv['player']]} fired at {mv['cell']}, {verdict(mv)}."
    else:
        cls, text = "", f"Ready. {NAMES[match.current]} fires first."
    slots["status"].markdown(f'<div class="pb-status {cls}" role="status" aria-atomic="true"><span class="dot"></span>{esc(text)}</div>',
                             unsafe_allow_html=True)
    for p in (0, 1):
        meta, s = match.meta[p], match.stats(p)
        enemy = match.boards[1 - p]
        mine = [m for m in match.moves if m["player"] == p]
        last = mine[-1] if mine else None
        next_chip = '<span class="pb-turn">next to fire</span>' if (not match.done and match.current == p) else ""
        stats = [("Shots", s["shots"]), ("Hit rate", f'{s["accuracy"]:.0%}'), ("Ships sunk", f'{s["sunk"]}/{len(enemy.ships)}'),
                 ("Invalid answers", s["invalid"])]
        slots[f"head{p}"].markdown(
            f'<div class="side-{SIDE[p]}"><div class="pb-head"><span class="pb-name">{NAMES[p]}</span>'
            f'<span class="pb-chip">{esc(meta["strategy"])}</span>{next_chip}</div>'
            f'<div class="pb-model">{esc(meta.get("model", ""))}</div>'
            '<div class="pb-stats">' + "".join(f'<div class="pb-stat"><small>{k}</small><b>{v}</b></div>' for k, v in stats) + "</div>"
            + fleet_html(enemy) + "</div>", unsafe_allow_html=True)
        label = f"{NAMES[p]}'s view of the enemy grid: {s['shots']} shots, {s['hits']} hits, {s['sunk']} ships sunk."
        slots[f"board{p}"].markdown('<div class="pb-label">Enemy waters</div>' + board_html(enemy, last and last["cell"], reveal, label),
                                    unsafe_allow_html=True)
        if thinking == p:
            body = ('<div class="pb-think busy" aria-busy="true"><span class="pb-dots" aria-hidden="true"><i></i><i></i><i></i></span>'
                    f'{NAMES[p]} is reading the board and reasoning…</div>')
        elif last:
            extra = ""
            if not last["valid_first_try"]:
                extra = ('<span class="note">  Invalid answer twice: a random shot was fired.</span>' if last["fallback"]
                         else '<span class="note">  First answer was invalid, corrected on retry.</span>')
            secs = f' · {last["latency"]:.1f}s' if last["latency"] else ""
            reason = esc(last["reasoning"]) or "<i>No reasoning given.</i>"
            body = f'<div class="pb-think"><span class="t">{last["cell"]}: {verdict(last)}{secs}</span>{reason}{extra}</div>'
        else:
            body = '<div class="pb-think"><i>Waiting for the first shot.</i></div>'
        slots[f"think{p}"].markdown(f'<div class="side-{SIDE[p]}">{body}</div>', unsafe_allow_html=True)


def set_prompt(i: int):
    preset = st.session_state[f"strategy{i}"]
    if preset in PRESETS:
        st.session_state[f"prompt{i}"] = PRESETS[preset]["prompt"]


# ---------- sidebar ----------
ss = st.session_state
ss.setdefault("match", None)
ss.setdefault("auto", False)
ss.setdefault("error", "")

with st.sidebar:
    st.header("Match setup")
    mode = st.radio("Mode", ["Live LLM match", "Watch a replay", "Practice bots (no API key)"],
                    help="Practice bots are simple scripted players, not LLMs. Use them to try the app without a key.")
    cfg, key, replay_data = [], "", None
    if mode == "Live LLM match":
        key_in = st.text_input("NVIDIA API key", type="password", placeholder="nvapi-…",
                               help="Free from build.nvidia.com. Used only for this session's model calls.")
        key = key_in or secret_key()
        if not key_in and key:
            st.caption("Using the key saved in this app's secrets.")
        for i, default in ((0, "Zero-shot"), (1, "Few-shot strategist")):
            st.subheader(NAMES[i])
            ss.setdefault(f"strategy{i}", default)
            ss.setdefault(f"prompt{i}", PRESETS[default]["prompt"])
            strat = st.selectbox("Prompt strategy", list(PRESETS) + ["Custom"], key=f"strategy{i}",
                                 on_change=set_prompt, args=(i,))
            if strat in PRESETS:
                st.caption(PRESETS[strat]["blurb"])
            model = st.selectbox("Model", MODELS, key=f"model{i}")
            temp = st.slider("Temperature", 0.0, 1.0, 0.3, 0.1, key=f"temp{i}")
            with st.expander("Edit system prompt"):
                st.text_area("System prompt", key=f"prompt{i}", height=260, label_visibility="collapsed")
            cfg.append({"name": NAMES[i], "strategy": strat, "model": model, "temperature": temp, "prompt": ss[f"prompt{i}"]})
    elif mode == "Watch a replay":
        bundled = sorted(Path(__file__).parent.glob("replays/*.json"))
        up = st.file_uploader("Replay file (.json)", type="json")
        pick = st.selectbox("Or a saved match", ["–"] + [p.name for p in bundled]) if bundled else "–"
        try:
            if up is not None:
                replay_data = json.load(up)
            elif pick != "–":
                replay_data = json.loads((Path(__file__).parent / "replays" / pick).read_text())
        except Exception as e:
            st.error(f"Could not read that replay: {e}")
        if not bundled and up is None:
            st.caption("Play a live match and download its replay to watch it here.")
    else:
        st.caption("Alpha fires at random. Bravo uses a scripted hunt-and-target algorithm. Neither is an LLM.")

    st.subheader("Board")
    seed = st.number_input("Fleet seed", 0, 99999, 7, help="Same seed, same ship layout.")
    mirror = st.checkbox("Mirror fleets", True, help="Both sides hide an identical layout, so luck is equal.")
    first = st.radio("Fires first", NAMES, horizontal=True)
    delay = st.slider("Pause between shots (s)", 0.0, 3.0, 1.0, 0.25,
                      help="Free NVIDIA keys have a per-minute request limit. A pause keeps you under it.")
    reveal = st.checkbox("Spectator view (show hidden ships)", True)


# ---------- header ----------
st.markdown(f'<div class="pb-brand">{ICON_ANCHOR}<span>Prompt Battleship</span></div>'
            '<p class="pb-tag">Two AI admirals play Battleship with the same model and different prompts. '
            'Watch how much prompt engineering changes the game.</p>', unsafe_allow_html=True)


def new_match():
    ss.auto, ss.error = False, ""
    f = NAMES.index(first)
    if mode == "Live LLM match":
        if not key:
            ss.error = "Add your NVIDIA API key in the sidebar first. It's free from build.nvidia.com."
            return
        players = [LLMPlayer(c["model"], c["prompt"], c["temperature"], api_key=key, seed=seed + i) for i, c in enumerate(cfg)]
        meta = [{k: c[k] for k in ("name", "strategy", "model", "temperature", "prompt")} for c in cfg]
        ss.match = Match(players, meta, seed, mirror, f)
    elif mode == "Watch a replay":
        if not replay_data:
            ss.error = "Choose a replay file in the sidebar first."
            return
        try:
            ss.match = match_from_replay(replay_data)
        except Exception as e:
            ss.error = str(e)
    else:
        players = [RandomBot(seed), HuntTargetBot(seed + 1)]
        meta = [{"name": "Alpha", "strategy": "Random shooter (bot)", "model": "scripted, no LLM"},
                {"name": "Bravo", "strategy": "Hunt & target (bot)", "model": "scripted, no LLM"}]
        ss.match = Match(players, meta, seed, mirror, f)


c1, c2, c3, _ = st.columns([1.25, 1.1, 1.25, 2.4])
start_label = "Load replay" if mode == "Watch a replay" else "New match"
if c1.button(start_label, type="primary", icon=":material/restart_alt:", width="stretch"):
    new_match()
m: Match | None = ss.match
can_play = m is not None and not m.done
want_step = c2.button("Next shot", icon=":material/skip_next:", disabled=not can_play, width="stretch")
if want_step:
    ss.auto = False
if ss.auto:
    if c3.button("Stop", icon=":material/stop:", width="stretch"):
        ss.auto = False
        st.rerun()
elif c3.button("Auto-play", icon=":material/play_arrow:", disabled=not can_play, width="stretch"):
    ss.auto = True

if ss.error:
    st.error(ss.error, icon=":material/error:")

if m is None:
    st.markdown(
        '<div class="pb-empty"><h3>Set up a match</h3><div class="pb-steps">'
        '<div><b>1. Pick a mode</b>Live LLM match needs a free NVIDIA key. No key yet? Choose Practice bots.</div>'
        '<div><b>2. Arm both admirals</b>Choose a prompt strategy and model for Alpha and Bravo, or write your own prompt.</div>'
        '<div><b>3. Press New match</b>Then step shot by shot, or press Auto-play and watch them reason.</div>'
        "</div></div>", unsafe_allow_html=True)
    st.stop()

slots = {"vs": st.empty(), "status": st.empty()}
left, right = st.columns(2, gap="large")
for p, col in ((0, left), (1, right)):
    with col:
        slots[f"head{p}"] = st.empty()
        slots[f"think{p}"] = st.empty()
        slots[f"board{p}"] = st.empty()
st.markdown(LEGEND, unsafe_allow_html=True)
render(m, slots, reveal)


def play_one() -> None:
    """One shot. LLM players get a visible 'thinking' state while the model works."""
    p = m.current
    if getattr(m.players[p], "kind", "") == "llm":
        render(m, slots, reveal, thinking=p)
    try:
        m.step()
    except Exception as e:
        ss.auto = False
        ss.error = f"The model call failed: {e}"
        st.rerun()
    render(m, slots, reveal)


if want_step and not m.done:
    play_one()
    if m.done:
        st.rerun()
while ss.auto and not m.done:
    time.sleep(delay)
    play_one()
if ss.auto and m.done:
    ss.auto = False
    st.rerun()

# ---------- result ----------
if m.done:
    w, s = m.winner, m.stats(m.winner)
    lose = m.stats(1 - w)
    st.markdown(
        f'<div class="pb-win {SIDE[w]}"><div class="big"><span>{NAMES[w]}</span> wins with '
        f'{esc(m.meta[w]["strategy"])}</div>'
        f'<p>Sank the whole fleet in {s["shots"]} shots ({s["accuracy"]:.0%} hit rate, {s["invalid"]} invalid answers). '
        f'{NAMES[1 - w]} hit {lose["accuracy"]:.0%} with {lose["invalid"]} invalid answers.</p></div>',
        unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    d1.download_button("Download replay (.json)", json.dumps(m.to_dict(), indent=1), icon=":material/download:",
                       file_name=f"battleship-replay-seed{m.seed}.json", mime="application/json", width="stretch")
    d2.download_button("Download match report (.md)", report_markdown(m), icon=":material/description:",
                       file_name=f"battleship-report-seed{m.seed}.md", mime="text/markdown", width="stretch")

if m.moves:
    with st.expander(f"Move log ({len(m.moves)} shots)", icon=":material/list:"):
        st.dataframe([{"#": i, "Player": NAMES[mv["player"]], "Cell": mv["cell"], "Result": mv["result"],
                       "Retry": "" if mv["valid_first_try"] else ("random" if mv["fallback"] else "yes"),
                       "Seconds": mv["latency"], "Reasoning": mv["reasoning"]}
                      for i, mv in enumerate(m.moves, 1)], width="stretch", hide_index=True)
    with st.expander("What the models were told (system prompts)", icon=":material/psychology:"):
        for p in (0, 1):
            st.markdown(f"**{NAMES[p]}: {m.meta[p]['strategy']}**")
            st.code(m.meta[p].get("prompt", "(scripted bot, no prompt)"), language=None)

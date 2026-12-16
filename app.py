"""
Streamlit interface for the multi-agent research pipeline.

Run:
    streamlit run app.py
"""

from __future__ import annotations

import json
import os
import random
import re
import time
import traceback
import uuid
from datetime import datetime
from typing import Any


import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Research Pipeline · Multi-Agent",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Pipeline import (guarded: the UI must open even if the backend is broken)
# ---------------------------------------------------------------------------

BACKEND_ERROR: str | None = None
try:
    from src.agents.agents import (  # noqa: E402
        build_reader_agent,
        build_search_agent,
        critic_chain,
        writer_chain,
    )
except Exception as exc:  # pragma: no cover - surfaced in the UI
    BACKEND_ERROR = f"{type(exc).__name__}: {exc}"
    BACKEND_TRACE = traceback.format_exc()


# ---------------------------------------------------------------------------
# Palette / theme
# ---------------------------------------------------------------------------

ACCENTS = {
    "Cyan lab": "#22D3EE",
    "Acid green": "#A3E635",
    "Amber": "#F59E0B",
    "Hot magenta": "#F472B6",
    "Electric blue": "#60A5FA",
}

STAGES: list[dict[str, str]] = [
    {
        "key": "search",
        "n": 1,
        "icon": "🔎",
        "title": "Search",
        "color": "#22D3EE",
        "blurb": "Search agent is gathering recent, reliable sources.",
    },
    {
        "key": "reader",
        "n": 2,
        "icon": "📖",
        "title": "Reader",
        "color": "#A78BFA",
        "blurb": "Reader agent picks the best URL and scrapes it deeply.",
    },
    {
        "key": "report",
        "n": 3,
        "icon": "✍️",
        "title": "Writer",
        "color": "#F59E0B",
        "blurb": "Writer chain drafts the structured report.",
    },
    {
        "key": "feedback",
        "n": 4,
        "icon": "🧐",
        "title": "Critic",
        "color": "#FB7185",
        "blurb": "Critic chain reviews the draft and returns feedback.",
    },
]
STAGE_BY_KEY = {s["key"]: s for s in STAGES}

PRESETS = [
    "Recent advances in multi-agent LLM orchestration",
    "State of open-weight coding models",
    "How RAG evaluation benchmarks are built",
    "Vector database performance trade-offs",
    "Regulation of AI agents in the EU",
    "Small language models for on-device inference",
    "Techniques for reducing LLM hallucination",
    "Context engineering patterns for long-horizon agents",
]

CSS = """
<style>
:root{
  --accent: __ACCENT__;
  --bg: #0A0E13;
  --surface: #111823;
  --surface-2: #16202D;
  --line: #22303F;
  --ink: #EAF2F8;
  --ink-dim: #9DB0C2;
  --ink-faint: #64798C;
  --ok: #34D399;
  --warn: #FBBF24;
  --danger: #F87171;
  --info: #60A5FA;
  --pad: __PAD__;
  --radius: 14px;
}

/* ---------- canvas ---------- */
.stApp{
  background:
    radial-gradient(1100px 620px at 8% -8%, rgba(34,211,238,.13), transparent 60%),
    radial-gradient(900px 560px at 96% 4%, rgba(167,139,250,.12), transparent 62%),
    radial-gradient(760px 520px at 50% 108%, rgba(245,158,11,.09), transparent 60%),
    var(--bg);
  color: var(--ink);
}
.stApp::before{
  content:"";
  position:fixed; inset:0; pointer-events:none; z-index:0; opacity:.035;
  background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='140' height='140'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='3'/%3E%3C/filter%3E%3Crect width='140' height='140' filter='url(%23n)'/%3E%3C/svg%3E");
}
.block-container{ padding-top: 2.1rem; padding-bottom: 4rem; max-width: 1320px; }
#MainMenu, footer { visibility: hidden; }

/* ---------- scrollbars ---------- */
*{ scrollbar-width: thin; scrollbar-color: var(--accent) var(--surface); }
::-webkit-scrollbar{ width: 11px; height: 11px; }
::-webkit-scrollbar-track{ background: var(--surface); border-radius: 99px; }
::-webkit-scrollbar-thumb{
  background: linear-gradient(180deg, var(--accent), #7C6CF0);
  border: 3px solid var(--surface); border-radius: 99px;
}
::-webkit-scrollbar-thumb:hover{ background: var(--accent); border-width: 2px; }
::-webkit-scrollbar-corner{ background: var(--surface); }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"]{
  background: linear-gradient(180deg, #0D141D 0%, #0A1017 100%);
  border-right: 1px solid var(--line);
}
section[data-testid="stSidebar"] .block-container{ padding-top: 1.4rem; }
.side-title{
  font: 700 11px/1 ui-monospace, monospace; letter-spacing:.16em;
  text-transform: uppercase; color: var(--ink-faint);
  margin: 1.35rem 0 .6rem; padding-bottom:.45rem;
  border-bottom: 1px dashed var(--line);
}
.brand{ display:flex; align-items:center; gap:.6rem; margin-bottom:.2rem; }
.brand-mark{
  width:38px; height:38px; flex:0 0 38px; border-radius:11px;
  display:grid; place-items:center; font-size:19px;
  background: linear-gradient(140deg, var(--accent), #7C6CF0);
  box-shadow: 0 0 0 1px rgba(255,255,255,.09), 0 8px 22px -8px var(--accent);
}
.brand-name{ font: 800 16px/1.15 system-ui, sans-serif; letter-spacing:-.01em; }
.brand-sub{ font: 500 10.5px/1.3 ui-monospace, monospace; color: var(--ink-faint); letter-spacing:.06em; }

/* ---------- hero ---------- */
.hero{
  position:relative; overflow:hidden;
  border:1px solid var(--line); border-radius: 20px;
  padding: calc(var(--pad) * 1.5) calc(var(--pad) * 1.6);
  background:
    linear-gradient(135deg, rgba(34,211,238,.10), rgba(167,139,250,.07) 46%, rgba(245,158,11,.06)),
    var(--surface);
  margin-bottom: 1.1rem;
}
.hero::after{
  content:""; position:absolute; right:-90px; top:-110px; width:320px; height:320px;
  background: radial-gradient(circle, var(--accent), transparent 66%);
  opacity:.16; filter: blur(12px);
}
.hero-eyebrow{
  font: 700 10.5px/1 ui-monospace, monospace; letter-spacing:.2em; text-transform:uppercase;
  color: var(--accent); margin-bottom:.7rem;
}
.hero h1{
  margin:0 0 .5rem; font: 800 clamp(1.7rem, 3.1vw, 2.5rem)/1.08 system-ui, sans-serif;
  letter-spacing:-.025em;
  background: linear-gradient(96deg, #FFFFFF 8%, var(--accent) 58%, #A78BFA 100%);
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;
}
.hero p{ margin:0; color: var(--ink-dim); font-size:.94rem; max-width: 74ch; }
.hero-topic{
  margin-top:.95rem; display:inline-flex; align-items:center; gap:.5rem;
  padding:.42rem .8rem; border-radius:99px; font-size:.83rem;
  background: rgba(255,255,255,.045); border:1px solid var(--line); color: var(--ink);
}

/* ---------- stage rail ---------- */
.rail{ display:flex; align-items:stretch; gap:.55rem; margin: .2rem 0 1.15rem; }
.node{
  flex:1 1 0; min-width:0; position:relative;
  border:1px solid var(--line); border-left:3px solid var(--node);
  border-radius: var(--radius); padding: .72rem .8rem;
  background: var(--surface);
  transition: transform .18s ease, box-shadow .18s ease, background .18s ease;
}
.node.is-running{
  background: var(--surface-2);
  box-shadow: 0 0 0 1px var(--node), 0 10px 30px -14px var(--node);
  animation: pulse 1.5s ease-in-out infinite;
}
.node.is-done{ background: linear-gradient(180deg, rgba(52,211,153,.07), var(--surface)); }
.node.is-error{ background: linear-gradient(180deg, rgba(248,113,113,.10), var(--surface)); }
.node.is-skipped{ opacity:.42; }
@keyframes pulse{ 0%,100%{ box-shadow:0 0 0 1px var(--node), 0 8px 26px -16px var(--node);} 50%{ box-shadow:0 0 0 1px var(--node), 0 14px 38px -10px var(--node);} }
.node-top{ display:flex; align-items:center; justify-content:space-between; gap:.4rem; }
.node-n{ font: 800 10px/1 ui-monospace, monospace; color: var(--ink-faint); letter-spacing:.14em; }
.node-name{ margin-top:.3rem; font: 700 .92rem/1.2 system-ui, sans-serif; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.node-meta{ margin-top:.22rem; font: 500 10.5px/1.3 ui-monospace, monospace; color: var(--ink-faint); }
.dot{ width:8px; height:8px; border-radius:99px; background: var(--ink-faint); flex:0 0 8px; }
.dot.running{ background: var(--warn); box-shadow:0 0 0 4px rgba(251,191,36,.16); }
.dot.done{ background: var(--ok); box-shadow:0 0 0 4px rgba(52,211,153,.15); }
.dot.error{ background: var(--danger); box-shadow:0 0 0 4px rgba(248,113,113,.16); }

/* ---------- metric cards ---------- */
.metrics{ display:grid; grid-template-columns: repeat(auto-fit, minmax(158px,1fr)); gap:.6rem; margin-bottom:1.1rem; }
.metric{
  border:1px solid var(--line); border-radius: var(--radius);
  padding: .8rem .9rem; background: var(--surface);
  border-top:2px solid var(--m);
}
.metric-k{ font: 700 9.5px/1 ui-monospace, monospace; letter-spacing:.16em; text-transform:uppercase; color: var(--ink-faint); }
.metric-v{ margin-top:.42rem; font: 800 1.42rem/1 system-ui, sans-serif; letter-spacing:-.02em; color: var(--ink); }
.metric-s{ margin-top:.24rem; font-size:.74rem; color: var(--ink-dim); }

/* ---------- verdict / callouts ---------- */
.callout{
  border:1px solid var(--line); border-left:3px solid var(--c);
  border-radius: 12px; padding:.75rem .95rem; background: var(--surface);
  font-size:.88rem; color: var(--ink-dim); margin-bottom:.85rem;
}
.callout b{ color: var(--ink); }
.verdict{
  display:inline-flex; align-items:center; gap:.45rem; padding:.3rem .7rem;
  border-radius:99px; font: 700 11px/1 ui-monospace, monospace; letter-spacing:.1em;
  text-transform:uppercase; border:1px solid var(--c); color: var(--c);
  background: color-mix(in srgb, var(--c) 12%, transparent);
}

/* ---------- report typography ---------- */
.report-wrap{
  border:1px solid var(--line); border-radius: var(--radius);
  padding: calc(var(--pad) * 1.35); background: var(--surface);
}
.report-wrap h1,.report-wrap h2,.report-wrap h3{ letter-spacing:-.015em; }
.report-wrap h1{ font-size:1.5rem; border-bottom:1px solid var(--line); padding-bottom:.5rem; }
.report-wrap h2{ font-size:1.2rem; color: var(--accent); margin-top:1.6rem; }
.report-wrap h3{ font-size:1.02rem; color:#C9D8E6; }
.report-wrap p, .report-wrap li{ color:#D6E2EC; line-height:1.72; font-size:.945rem; }
.report-wrap a{ color: var(--accent); text-decoration:none; border-bottom:1px dotted var(--accent); }
.report-wrap code{ background: rgba(255,255,255,.06); padding:.1rem .34rem; border-radius:5px; font-size:.85em; }
.report-wrap blockquote{ border-left:3px solid var(--accent); margin-left:0; padding-left:1rem; color: var(--ink-dim); }
.report-wrap table{ width:100%; border-collapse:collapse; font-size:.88rem; }
.report-wrap th,.report-wrap td{ border:1px solid var(--line); padding:.5rem .65rem; text-align:left; }
.report-wrap th{ background: var(--surface-2); }

.raw-note{ font: 500 11px/1.4 ui-monospace, monospace; color: var(--ink-faint); margin-bottom:.4rem; }
.src-item{
  display:flex; gap:.6rem; align-items:baseline; padding:.5rem .7rem;
  border:1px solid var(--line); border-radius:10px; background: var(--surface);
  margin-bottom:.4rem; font-size:.84rem;
}
.src-idx{ font: 700 10px/1 ui-monospace, monospace; color: var(--accent); flex:0 0 auto; }
.src-item a{ color:#CFE0EE; text-decoration:none; word-break:break-all; }
.src-item a:hover{ color: var(--accent); }

/* ---------- widgets ---------- */
.stButton>button, .stDownloadButton>button{
  border-radius:11px; border:1px solid var(--line);
  background: var(--surface-2); color: var(--ink);
  font-weight:650; font-size:.86rem; padding:.5rem .9rem;
  transition: transform .14s ease, border-color .14s ease, box-shadow .14s ease;
}
.stButton>button:hover, .stDownloadButton>button:hover{
  border-color: var(--accent); color:#fff; transform: translateY(-1px);
  box-shadow: 0 8px 22px -12px var(--accent);
}
.stButton>button[kind="primary"]{
  background: linear-gradient(135deg, var(--accent), #7C6CF0);
  border-color: transparent; color:#06121A;
}
.stButton>button[kind="primary"]:hover{ color:#06121A; filter:brightness(1.08); }
.stButton>button:disabled{ opacity:.4; transform:none; }
div[data-baseweb="select"]>div, .stTextInput input, .stTextArea textarea, .stNumberInput input{
  background: var(--surface-2) !important; border-color: var(--line) !important;
  color: var(--ink) !important; border-radius:11px !important;
}
.stTextArea textarea{ font-size:.9rem !important; line-height:1.55 !important; }
[data-testid="stStatusWidget"]{ visibility:hidden; }
div[data-testid="stExpander"]{ border:1px solid var(--line); border-radius:12px; background: var(--surface); }
.stTabs [data-baseweb="tab-list"]{ gap:.3rem; border-bottom:1px solid var(--line); }
.stTabs [data-baseweb="tab"]{
  border-radius:10px 10px 0 0; font-weight:650; font-size:.86rem;
  color: var(--ink-dim); padding:.55rem .95rem;
}
.stTabs [aria-selected="true"]{ color: var(--accent); background: var(--surface); }
.stProgress>div>div>div{ background: linear-gradient(90deg, var(--accent), #A78BFA); }
label, .stCheckbox label, .stToggle label{ color: var(--ink-dim) !important; font-size:.85rem !important; }
.hist-row{ font: 500 10.5px/1.35 ui-monospace, monospace; color: var(--ink-faint); margin:-.35rem 0 .5rem; }
@media (max-width: 900px){
  .rail{ flex-wrap:wrap; }
  .node{ flex:1 1 44%; }
  .block-container{ padding-left:1rem; padding-right:1rem; }
}
</style>
"""


def inject_css() -> None:
    accent = ACCENTS[st.session_state.get("accent_name", "Cyan lab")]
    pad = "0.78rem" if st.session_state.get("compact", False) else "1.15rem"
    st.markdown(
        CSS.replace("__ACCENT__", accent).replace("__PAD__", pad),
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Normalisation helpers — chains/agents return different shapes
# ---------------------------------------------------------------------------


def as_text(obj: Any) -> str:
    """Flatten AIMessage / dict / list-of-blocks / str into plain text."""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    content = getattr(obj, "content", None)
    if content is not None:
        return as_text(content)
    if isinstance(obj, (list, tuple)):
        parts = []
        for item in obj:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text") or item.get("content") or ""))
            else:
                parts.append(as_text(item))
        return "\n".join(p for p in parts if p).strip()
    if isinstance(obj, dict):
        for key in (
            "text",
            "output",
            "report",
            "feedback",
            "result",
            "answer",
            "content",
        ):
            if key in obj:
                return as_text(obj[key])
        return json.dumps(obj, ensure_ascii=False, indent=2, default=str)
    return str(obj)


def last_message(result: Any) -> str:
    if isinstance(result, dict) and result.get("messages"):
        return as_text(result["messages"][-1])
    return as_text(result)


URL_RE = re.compile(r"https?://[^\s\)\]\"'<>,]+")


def extract_urls(text: str, limit: int = 40) -> list[str]:
    seen, out = set(), []
    for raw in URL_RE.findall(text or ""):
        url = raw.rstrip(".,;:")
        if url not in seen:
            seen.add(url)
            out.append(url)
        if len(out) >= limit:
            break
    return out


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'-]+\b", text or ""))


def fmt_secs(s: float) -> str:
    if s < 1:
        return f"{s * 1000:.0f} ms"
    if s < 60:
        return f"{s:.1f} s"
    return f"{int(s // 60)}m {int(s % 60)}s"


VERDICT_RE = re.compile(
    r"\b(pass|approved?|accept(?:ed)?|excellent|strong|good|"
    r"revise|revision|needs work|weak|fail(?:ed)?|reject(?:ed)?|poor)\b",
    re.I,
)
SCORE_RE = re.compile(r"\b(\d{1,2}(?:\.\d)?)\s*/\s*10\b")
POSITIVE = {
    "pass",
    "approve",
    "approved",
    "accept",
    "accepted",
    "excellent",
    "strong",
    "good",
}


def parse_verdict(feedback: str) -> tuple[str, str] | None:
    """Best-effort heuristic badge. Returns (label, colour) or None."""
    if not feedback:
        return None
    score = SCORE_RE.search(feedback)
    verdict = VERDICT_RE.search(feedback)
    if score:
        val = float(score.group(1))
        colour = "#34D399" if val >= 8 else "#FBBF24" if val >= 5 else "#F87171"
        label = f"score {score.group(1)}/10"
        if verdict:
            label += f" · {verdict.group(1).lower()}"
        return label, colour
    if verdict:
        word = verdict.group(1).lower()
        colour = (
            "#34D399"
            if word in POSITIVE
            else (
                "#FBBF24" if word in {"revise", "revision", "needs work"} else "#F87171"
            )
        )
        return word, colour
    return None


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------


def boot_state() -> None:
    defaults = {
        "topic_input": PRESETS[0],
        "preset": PRESETS[0],
        "use_reader": True,
        "use_critic": True,
        "ctx_chars": 800,
        "auto_expand": True,
        "show_raw": False,
        "compact": False,
        "accent_name": "Cyan lab",
        "hist_limit": 8,
        "current": None,
        "history": [],
        "busy": False,
    }
    for k, v in defaults.items():
        st.session_state.setdefault(k, v)


def new_run(topic: str) -> dict:
    return {
        "id": uuid.uuid4().hex[:8],
        "topic": topic,
        "started": datetime.now().isoformat(timespec="seconds"),
        "stages": {},
        "finished": False,
        "total": 0.0,
    }


def save_history(run: dict) -> None:
    if not run or not run.get("stages"):
        return
    hist: list[dict] = st.session_state.history
    if any(h["id"] == run["id"] for h in hist):
        hist[:] = [run if h["id"] == run["id"] else h for h in hist]
    else:
        hist.insert(0, json.loads(json.dumps(run, default=str)))
    limit = int(st.session_state.hist_limit)
    del hist[limit:]


# ---------------------------------------------------------------------------
# Pipeline execution — mirrors run_research_pipeline(), but stage-by-stage
# ---------------------------------------------------------------------------


def run_stage(key: str, topic: str, state: dict[str, str], ctx_chars: int) -> str:
    if key == "search":
        agent = build_search_agent()
        res = agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Find recent, reliable and detailed information about: {topic}",
                    )
                ]
            }
        )
        return last_message(res)

    if key == "reader":
        agent = build_reader_agent()
        res = agent.invoke(
            {
                "messages": [
                    (
                        "user",
                        f"Based on the following search results about '{topic}', "
                        f"pick the most relevant URL and scrape it for deeper content.\n\n"
                        f"Search Results:\n{state.get('search', '')[:ctx_chars]}",
                    )
                ]
            }
        )
        return last_message(res)

    if key == "report":
        combined = (
            f"SEARCH RESULTS : \n {state.get('search', '')} \n\n"
            f"DETAILED SCRAPED CONTENT : \n {state.get('reader', '')}"
        )
        return as_text(writer_chain.invoke({"topic": topic, "research": combined}))

    if key == "feedback":
        return as_text(critic_chain.invoke({"report": state.get("report", "")}))

    raise KeyError(key)


def enabled_keys() -> list[str]:
    keys = ["search"]
    if st.session_state.use_reader:
        keys.append("reader")
    keys.append("report")
    if st.session_state.use_critic:
        keys.append("feedback")
    return keys


def execute(topic: str, start_key: str = "search", prior: dict | None = None) -> None:
    """Run the pipeline, persisting every stage the moment it finishes."""
    run = prior or new_run(topic)
    run["topic"] = topic
    run["finished"] = False
    st.session_state.current = run

    keys = enabled_keys()
    ctx_chars = int(st.session_state.ctx_chars)
    auto = bool(st.session_state.auto_expand)
    started_at = time.perf_counter()

    rail_ph = st.empty()
    bar_ph = st.empty()
    metrics_ph = st.empty()

    def paint(active: str | None = None) -> None:
        rail_ph.markdown(render_rail(run, keys, active), unsafe_allow_html=True)
        done = sum(1 for k in keys if run["stages"].get(k, {}).get("status") == "done")
        bar_ph.progress(done / max(len(keys), 1))
        metrics_ph.markdown(render_metrics(run), unsafe_allow_html=True)

    for meta in STAGES:
        key = meta["key"]
        if key not in keys:
            run["stages"][key] = {"status": "skipped", "text": "", "seconds": 0.0}
            continue

        if (
            key != start_key
            and start_key in keys
            and keys.index(key) < keys.index(start_key)
        ):
            run["stages"].setdefault(
                key, {"status": "done", "text": "", "seconds": 0.0}
            )
            paint()
            continue

        paint(active=key)
        box = st.status(
            f"{meta['icon']}  Step {meta['n']} — {meta['title']}", expanded=auto
        )
        t0 = time.perf_counter()
        try:
            with box:
                st.caption(meta["blurb"])
                text = run_stage(key, topic, stage_texts(run), ctx_chars)
                elapsed = time.perf_counter() - t0
                if not text.strip():
                    raise ValueError("Stage returned an empty response.")
                run["stages"][key] = {
                    "status": "done",
                    "text": text,
                    "seconds": elapsed,
                }
                st.markdown(
                    f"<div class='raw-note'>✓ {fmt_secs(elapsed)} · "
                    f"{word_count(text):,} words · {len(text):,} chars</div>",
                    unsafe_allow_html=True,
                )
                st.code(
                    text[:900] + ("…" if len(text) > 900 else ""), language="markdown"
                )
            box.update(
                label=f"{meta['icon']}  Step {meta['n']} — {meta['title']} · {fmt_secs(elapsed)}",
                state="complete",
                expanded=False,
            )
        except Exception as exc:
            elapsed = time.perf_counter() - t0
            run["stages"][key] = {
                "status": "error",
                "text": "",
                "seconds": elapsed,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(),
            }
            with box:
                st.error(f"{type(exc).__name__}: {exc}")
                with st.expander("Traceback"):
                    st.code(traceback.format_exc(), language="text")
            box.update(
                label=f"{meta['icon']}  Step {meta['n']} — {meta['title']} · failed",
                state="error",
                expanded=True,
            )
            paint()
            break
        finally:
            run["total"] = time.perf_counter() - started_at
            st.session_state.current = run
            save_history(run)

        paint()

    run["total"] = time.perf_counter() - started_at
    run["finished"] = all(
        run["stages"].get(k, {}).get("status") in {"done", "skipped"} for k in keys
    )
    st.session_state.current = run
    save_history(run)
    paint()
    bar_ph.empty()


def stage_texts(run: dict) -> dict[str, str]:
    return {k: v.get("text", "") for k, v in run.get("stages", {}).items()}


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def render_rail(run: dict | None, keys: list[str], active: str | None = None) -> str:
    cells = []
    for meta in STAGES:
        rec = (run or {}).get("stages", {}).get(meta["key"], {})
        status = rec.get("status", "idle")
        if active == meta["key"]:
            status = "running"
        if meta["key"] not in keys:
            status = "skipped"
        label = {
            "idle": "waiting",
            "running": "running…",
            "done": fmt_secs(rec.get("seconds", 0.0)),
            "error": "failed",
            "skipped": "skipped",
        }.get(status, status)
        cells.append(
            f"<div class='node is-{status}' style='--node:{meta['color']}'>"
            f"<div class='node-top'><span class='node-n'>STEP {meta['n']}</span>"
            f"<span class='dot {status}'></span></div>"
            f"<div class='node-name'>{meta['icon']} {meta['title']}</div>"
            f"<div class='node-meta'>{label}</div></div>"
        )
    return "<div class='rail'>" + "".join(cells) + "</div>"


def render_metrics(run: dict | None) -> str:
    texts = stage_texts(run or {})
    stages = (run or {}).get("stages", {})
    done = sum(1 for v in stages.values() if v.get("status") == "done")
    urls = extract_urls(texts.get("search", "")) + extract_urls(texts.get("reader", ""))
    uniq = len(dict.fromkeys(urls))
    cards = [
        ("elapsed", fmt_secs((run or {}).get("total", 0.0)), "wall clock", "#22D3EE"),
        ("stages", f"{done}/4", "completed", "#A78BFA"),
        (
            "report",
            f"{word_count(texts.get('report', '')):,}",
            "words drafted",
            "#F59E0B",
        ),
        ("sources", str(uniq), "urls surfaced", "#34D399"),
    ]
    return (
        "<div class='metrics'>"
        + "".join(
            f"<div class='metric' style='--m:{c}'><div class='metric-k'>{k}</div>"
            f"<div class='metric-v'>{v}</div><div class='metric-s'>{s}</div></div>"
            for k, v, s, c in cards
        )
        + "</div>"
    )


def build_report_md(run: dict) -> str:
    t = stage_texts(run)
    head = (
        f"<!-- research run {run['id']} · {run['started']} -->\n"
        f"# {run['topic']}\n\n"
        f"*Generated {run['started']} · {fmt_secs(run.get('total', 0.0))}*\n\n---\n\n"
    )
    body = t.get("report", "") or "_No report produced._"
    if t.get("feedback"):
        body += f"\n\n---\n\n## Critic feedback\n\n{t['feedback']}"
    return head + body


def build_bundle_md(run: dict) -> str:
    t = stage_texts(run)
    parts = [
        f"# Research bundle — {run['topic']}\n",
        f"*Run `{run['id']}` · {run['started']}*\n",
    ]
    for meta in STAGES:
        txt = t.get(meta["key"], "")
        if txt:
            parts.append(
                f"\n---\n\n## {meta['icon']} Step {meta['n']} — {meta['title']}\n\n{txt}\n"
            )
    return "\n".join(parts)


def render_artifacts(run: dict) -> None:
    texts = stage_texts(run)
    stages = run.get("stages", {})
    keys = [
        m["key"] for m in STAGES if stages.get(m["key"], {}).get("status") == "done"
    ]
    if not keys:
        return

    failed = [m for m in STAGES if stages.get(m["key"], {}).get("status") == "error"]
    if failed:
        meta = failed[0]
        rec = stages[meta["key"]]
        st.markdown(
            f"<div class='callout' style='--c:#F87171'><b>{meta['icon']} {meta['title']} failed.</b> "
            f"{rec.get('error', '')} — earlier stages are preserved; use "
            f"<b>Resume</b> in the sidebar to continue from here.</div>",
            unsafe_allow_html=True,
        )

    label_map = {
        "search": "🔎 Search results",
        "reader": "📖 Scraped content",
        "report": "✍️ Report",
        "feedback": "🧐 Critic",
    }
    ordered = [k for k in ("report", "feedback", "search", "reader") if k in keys]
    tabs = st.tabs([label_map[k] for k in ordered])

    for tab, key in zip(tabs, ordered):
        with tab:
            text = texts[key]
            rec = stages[key]
            st.markdown(
                f"<div class='raw-note'>{fmt_secs(rec.get('seconds', 0.0))} · "
                f"{word_count(text):,} words · {len(text):,} chars</div>",
                unsafe_allow_html=True,
            )

            if key == "report":
                c1, c2, c3 = st.columns([1, 1, 2])
                c1.download_button(
                    "⬇ Report .md",
                    build_report_md(run),
                    file_name=f"report-{run['id']}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                c2.download_button(
                    "⬇ Full bundle .md",
                    build_bundle_md(run),
                    file_name=f"bundle-{run['id']}.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                c3.download_button(
                    "⬇ Run .json",
                    json.dumps(run, ensure_ascii=False, indent=2, default=str),
                    file_name=f"run-{run['id']}.json",
                    mime="application/json",
                    use_container_width=True,
                )
                with st.container():
                    st.markdown(text)
                if st.session_state.show_raw:
                    with st.expander("Raw markdown source"):
                        st.code(text, language="markdown")

            elif key == "feedback":
                verdict = parse_verdict(text)
                if verdict:
                    label, colour = verdict
                    st.markdown(
                        f"<span class='verdict' style='--c:{colour}'>◈ {label}</span>"
                        f"<span class='raw-note' style='margin-left:.6rem'>heuristic parse</span>",
                        unsafe_allow_html=True,
                    )
                    st.write("")

                st.markdown(text)
                if st.session_state.show_raw:
                    with st.expander("Raw feedback"):
                        st.code(text, language="text")

            else:
                urls = extract_urls(text)
                if urls:
                    st.markdown(
                        f"<div class='raw-note'>{len(urls)} link(s) detected</div>",
                        unsafe_allow_html=True,
                    )
                    for i, url in enumerate(urls[:12], 1):
                        st.markdown(
                            f"<div class='src-item'><span class='src-idx'>{i:02d}</span>"
                            f"<a href='{url}' target='_blank' rel='noopener'>{url}</a></div>",
                            unsafe_allow_html=True,
                        )
                st.text_area(
                    "Payload",
                    text,
                    height=340,
                    key=f"raw_{run['id']}_{key}",
                    label_visibility="collapsed",
                )
                st.download_button(
                    f"⬇ {key}.txt",
                    text,
                    file_name=f"{key}-{run['id']}.txt",
                    mime="text/plain",
                    key=f"dl_{run['id']}_{key}",
                )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------


def on_preset_change() -> None:
    st.session_state.topic_input = st.session_state.preset


def _random_topic() -> None:
    pool = [p for p in PRESETS if p != st.session_state.get("topic_input")]
    pick = random.choice(pool or PRESETS)
    st.session_state.topic_input = pick
    st.session_state.preset = pick


def _clear_topic() -> None:
    st.session_state.topic_input = ""


def _discard_run() -> None:
    st.session_state.current = None


def _load_run(record: dict) -> None:
    st.session_state.current = json.loads(json.dumps(record, default=str))


def sidebar() -> tuple[bool, str | None]:
    with st.sidebar:
        st.markdown(
            "<div class='brand'><div class='brand-mark'>🪲</div><div>"
            "<div class='brand-name'>Research Pipeline</div>"
            "<div class='brand-sub'>search · read · write · critique</div>"
            "</div></div>",
            unsafe_allow_html=True,
        )

        st.markdown("<div class='side-title'>Topic</div>", unsafe_allow_html=True)
        st.selectbox(
            "Preset",
            PRESETS,
            key="preset",
            on_change=on_preset_change,
            label_visibility="collapsed",
        )
        st.text_area(
            "Research topic",
            key="topic_input",
            height=104,
            label_visibility="collapsed",
            placeholder="What should the agents research?",
        )
        c1, c2 = st.columns(2)
        c1.button("🎲 Random", use_container_width=True, on_click=_random_topic)
        c2.button("✕ Clear", use_container_width=True, on_click=_clear_topic)

        st.markdown("<div class='side-title'>Pipeline</div>", unsafe_allow_html=True)
        st.toggle("📖 Reader agent (scrape)", key="use_reader")
        st.toggle("🧐 Critic chain (review)", key="use_critic")
        st.slider(
            "Search context passed to reader",
            min_value=200,
            max_value=4000,
            step=100,
            key="ctx_chars",
            help="Characters of search output injected into the reader prompt.",
        )

        st.markdown("<div class='side-title'>Interface</div>", unsafe_allow_html=True)
        st.selectbox("Accent", list(ACCENTS), key="accent_name")
        st.toggle("Auto-expand running step", key="auto_expand")
        st.toggle("Show raw payloads", key="show_raw")
        st.toggle("Compact density", key="compact")
        st.number_input(
            "History kept", min_value=1, max_value=30, step=1, key="hist_limit"
        )

        run_clicked = st.button(
            "▶  Run pipeline",
            type="primary",
            use_container_width=True,
            disabled=BACKEND_ERROR is not None,
        )

        resume_key: str | None = None
        cur = st.session_state.current
        if cur:
            keys = enabled_keys()
            broken = next(
                (k for k in keys if cur["stages"].get(k, {}).get("status") == "error"),
                None,
            )
            if broken and BACKEND_ERROR is None:
                st.markdown(
                    "<div class='side-title'>Recover</div>", unsafe_allow_html=True
                )
                st.markdown(
                    f"<div class='hist-row'>failed at {STAGE_BY_KEY[broken]['title']} — "
                    f"earlier output is kept</div>",
                    unsafe_allow_html=True,
                )
                if st.button(
                    f"↻ Resume from {STAGE_BY_KEY[broken]['title']}",
                    use_container_width=True,
                ):
                    resume_key = broken
            st.button(
                "🗑 Discard current run",
                use_container_width=True,
                on_click=_discard_run,
            )

        hist: list[dict] = st.session_state.history
        if hist:
            st.markdown("<div class='side-title'>History</div>", unsafe_allow_html=True)
            for rec in hist[: int(st.session_state.hist_limit)]:
                mark = "✓" if rec.get("finished") else "!"
                st.button(
                    f"{mark}  {rec['topic'][:34]}",
                    key=f"hist_{rec['id']}",
                    use_container_width=True,
                    on_click=_load_run,
                    args=(rec,),
                )
                st.markdown(
                    f"<div class='hist-row'>{rec['started'].replace('T', ' · ')} "
                    f"· {fmt_secs(rec.get('total', 0.0))} · #{rec['id']}</div>",
                    unsafe_allow_html=True,
                )

        st.markdown("<div class='side-title'>Credentials</div>", unsafe_allow_html=True)
        for env_key, nice in (
            ("OPENAI_API_KEY", "OpenAI"),
            ("TAVILY_API_KEY", "Tavily"),
        ):
            present = bool(os.getenv(env_key))
            colour = "#34D399" if present else "#FBBF24"
            glyph = "●" if present else "○"
            status = "loaded" if present else "missing"
            st.markdown(
                f"<div class='hist-row' style='color:{colour}'>"
                f"{glyph} {nice} {status}</div>",
                unsafe_allow_html=True,
            )

    return run_clicked, resume_key


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    boot_state()
    inject_css()
    run_clicked, resume_key = sidebar()
    inject_css()  # re-apply after widget-driven theme changes

    cur = st.session_state.current
    topic_now = (st.session_state.topic_input or "").strip()

    st.markdown(
        "<div class='hero'><div class='hero-eyebrow'>multi-agent · langchain</div>"
        "<h1>Four agents, one research report.</h1>"
        "<p>A search agent hunts sources, a reader scrapes the strongest one, a writer "
        "drafts the report and a critic tears it apart. Every stage streams here as it "
        "finishes — and nothing is lost if one of them falls over.</p>"
        + (
            f"<div class='hero-topic'>🎯 <b>{cur['topic']}</b></div>"
            if cur
            else (f"<div class='hero-topic'>🎯 {topic_now}</div>" if topic_now else "")
        )
        + "</div>",
        unsafe_allow_html=True,
    )

    if BACKEND_ERROR:
        st.markdown(
            "<div class='callout' style='--c:#F87171'><b>Backend not importable.</b> "
            "The UI is alive but the agents could not be loaded.</div>",
            unsafe_allow_html=True,
        )
        st.code(BACKEND_ERROR, language="text")
        with st.expander("Full traceback"):
            st.code(BACKEND_TRACE, language="text")
        st.markdown(
            "<div class='callout' style='--c:#60A5FA'>Check that "
            "<b>src/agents/agents.py</b> exposes <b>build_search_agent</b>, "
            "<b>build_reader_agent</b>, <b>writer_chain</b>, <b>critic_chain</b>, that "
            "<b>src/__init__.py</b> exists, and that your <b>.env</b> keys are set. "
            "Then hit <b>Rerun</b>.</div>",
            unsafe_allow_html=True,
        )
        return

    if run_clicked:
        if not topic_now:
            st.warning(
                "Enter a topic first — the search agent needs something to chase."
            )
        else:
            execute(topic_now)
    elif resume_key and cur:
        execute(cur["topic"], start_key=resume_key, prior=cur)
    else:
        keys = enabled_keys()
        st.markdown(render_rail(cur, keys), unsafe_allow_html=True)
        st.markdown(render_metrics(cur), unsafe_allow_html=True)

    cur = st.session_state.current
    if cur:
        if cur.get("finished"):
            st.markdown(
                "<div class='callout' style='--c:#34D399'><b>Run complete.</b> "
                "Report, critique and raw agent payloads are below — export any of them.</div>",
                unsafe_allow_html=True,
            )
        st.markdown("### Artifacts")
        render_artifacts(cur)
    else:
        st.markdown(
            "<div class='callout' style='--c:#22D3EE'><b>Ready.</b> Pick a preset or type "
            "your own topic in the sidebar, toggle the reader/critic stages if you want a "
            "faster pass, then press <b>Run pipeline</b>.</div>",
            unsafe_allow_html=True,
        )
        cols = st.columns(3)
        hints = [
            (
                "🔎",
                "Search",
                "Finds recent, reliable coverage of the topic via Tavily.",
            ),
            ("📖", "Reader", "Chooses the best URL and pulls the full page content."),
            ("✍️", "Writer → Critic", "Drafts the report, then reviews it for gaps."),
        ]
        for col, (icon, title, body) in zip(cols, hints):
            with col:
                st.markdown(
                    f"<div class='metric' style='--m:#22D3EE'><div class='metric-k'>{icon} {title}</div>"
                    f"<div class='metric-s' style='margin-top:.5rem;font-size:.85rem'>{body}</div></div>",
                    unsafe_allow_html=True,
                )


main()

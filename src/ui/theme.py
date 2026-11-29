"""The dashboard's look: a case file on warm paper. Serif headings and amounts, white
cards, tags with a coloured edge, a numbered progress rail for the pipeline, and a
case-file timeline with one marker per actor (rules, agents, critic, person).

Cards are Streamlit containers whose key starts with "card" or "row"; Streamlit
gives them a matching CSS class, which the rules below style.
"""

from __future__ import annotations

import html

import streamlit as st

SERIF = '"Source Serif 4","Source Serif Pro","Iowan Old Style",Georgia,serif'

# name -> (text, tint)
COLORS = {
    "green": ("#2c6b47", "#e7f1e9"),
    "amber": ("#9a5f12", "#f8ecd8"),
    "red": ("#9e3328", "#f6e2de"),
    "blue": ("#2b5f94", "#e2ebf5"),
    "plum": ("#6b4c93", "#ece5f4"),
    "plain": ("#5d584e", "#ece7dd"),
}

CSS = f"""
<style>
:root{{--ink:#1d2622;--muted:#6f6a5f;--line:#e3dccd;--paper:#fffdf9;--accent:#24594c}}
h1,h2,h3,h4{{font-family:{SERIF}!important;letter-spacing:-.01em}}
.eyebrow{{font-size:.7rem;font-weight:700;letter-spacing:.16em;text-transform:uppercase;
  color:var(--accent);margin:0 0 -.35rem}}
.lede{{font-size:1.12rem;color:var(--muted);line-height:1.55;margin:.2rem 0 .6rem}}
.lede b{{color:var(--ink)}}
.label{{font-size:.68rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;
  color:#8d8778;margin-bottom:2px}}
.muted{{color:var(--muted);font-size:.86rem}}
.money{{font-family:{SERIF};font-variant-numeric:tabular-nums;font-weight:600}}
.hero-amount{{font-family:{SERIF};font-size:2.7rem;font-weight:600;line-height:1.05;
  letter-spacing:-.02em;font-variant-numeric:tabular-nums;white-space:nowrap}}
.hero-cur{{font-size:.95rem;color:var(--muted);margin-left:6px;font-family:sans-serif;
  font-weight:600;letter-spacing:.05em}}

[class*="st-key-card"]{{background:var(--paper);border:1px solid var(--line);
  border-radius:16px;padding:20px 22px 18px;
  box-shadow:0 1px 2px rgba(60,45,20,.04),0 12px 32px -18px rgba(60,45,20,.18)}}
[class*="st-key-row"]{{background:var(--paper);border:1px solid var(--line);
  border-radius:12px;padding:10px 14px 10px 16px}}
[class*="st-key-row"]:hover{{border-color:#cdc3ae}}
[class*="st-key-hero"]{{background:var(--paper);border:1px solid var(--line);
  border-radius:16px;padding:22px 24px;border-left:6px solid var(--edge,#cdc3ae)}}

.tag{{display:inline-block;padding:2px 9px 2px 8px;border-radius:6px;font-size:.76rem;
  font-weight:650;margin:2px 6px 2px 0;white-space:nowrap;border-left:3px solid}}
{
    "".join(
        f".tag.{n}{{color:{fg};background:{bg};border-left-color:{fg}}}"
        f'[class*="st-key-hero-{n}"]{{border-left-color:{fg}!important}}'
        for n, (fg, bg) in COLORS.items()
    )
}

.stat .v{{font-family:{SERIF};font-size:1.7rem;font-weight:600;line-height:1.1;
  font-variant-numeric:tabular-nums}}
.stat .n{{font-size:.8rem;color:var(--muted)}}
.share{{display:flex;height:8px;border-radius:99px;overflow:hidden;margin:14px 0 6px;
  background:#ece7dd}}
.share div{{height:100%}}
.legend{{font-size:.78rem;color:var(--muted)}}
.legend span{{margin-right:14px;white-space:nowrap}}
.legend i{{display:inline-block;width:8px;height:8px;border-radius:2px;margin-right:5px}}

.rail{{display:flex;align-items:flex-start;margin:10px 0 18px}}
.rail .s{{flex:1;position:relative;text-align:center;font-size:.76rem;color:var(--muted);
  font-weight:600}}
.rail .s:before{{content:"";position:absolute;top:14px;left:-50%;right:50%;height:2px;
  background:var(--line)}}
.rail .s:first-child:before{{display:none}}
.rail .d{{position:relative;z-index:1;width:30px;height:30px;border-radius:50%;
  margin:0 auto 6px;display:flex;align-items:center;justify-content:center;font-weight:700;
  font-size:.8rem;background:#ece7dd;color:#8d8778;border:2px solid #ece7dd}}
.rail .done .d{{background:#2c6b47;border-color:#2c6b47;color:#fff}}
.rail .done:before,.rail .flagged:before,.rail .end:before{{background:#9fc2ab}}
.rail .flagged .d,.rail .waiting .d{{background:#fff;border-color:#b8741a;color:#9a5f12}}
.rail .waiting .d{{border-style:dashed}}
.rail .failed .d{{background:#9e3328;border-color:#9e3328;color:#fff}}
.rail .skipped .d{{background:transparent;border:2px dashed #d4ccbb;color:#b3ab99}}
.rail .current .d{{background:#fff;border-color:var(--accent);color:var(--accent);
  animation:pulse 1.1s ease-in-out infinite}}
.rail .end .d{{display:inline-flex;width:auto;padding:0 14px;border-radius:99px;color:#fff}}
.rail .end.paid .d{{background:#2c6b47;border-color:#2c6b47}}
.rail .end.held .d{{background:#b8741a;border-color:#b8741a}}
.rail .end.rejected .d{{background:#9e3328;border-color:#9e3328}}
.rail .end.returned .d{{background:#2b5f94;border-color:#2b5f94}}
.rail .end.duplicate .d{{background:#6b4c93;border-color:#6b4c93}}
@keyframes pulse{{50%{{box-shadow:0 0 0 7px rgba(36,89,76,.14)}}}}

.tl{{position:relative;margin:6px 0 4px 16px;padding-left:28px;border-left:2px solid var(--line)}}
.tl .e{{position:relative;margin-bottom:20px}}
.tl .e:last-child{{margin-bottom:4px}}
.tl .who{{position:absolute;left:-46px;top:-2px;width:34px;height:34px;border-radius:50%;
  display:flex;align-items:center;justify-content:center;font-size:.64rem;font-weight:800;
  letter-spacing:.02em;background:var(--paper);border:2px solid #cdc3ae;color:#6f6a5f}}
.tl .who.agent{{border-color:#24594c;color:#24594c}}
.tl .who.critic{{border-color:#6b4c93;color:#6b4c93}}
.tl .who.person{{background:#24594c;border-color:#24594c;color:#fff}}
.tl .who.money{{background:#2c6b47;border-color:#2c6b47;color:#fff;font-family:sans-serif}}
.tl .who.stop{{background:#9e3328;border-color:#9e3328;color:#fff;font-family:sans-serif}}
.tl .actor{{font-size:.68rem;font-weight:700;letter-spacing:.13em;text-transform:uppercase;
  color:#8d8778}}
.tl .t{{font-weight:650;margin:1px 0 3px;color:var(--ink)}}
.tl .b{{color:#3b3a35;font-size:.93rem;line-height:1.55}}
.tl .b ul{{margin:4px 0 0 0;padding-left:18px}}
.tl .reply{{margin:10px 0 0 4px;padding:10px 14px;border-radius:10px;background:#f6f2fa;
  border:1px solid #e4daf0}}

.find{{display:flex;gap:12px;padding:10px 0;border-top:1px dashed var(--line)}}
.find:first-child{{border-top:none;padding-top:2px}}
.find .ic{{flex:0 0 26px;height:26px;border-radius:7px;display:flex;align-items:center;
  justify-content:center;font-weight:800;font-size:.8rem}}
.find .t{{font-weight:650}}
.find .m{{font-size:.9rem;color:#3b3a35;line-height:1.5}}
.find .p{{font-size:.76rem;color:#8d8778;font-style:italic;margin-top:2px}}

.kv{{display:flex;justify-content:space-between;gap:12px;padding:7px 0;
  border-bottom:1px solid #efe9dd;font-size:.92rem}}
.kv:last-child{{border-bottom:none}}
.kv .k{{color:var(--muted)}}
.kv .v{{text-align:right;font-weight:600}}
.kv.warn .v{{color:#9e3328}}
.kv.sum{{border-top:1px solid var(--line);margin-top:2px}}

.src{{font-family:ui-monospace,Menlo,monospace;font-size:.78rem;border:1px solid var(--line);
  border-radius:10px;background:#fff;max-height:560px;overflow:auto;padding:6px 0}}
.src .ln{{display:flex;white-space:pre-wrap;word-break:break-word;padding-right:8px}}
.src .no{{color:#aaa59b;min-width:3.2em;text-align:right;padding-right:12px;user-select:none}}
.src .txt{{flex:1 1 auto;min-width:0}}
.src .hl{{background:#fbefd6;box-shadow:inset 3px 0 0 #c98a26}}
.src .pv{{box-shadow:inset 3px 0 0 #8fbf9f}}
.strip4{{display:grid;grid-template-columns:1.3fr 1fr 1fr 1.2fr;background:var(--paper);
  border:1px solid var(--line);border-radius:16px;margin:4px 0 18px;overflow:hidden}}
.strip4 .c{{padding:16px 20px;border-left:1px solid var(--line)}}
.strip4 .c:first-child{{border-left:none}}
.strip4 .v{{font-family:{SERIF};font-size:1.45rem;font-weight:600;line-height:1.2;
  font-variant-numeric:tabular-nums}}
.strip4 .c:first-child .v{{font-size:1.9rem}}
.strip4 .n{{font-size:.8rem;color:var(--muted);margin-top:2px}}
@media (max-width:900px){{.strip4{{grid-template-columns:1fr 1fr}}
  .strip4 .c:nth-child(3){{border-left:none}}}}
.tl .who.gate{{background:#1d2622;border-color:#1d2622;color:#fff}}
.flow{{display:flex;align-items:stretch;gap:6px;margin:8px 0 20px}}
.flow .n{{flex:1 1 0;min-width:0;background:var(--paper);border:1px solid var(--line);
  border-radius:10px;padding:8px 12px;font-size:.84rem}}
.flow .a{{align-self:center}}
@media (max-width:900px){{.flow{{flex-wrap:wrap}}}}
.flow .n b{{display:block;font-size:.9rem}}
.flow .n span{{color:var(--muted);font-size:.76rem}}
.flow .n.code{{border-style:dashed}}
.flow .a{{color:#b3ab99;font-weight:700}}
.src .tag2{{flex:0 1 auto;max-width:40%;padding-left:10px;color:#9a5f12;font-family:sans-serif;
  font-size:.72rem;text-align:right}}
</style>
"""


def inject() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def tag(text: str, color: str = "plain") -> str:
    return f'<span class="tag {color}">{html.escape(text)}</span>'


def eyebrow(text: str) -> None:
    st.markdown(f'<div class="eyebrow">{html.escape(text)}</div>', unsafe_allow_html=True)


def lede(markup: str) -> None:
    """A lead paragraph; markup may contain <b> (callers escape their values)."""
    st.markdown(f'<div class="lede">{markup}</div>', unsafe_allow_html=True)


def html_block(markup: str) -> None:
    st.markdown(markup, unsafe_allow_html=True)


def esc(value) -> str:
    return html.escape(str(value)) if value is not None else "—"

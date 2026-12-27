#!/usr/bin/env python3
"""
Archive Digitization Quality, Multi-Page MusicXML Merging, and Self-Improving Flywheel Logic.

Zero external dependencies (Python stdlib only) so the same verified logic runs locally,
in CI unit tests, and inside Colab T4 digitization workers.
"""

from __future__ import annotations

import copy
import html as html_lib
import os
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from datetime import datetime

LOCKED_TITLE_SUBSTRS: tuple[str, ...] = (
    "адай",
    "аман бол",
    "қосалқа",
    "сарыжайлау",
    "саржайлау",
)

NON_DOMBRA_SUBSTRS: tuple[str, ...] = (
    "қобыз",
    "хор",
    "романс",
    "сыбызғы",
    "жетіген",
    "фортепиано",
    "скрипка",
    "баян",
    "вальс",
    "әні",
)

CYR_LATIN = {
    "а": "a", "ә": "a", "б": "b", "в": "v", "г": "g", "ғ": "g", "д": "d", "е": "e", "ё": "e",
    "ж": "zh", "з": "z", "и": "i", "й": "y", "к": "k", "қ": "q", "л": "l", "м": "m", "н": "n",
    "ң": "ng", "о": "o", "ө": "o", "п": "p", "р": "r", "с": "s", "т": "t", "у": "u", "ұ": "u",
    "ү": "u", "ф": "f", "х": "h", "һ": "h", "ц": "ts", "ч": "ch", "ш": "sh", "щ": "sh",
    "ъ": "", "ы": "y", "і": "i", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def slugify_kui(kui_id: int, title: str) -> str:
    out: list[str] = []
    for ch in (title or "").lower():
        if ch in CYR_LATIN:
            out.append(CYR_LATIN[ch])
        elif ch.isalnum():
            out.append(ch)
        else:
            out.append("_")
    slug = re.sub(r"_+", "_", "".join(out)).strip("_")[:48] or "kui"
    return f"k{int(kui_id):04d}_{slug}"


def is_non_dombra_item(item: dict) -> bool:
    t_low = (item.get("t") or item.get("title") or "").lower()
    c_low = (item.get("c") or item.get("book") or "").lower()
    return any(s in t_low or s in c_low for s in NON_DOMBRA_SUBSTRS)


def is_locked_test_title(title: str) -> bool:
    t_low = (title or "").lower()
    return any(s in t_low for s in LOCKED_TITLE_SUBSTRS)


def select_batch_kuis(
    catalog_items: list[dict],
    *,
    done_ids: set[int] | None = None,
    batch_size: int = 200,
    max_pages_total: int = 450,
    max_pages_per_kui: int | None = None,
    books: list[str] | None = None,
    exclude_non_dombra: bool = True,
    prefer_cached_ids: set[int] | None = None,
) -> list[dict]:
    """
    Pick the next resumable batch of kuis using fair round-robin across collections.

    - Skips any kui whose `id` is in `done_ids`.
    - Optionally filters to specific book names (`books`, case-insensitive substring match).
    - Optionally prioritizes cached local PDFs *within* each book while still keeping
      cross-book round-robin diversity.
    - Honors both `batch_size` and `max_pages_total` budgets.
    """
    done = done_ids or set()
    cached = prefer_cached_ids or set()
    book_needles = [b.lower().strip() for b in (books or []) if b.strip()]

    by_book: dict[str, list[dict]] = {}
    book_order: list[str] = []

    for it in catalog_items:
        kid = int(it["id"])
        if kid in done:
            continue
        if exclude_non_dombra and is_non_dombra_item(it):
            continue
        pages = int(it.get("p") or 1)
        if pages < 1:
            continue
        if max_pages_per_kui is not None and pages > max_pages_per_kui:
            continue
        book = str(it.get("c") or "unknown")
        if book_needles and not any(n in book.lower() for n in book_needles):
            continue
        if book not in by_book:
            by_book[book] = []
            book_order.append(book)
        by_book[book].append(it)

    if cached:
        for book in book_order:
            by_book[book].sort(key=lambda x: (0 if int(x["id"]) in cached else 1, int(x["id"])))

    picked: list[dict] = []
    offsets = {b: 0 for b in book_order}
    total_pages = 0

    while len(picked) < batch_size and total_pages < max_pages_total:
        progressed = False
        for book in book_order:
            if len(picked) >= batch_size or total_pages >= max_pages_total:
                break
            items_b = by_book[book]
            idx = offsets[book]
            while idx < len(items_b):
                cand = items_b[idx]
                idx += 1
                p = int(cand.get("p") or 1)
                if total_pages + p <= max_pages_total or not picked:
                    offsets[book] = idx
                    picked.append(cand)
                    total_pages += p
                    progressed = True
                    break
            else:
                offsets[book] = idx
        if not progressed:
            break

    return picked


def merge_pages_musicxml(
    page_xmls: list[str],
    out_path: str,
    *,
    title: str = "",
    composer: str = "",
) -> dict:
    """
    Stitch per-page MusicXML files into one clean, valid multi-page `<score-partwise>`.

    Preserves per-page `<divisions>` changes, inserts `<print new-page="yes"/>` on page
    boundaries, and renumbers measures sequentially from 1..N.
    """
    valid_paths = [p for p in page_xmls if p and os.path.isfile(p)]
    if not valid_paths:
        raise ValueError("No valid page MusicXML files to merge")

    merged_root = ET.Element("score-partwise", {"version": "4.0"})
    if title:
        work = ET.SubElement(merged_root, "work")
        ET.SubElement(work, "work-title").text = title
    ident = ET.SubElement(merged_root, "identification")
    if composer:
        cr = ET.SubElement(ident, "creator", {"type": "composer"})
        cr.text = composer
    enc = ET.SubElement(ident, "encoding")
    ET.SubElement(enc, "software").text = "mula"
    ET.SubElement(enc, "encoding-date").text = datetime.now().strftime("%Y-%m-%d")

    part_list = ET.SubElement(merged_root, "part-list")
    sp = ET.SubElement(part_list, "score-part", {"id": "P1"})
    ET.SubElement(sp, "part-name").text = "Домбыра"

    out_part = ET.SubElement(merged_root, "part", {"id": "P1"})

    seq_num = 0
    pages_merged = 0
    running_div: str | None = None

    for page_idx, xml_p in enumerate(valid_paths):
        try:
            tree = ET.parse(xml_p)
        except ET.ParseError:
            continue
        root = tree.getroot()
        part = root.find("part")
        if part is None:
            continue
        measures = part.findall("measure")
        if not measures:
            continue
        pages_merged += 1

        page_div: str | None = None
        for m_idx, orig_m in enumerate(measures):
            seq_num += 1
            mc = copy.deepcopy(orig_m)
            mc.set("number", str(seq_num))

            attr = mc.find("attributes")
            if attr is not None:
                d_txt = attr.findtext("divisions")
                if d_txt:
                    page_div = d_txt.strip()
                    running_div = page_div

            if pages_merged > 1 and m_idx == 0:
                pr = mc.find("print")
                if pr is None:
                    pr = ET.Element("print", {"new-page": "yes"})
                    mc.insert(0, pr)
                else:
                    pr.set("new-page", "yes")
                # Ensure divisions is preserved explicitly on page boundary if this page specified one
                if page_div is None and running_div is not None:
                    if attr is None:
                        attr = ET.Element("attributes")
                        insert_at = 1 if mc.find("print") is not None else 0
                        mc.insert(insert_at, attr)
                    if attr.find("divisions") is None:
                        d_el = ET.Element("divisions")
                        d_el.text = running_div
                        attr.insert(0, d_el)

            out_part.append(mc)

    if seq_num == 0:
        raise ValueError("Merged MusicXML contained 0 measures across input pages")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ET.ElementTree(merged_root).write(out_path, encoding="utf-8", xml_declaration=True)
    return {"pagesMerged": pages_merged, "totalMeasures": seq_num}


@dataclass
class KuiQualityReport:
    total_bars: int = 0
    valid_bars: int = 0
    broken_bars: int = 0
    valid_bar_pct: float = 0.0
    broken_bar_numbers: list[int] = field(default_factory=list)
    total_notes: int = 0
    grace_notes: int = 0
    chords: int = 0
    spurious_clefs: int = 0
    multi_staves: int = 0
    meter_changes: int = 0
    bowing_down: int = 0
    bowing_up: int = 0
    tier: str = "review"

    def to_dict(self) -> dict:
        return {
            "totalBars": self.total_bars,
            "validBars": self.valid_bars,
            "brokenBars": self.broken_bars,
            "validBarPct": self.valid_bar_pct,
            "brokenBarNumbers": self.broken_bar_numbers,
            "totalNotes": self.total_notes,
            "graceNotes": self.grace_notes,
            "chords": self.chords,
            "spuriousClefs": self.spurious_clefs,
            "multiStaves": self.multi_staves,
            "meterChanges": self.meter_changes,
            "bowingDown": self.bowing_down,
            "bowingUp": self.bowing_up,
            "tier": self.tier,
        }


def grade_musicxml_score(xml_path: str) -> KuiQualityReport:
    """Compute deterministic bar-level musical validity and bowing/structure telemetry."""
    rep = KuiQualityReport()
    if not os.path.isfile(xml_path):
        return rep
    try:
        root = ET.parse(xml_path).getroot()
    except ET.ParseError:
        return rep

    part = root.find("part")
    if part is None:
        return rep
    measures = part.findall("measure")
    if not measures:
        return rep

    divisions = 12
    beats, beat_type = 4, 4
    seen_initial_meter = False

    for idx, m in enumerate(measures, 1):
        try:
            mnum = int(m.attrib.get("number", str(idx)))
        except ValueError:
            mnum = idx

        for attr in m.findall("attributes"):
            d_txt = attr.findtext("divisions")
            if d_txt:
                try:
                    divisions = max(1, int(d_txt))
                except ValueError:
                    pass
            t_el = attr.find("time")
            if t_el is not None:
                b_txt = t_el.findtext("beats")
                bt_txt = t_el.findtext("beat-type")
                if b_txt and bt_txt:
                    try:
                        nb, nbt = int(b_txt), int(bt_txt)
                        if nb > 0 and nbt > 0:
                            if seen_initial_meter and (nb, nbt) != (beats, beat_type):
                                rep.meter_changes += 1
                            beats, beat_type = nb, nbt
                            seen_initial_meter = True
                    except ValueError:
                        pass
            st_txt = attr.findtext("staves")
            if st_txt:
                try:
                    if int(st_txt) > 1:
                        rep.multi_staves += 1
                except ValueError:
                    pass
            for cl in attr.findall("clef"):
                sig = f"{(cl.findtext('sign') or '').strip()}{(cl.findtext('line') or '').strip()}"
                if sig and sig != "G2":
                    rep.spurious_clefs += 1

        expected_div = divisions * beats * (4.0 / beat_type)
        v1_sum = 0
        for n in m.findall("note"):
            is_grace = n.find("grace") is not None
            is_chord = n.find("chord") is not None
            is_rest = n.find("rest") is not None
            if is_grace:
                rep.grace_notes += 1
            if not is_rest:
                rep.total_notes += 1
            if is_chord and not is_rest:
                rep.chords += 1
            for tech in n.findall("notations/technical"):
                if tech.find("down-bow") is not None:
                    rep.bowing_down += 1
                if tech.find("up-bow") is not None:
                    rep.bowing_up += 1
            if is_grace or is_chord:
                continue
            voice = (n.findtext("voice") or "1").strip()
            if voice == "1":
                try:
                    v1_sum += int(n.findtext("duration") or 0)
                except ValueError:
                    pass

        rep.total_bars += 1
        if abs(v1_sum - expected_div) <= 0.5:
            rep.valid_bars += 1
        else:
            rep.broken_bars += 1
            rep.broken_bar_numbers.append(mnum)

    rep.valid_bar_pct = round(100.0 * rep.valid_bars / max(1, rep.total_bars), 2)
    if (
        rep.total_bars >= 4
        and rep.valid_bars == rep.total_bars
        and rep.spurious_clefs == 0
        and rep.multi_staves == 0
        and rep.total_notes >= 12
    ):
        rep.tier = "gold"
    elif (
        rep.total_bars >= 4
        and rep.valid_bar_pct >= 90.0
        and rep.spurious_clefs == 0
        and rep.multi_staves == 0
    ):
        rep.tier = "silver"
    else:
        rep.tier = "review"
    return rep


def build_flywheel_queues(
    records: list[dict],
    *,
    excluded_training_ids: set[int] | None = None,
) -> dict:
    """
    Partition digitized kuis into leak-free training harvest queues for `mula v0.4.0`:
      - `goldKuiIds`: 100%-valid kuis suitable for clean SFT staff harvesting.
      - `grpoHardKuis`: fixable broken-meter kuis (50% <= validBarPct < 100%) ranked
        for Stage-2 Musical-Reward GRPO.
    Strictly excludes locked test pieces and exam IDs.
    """
    excl = excluded_training_ids or set()
    gold_ids: list[int] = []
    grpo_hard: list[dict] = []
    excluded_seen: list[int] = []

    for rec in records:
        kid = int(rec["id"])
        title = str(rec.get("title") or "")
        if kid in excl or is_locked_test_title(title):
            excluded_seen.append(kid)
            continue
        tier = rec.get("tier")
        valid_pct = float(rec.get("validBarPct") or 0.0)
        broken = int(rec.get("brokenBars") or 0)
        total_bars = int(rec.get("totalBars") or 0)
        total_notes = int(rec.get("totalNotes") or 0)

        if tier == "gold":
            gold_ids.append(kid)
        elif broken >= 1 and total_bars >= 4 and 50.0 <= valid_pct < 100.0:
            grpo_hard.append({
                "id": kid,
                "title": title,
                "book": rec.get("book", ""),
                "pages": int(rec.get("pages") or 0),
                "totalBars": total_bars,
                "validBars": int(rec.get("validBars") or 0),
                "brokenBars": broken,
                "validBarPct": valid_pct,
                "totalNotes": total_notes,
            })

    gold_ids.sort()
    # Prioritize fixable high-signal kuis (1..8 broken bars, high note density)
    grpo_hard.sort(
        key=lambda x: (
            1 if x["brokenBars"] <= 8 else 0,
            x["brokenBars"],
            x["totalNotes"],
        ),
        reverse=True,
    )
    return {
        "goldKuiIds": gold_ids,
        "grpoHardKuis": grpo_hard,
        "excludedCountIds": sorted(set(excluded_seen)),
    }


def build_archive_catalog(records: list[dict], *, model_version: str = "v0.3.0") -> dict:
    """Aggregate summary KPIs, per-book stats, and sorted kui entries."""
    sorted_recs = sorted(records, key=lambda r: int(r["id"]))
    tiers = {"gold": 0, "silver": 0, "review": 0, "failed": 0}
    total_pages = 0
    total_bars = 0
    valid_bars = 0
    broken_bars = 0
    total_notes = 0
    total_bowing = 0
    by_book: dict[str, dict] = {}

    for r in sorted_recs:
        t = r.get("tier", "review")
        tiers[t] = tiers.get(t, 0) + 1
        total_pages += int(r.get("pages") or 0)
        tb = int(r.get("totalBars") or 0)
        vb = int(r.get("validBars") or 0)
        bb = int(r.get("brokenBars") or 0)
        total_bars += tb
        valid_bars += vb
        broken_bars += bb
        total_notes += int(r.get("totalNotes") or 0)
        total_bowing += int(r.get("bowingDown") or 0) + int(r.get("bowingUp") or 0)

        bk = str(r.get("book") or "unknown")
        b = by_book.setdefault(
            bk,
            {"book": bk, "kuis": 0, "gold": 0, "silver": 0, "review": 0, "totalBars": 0, "validBars": 0},
        )
        b["kuis"] += 1
        if t in ("gold", "silver", "review"):
            b[t] += 1
        b["totalBars"] += tb
        b["validBars"] += vb

    book_rows = []
    for b in by_book.values():
        b["validBarPct"] = round(100.0 * b["validBars"] / max(1, b["totalBars"]), 2)
        book_rows.append(b)
    book_rows.sort(key=lambda x: (-x["kuis"], -x["validBarPct"], x["book"]))

    return {
        "updatedAt": datetime.now().isoformat(timespec="seconds"),
        "modelVersion": model_version,
        "summary": {
            "totalKuis": len(sorted_recs),
            "totalBooks": len(by_book),
            "totalPages": total_pages,
            "totalBars": total_bars,
            "validBars": valid_bars,
            "brokenBars": broken_bars,
            "overallValidBarPct": round(100.0 * valid_bars / max(1, total_bars), 2),
            "totalNotes": total_notes,
            "totalBowingMarks": total_bowing,
            "tiers": tiers,
        },
        "books": book_rows,
        "kuis": sorted_recs,
    }


def render_archive_html(catalog: dict) -> str:
    """Render a self-contained local Kazakh HTML dashboard for browsing digitized kuis."""
    s = catalog["summary"]
    tiers = s["tiers"]
    rows_html: list[str] = []
    for r in catalog["kuis"]:
        tier = str(r.get("tier", "review"))
        badge_cls = f"badge-{html_lib.escape(tier)}"
        tier_kk = {"gold": "Алтын 100%", "silver": "Күміс 90%+", "review": "Тексеру", "failed": "Қате"}.get(tier, tier)
        title_esc = html_lib.escape(str(r.get("title", "")))
        comp_esc = html_lib.escape(str(r.get("composer", "")))
        book_esc = html_lib.escape(str(r.get("book", "")))
        slug_esc = html_lib.escape(str(r.get("slug", "")))
        tuning_esc = html_lib.escape(str(r.get("tuning", "-")))
        bow_total = int(r.get("bowingDown") or 0) + int(r.get("bowingUp") or 0)
        rows_html.append(
            f'<tr data-tier="{html_lib.escape(tier)}" data-q="{html_lib.escape((str(r.get("title","")) + " " + str(r.get("composer","")) + " " + str(r.get("book",""))).lower())}">'
            f"<td>{int(r['id'])}</td>"
            f"<td><strong>{title_esc}</strong><div class='sub'>{comp_esc}</div></td>"
            f"<td>{book_esc}</td>"
            f"<td>{int(r.get('pages') or 0)}</td>"
            f"<td>{int(r.get('validBars') or 0)} / {int(r.get('totalBars') or 0)} ({float(r.get('validBarPct') or 0.0):.2f}%)</td>"
            f"<td>{int(r.get('totalNotes') or 0)}</td>"
            f"<td>{bow_total}</td>"
            f"<td>{tuning_esc}</td>"
            f"<td><span class='badge {badge_cls}'>{tier_kk}</span></td>"
            f"<td class='files'><code>kuis/{slug_esc}/</code></td>"
            f"</tr>"
        )

    return f"""<!doctype html>
<html lang="kk">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>mula — Цифрланған күйлер архиві</title>
<style>
  :root {{ --bg:#f8f9fb; --card:#fff; --ink:#151922; --muted:#5c6577; --line:#e3e7ef; --gold:#15803d; --silver:#1d4ed8; --review:#b45309; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }}
  .wrap {{ max-width:1280px; margin:0 auto; padding:24px; }}
  h1 {{ margin:0 0 6px; font-size:24px; }}
  .meta {{ color:var(--muted); font-size:14px; margin-bottom:20px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:12px; margin-bottom:20px; }}
  .kpi {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; }}
  .kpi .lbl {{ font-size:12px; color:var(--muted); text-transform:uppercase; letter-spacing:.03em; }}
  .kpi .val {{ font-size:24px; font-weight:700; margin-top:4px; }}
  .bar {{ display:flex; flex-wrap:wrap; gap:10px; margin-bottom:14px; align-items:center; }}
  input[type=search] {{ flex:1; min-width:240px; padding:9px 12px; border:1px solid var(--line); border-radius:8px; font-size:14px; background:#fff; }}
  .btn {{ padding:8px 14px; border:1px solid var(--line); background:#fff; border-radius:8px; cursor:pointer; font-size:13px; font-weight:600; color:var(--ink); }}
  .btn.active {{ background:var(--ink); color:#fff; border-color:var(--ink); }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--line); border-radius:10px; overflow:hidden; font-size:13.5px; }}
  th, td {{ padding:10px 12px; border-bottom:1px solid var(--line); text-align:left; vertical-align:top; }}
  th {{ background:#f1f4f9; font-weight:600; font-size:12.5px; color:var(--muted); }}
  .sub {{ color:var(--muted); font-size:12px; margin-top:2px; }}
  .badge {{ display:inline-block; padding:3px 8px; border-radius:999px; font-size:12px; font-weight:600; }}
  .badge-gold {{ background:#dcfce7; color:var(--gold); }}
  .badge-silver {{ background:#dbeafe; color:var(--silver); }}
  .badge-review {{ background:#fef3c7; color:var(--review); }}
  .badge-failed {{ background:#fee2e2; color:#b91c1c; }}
  code {{ font-size:12px; color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <h1>mula {html_lib.escape(str(catalog.get("modelVersion", "v0.3.0")))} — Цифрланған қазақ күйлері архиві</h1>
  <div class="meta">Жаңартылды: {html_lib.escape(str(catalog.get("updatedAt", "")))} | Кітап саны: {s["totalBooks"]} | Жалпы бет: {s["totalPages"]}</div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Цифрланған күй</div><div class="val">{s["totalKuis"]}</div></div>
    <div class="kpi"><div class="lbl">Дұрыс такт үлесі</div><div class="val">{s["overallValidBarPct"]:.2f}%</div></div>
    <div class="kpi"><div class="lbl">Алтын (100% таза)</div><div class="val" style="color:var(--gold)">{tiers.get("gold", 0)}</div></div>
    <div class="kpi"><div class="lbl">Күміс (90%+)</div><div class="val" style="color:var(--silver)">{tiers.get("silver", 0)}</div></div>
    <div class="kpi"><div class="lbl">Тексеру керек</div><div class="val" style="color:var(--review)">{tiers.get("review", 0)}</div></div>
    <div class="kpi"><div class="lbl">Нота / Қағыс</div><div class="val">{s["totalNotes"]:,} / {s["totalBowingMarks"]:,}</div></div>
  </div>
  <div class="bar">
    <input id="q" type="search" placeholder="Күй, күйші немесе кітап атауымен іздеу...">
    <button class="btn active" data-f="all">Барлығы ({s["totalKuis"]})</button>
    <button class="btn" data-f="gold">Алтын ({tiers.get("gold", 0)})</button>
    <button class="btn" data-f="silver">Күміс ({tiers.get("silver", 0)})</button>
    <button class="btn" data-f="review">Тексеру ({tiers.get("review", 0)})</button>
  </div>
  <table>
    <thead>
      <tr><th>ID</th><th>Күй / Автор</th><th>Кітап</th><th>Бет</th><th>Дұрыс такт</th><th>Нота</th><th>Қағыс</th><th>Бұрау</th><th>Сапа</th><th>Қалта</th></tr>
    </thead>
    <tbody id="rows">
      {"".join(rows_html)}
    </tbody>
  </table>
</div>
<script>
const q = document.getElementById("q");
const btns = [...document.querySelectorAll(".btn")];
const rows = [...document.querySelectorAll("#rows tr")];
let tierFilter = "all";
function apply() {{
  const needle = q.value.trim().toLowerCase();
  for (const r of rows) {{
    const okTier = tierFilter === "all" || r.dataset.tier === tierFilter;
    const okQ = !needle || r.dataset.q.includes(needle);
    r.style.display = (okTier && okQ) ? "" : "none";
  }}
}}
q.addEventListener("input", apply);
btns.forEach(b => b.addEventListener("click", () => {{
  tierFilter = b.dataset.f;
  btns.forEach(x => x.classList.toggle("active", x === b));
  apply();
}}));
</script>
</body>
</html>
"""

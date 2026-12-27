#!/usr/bin/env python3
"""Unit tests for omr_pipeline/archive_quality.py (batch selection, merging, grading, flywheel)."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

PIPE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PIPE_DIR not in sys.path:
    sys.path.insert(0, PIPE_DIR)

import archive_quality as aq  # noqa: E402


def _make_measure_xml(
    num: int,
    notes_spec: list[tuple[str, int, int, dict | None]],
    *,
    divisions: int | None = None,
    fifths: int | None = None,
    time_sig: tuple[int, int] | None = None,
    clef: tuple[str, int] | None = None,
    new_system: bool = False,
) -> str:
    """Helper to build a MusicXML <measure> snippet.

    notes_spec entries: (step, octave, duration, opts_dict)
      opts_dict keys: voice, chord, grace, rest, bowing ('down'|'up')
    """
    parts = [f'<measure number="{num}">']
    if new_system:
        parts.append('<print new-system="yes"/>')
    if any(x is not None for x in (divisions, fifths, time_sig, clef)):
        parts.append("<attributes>")
        if divisions is not None:
            parts.append(f"<divisions>{divisions}</divisions>")
        if fifths is not None:
            parts.append(f"<key><fifths>{fifths}</fifths></key>")
        if time_sig is not None:
            parts.append(f"<time><beats>{time_sig[0]}</beats><beat-type>{time_sig[1]}</beat-type></time>")
        if clef is not None:
            parts.append(f"<clef><sign>{clef[0]}</sign><line>{clef[1]}</line></clef>")
        parts.append("</attributes>")
    for step, octave, dur, opts in notes_spec:
        o = opts or {}
        parts.append("<note>")
        if o.get("grace"):
            parts.append('<grace slash="yes"/>')
        if o.get("chord"):
            parts.append("<chord/>")
        if o.get("rest"):
            parts.append("<rest/>")
        else:
            parts.append(f"<pitch><step>{step}</step><octave>{octave}</octave></pitch>")
        if not o.get("grace"):
            parts.append(f"<duration>{dur}</duration>")
        parts.append(f"<voice>{o.get('voice', 1)}</voice>")
        if o.get("bowing") == "down":
            parts.append("<notations><technical><down-bow/></technical></notations>")
        elif o.get("bowing") == "up":
            parts.append("<notations><technical><up-bow/></technical></notations>")
        parts.append("</note>")
    parts.append("</measure>")
    return "\n".join(parts)


def _wrap_score(measures_xml: list[str]) -> str:
    body = "\n".join(measures_xml)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<score-partwise version="4.0">\n'
        '  <part-list><score-part id="P1"><part-name>Music</part-name></score-part></part-list>\n'
        '  <part id="P1">\n'
        f"{body}\n"
        "  </part>\n"
        "</score-partwise>\n"
    )


class TestBatchSelection(unittest.TestCase):
    def setUp(self) -> None:
        self.items = [
            {"id": 1, "c": "Құрманғазы", "a": "Құрманғазы", "t": "Адай", "p": 3, "kb": 100, "path": "a/1.pdf"},
            {"id": 2, "c": "Құрманғазы", "a": "Құрманғазы", "t": "Балбырауын", "p": 2, "kb": 95, "path": "a/2.pdf"},
            {"id": 3, "c": "Құрманғазы", "a": "Құрманғазы", "t": "Серпер", "p": 3, "kb": 120, "path": "a/3.pdf"},
            {"id": 10, "c": "Дина", "a": "Дина", "t": "Әсемқоңыр", "p": 2, "kb": 90, "path": "b/10.pdf"},
            {"id": 11, "c": "Дина", "a": "Дина", "t": "Бұлбұл", "p": 3, "kb": 110, "path": "b/11.pdf"},
            {"id": 20, "c": "Тәттімбет", "a": "Тәттімбет", "t": "Сылқылдақ", "p": 2, "kb": 80, "path": "c/20.pdf"},
            {"id": 30, "c": "Қобыз кітабы", "a": "Ықылас", "t": "Қобыз күйі", "p": 2, "kb": 85, "path": "d/30.pdf"},
            {"id": 31, "c": "Тәттімбет", "a": "Автор", "t": "Вальс", "p": 2, "kb": 85, "path": "c/31.pdf"},
        ]

    def test_round_robin_skips_done_and_non_dombra(self) -> None:
        picked = aq.select_batch_kuis(
            self.items,
            done_ids={1},
            batch_size=4,
            max_pages_total=20,
            exclude_non_dombra=True,
        )
        ids = [x["id"] for x in picked]
        # Non-dombra (30, 31) and done (1) must be excluded.
        self.assertNotIn(1, ids)
        self.assertNotIn(30, ids)
        self.assertNotIn(31, ids)
        # First 3 picks should cover all 3 distinct dombra books before repeating a book.
        first_three_books = [x["c"] for x in picked[:3]]
        self.assertEqual(len(set(first_three_books)), 3)
        self.assertEqual(len(ids), 4)

    def test_respects_page_budget_and_cached_preference(self) -> None:
        picked = aq.select_batch_kuis(
            self.items,
            done_ids=set(),
            batch_size=10,
            max_pages_total=6,
            prefer_cached_ids={2, 10, 20},
        )
        self.assertLessEqual(sum(x["p"] for x in picked), 6)
        self.assertEqual([x["id"] for x in picked], [2, 10, 20])

    def test_book_filter_selects_only_matching_book(self) -> None:
        picked = aq.select_batch_kuis(
            self.items,
            done_ids={1},
            batch_size=10,
            max_pages_total=50,
            books=["Құрманғазы"],
        )
        self.assertEqual([x["id"] for x in picked], [2, 3])


class TestMergePagesMusicXML(unittest.TestCase):
    def test_stitches_two_pages_with_continuous_measures_and_page_break(self) -> None:
        p1 = _wrap_score([
            _make_measure_xml(
                1,
                [("G", 4, 6, None), ("D", 4, 6, None), ("A", 4, 6, None), ("G", 4, 6, None)],
                divisions=12, fifths=1, time_sig=(2, 4), clef=("G", 2),
            ),
            _make_measure_xml(2, [("A", 4, 6, None), ("G", 4, 6, None), ("F", 4, 6, None), ("G", 4, 6, None)]),
        ])
        p2 = _wrap_score([
            _make_measure_xml(
                1,
                [("B", 4, 12, None), ("A", 4, 12, None), ("G", 4, 12, None), ("A", 4, 12, None)],
                divisions=24, fifths=1, time_sig=(2, 4), clef=("G", 2),
            ),
            _make_measure_xml(2, [("G", 4, 24, None), ("D", 4, 24, None)]),
        ])
        with tempfile.TemporaryDirectory() as tmp:
            f1 = os.path.join(tmp, "k0002-1.musicxml")
            f2 = os.path.join(tmp, "k0002-2.musicxml")
            out = os.path.join(tmp, "merged.musicxml")
            with open(f1, "w", encoding="utf-8") as fh:
                fh.write(p1)
            with open(f2, "w", encoding="utf-8") as fh:
                fh.write(p2)

            res = aq.merge_pages_musicxml([f1, f2], out, title="Балбырауын", composer="Құрманғазы")
            self.assertEqual(res["pagesMerged"], 2)
            self.assertEqual(res["totalMeasures"], 4)

            root = ET.parse(out).getroot()
            self.assertEqual(root.findtext("work/work-title"), "Балбырауын")
            measures = root.findall("part/measure")
            self.assertEqual([m.attrib["number"] for m in measures], ["1", "2", "3", "4"])
            # Measure 3 (first of page 2) must carry new-page="yes" and preserve its divisions=24
            pr3 = measures[2].find("print")
            self.assertIsNotNone(pr3)
            self.assertEqual(pr3.attrib.get("new-page"), "yes")
            self.assertEqual(measures[2].findtext("attributes/divisions"), "24")
            # Grading the merged score must see all 4 measures as valid despite 12->24 division switch
            grade = aq.grade_musicxml_score(out)
            self.assertEqual(grade.total_bars, 4)
            self.assertEqual(grade.valid_bars, 4)
            self.assertEqual(grade.tier, "gold")


class TestGradeMusicXMLScore(unittest.TestCase):
    def test_gold_score_with_meter_change_chords_grace_and_bowing(self) -> None:
        # 4 valid bars: 2/4, 3/8, 5/8, 2/4 (with voice 2 + chord + grace + bowing)
        m1 = _make_measure_xml(
            1,
            [
                ("A", 4, 0, {"grace": True}),
                ("G", 4, 6, {"bowing": "down"}),
                ("D", 4, 6, {"chord": True}),
                ("A", 4, 6, {"bowing": "up"}),
                ("G", 4, 12, {"bowing": "down"}),
                ("D", 4, 24, {"voice": 2}),
            ],
            divisions=12, fifths=0, time_sig=(2, 4), clef=("G", 2),
        )
        m2 = _make_measure_xml(
            2,
            [("G", 4, 6, {"bowing": "down"}), ("A", 4, 6, {"bowing": "up"}), ("B", 4, 6, None)],
            time_sig=(3, 8),
        )
        m3 = _make_measure_xml(
            3,
            [("G", 4, 6, None), ("A", 4, 6, None), ("B", 4, 6, None), ("A", 4, 6, None), ("G", 4, 6, None)],
            time_sig=(5, 8),
        )
        m4 = _make_measure_xml(
            4,
            [("G", 4, 6, None), ("D", 4, 6, {"chord": True}), ("G", 4, 6, None), ("A", 4, 6, None), ("G", 4, 6, None)],
            time_sig=(2, 4),
        )
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "gold.musicxml")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(_wrap_score([m1, m2, m3, m4]))
            rep = aq.grade_musicxml_score(p)
            self.assertEqual(rep.total_bars, 4)
            self.assertEqual(rep.valid_bars, 4)
            self.assertEqual(rep.broken_bars, 0)
            self.assertEqual(rep.broken_bar_numbers, [])
            self.assertEqual(rep.grace_notes, 1)
            self.assertEqual(rep.bowing_down, 3)
            self.assertEqual(rep.bowing_up, 2)
            self.assertEqual(rep.meter_changes, 3)
            self.assertEqual(rep.tier, "gold")

    def test_silver_and_review_tiers(self) -> None:
        # 10 bars of 2/4, bar 7 broken (only 12 divs instead of 24) -> 90.0% -> silver
        ms = [
            _make_measure_xml(
                1,
                [("G", 4, 12, None), ("A", 4, 12, None)],
                divisions=12, fifths=0, time_sig=(2, 4), clef=("G", 2),
            )
        ]
        for i in range(2, 11):
            notes = [("G", 4, 12, None)] if i == 7 else [("G", 4, 12, None), ("A", 4, 12, None)]
            ms.append(_make_measure_xml(i, notes))
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "silver.musicxml")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(_wrap_score(ms))
            rep = aq.grade_musicxml_score(p)
            self.assertEqual(rep.valid_bars, 9)
            self.assertEqual(rep.broken_bar_numbers, [7])
            self.assertEqual(rep.tier, "silver")

            # Adding a spurious C3 clef drops it to review
            ms_bad = list(ms)
            ms_bad[2] = _make_measure_xml(3, [("G", 4, 12, None), ("A", 4, 12, None)], clef=("C", 3))
            p2 = os.path.join(tmp, "review.musicxml")
            with open(p2, "w", encoding="utf-8") as fh:
                fh.write(_wrap_score(ms_bad))
            rep2 = aq.grade_musicxml_score(p2)
            self.assertEqual(rep2.spurious_clefs, 1)
            self.assertEqual(rep2.tier, "review")


class TestFlywheelAndCatalog(unittest.TestCase):
    def test_flywheel_strictly_excludes_locked_and_exam_ids(self) -> None:
        records = [
            {"id": 1, "title": "Адай", "book": "Құрманғазы", "pages": 3, "tier": "gold",
             "totalBars": 40, "validBars": 40, "brokenBars": 0, "validBarPct": 100.0, "totalNotes": 300},
            {"id": 4, "title": "Кішкентай", "book": "Құрманғазы", "pages": 2, "tier": "review",
             "totalBars": 30, "validBars": 25, "brokenBars": 5, "validBarPct": 83.3, "totalNotes": 220},
            {"id": 2, "title": "Балбырауын", "book": "Құрманғазы", "pages": 2, "tier": "gold",
             "totalBars": 36, "validBars": 36, "brokenBars": 0, "validBarPct": 100.0, "totalNotes": 280},
            {"id": 10, "title": "Әсемқоңыр", "book": "Дина", "pages": 2, "tier": "silver",
             "totalBars": 32, "validBars": 29, "brokenBars": 3, "validBarPct": 90.6, "totalNotes": 250},
            {"id": 11, "title": "Бұлбұл", "book": "Дина", "pages": 3, "tier": "review",
             "totalBars": 20, "validBars": 6, "brokenBars": 14, "validBarPct": 30.0, "totalNotes": 110},
        ]
        fw = aq.build_flywheel_queues(records, excluded_training_ids={4})
        self.assertEqual(fw["goldKuiIds"], [2])
        # id=4 is exam-excluded, id=11 is below 50% (likely scan-broken), id=10 is in GRPO sweet spot!
        self.assertEqual([x["id"] for x in fw["grpoHardKuis"]], [10])
        self.assertIn(1, fw["excludedCountIds"])
        self.assertIn(4, fw["excludedCountIds"])

    def test_catalog_and_html_render(self) -> None:
        records = [
            {"id": 2, "slug": "k0002_balbyrauyn", "title": "Балбырауын", "composer": "Құрманғазы",
             "book": "Құрманғазы", "pages": 2, "tier": "gold", "totalBars": 36, "validBars": 36,
             "brokenBars": 0, "validBarPct": 100.0, "totalNotes": 280, "bowingDown": 40, "bowingUp": 38,
             "tuning": "quart", "unplayableTabNotes": 0, "spuriousClefs": 0},
            {"id": 10, "slug": "k0010_asemqonyr", "title": "Әсемқоңыр", "composer": "Дина",
             "book": "Дина", "pages": 2, "tier": "silver", "totalBars": 32, "validBars": 30,
             "brokenBars": 2, "validBarPct": 93.75, "totalNotes": 250, "bowingDown": 30, "bowingUp": 25,
             "tuning": "quint", "unplayableTabNotes": 1, "spuriousClefs": 0},
        ]
        cat = aq.build_archive_catalog(records)
        self.assertEqual(cat["summary"]["totalKuis"], 2)
        self.assertEqual(cat["summary"]["tiers"]["gold"], 1)
        self.assertEqual(cat["summary"]["tiers"]["silver"], 1)
        self.assertAlmostEqual(cat["summary"]["overallValidBarPct"], round(66 / 68 * 100, 2))
        html = aq.render_archive_html(cat)
        self.assertIn("Балбырауын", html)
        self.assertIn("Әсемқоңыр", html)
        self.assertIn("97.06%", html)


class TestMergeBatchIntoArchive(unittest.TestCase):
    def test_idempotent_merge_and_flywheel_leak_filtering(self) -> None:
        import json
        import digitize_archive as da

        with tempfile.TemporaryDirectory() as tmp:
            raw_dir = os.path.join(tmp, "raw_b1")
            out_dir = os.path.join(tmp, "archive")
            os.makedirs(os.path.join(raw_dir, "kuis", "k0002_balbyrauyn"), exist_ok=True)
            os.makedirs(os.path.join(raw_dir, "flywheel", "gold_staves", "images"), exist_ok=True)
            os.makedirs(os.path.join(raw_dir, "flywheel", "gold_staves", "musicxml"), exist_ok=True)
            os.makedirs(os.path.join(raw_dir, "flywheel", "hard_staves", "images"), exist_ok=True)

            with open(os.path.join(raw_dir, "kuis", "k0002_balbyrauyn", "meta.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")
            with open(os.path.join(raw_dir, "batch_records.json"), "w", encoding="utf-8") as fh:
                json.dump([
                    {"id": 2, "slug": "k0002_balbyrauyn", "title": "Балбырауын", "composer": "Құрманғазы",
                     "book": "Құрманғазы", "pages": 2, "tier": "gold", "totalBars": 20, "validBars": 20,
                     "brokenBars": 0, "validBarPct": 100.0, "totalNotes": 180, "bowingDown": 12, "bowingUp": 10},
                    {"id": 4, "slug": "k0004_kishkentay", "title": "Кішкентай", "composer": "Құрманғазы",
                     "book": "Құрманғазы", "pages": 2, "tier": "silver", "totalBars": 20, "validBars": 18,
                     "brokenBars": 2, "validBarPct": 90.0, "totalNotes": 150, "bowingDown": 8, "bowingUp": 8},
                ], fh)
            # Two gold staves: one clean (kuiId=2), one exam-excluded (kuiId=4 -> must be dropped!)
            for sid, kid in [("arch_k0002_s01", 2), ("arch_k0004_s01", 4)]:
                with open(os.path.join(raw_dir, "flywheel", "gold_staves", "images", f"{sid}.png"), "wb") as fh:
                    fh.write(b"PNG")
                with open(os.path.join(raw_dir, "flywheel", "gold_staves", "musicxml", f"{sid}.musicxml"), "w", encoding="utf-8") as fh:
                    fh.write("<score-partwise/>")
            with open(os.path.join(raw_dir, "flywheel", "gold_staves", "manifest.jsonl"), "w", encoding="utf-8") as fh:
                fh.write(json.dumps({"sampleId": "arch_k0002_s01", "kuiId": 2, "imageRelPath": "images/arch_k0002_s01.png", "musicxmlRelPath": "musicxml/arch_k0002_s01.musicxml"}) + "\n")
                fh.write(json.dumps({"sampleId": "arch_k0004_s01", "kuiId": 4, "imageRelPath": "images/arch_k0004_s01.png", "musicxmlRelPath": "musicxml/arch_k0004_s01.musicxml"}) + "\n")

            res = da.merge_batch_into_archive(raw_dir, out_dir, excluded_training_ids={4})
            self.assertEqual(res["catalog"]["totalKuis"], 2)
            self.assertEqual(res["flywheel"]["harvestedGoldStaves"], 1)
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "index.html")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "catalog.json")))
            self.assertTrue(os.path.isfile(os.path.join(out_dir, "flywheel", "flywheel_summary.json")))


if __name__ == "__main__":
    unittest.main()

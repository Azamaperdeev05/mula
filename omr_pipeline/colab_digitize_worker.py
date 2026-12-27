#!/usr/bin/env python3
"""
Colab T4 GPU Worker — Batch Kazakh Dombra Archive Digitizer + Self-Improving Flywheel.

Processes a batch of real Kazakh kui PDFs in ONE warm CUDA T4 pass using the full
`mula v0.3.0` + `v0.2.0` production pipeline:
  1. Parallel 300 DPI PDF rendering (`pdftoppm`)
  2. Stage-0 adaptive 5-line comb scan restoration (only on faded/broken scans)
  3. Full `mula v0.3.0` FP16 ONNX + `--staff-tta` + `--second-weights stock` +
     `--constrained-decoding --dombra-mode --meter-tuplets --staff-repair --heal-lines`
  4. Multi-page MusicXML stitching + Kazakh Dombra Post-Processor
  5. Stage-4 `v0.2.0` topological `П`/`V` bowing mark detection & MusicXML injection
  6. Stage-5 `v0.2.0` Viterbi DP ergonomic dombra tablature (`quart`/`quint` auto-detect)
  7. Playable MIDI export (`music21`) + deterministic bar-level quality grading
  8. Leak-free Flywheel Harvest: verified 100%-valid single-system gold staves +
     fixable broken-meter hard staves ready for `mula v0.4.0` SFT + GRPO.
"""

from __future__ import annotations

import argparse
import copy
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
from PIL import Image


_PAGE_NUM_RE = re.compile(r"-(\d+)\.png$")


def _page_sort_key(path: str) -> tuple[int, str]:
    m = _PAGE_NUM_RE.search(os.path.basename(path))
    return (int(m.group(1)) if m else 0, os.path.basename(path))


def render_pdfs_parallel(pdfs_dir: str, pages_dir: str, workers: int = 4) -> dict[str, list[str]]:
    """Render all `kXXXX.pdf` files at 300 DPI in parallel and return `{stem: [sorted_pngs]}`."""
    os.makedirs(pages_dir, exist_ok=True)
    pdfs = sorted(glob.glob(os.path.join(pdfs_dir, "k*.pdf")))

    def _render_one(pdf_p: str) -> tuple[str, list[str]]:
        stem = os.path.splitext(os.path.basename(pdf_p))[0]
        prefix = os.path.join(pages_dir, stem)
        subprocess.run(
            ["pdftoppm", "-png", "-r", "300", pdf_p, prefix],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
        pngs = sorted(glob.glob(f"{prefix}-*.png"), key=_page_sort_key)
        return stem, pngs

    out: dict[str, list[str]] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as ex:
        futs = [ex.submit(_render_one, p) for p in pdfs]
        for fut in as_completed(futs):
            stem, pngs = fut.result()
            out[stem] = pngs
    return out


def crop_systems_from_txt(img_path: str, txt_path: str) -> list[Image.Image]:
    """Crop every detected staff system cleanly from a page PNG using homr's staff boxes."""
    img = Image.open(img_path).convert("RGB")
    gray = np.array(img.convert("L"))
    h, w = gray.shape
    row_ink = (gray < 200).sum(axis=1)

    boxes: list[tuple[int, int]] = []
    if os.path.isfile(txt_path):
        with open(txt_path, "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.strip().split()
                if len(parts) >= 5:
                    cx, cy, bw, bh = map(float, parts[1:5])
                    top = int((cy - bh / 2) * h)
                    bot = int((cy + bh / 2) * h)
                    if bot > top + 12:
                        boxes.append((top, bot))
    boxes.sort(key=lambda b: b[0])

    crops: list[Image.Image] = []
    for row_i, (top, bot) in enumerate(boxes, 1):
        sh = max(36, bot - top)
        if row_i == 1:
            y1 = max(0, top - int(sh * 1.45))
        else:
            prev_bot = boxes[row_i - 2][1]
            lo = min(top - 5, prev_bot + int(sh * 0.45))
            hi = max(lo + 1, top - int(sh * 0.35))
            seg = row_ink[lo:hi]
            cands = np.where(seg == seg.min())[0] + lo if len(seg) else np.array([max(0, top - int(sh * 0.7))])
            y1 = int(cands[len(cands) // 2])

        if row_i == len(boxes):
            y2 = min(h, bot + int(sh * 1.45))
        else:
            next_top = boxes[row_i][0]
            lo = min(next_top - 5, bot + int(sh * 0.45))
            hi = max(lo + 1, next_top - int(sh * 0.35))
            seg = row_ink[lo:hi]
            cands = np.where(seg == seg.min())[0] + lo if len(seg) else np.array([min(h, bot + int(sh * 0.7))])
            y2 = int(cands[len(cands) // 2])

        sub_dark = (gray[y1:y2, :] < 200).astype(np.uint8)
        xs = np.where(sub_dark.sum(axis=0) >= 4)[0]
        x1 = max(0, int(xs[0]) - 20) if len(xs) else 0
        x2 = min(w, int(xs[-1]) + 20) if len(xs) else w
        ys = np.where((gray[y1:y2, x1:x2] < 200).sum(axis=1) >= 3)[0]
        ty1 = max(y1, y1 + int(ys[0]) - 16) if len(ys) else y1
        ty2 = min(y2, y1 + int(ys[-1]) + 16) if len(ys) else y2
        if x2 <= x1 + 100 or ty2 <= ty1 + 30:
            crops.append(Image.new("RGB", (1400, 180), (255, 255, 255)))
            continue
        crop = img.crop((x1, ty1, x2, ty2))
        padded = Image.new("RGB", (crop.width + 28, crop.height + 28), (255, 255, 255))
        padded.paste(crop, (14, 14))
        tw = 1400
        nh = max(60, int(round(padded.height * (tw / padded.width))))
        crops.append(padded.resize((tw, nh), Image.Resampling.LANCZOS))
    return crops


def split_musicxml_by_systems(mxml_path: str) -> list[tuple[ET.Element, dict]]:
    """Split a single-page MusicXML into standalone single-system MusicXML trees + metrics."""
    tree = ET.parse(mxml_path)
    root = tree.getroot()
    part = root.find("part")
    if part is None:
        return []
    measures = part.findall("measure")
    if not measures:
        return []

    sys_groups: list[list[ET.Element]] = []
    cur: list[ET.Element] = []
    for m in measures:
        pr = m.find("print")
        is_new = pr is not None and (pr.attrib.get("new-system") == "yes" or pr.attrib.get("new-page") == "yes")
        if is_new and cur:
            sys_groups.append(cur)
            cur = []
        cur.append(m)
    if cur:
        sys_groups.append(cur)

    running = {"divisions": 12, "fifths": "0", "beats": 4, "beat_type": 4}
    out: list[tuple[ET.Element, dict]] = []

    for grp in sys_groups:
        start_state = dict(running)
        new_root = ET.Element("score-partwise", {"version": "4.0"})
        pl = ET.SubElement(new_root, "part-list")
        sp = ET.SubElement(pl, "score-part", {"id": "P1"})
        ET.SubElement(sp, "part-name").text = ""
        new_part = ET.SubElement(new_root, "part", {"id": "P1"})

        exact_bars = 0
        total_bars = len(grp)
        total_notes = 0
        spurious_clefs = 0
        multi_staves = 0

        for idx, m in enumerate(grp):
            for attr in m.findall("attributes"):
                if attr.findtext("divisions"):
                    try:
                        running["divisions"] = int(attr.findtext("divisions"))
                    except ValueError:
                        pass
                if attr.find("key/fifths") is not None:
                    running["fifths"] = attr.findtext("key/fifths") or "0"
                if attr.find("time/beats") is not None and attr.find("time/beat-type") is not None:
                    try:
                        running["beats"] = int(attr.findtext("time/beats"))
                        running["beat_type"] = int(attr.findtext("time/beat-type"))
                    except ValueError:
                        pass
                if attr.find("staves") is not None:
                    try:
                        if int(attr.findtext("staves") or 1) > 1:
                            multi_staves += 1
                    except ValueError:
                        pass
                for cl in attr.findall("clef"):
                    if f"{cl.findtext('sign')}{cl.findtext('line')}" != "G2":
                        spurious_clefs += 1

            expected_div = running["divisions"] * running["beats"] * (4.0 / running["beat_type"])
            v1_sum = 0
            for n in m.findall("note"):
                if n.find("grace") is not None:
                    continue
                if n.find("rest") is None:
                    total_notes += 1
                if n.find("chord") is None and (n.findtext("voice") or "1") == "1":
                    try:
                        v1_sum += int(n.findtext("duration") or 0)
                    except ValueError:
                        pass
            if abs(v1_sum - expected_div) <= 0.5:
                exact_bars += 1

            mc = copy.deepcopy(m)
            for pr in list(mc.findall("print")):
                mc.remove(pr)
            if idx == 0:
                attr = mc.find("attributes")
                if attr is None:
                    attr = ET.Element("attributes")
                    mc.insert(0, attr)
                if attr.find("divisions") is None:
                    d_el = ET.Element("divisions")
                    d_el.text = str(start_state["divisions"])
                    attr.insert(0, d_el)
                if attr.find("key") is None:
                    k_el = ET.Element("key")
                    ET.SubElement(k_el, "fifths").text = str(start_state["fifths"])
                    attr.append(k_el)
                if attr.find("clef") is None:
                    c_el = ET.Element("clef")
                    ET.SubElement(c_el, "sign").text = "G"
                    ET.SubElement(c_el, "line").text = "2"
                    attr.append(c_el)
            new_part.append(mc)

        out.append((new_root, {
            "totalBars": total_bars,
            "exactBars": exact_bars,
            "mismatchBars": total_bars - exact_bars,
            "totalNotes": total_notes,
            "spuriousClefs": spurious_clefs,
            "multiStaves": multi_staves,
        }))
    return out


def extract_system_measure_ranges(mxml_path: str, expected_systems: int) -> list[list[int]]:
    """Infer measure number ranges per visual system from `<print new-system='yes'/>` / `new-page`."""
    tree = ET.parse(mxml_path)
    root = tree.getroot()
    systems: list[list[int]] = []
    cur: list[int] = []
    for m in root.findall(".//measure"):
        try:
            num = int(m.attrib["number"])
        except (KeyError, ValueError):
            continue
        pr = m.find("print")
        is_new = pr is not None and (pr.attrib.get("new-system") == "yes" or pr.attrib.get("new-page") == "yes")
        if is_new and cur:
            systems.append(cur)
            cur = []
        cur.append(num)
    if cur:
        systems.append(cur)

    while len(systems) < expected_systems and systems:
        longest_idx = max(range(len(systems)), key=lambda i: len(systems[i]))
        seg = systems[longest_idx]
        if len(seg) < 2:
            break
        mid = len(seg) // 2
        systems[longest_idx : longest_idx + 1] = [seg[:mid], seg[mid:]]
    return systems


def main() -> None:
    parser = argparse.ArgumentParser(description="Colab T4 Archive Digitization & Flywheel Worker")
    parser.add_argument("--homr-root", default="/content/homr")
    parser.add_argument("--pdfs-dir", default="/content/batch_pdfs")
    parser.add_argument("--manifest", default="/content/batch_manifest.json")
    parser.add_argument("--weights-dir", default="/content/mula_weights")
    parser.add_argument("--tools-dir", default="/content/batch_tools")
    parser.add_argument("--work-root", default="/content", help="Working scratch root directory")
    parser.add_argument("--second-weights", default="stock")
    parser.add_argument("--out-zip", default="/content/archive_batch_out.zip")
    parser.add_argument("--max-gold-staves", type=int, default=1200)
    parser.add_argument("--max-hard-staves", type=int, default=250)
    args = parser.parse_args()

    t0 = time.time()
    work_root = os.path.abspath(args.work_root)
    os.makedirs(work_root, exist_ok=True)
    if args.homr_root and os.path.isdir(args.homr_root):
        os.chdir(args.homr_root)
        sys.path.insert(0, args.homr_root)
    sys.path.insert(0, os.path.abspath(args.tools_dir))

    import archive_quality as aq
    from dombra_bowing import inject_bowing_into_full_score
    from dombra_postprocess import postprocess_musicxml
    from dombra_tab import tab_musicxml_file
    from scan_restorer import restore_image_file

    # Optional token roundtrip validator for Flywheel gold staves
    token_validator = None
    try:
        from homr.circle_of_fifths import strip_naturals
        from homr.transformer.configs import default_config
        from training.omr_datasets.music_xml_parser import (
            music_xml_file_to_tokens,
            normalize_barlines_and_repeats,
        )
        from training.transformer.training_vocabulary import (
            max_ledger_lines,
            read_tokens,
            to_decoder_branches,
            token_lines_to_str,
        )

        def _validate_tokens(xml_path: str, tmp_tok: str) -> bool:
            parts = music_xml_file_to_tokens(xml_path)
            if not parts or not parts[0]:
                return False
            syms = strip_naturals(normalize_barlines_and_repeats(parts[0]))
            with open(tmp_tok, "w", encoding="utf-8") as tf:
                tf.write(token_lines_to_str(syms))
            parsed = read_tokens(tmp_tok)
            if len(parsed) > default_config.max_seq_len - 2 or max_ledger_lines(parsed) > 4:
                return False
            to_decoder_branches(parsed)
            return True

        token_validator = _validate_tokens
    except Exception as e:
        print(f"[digitize] Token validator unavailable (will still harvest structural gold): {e}", flush=True)

    try:
        import music21
    except Exception:
        music21 = None
        print("[digitize] music21 unavailable; MIDI export will be skipped", flush=True)

    with open(args.manifest, "r", encoding="utf-8") as f:
        batch_items: list[dict] = json.load(f)

    pages_dir = os.path.join(work_root, "digitize_pages")
    work_dir = os.path.join(work_root, "digitize_work")
    out_root = os.path.join(work_root, "archive_batch_out")
    for d in (pages_dir, work_dir, out_root):
        shutil.rmtree(d, ignore_errors=True)
        os.makedirs(d, exist_ok=True)

    # Step 1: Parallel 300 DPI PDF rendering
    t_ren = time.time()
    kui_pages = render_pdfs_parallel(args.pdfs_dir, pages_dir, workers=4)
    all_pages = sorted(glob.glob(os.path.join(pages_dir, "*.png")))
    print(
        f"[digitize] Rendered {len(all_pages)} pages from {len(batch_items)} PDFs in {time.time() - t_ren:.1f}s",
        flush=True,
    )

    # Step 2: Adaptive Stage-0 scan restoration (only faded/broken scans are touched)
    restored_count = 0
    for orig_p in all_pages:
        work_p = os.path.join(work_dir, os.path.basename(orig_p))
        try:
            st = restore_image_file(orig_p, work_p, force=False)
            if st.triggered:
                restored_count += 1
        except Exception:
            shutil.copy2(orig_p, work_p)
    print(f"[digitize] Stage-0 adaptive restorer healed {restored_count}/{len(all_pages)} pages", flush=True)

    # Step 3: Warm single-pass OMR inference (`mula v0.3.0` + `--staff-tta` + second reader)
    run_custom = os.path.join(args.tools_dir, "run_homr_custom.py")
    unc_path = os.path.join(work_root, "batch_uncertainty.json")
    cmd = [
        sys.executable, run_custom,
        "--weights-dir", args.weights_dir,
        "--constrained-decoding", "--dombra-mode",
        "--meter-tuplets", "--staff-repair", "--heal-lines", "--staff-tta",
        "--uncertainty-json", unc_path,
        "--write-staff-positions", "--no-title",
    ]
    if args.second_weights and args.second_weights.lower() != "none":
        cmd.extend(["--second-weights", args.second_weights])
    cmd.append(work_dir)

    print(f"[digitize] Running mula v0.3.0 full OMR pass on {len(all_pages)} pages...", flush=True)
    t_omr = time.time()
    done_pages = 0
    err_pages = 0
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    tail: list[str] = []
    assert p.stdout is not None
    for line in p.stdout:
        s = line.strip()
        if s:
            tail.append(s)
            if len(tail) > 30:
                tail.pop(0)
        if s.startswith("Finished ") and s.endswith(".png"):
            done_pages += 1
            if done_pages <= 5 or done_pages % 5 == 0 or done_pages == len(all_pages):
                elapsed = time.time() - t_omr
                rate = done_pages / max(1.0, elapsed)
                eta = (len(all_pages) - done_pages) / max(1e-3, rate)
                print(
                    f"[digitize:omr] {done_pages}/{len(all_pages)} pages ({elapsed:.0f}s elapsed, ~{eta:.0f}s left)",
                    flush=True,
                )
        elif s.startswith("An error occurred while processing"):
            err_pages += 1
    rc = p.wait()
    if rc != 0:
        print(f"[digitize:omr] exited rc={rc}, tail:\n" + "\n".join(tail[-12:]), flush=True)
    print(
        f"[digitize] OMR pass finished: {done_pages} ok, {err_pages} errors in {time.time() - t_omr:.1f}s",
        flush=True,
    )

    # Step 4: Assemble every kui (MusicXML + Bowing + Viterbi Tab + MIDI + Grade + Flywheel)
    kuis_out_dir = os.path.join(out_root, "kuis")
    fw_gold_img_dir = os.path.join(out_root, "flywheel", "gold_staves", "images")
    fw_gold_xml_dir = os.path.join(out_root, "flywheel", "gold_staves", "musicxml")
    fw_hard_img_dir = os.path.join(out_root, "flywheel", "hard_staves", "images")
    tok_tmp_dir = os.path.join(out_root, "_tok_tmp")
    for d in (kuis_out_dir, fw_gold_img_dir, fw_gold_xml_dir, fw_hard_img_dir, tok_tmp_dir):
        os.makedirs(d, exist_ok=True)

    records: list[dict] = []
    gold_stave_records: list[dict] = []
    hard_stave_candidates: list[dict] = []
    hard_crop_pending: dict[str, Image.Image] = {}

    for idx_k, item in enumerate(batch_items, 1):
        kid = int(item["id"])
        stem = f"k{kid:04d}"
        slug = item.get("slug") or aq.slugify_kui(kid, item.get("title", ""))
        title = str(item.get("title") or "")
        composer = str(item.get("composer") or "")
        book = str(item.get("book") or "")
        allow_harvest = bool(item.get("allowTrainingHarvest", False)) and not aq.is_locked_test_title(title)

        orig_pages = kui_pages.get(stem, [])
        page_pairs: list[tuple[str, str, str]] = []
        for op in orig_pages:
            base = os.path.splitext(os.path.basename(op))[0]
            wp_xml = os.path.join(work_dir, base + ".musicxml")
            wp_txt = os.path.join(work_dir, base + ".txt")
            if os.path.isfile(wp_xml):
                page_pairs.append((op, wp_xml, wp_txt))

        kdir = os.path.join(kuis_out_dir, slug)
        os.makedirs(kdir, exist_ok=True)

        if not page_pairs:
            rec = {
                "id": kid,
                "slug": slug,
                "title": title,
                "composer": composer,
                "book": book,
                "pages": len(orig_pages),
                "pagesTranscribed": 0,
                "tier": "failed",
                "error": "no_musicxml_produced",
            }
            with open(os.path.join(kdir, "meta.json"), "w", encoding="utf-8") as mf:
                json.dump(rec, mf, ensure_ascii=False, indent=2)
            records.append(rec)
            continue

        raw_mxml = os.path.join(kdir, f"{slug}_raw.musicxml")
        final_mxml = os.path.join(kdir, f"{slug}.musicxml")
        tab_mxml = os.path.join(kdir, f"{slug}_tab.musicxml")
        tab_txt = os.path.join(kdir, f"{slug}_tab.txt")
        mid_path = os.path.join(kdir, f"{slug}.mid")

        try:
            aq.merge_pages_musicxml(
                [p[1] for p in page_pairs],
                raw_mxml,
                title=title,
                composer=composer,
            )
            postprocess_musicxml(raw_mxml, final_mxml, title=title, composer=composer)
            if os.path.isfile(raw_mxml):
                os.remove(raw_mxml)
        except Exception as e:
            rec = {
                "id": kid,
                "slug": slug,
                "title": title,
                "composer": composer,
                "book": book,
                "pages": len(orig_pages),
                "pagesTranscribed": len(page_pairs),
                "tier": "failed",
                "error": f"merge_or_postprocess: {e}",
            }
            with open(os.path.join(kdir, "meta.json"), "w", encoding="utf-8") as mf:
                json.dump(rec, mf, ensure_ascii=False, indent=2)
            records.append(rec)
            continue

        # Crop original system images for Stage-4 bowing AND Flywheel harvesting
        with tempfile.TemporaryDirectory(prefix=f"sys_{stem}_") as sys_tmp:
            all_crop_paths: list[str] = []
            page_crops_map: list[tuple[str, str, list[Image.Image]]] = []
            sys_counter = 0
            for op, wp_xml, wp_txt in page_pairs:
                crops = crop_systems_from_txt(op, wp_txt)
                page_crops_map.append((op, wp_xml, crops))
                for im in crops:
                    sys_counter += 1
                    cp = os.path.join(sys_tmp, f"sys_{sys_counter:02d}.png")
                    im.save(cp)
                    all_crop_paths.append(cp)

            # Stage-4: v0.2.0 topological П/V bowing mark injection
            bow_res = {"detectedTotal": 0, "injectedTotal": 0, "downBowCount": 0, "upBowCount": 0}
            try:
                sys_ranges = extract_system_measure_ranges(final_mxml, len(all_crop_paths))
                sys_entries = list(zip(all_crop_paths, sys_ranges))
                if sys_entries:
                    bow_res = inject_bowing_into_full_score(final_mxml, final_mxml, sys_entries)
            except Exception as e:
                print(f"[digitize] bowing skipped for {slug}: {e}", flush=True)

            # Flywheel single-system harvest (strictly leak-free kuis only!)
            if allow_harvest:
                for op, wp_xml, crops in page_crops_map:
                    pp_page = os.path.join(sys_tmp, os.path.basename(wp_xml) + ".pp.musicxml")
                    try:
                        postprocess_musicxml(wp_xml, pp_page)
                        sys_items = split_musicxml_by_systems(pp_page)
                    except Exception:
                        continue
                    if not crops or len(crops) != len(sys_items):
                        continue
                    page_stem = os.path.splitext(os.path.basename(op))[0]
                    for s_idx, (crop_im, (sys_root, sm)) in enumerate(zip(crops, sys_items), 1):
                        if (
                            sm["spuriousClefs"] > 0
                            or sm["multiStaves"] > 0
                            or sm["totalBars"] < 2
                            or sm["totalBars"] > 7
                            or sm["totalNotes"] < 12
                        ):
                            continue
                        cg = np.array(crop_im.convert("L"))
                        ch_px, cw_px = cg.shape[:2]
                        gutter_cols = int(np.sum((cg < 100).mean(axis=0) > 0.65))
                        aspect = cw_px / float(max(1, ch_px))
                        if gutter_cols >= 12 or aspect < 3.5 or aspect > 16.0:
                            continue

                        sid = f"arch_{page_stem}_s{s_idx:02d}"
                        if sm["mismatchBars"] == 0 and len(gold_stave_records) < args.max_gold_staves:
                            xml_dst = os.path.join(fw_gold_xml_dir, f"{sid}.musicxml")
                            ET.ElementTree(sys_root).write(xml_dst, encoding="utf-8", xml_declaration=True)
                            ok_tok = True
                            if token_validator is not None:
                                try:
                                    ok_tok = token_validator(xml_dst, os.path.join(tok_tmp_dir, f"{sid}.tokens"))
                                except Exception:
                                    ok_tok = False
                            if ok_tok:
                                img_dst = os.path.join(fw_gold_img_dir, f"{sid}.png")
                                crop_im.save(img_dst, optimize=True)
                                gold_stave_records.append({
                                    "sampleId": sid,
                                    "source": "archive_digitize_v030",
                                    "kuiId": kid,
                                    "book": book,
                                    "page": page_stem,
                                    "bars": sm["totalBars"],
                                    "notes": sm["totalNotes"],
                                    "imageRelPath": f"images/{sid}.png",
                                    "musicxmlRelPath": f"musicxml/{sid}.musicxml",
                                })
                            else:
                                if os.path.exists(xml_dst):
                                    os.remove(xml_dst)
                        elif 1 <= sm["mismatchBars"] <= 3:
                            cand = {
                                "sampleId": sid,
                                "kuiId": kid,
                                "title": title,
                                "book": book,
                                "page": page_stem,
                                "system": s_idx,
                                "totalBars": sm["totalBars"],
                                "exactBars": sm["exactBars"],
                                "mismatchBars": sm["mismatchBars"],
                                "notes": sm["totalNotes"],
                            }
                            hard_stave_candidates.append(cand)
                            if len(hard_crop_pending) < args.max_hard_staves * 2:
                                hard_crop_pending[sid] = crop_im.copy()

        # Stage-5: v0.2.0 Viterbi DP ergonomic dombra tablature
        tuning_str = "unknown"
        unplayable_cnt = 0
        try:
            tres = tab_musicxml_file(final_mxml, tab_mxml, tuning="auto", text_out=tab_txt)
            tuning_str = str(tres.tuning)
            unplayable_cnt = len(tres.unplayable)
        except Exception as e:
            print(f"[digitize] tab skipped for {slug}: {e}", flush=True)

        # Stage-6: Playable MIDI export
        midi_ok = False
        if music21 is not None:
            try:
                sc = music21.converter.parse(final_mxml)
                sc.write("midi", fp=mid_path)
                midi_ok = os.path.isfile(mid_path) and os.path.getsize(mid_path) > 0
            except Exception:
                midi_ok = False

        # Stage-7: Deterministic bar-level quality grading
        grade = aq.grade_musicxml_score(final_mxml)
        rec = {
            "id": kid,
            "slug": slug,
            "title": title,
            "composer": composer,
            "book": book,
            "pages": len(orig_pages),
            "pagesTranscribed": len(page_pairs),
            "allowTrainingHarvest": allow_harvest,
            "tuning": tuning_str,
            "unplayableTabNotes": unplayable_cnt,
            "midiExported": midi_ok,
            "bowingDetected": int(bow_res.get("detectedTotal", 0)),
            "bowingInjected": int(bow_res.get("injectedTotal", 0)),
            **grade.to_dict(),
        }
        with open(os.path.join(kdir, "meta.json"), "w", encoding="utf-8") as mf:
            json.dump(rec, mf, ensure_ascii=False, indent=2)
        records.append(rec)

        if idx_k % 25 == 0 or idx_k == len(batch_items):
            print(
                f"[digitize:assemble] {idx_k}/{len(batch_items)} kuis assembled | "
                f"gold_staves={len(gold_stave_records)} | hard_staves={len(hard_stave_candidates)}",
                flush=True,
            )

    # Save top hard staves crops (ranked by fixable mismatch count & note density)
    hard_stave_candidates.sort(key=lambda x: (x["mismatchBars"], x["notes"]), reverse=True)
    saved_hard = []
    for hc in hard_stave_candidates[: args.max_hard_staves]:
        sid = hc["sampleId"]
        im = hard_crop_pending.get(sid)
        if im is not None:
            im.save(os.path.join(fw_hard_img_dir, f"{sid}.png"), optimize=True)
            hc = dict(hc, imageRelPath=f"images/{sid}.png")
        saved_hard.append(hc)

    with open(os.path.join(out_root, "flywheel", "gold_staves", "manifest.jsonl"), "w", encoding="utf-8") as gf:
        for r in gold_stave_records:
            gf.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_root, "flywheel", "hard_staves_queue.json"), "w", encoding="utf-8") as hf:
        json.dump(
            {"totalFlagged": len(hard_stave_candidates), "savedTop": saved_hard},
            hf,
            ensure_ascii=False,
            indent=2,
        )

    shutil.rmtree(tok_tmp_dir, ignore_errors=True)
    cat = aq.build_archive_catalog(records, model_version="v0.3.0")
    batch_stats = {
        "durationSec": round(time.time() - t0, 1),
        "pagesRendered": len(all_pages),
        "pagesRestored": restored_count,
        "pagesOmrOk": done_pages,
        "pagesOmrErr": err_pages,
        "flywheelGoldStaves": len(gold_stave_records),
        "flywheelHardStavesTotal": len(hard_stave_candidates),
        "flywheelHardStavesSaved": len(saved_hard),
        **cat["summary"],
    }
    with open(os.path.join(out_root, "batch_records.json"), "w", encoding="utf-8") as rf:
        json.dump(records, rf, ensure_ascii=False, indent=2)
    with open(os.path.join(out_root, "batch_stats.json"), "w", encoding="utf-8") as sf:
        json.dump(batch_stats, sf, ensure_ascii=False, indent=2)

    with zipfile.ZipFile(args.out_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for rd, _, files in os.walk(out_root):
            for fn in sorted(files):
                fp = os.path.join(rd, fn)
                zf.write(fp, os.path.relpath(fp, out_root))

    print("\n=== ARCHIVE BATCH DIGITIZATION COMPLETE ===", flush=True)
    print(json.dumps(batch_stats, ensure_ascii=False, indent=2), flush=True)
    print(f"ZIP READY: {args.out_zip} ({os.path.getsize(args.out_zip) / (1024 * 1024):.1f} MB)", flush=True)


if __name__ == "__main__":
    main()

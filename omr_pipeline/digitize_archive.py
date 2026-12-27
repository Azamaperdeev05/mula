#!/usr/bin/env python3
"""
Resumable Batch Archive Digitizer for `Azamaperdeev05/qazaq-kuileri` (3,259 Kazakh dombra kuis).

Runs the full `mula v0.3.0` + `v0.2.0` pipeline on Google Colab T4 GPU:
  - Resumable: reads `archive_digitized/catalog.json` and skips already-digitized kuis.
  - Fair coverage: round-robins across all 95 books (or filters with `--book`).
  - Produces per-kui MusicXML (with `П`/`V` bowing), Viterbi DP dombra tablature
    (`_tab.musicxml` + `_tab.txt`), playable MIDI, and bar-level quality tier (`gold`/`silver`/`review`).
  - Self-Improving Flywheel: simultaneously harvests leak-free 100%-valid real staves and
    ranked broken-meter hard staves into `archive_digitized/flywheel/` for `mula v0.4.0`.
  - Zero Idle Burn: always stops the Colab T4 VM in `finally:` and prints `colab sessions`.

Examples:
  # Preview Batch 1 selection without starting Colab
  python3 omr_pipeline/digitize_archive.py --batch-size 200 --max-pages 450 --dry-run

  # Run Batch 1 on Colab T4 (~20-25 min)
  python3 omr_pipeline/digitize_archive.py --batch-size 200 --max-pages 450 --session mula-archive-b1

  # Digitize one specific collection completely
  python3 omr_pipeline/digitize_archive.py --book "Құрманғазы" --session mula-kurmangazy
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIPE_DIR = os.path.dirname(os.path.abspath(__file__))
TRAIN_DIR = os.path.join(REPO_ROOT, "omr_training")

sys.path.insert(0, PIPE_DIR)
sys.path.insert(0, TRAIN_DIR)

import archive_quality as aq  # noqa: E402
import fetch_from_repo as ffr  # noqa: E402
from colab_utils import colab_upload_robust, run_detached_and_monitor  # noqa: E402
from homr_pin import HOMR_CPU_SPEC, HOMR_CUDA_SPEC, HOMR_GIT_TAG, HOMR_GIT_URL  # noqa: E402


def load_excluded_training_ids() -> set[int]:
    """Load all exam / locked test kui IDs that must NEVER enter Flywheel training harvests."""
    excl: set[int] = set()
    try:
        from synthetic_v15 import exam_page_ids

        for pid in exam_page_ids():
            m = re.search(r"(\d+)", str(pid))
            if m:
                excl.add(int(m.group(1)))
    except Exception:
        pass
    q18 = os.path.join(REPO_ROOT, "omr_review_app", "check_v18", "queue.json")
    if os.path.isfile(q18):
        try:
            with open(q18, "r", encoding="utf-8") as f:
                for it in json.load(f):
                    if it.get("role") == "exam":
                        m = re.search(r"k(\d+)", str(it.get("id", "")))
                        if m:
                            excl.add(int(m.group(1)))
        except Exception:
            pass
    return excl


def load_existing_records(out_dir: str) -> dict[int, dict]:
    cat_path = os.path.join(out_dir, "catalog.json")
    if not os.path.isfile(cat_path):
        return {}
    try:
        with open(cat_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {int(r["id"]): r for r in data.get("kuis", []) if "id" in r}
    except Exception:
        return {}


def discover_cached_pdf_ids() -> set[int]:
    ids: set[int] = set()
    if os.path.isdir(ffr.PDFS_DIR):
        for fn in os.listdir(ffr.PDFS_DIR):
            if fn.endswith(".pdf") and fn[:4].isdigit():
                p = os.path.join(ffr.PDFS_DIR, fn)
                if os.path.getsize(p) > 1000:
                    ids.add(int(fn[:4]))
    return ids


def merge_batch_into_archive(raw_dir: str, out_dir: str, excluded_training_ids: set[int]) -> dict:
    """Idempotently merge a downloaded Colab batch directory into `archive_digitized/`."""
    os.makedirs(out_dir, exist_ok=True)
    kuis_dst = os.path.join(out_dir, "kuis")
    os.makedirs(kuis_dst, exist_ok=True)

    # 1. Copy per-kui output folders
    raw_kuis = os.path.join(raw_dir, "kuis")
    if os.path.isdir(raw_kuis):
        for slug in sorted(os.listdir(raw_kuis)):
            src = os.path.join(raw_kuis, slug)
            dst = os.path.join(kuis_dst, slug)
            if os.path.isdir(src):
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)

    # 2. Merge catalog records
    existing = load_existing_records(out_dir)
    batch_rec_path = os.path.join(raw_dir, "batch_records.json")
    batch_records: list[dict] = []
    if os.path.isfile(batch_rec_path):
        with open(batch_rec_path, "r", encoding="utf-8") as f:
            batch_records = json.load(f)
    for rec in batch_records:
        existing[int(rec["id"])] = rec

    catalog = aq.build_archive_catalog(list(existing.values()), model_version="v0.3.0")
    with open(os.path.join(out_dir, "catalog.json"), "w", encoding="utf-8") as f:
        json.dump(catalog, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write(aq.render_archive_html(catalog))

    # 3. Merge Flywheel gold staves & hard staves
    fw_dst = os.path.join(out_dir, "flywheel")
    fw_gold_dst = os.path.join(fw_dst, "gold_staves")
    fw_hard_dst = os.path.join(fw_dst, "hard_staves")
    os.makedirs(os.path.join(fw_gold_dst, "images"), exist_ok=True)
    os.makedirs(os.path.join(fw_gold_dst, "musicxml"), exist_ok=True)
    os.makedirs(os.path.join(fw_hard_dst, "images"), exist_ok=True)

    gold_by_id: dict[str, dict] = {}
    gold_manifest = os.path.join(fw_gold_dst, "manifest.jsonl")
    if os.path.isfile(gold_manifest):
        with open(gold_manifest, "r", encoding="utf-8") as gf:
            for line in gf:
                if line.strip():
                    rec = json.loads(line)
                    gold_by_id[rec["sampleId"]] = rec

    raw_gold = os.path.join(raw_dir, "flywheel", "gold_staves")
    raw_gold_manifest = os.path.join(raw_gold, "manifest.jsonl")
    if os.path.isfile(raw_gold_manifest):
        with open(raw_gold_manifest, "r", encoding="utf-8") as gf:
            for line in gf:
                if not line.strip():
                    continue
                rec = json.loads(line)
                kid = int(rec.get("kuiId") or 0)
                if kid in excluded_training_ids:
                    continue
                sid = rec["sampleId"]
                img_s = os.path.join(raw_gold, rec["imageRelPath"])
                xml_s = os.path.join(raw_gold, rec["musicxmlRelPath"])
                if os.path.isfile(img_s) and os.path.isfile(xml_s):
                    shutil.copy2(img_s, os.path.join(fw_gold_dst, rec["imageRelPath"]))
                    shutil.copy2(xml_s, os.path.join(fw_gold_dst, rec["musicxmlRelPath"]))
                    gold_by_id[sid] = rec

    with open(gold_manifest, "w", encoding="utf-8") as gf:
        for sid in sorted(gold_by_id):
            gf.write(json.dumps(gold_by_id[sid], ensure_ascii=False) + "\n")

    hard_by_id: dict[str, dict] = {}
    hard_q_path = os.path.join(fw_dst, "hard_staves_queue.json")
    if os.path.isfile(hard_q_path):
        try:
            with open(hard_q_path, "r", encoding="utf-8") as hf:
                for it in json.load(hf).get("savedTop", []):
                    hard_by_id[it["sampleId"]] = it
        except Exception:
            pass
    raw_hard_q = os.path.join(raw_dir, "flywheel", "hard_staves_queue.json")
    raw_hard_imgs = os.path.join(raw_dir, "flywheel", "hard_staves", "images")
    if os.path.isfile(raw_hard_q):
        with open(raw_hard_q, "r", encoding="utf-8") as hf:
            for it in json.load(hf).get("savedTop", []):
                if int(it.get("kuiId") or 0) in excluded_training_ids:
                    continue
                sid = it["sampleId"]
                img_s = os.path.join(raw_hard_imgs, f"{sid}.png")
                if os.path.isfile(img_s):
                    shutil.copy2(img_s, os.path.join(fw_hard_dst, "images", f"{sid}.png"))
                hard_by_id[sid] = it
    hard_list = sorted(hard_by_id.values(), key=lambda x: (x.get("mismatchBars", 0), x.get("notes", 0)), reverse=True)
    with open(hard_q_path, "w", encoding="utf-8") as hf:
        json.dump({"totalSaved": len(hard_list), "savedTop": hard_list}, hf, ensure_ascii=False, indent=2)

    # 4. Aggregate Flywheel summary (kui-level + stave-level)
    fw_queues = aq.build_flywheel_queues(list(existing.values()), excluded_training_ids=excluded_training_ids)
    fw_summary = {
        "updatedAt": catalog["updatedAt"],
        "goldKuisCount": len(fw_queues["goldKuiIds"]),
        "grpoHardKuisCount": len(fw_queues["grpoHardKuis"]),
        "harvestedGoldStaves": len(gold_by_id),
        "harvestedHardStaves": len(hard_list),
        "excludedLockedOrExamKuis": len(fw_queues["excludedCountIds"]),
        **fw_queues,
    }
    with open(os.path.join(fw_dst, "flywheel_summary.json"), "w", encoding="utf-8") as fsf:
        json.dump(fw_summary, fsf, ensure_ascii=False, indent=2)

    return {"catalog": catalog["summary"], "flywheel": {
        "goldKuisCount": fw_summary["goldKuisCount"],
        "grpoHardKuisCount": fw_summary["grpoHardKuisCount"],
        "harvestedGoldStaves": fw_summary["harvestedGoldStaves"],
        "harvestedHardStaves": fw_summary["harvestedHardStaves"],
    }}


def main() -> None:
    ap = argparse.ArgumentParser(description="Resumable Colab T4 batch digitizer for 3,259 Kazakh dombra kuis")
    ap.add_argument("--batch-size", type=int, default=200, help="Max kuis in this batch (default: 200)")
    ap.add_argument("--max-pages", type=int, default=450, help="Max total PDF pages in this batch (default: 450)")
    ap.add_argument("--max-pages-per-kui", type=int, default=5, help="Max pages per individual kui (default: 5)")
    ap.add_argument("--book", action="append", default=None, help="Filter to specific book name(s), repeatable")
    ap.add_argument("--include-all", action="store_true", help="Include non-dombra pieces (kobyz, choir, etc.)")
    ap.add_argument("--no-prefer-cached", action="store_true", help="Do not prioritize locally cached PDFs inside each book")
    ap.add_argument("--retry-failed", action="store_true", help="Retry previously failed kui IDs")
    ap.add_argument("--weights-dir", default=os.path.join(REPO_ROOT, "models", "mula"))
    ap.add_argument("--second-weights", default="stock", help="Second reader for broken bars ('stock', path, or 'none')")
    ap.add_argument("--out-dir", default=os.path.join(REPO_ROOT, "archive_digitized"))
    ap.add_argument("--backend", choices=["colab", "local"], default="colab", help="Run on Colab T4 GPU or local CPU/CoreML")
    ap.add_argument("--local-workers", type=int, default=1, help="Parallel local shard processes when --backend local (e.g. 3 on Apple Silicon)")
    ap.add_argument("--session", default="mula-archive-b1")
    ap.add_argument("--reuse-session", action="store_true")
    ap.add_argument("--keep-colab", action="store_true")
    ap.add_argument("--exec-timeout", type=int, default=5400)
    ap.add_argument("--workers", type=int, default=6, help="Parallel PDF download threads")
    ap.add_argument("--dry-run", action="store_true", help="Print selected batch and exit without running Colab")
    args = ap.parse_args()

    cat_src = ffr.ensure_catalog(refresh=False)
    items = cat_src["items"]
    existing = load_existing_records(args.out_dir)
    done_ids = {
        kid for kid, rec in existing.items()
        if not (args.retry_failed and rec.get("tier") == "failed")
    }
    cached_ids = discover_cached_pdf_ids()
    excluded_training_ids = load_excluded_training_ids()

    picks = aq.select_batch_kuis(
        items,
        done_ids=done_ids,
        batch_size=args.batch_size,
        max_pages_total=args.max_pages,
        max_pages_per_kui=args.max_pages_per_kui,
        books=args.book,
        exclude_non_dombra=not args.include_all,
        prefer_cached_ids=None if args.no_prefer_cached else cached_ids,
    )
    if not picks:
        print("[archive] No remaining eligible kuis matched the filters — archive batch complete!")
        return

    n_books = len({x["c"] for x in picks})
    n_pages = sum(int(x.get("p") or 1) for x in picks)
    n_cached = sum(1 for x in picks if int(x["id"]) in cached_ids)
    n_harvest = sum(
        1 for x in picks
        if int(x["id"]) not in excluded_training_ids and not aq.is_locked_test_title(x.get("t", ""))
    )
    print(
        f"[archive] Batch plan: {len(picks)} kuis | {n_books} books | {n_pages} pages | "
        f"already cached={n_cached}/{len(picks)} | leak-free harvest eligible={n_harvest}/{len(picks)} | "
        f"previously done={len(done_ids)}",
        flush=True,
    )
    if args.dry_run:
        for it in picks[:15]:
            tag = "cached" if int(it["id"]) in cached_ids else "fetch"
            print(f"  id={it['id']:4d} ({it['p']}p, {tag}) | {it['c']} — {it['t']} ({it['a']})")
        if len(picks) > 15:
            print(f"  ... and {len(picks) - 15} more kuis")
        return

    # Ensure all selected PDFs exist in repo_cache/pdfs
    missing_ids = [str(it["id"]) for it in picks if int(it["id"]) not in cached_ids]
    if missing_ids:
        print(f"[archive] Downloading {len(missing_ids)} missing PDFs from {ffr.REPO}...", flush=True)
        subprocess.run(
            [sys.executable, os.path.join(PIPE_DIR, "fetch_from_repo.py"),
             "--workers", str(args.workers), "--skip-failed", "--ids", *missing_ids],
            check=True,
        )

    weights_dir = os.path.abspath(args.weights_dir)
    onnx_files = sorted(glob.glob(os.path.join(weights_dir, "*.onnx")))
    if len(onnx_files) < 2:
        raise SystemExit(f"Expected encoder & decoder ONNX files in {weights_dir}")

    ready_picks: list[tuple[dict, str]] = []
    for it in picks:
        matches = sorted(glob.glob(os.path.join(ffr.PDFS_DIR, f"{int(it['id']):04d}_*.pdf")))
        if matches and os.path.getsize(matches[0]) > 1000:
            ready_picks.append((it, matches[0]))
    if not ready_picks:
        raise SystemExit("No PDFs could be prepared for upload.")

    target_label = "local" if args.backend == "local" else "Colab T4"
    print(
        f"[archive] Ready to digitize {len(ready_picks)}/{len(picks)} PDFs "
        f"({sum(int(it.get('p') or 1) for it, _ in ready_picks)} pages) on {target_label}...",
        flush=True,
    )

    with tempfile.TemporaryDirectory(prefix="mula_archive_") as tmp:
        pdfs_zip = os.path.join(tmp, "batch_pdfs.zip")
        manifest_items: list[dict] = []
        with zipfile.ZipFile(pdfs_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for it, pdf_p in ready_picks:
                kid = int(it["id"])
                zf.write(pdf_p, f"k{kid:04d}.pdf")
                allow_h = (kid not in excluded_training_ids) and not aq.is_locked_test_title(it.get("t", ""))
                manifest_items.append({
                    "id": kid,
                    "slug": aq.slugify_kui(kid, it.get("t", "")),
                    "title": it.get("t", ""),
                    "composer": it.get("a", ""),
                    "book": it.get("c", ""),
                    "pages": int(it.get("p") or 1),
                    "allowTrainingHarvest": allow_h,
                })
        manifest_local = os.path.join(tmp, "batch_manifest.json")
        with open(manifest_local, "w", encoding="utf-8") as mf:
            json.dump(manifest_items, mf, ensure_ascii=False, indent=2)

        tools_zip = os.path.join(tmp, "batch_tools.zip")
        tool_files = [
            (os.path.join(PIPE_DIR, "archive_quality.py"), "archive_quality.py"),
            (os.path.join(PIPE_DIR, "dombra_postprocess.py"), "dombra_postprocess.py"),
            (os.path.join(PIPE_DIR, "dombra_bowing.py"), "dombra_bowing.py"),
            (os.path.join(PIPE_DIR, "dombra_tab.py"), "dombra_tab.py"),
            (os.path.join(PIPE_DIR, "scan_restorer.py"), "scan_restorer.py"),
            (os.path.join(TRAIN_DIR, "run_homr_custom.py"), "run_homr_custom.py"),
            (os.path.join(TRAIN_DIR, "homr_fixes.py"), "homr_fixes.py"),
            (os.path.join(TRAIN_DIR, "staff_finder.py"), "staff_finder.py"),
        ]
        with zipfile.ZipFile(tools_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for src, arc in tool_files:
                zf.write(src, arc)

        weights_zip = os.path.join(tmp, "mula_weights.zip")
        with zipfile.ZipFile(weights_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for fp in onnx_files:
                zf.write(fp, os.path.basename(fp))

        print(
            f"[archive] Packed: pdfs={os.path.getsize(pdfs_zip)/(1024*1024):.1f} MB, "
            f"weights={os.path.getsize(weights_zip)/(1024*1024):.1f} MB",
            flush=True,
        )

        if args.backend == "local":
            from concurrent.futures import ThreadPoolExecutor, as_completed

            local_tools = os.path.join(tmp, "batch_tools")
            os.makedirs(local_tools, exist_ok=True)
            with zipfile.ZipFile(tools_zip) as zf:
                zf.extractall(local_tools)
            local_second = args.second_weights
            if local_second == "stock":
                homr_617_dir = os.path.join(REPO_ROOT, "models", "homr_617")
                if os.path.isdir(homr_617_dir):
                    local_second = homr_617_dir
            homr_src = os.path.join(TRAIN_DIR, "_homr_src")
            n_shards = max(1, min(int(args.local_workers), len(ready_picks)))

            # Balance shards by page count (greedy LPT)
            shards: list[list[tuple[dict, str, dict]]] = [[] for _ in range(n_shards)]
            shard_pages = [0] * n_shards
            paired = sorted(
                [(it, pdf_p, m_it) for (it, pdf_p), m_it in zip(ready_picks, manifest_items)],
                key=lambda x: int(x[0].get("p") or 1),
                reverse=True,
            )
            for tup in paired:
                bi = min(range(n_shards), key=lambda i: shard_pages[i])
                shards[bi].append(tup)
                shard_pages[bi] += int(tup[0].get("p") or 1)

            def _run_local_shard(shard_idx: int, shard_rows: list[tuple[dict, str, dict]]) -> str:
                s_dir = os.path.join(tmp, f"shard_{shard_idx}")
                s_pdfs = os.path.join(s_dir, "pdfs")
                s_work = os.path.join(s_dir, "work")
                os.makedirs(s_pdfs, exist_ok=True)
                for it_s, pdf_s, _ in shard_rows:
                    shutil.copy2(pdf_s, os.path.join(s_pdfs, f"k{int(it_s['id']):04d}.pdf"))
                s_manifest = os.path.join(s_dir, "manifest.json")
                with open(s_manifest, "w", encoding="utf-8") as smf:
                    json.dump([r[2] for r in shard_rows], smf, ensure_ascii=False, indent=2)
                s_out_zip = os.path.join(s_dir, "out.zip")
                cmd_local = [
                    "uvx", "--python", "3.12",
                    "--from", HOMR_CPU_SPEC,
                    "--with", "music21",
                    "python", "-u", os.path.join(PIPE_DIR, "colab_digitize_worker.py"),
                    "--homr-root", homr_src if os.path.isdir(homr_src) else REPO_ROOT,
                    "--pdfs-dir", s_pdfs,
                    "--manifest", s_manifest,
                    "--weights-dir", weights_dir,
                    "--tools-dir", local_tools,
                    "--work-root", s_work,
                    "--second-weights", local_second,
                    "--out-zip", s_out_zip,
                ]
                env = os.environ.copy()
                if n_shards > 1:
                    threads = str(max(1, (os.cpu_count() or 8) // n_shards))
                    env["OMP_NUM_THREADS"] = threads
                    env["OPENBLAS_NUM_THREADS"] = threads
                p = subprocess.Popen(cmd_local, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)
                assert p.stdout is not None
                for line in p.stdout:
                    print(f"[shard {shard_idx + 1}/{n_shards}] {line}", end="", flush=True)
                rc = p.wait()
                if rc != 0:
                    raise RuntimeError(f"Local shard {shard_idx + 1} failed with rc={rc}")
                return s_out_zip

            print(
                f"[archive:local] Running {len(ready_picks)} kuis across {n_shards} local worker(s) "
                f"(pages per shard: {shard_pages})...",
                flush=True,
            )
            merged = None
            with ThreadPoolExecutor(max_workers=n_shards) as ex:
                futs = {ex.submit(_run_local_shard, i, sh): i for i, sh in enumerate(shards)}
                for fut in as_completed(futs):
                    si = futs[fut]
                    s_zip = fut.result()
                    raw_out = os.path.join(tmp, f"raw_out_{si}")
                    os.makedirs(raw_out, exist_ok=True)
                    with zipfile.ZipFile(s_zip) as zf:
                        zf.extractall(raw_out)
                    merged = merge_batch_into_archive(raw_out, args.out_dir, excluded_training_ids)
                    print(f"[archive:local] Shard {si + 1}/{n_shards} merged -> {merged['catalog']['totalKuis']} kuis total", flush=True)
            print("\n=== ARCHIVE UPDATED (LOCAL) ===", flush=True)
            print(json.dumps(merged, ensure_ascii=False, indent=2), flush=True)
            print(f"Dashboard: {os.path.join(args.out_dir, 'index.html')}", flush=True)
            print(f"Catalog:   {os.path.join(args.out_dir, 'catalog.json')}", flush=True)
            print(f"Flywheel:  {os.path.join(args.out_dir, 'flywheel', 'flywheel_summary.json')}", flush=True)
            return

        if not args.reuse_session:
            subprocess.run(["colab", "new", "-s", args.session, "--gpu", "T4"], check=True)
        try:
            colab_upload_robust(args.session, pdfs_zip, "/content/batch_pdfs.zip")
            colab_upload_robust(args.session, manifest_local, "/content/batch_manifest.json")
            colab_upload_robust(args.session, tools_zip, "/content/batch_tools.zip")
            colab_upload_robust(args.session, weights_zip, "/content/mula_weights.zip")
            colab_upload_robust(
                args.session,
                os.path.join(PIPE_DIR, "colab_digitize_worker.py"),
                "/content/colab_digitize_worker.py",
            )

            launch_py = os.path.join(tmp, "digitize_job.py")
            with open(launch_py, "w", encoding="utf-8") as f:
                f.write(
                    "import os, shutil, subprocess, zipfile\n"
                    "def run_stream(cmd):\n"
                    "    print('>>>', ' '.join(cmd), flush=True)\n"
                    "    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)\n"
                    "    for line in p.stdout:\n"
                    "        print(line, end='', flush=True)\n"
                    "    rc = p.wait()\n"
                    "    if rc != 0:\n"
                    "        raise SystemExit(rc)\n"
                    "if os.path.exists('/content/archive_batch_out.zip'):\n"
                    "    os.remove('/content/archive_batch_out.zip')\n"
                    "for d in ('/content/batch_pdfs', '/content/batch_tools', '/content/mula_weights'):\n"
                    "    shutil.rmtree(d, ignore_errors=True)\n"
                    "    os.makedirs(d, exist_ok=True)\n"
                    "for z, d in [\n"
                    "    ('/content/batch_pdfs.zip', '/content/batch_pdfs'),\n"
                    "    ('/content/batch_tools.zip', '/content/batch_tools'),\n"
                    "    ('/content/mula_weights.zip', '/content/mula_weights'),\n"
                    "]:\n"
                    "    with zipfile.ZipFile(z) as zf: zf.extractall(d)\n"
                    "if not shutil.which('pdftoppm'):\n"
                    "    run_stream(['apt-get', 'update', '-qq'])\n"
                    "    run_stream(['apt-get', 'install', '-y', '-qq', 'poppler-utils'])\n"
                    "if not os.path.isdir('/content/homr/.git'):\n"
                    f"    run_stream(['git', 'clone', '--depth', '1', '--branch', '{HOMR_GIT_TAG}', '{HOMR_GIT_URL}', '/content/homr'])\n"
                    "uv = shutil.which('uv') or '/usr/local/bin/uv'\n"
                    "venv_py = '/content/digitize_venv/bin/python'\n"
                    "if not os.path.isfile(venv_py):\n"
                    "    run_stream([uv, 'venv', '--python', '3.12', '/content/digitize_venv'])\n"
                    f"    run_stream([uv, 'pip', 'install', '--python', venv_py, '{HOMR_CUDA_SPEC}', 'music21', 'editdistance'])\n"
                    "    run_stream([uv, 'pip', 'install', '--python', venv_py, '--index-url', 'https://download.pytorch.org/whl/cpu', 'torch'])\n"
                    "run_stream([venv_py, '-m', 'homr.main', '--init', '--no-title'])\n"
                    f"run_stream([venv_py, '-u', '/content/colab_digitize_worker.py', '--second-weights', '{args.second_weights}'])\n"
                )

            colab_upload_robust(args.session, launch_py, "/content/digitize_job.py")
            run_detached_and_monitor(
                session=args.session,
                remote_job_py="/content/digitize_job.py",
                log_remote="/content/digitize.log",
                rc_remote="/content/DIGITIZE_EXIT_CODE.txt",
                timeout_sec=args.exec_timeout,
                label="digitize",
                scratch_dir=tmp,
            )

            dl_zip = os.path.join(tmp, "archive_batch_out.zip")
            print("[archive] Downloading archive_batch_out.zip from Colab...", flush=True)
            subprocess.run(["colab", "download", "-s", args.session, "/content/archive_batch_out.zip", dl_zip], check=True)
            raw_out = os.path.join(tmp, "raw_out")
            os.makedirs(raw_out, exist_ok=True)
            with zipfile.ZipFile(dl_zip) as zf:
                zf.extractall(raw_out)

            merged = merge_batch_into_archive(raw_out, args.out_dir, excluded_training_ids)
            print("\n=== ARCHIVE UPDATED ===", flush=True)
            print(json.dumps(merged, ensure_ascii=False, indent=2), flush=True)
            print(f"Dashboard: {os.path.join(args.out_dir, 'index.html')}", flush=True)
            print(f"Catalog:   {os.path.join(args.out_dir, 'catalog.json')}", flush=True)
            print(f"Flywheel:  {os.path.join(args.out_dir, 'flywheel', 'flywheel_summary.json')}", flush=True)
        finally:
            if not args.keep_colab:
                print(f"[colab] Stopping session '{args.session}' (Zero Idle Burn)...", flush=True)
                subprocess.run(["colab", "stop", "-s", args.session], check=False)
                subprocess.run(["colab", "sessions"], check=False)


if __name__ == "__main__":
    main()

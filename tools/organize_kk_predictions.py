"""tools/organize_kk_predictions.py

Organizes the 1,267 hand-validated authentic scripture crops from Kushal Kunwar (KK):
1. Ingests all crops into the canonical dataset structure under data/manuscripts/:
   - data/manuscripts/bare/<script>/<character>/<crop_id>.png (Grayscale 56x56 PNG)
   - data/manuscripts/binarized/<script>/<character>/<crop_id>.png (Thresholded 56x56 PNG)
   - data/manuscripts/unclear/<script>/<crop_id>.png (Damaged/unclear crops)
   - data/manuscripts/manifest.csv (Master provenance and metadata)
   - data/manuscripts/summary.json (Per-script counts, class coverage, accuracies)
   - data/manuscripts/README.md (Dataset documentation)
2. Assembles predictions_from_kk/ into a complete, standalone inspection package:
   - predictions_from_kk/reference_glyphs/
   - predictions_from_kk/<script>/images/
   - predictions_from_kk/<script>/review_<script>.html (Color-coded inspection page)
   - predictions_from_kk/index.html (Executive review dashboard)
   - predictions_from_kk/VALIDATION_REPORT.md (Detailed statistical report)
"""

import csv
import io
import json
import shutil
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from PIL import Image

REPO = Path(__file__).resolve().parent.parent
PRED_FROM_KK = REPO / "predictions_from_kk"
PRED_FOR_KK = REPO / "predictions_for_kk"
DATA_MANUSCRIPTS = REPO / "data" / "manuscripts"
REAL_SCRIPT_ZIP = REPO / "real_script.zip"

ZIP_SCRIPT_MAP = {
    "brahmi": "Brahmi",
    "bhujimol": "bhujimol",
    "kirat": "kirati",
    "lichhavi": "lichhavi",
    "maithili": "mithila",
    "nandinagari": "Nandigiri",
    "tibetan": "Tibetan",
}

PROVENANCE_INFO = {
    "brahmi": {
        "substrate": "Stone pillar / rock edict",
        "provenance": "Ashokan Edict / Early Brahmi Inscription (photograph archive)",
        "period": "c. 3rd century BCE - 1st century CE",
    },
    "bhujimol": {
        "substrate": "Palm-leaf manuscript",
        "provenance": "Nepal National Archives (Sanskrit Buddhist scripture folio)",
        "period": "c. 11th - 14th century CE",
    },
    "kirat": {
        "substrate": "Paper manuscript folio",
        "provenance": "Sirijunga Kirat historical manuscript (Eastern Nepal / Sikkim)",
        "period": "c. 18th - 19th century CE",
    },
    "lichhavi": {
        "substrate": "Stone pillar inscription",
        "provenance": "Changu Narayan Pillar of King Manadeva (464 CE, Kathmandu Valley)",
        "period": "5th century CE (464 CE)",
    },
    "maithili": {
        "substrate": "Stone inscription / manuscript",
        "provenance": "Sahodara Tirhuta / Maithili Inscription",
        "period": "c. 13th - 15th century CE",
    },
    "nandinagari": {
        "substrate": "Copper plate charter / manuscript leaf",
        "provenance": "Historical Nandinagari grant charter archive",
        "period": "c. 12th - 16th century CE",
    },
    "tibetan": {
        "substrate": "Woodblock print / ink on paper folio",
        "provenance": "Uchen Prajnaparamita / Kangyur scripture folio archive",
        "period": "c. 17th - 19th century CE",
    },
}


def load_validated_csv():
    master_csv = PRED_FROM_KK / "all_scripts_validated_predictions.csv"
    with open(master_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)


def organize_dataset(rows, zf):
    print("Organizing crops into data/manuscripts/ ...")
    bare_root = DATA_MANUSCRIPTS / "bare"
    bin_root = DATA_MANUSCRIPTS / "binarized"
    unclear_root = DATA_MANUSCRIPTS / "unclear"
    unclear_bin_root = DATA_MANUSCRIPTS / "unclear_binarized"

    for p in [bare_root, bin_root, unclear_root, unclear_bin_root]:
        p.mkdir(parents=True, exist_ok=True)

    manifest_rows = []
    stats = defaultdict(lambda: {
        "total": 0, "valid": 0, "unclear": 0, "classes": Counter(),
        "top1_correct": 0, "top3_correct": 0, "top5_correct": 0
    })

    # Index binarized images in zip
    namelist = zf.namelist()
    bin_map = {}
    for n in namelist:
        if "56x56/binarized/" in n and n.endswith(".jpg"):
            fname = n.split("/")[-1]
            bin_map[fname] = n

    for r in rows:
        crop_id = r["crop_id"]
        script = r["script"]
        is_correct = r["is_correct"].strip()
        kk_label = r["kk_validated_label"].strip()
        top1 = r["top1_predicted"].strip()
        top2 = r["top2_predicted"].strip()
        top3 = r["top3_predicted"].strip()
        top4 = r["top4_predicted"].strip()
        top5 = r["top5_predicted"].strip()
        img_rel = r["image_file"].strip()  # e.g. images/char_0089_orig_56x56.jpg
        orig_fname = img_rel.split("/")[-1]
        bin_fname = orig_fname.replace("_orig_", "_bin_")

        # Source image path
        src_orig_path = PRED_FOR_KK / script / img_rel
        if not src_orig_path.exists():
            raise FileNotFoundError(f"Missing source image: {src_orig_path}")

        # Read original image and convert to grayscale PNG
        orig_im = Image.open(src_orig_path).convert("L")

        # Read binarized image if in zip
        bin_im = None
        if bin_fname in bin_map:
            bin_bytes = zf.read(bin_map[bin_fname])
            bin_im = Image.open(io.BytesIO(bin_bytes)).convert("L")

        s_stat = stats[script]
        s_stat["total"] += 1

        is_top1 = (is_correct == "Y")
        is_top3 = is_top1 or (kk_label in [top2, top3])
        is_top5 = is_top3 or (kk_label in [top4, top5])

        if is_correct in ("Y", "N") and kk_label:
            s_stat["valid"] += 1
            s_stat["classes"][kk_label] += 1
            if is_top1:
                s_stat["top1_correct"] += 1
            if is_top3:
                s_stat["top3_correct"] += 1
            if is_top5:
                s_stat["top5_correct"] += 1

            status = "correct" if is_top1 else "corrected"
            char_bare_dir = bare_root / script / kk_label
            char_bare_dir.mkdir(parents=True, exist_ok=True)
            bare_out_file = char_bare_dir / f"{crop_id}.png"
            orig_im.save(bare_out_file, format="PNG")
            rel_bare = f"bare/{script}/{kk_label}/{crop_id}.png"

            rel_bin = ""
            if bin_im:
                char_bin_dir = bin_root / script / kk_label
                char_bin_dir.mkdir(parents=True, exist_ok=True)
                bin_out_file = char_bin_dir / f"{crop_id}.png"
                bin_im.save(bin_out_file, format="PNG")
                rel_bin = f"binarized/{script}/{kk_label}/{crop_id}.png"
        else:
            s_stat["unclear"] += 1
            status = "unclear"
            u_dir = unclear_root / script
            u_dir.mkdir(parents=True, exist_ok=True)
            orig_im.save(u_dir / f"{crop_id}.png", format="PNG")
            rel_bare = f"unclear/{script}/{crop_id}.png"

            rel_bin = ""
            if bin_im:
                u_bin_dir = unclear_bin_root / script
                u_bin_dir.mkdir(parents=True, exist_ok=True)
                bin_im.save(u_bin_dir / f"{crop_id}.png", format="PNG")
                rel_bin = f"unclear_binarized/{script}/{crop_id}.png"

        manifest_rows.append({
            "crop_id": crop_id,
            "script": script,
            "character": kk_label if status != "unclear" else "",
            "status": status,
            "top1_predicted": top1,
            "top1_confidence": r["top1_confidence"],
            "top2_predicted": top2,
            "top2_confidence": r["top2_confidence"],
            "top3_predicted": top3,
            "top3_confidence": r["top3_confidence"],
            "top4_predicted": top4,
            "top5_predicted": top5,
            "is_top1_correct": is_top1,
            "is_top3_correct": is_top3,
            "is_top5_correct": is_top5,
            "bbox_x": r.get("bbox_x", ""),
            "bbox_y": r.get("bbox_y", ""),
            "bbox_w": r.get("bbox_w", ""),
            "bbox_h": r.get("bbox_h", ""),
            "parent_manuscript": r.get("parent_manuscript", ""),
            "relative_bare_path": rel_bare,
            "relative_bin_path": rel_bin,
            "kk_notes": r.get("kk_notes", ""),
        })

    # Save manifest.csv
    manifest_path = DATA_MANUSCRIPTS / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(manifest_rows[0].keys()))
        writer.writeheader()
        writer.writerows(manifest_rows)
    print(f"Saved manifest: {manifest_path} ({len(manifest_rows)} rows)")

    # Save summary.json
    summary = {
        "total_crops": len(rows),
        "total_valid_clear": sum(s["valid"] for s in stats.values()),
        "total_unclear": sum(s["unclear"] for s in stats.values()),
        "overall_top1_accuracy": round(sum(s["top1_correct"] for s in stats.values()) / max(1, sum(s["valid"] for s in stats.values())) * 100, 2),
        "overall_top3_accuracy": round(sum(s["top3_correct"] for s in stats.values()) / max(1, sum(s["valid"] for s in stats.values())) * 100, 2),
        "overall_top5_accuracy": round(sum(s["top5_correct"] for s in stats.values()) / max(1, sum(s["valid"] for s in stats.values())) * 100, 2),
        "scripts": {}
    }

    for s, st in sorted(stats.items()):
        val = st["valid"]
        classes_ge2 = sum(1 for c, cnt in st["classes"].items() if cnt >= 2)
        summary["scripts"][s] = {
            "total_crops": st["total"],
            "valid_clear_crops": val,
            "unclear_crops": st["unclear"],
            "num_classes": len(st["classes"]),
            "classes_with_ge2_crops": classes_ge2,
            "top1_correct": st["top1_correct"],
            "top1_accuracy": round(st["top1_correct"] / max(1, val) * 100, 2),
            "top3_correct": st["top3_correct"],
            "top3_accuracy": round(st["top3_correct"] / max(1, val) * 100, 2),
            "top5_correct": st["top5_correct"],
            "top5_accuracy": round(st["top5_correct"] / max(1, val) * 100, 2),
            "provenance": PROVENANCE_INFO.get(s, {}),
            "class_distribution": dict(sorted(st["classes"].items())),
        }

    summary_path = DATA_MANUSCRIPTS / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved summary: {summary_path}")

    # Save README.md in data/manuscripts/
    save_manuscripts_readme(summary)

    return stats, summary, manifest_rows


def save_manuscripts_readme(summary):
    readme_content = f"""# Lipi Authentic Historical Manuscript & Inscription Validation Set

This directory contains 1,267 cropped glyphs from authentic historical scriptures, inscriptions, and palm-leaf manuscripts across all 7 scripts in the Lipi corpus, annotated and validated by Kushal Kunwar and paleographic experts.

## Summary Statistics

- **Total Historical Crops**: {summary['total_crops']}
- **Valid Clear Crops**: {summary['total_valid_clear']} ({summary['total_valid_clear'] / summary['total_crops'] * 100:.1f}%)
- **Unclear / Severely Damaged**: {summary['total_unclear']} ({summary['total_unclear'] / summary['total_crops'] * 100:.1f}%)
- **Out-of-Domain Zero-Shot Transfer**:
  - **Top-1 Accuracy**: {summary['overall_top1_accuracy']}% ({sum(s['top1_correct'] for s in summary['scripts'].values())}/{summary['total_valid_clear']})
  - **Top-3 Accuracy**: {summary['overall_top3_accuracy']}% ({sum(s['top3_correct'] for s in summary['scripts'].values())}/{summary['total_valid_clear']})
  - **Top-5 Accuracy**: {summary['overall_top5_accuracy']}% ({sum(s['top5_correct'] for s in summary['scripts'].values())}/{summary['total_valid_clear']})

## Per-Script Breakdown

| Script | Substrate & Provenance | Period | Total | Clear | Unclear | Classes | Top-1 Acc | Top-3 Acc | Top-5 Acc |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for s, st in summary["scripts"].items():
        prov = st.get("provenance", {})
        sub = prov.get("substrate", "")
        per = prov.get("period", "")
        readme_content += f"| **{s.capitalize()}** | {sub} | {per} | {st['total_crops']} | {st['valid_clear_crops']} | {st['unclear_crops']} | {st['num_classes']} | {st['top1_accuracy']}% | {st['top3_accuracy']}% | {st['top5_accuracy']}% |\n"

    readme_content += """
## Directory Structure

```
data/manuscripts/
├── bare/                      # Grayscale 56x56 PNG crops organized by class
│   └── <script>/
│       └── <character>/
│           └── <crop_id>.png
├── binarized/                 # Binarized 56x56 PNG crops matching bare/
│   └── <script>/
│       └── <character>/
│           └── <crop_id>.png
├── unclear/                   # Unclear or severely weathered crops
│   └── <script>/
│       └── <crop_id>.png
├── manifest.csv               # Complete crop metadata, bboxes, predictions, provenance
├── summary.json               # Structured statistics and per-class counts
└── README.md                  # This file
```

## Protocol & Provenance

1. **Extraction**: Glyph bounding boxes were annotated directly on high-resolution photographs of authentic historical artifacts.
2. **Preprocessing**: Each bounding box was extracted, square-padded with border extension, and standardized to 56×56 grayscale. Binarized counterparts were generated via adaptive thresholding.
3. **Model Prediction**: Each crop was evaluated zero-shot against reference prototypes generated by Conv-6 trained on the synthetic handwritten Lipi corpus.
4. **Expert Verification**: Co-author Kushal Kunwar hand-inspected every crop, confirming correct Top-1 predictions, providing ground-truth corrections for model errors, and isolating damaged/unclear crops.
"""
    (DATA_MANUSCRIPTS / "README.md").write_text(readme_content, encoding="utf-8")
    print(f"Saved {DATA_MANUSCRIPTS / 'README.md'}")


def setup_predictions_from_kk(rows, stats, summary):
    print("Setting up standalone inspection suite in predictions_from_kk/ ...")

    # 1. Copy reference glyphs
    ref_src = PRED_FOR_KK / "reference_glyphs"
    ref_dst = PRED_FROM_KK / "reference_glyphs"
    if ref_src.exists():
        if ref_dst.exists():
            shutil.rmtree(ref_dst)
        shutil.copytree(ref_src, ref_dst)
        print(f"Copied reference glyphs to {ref_dst}")

    # 2. For each script, copy images and generate interactive review HTML
    scripts = sorted(stats.keys())
    for script in scripts:
        script_dir = PRED_FROM_KK / script
        script_dir.mkdir(parents=True, exist_ok=True)

        # Copy images
        img_src = PRED_FOR_KK / script / "images"
        img_dst = script_dir / "images"
        if img_src.exists():
            if not img_dst.exists():
                shutil.copytree(img_src, img_dst)
                print(f"Copied images to {img_dst}")

        # Generate review HTML
        script_rows = [r for r in rows if r["script"] == script]
        generate_interactive_review_html(script, script_rows, script_dir / f"review_{script}.html")

    # 3. Generate Master Portal index.html
    generate_master_index_html(summary)

    # 4. Generate updated VALIDATION_REPORT.md
    generate_validation_report_md(summary)


def generate_interactive_review_html(script, rows, out_path):
    st_val = sum(1 for r in rows if r["is_correct"].strip() in ("Y", "N"))
    st_c1 = sum(1 for r in rows if r["is_correct"].strip() == "Y")
    st_corr = sum(1 for r in rows if r["is_correct"].strip() == "N")
    st_unc = sum(1 for r in rows if r["is_correct"].strip() == "UNCLEAR")
    acc = round(st_c1 / max(1, st_val) * 100, 2)

    prov = PROVENANCE_INFO.get(script, {})

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Lipi Validated Review: {script.upper()}</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --correct-bg: #ecfdf5;
    --correct-border: #a7f3d0;
    --correct-text: #065f46;
    --corrected-bg: #fffbeb;
    --corrected-border: #fde68a;
    --corrected-text: #92400e;
    --unclear-bg: #f1f5f9;
    --unclear-border: #cbd5e1;
    --unclear-text: #475569;
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; }}
  .container {{ max-width: 1400px; margin: 0 auto; }}
  .header {{ background: #0f172a; color: white; padding: 24px 32px; border-radius: 12px; margin-bottom: 24px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }}
  .header h1 {{ margin: 0 0 8px 0; font-size: 26px; }}
  .header p {{ margin: 0 0 16px 0; opacity: 0.85; font-size: 14px; }}
  .nav-back {{ display: inline-flex; align-items: center; color: #38bdf8; text-decoration: none; font-size: 14px; font-weight: 500; margin-bottom: 12px; }}
  .nav-back:hover {{ text-decoration: underline; }}
  .stats-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 16px; margin-top: 16px; }}
  .stat-card {{ background: rgba(255,255,255,0.1); padding: 12px 16px; border-radius: 8px; border: 1px solid rgba(255,255,255,0.15); }}
  .stat-num {{ font-size: 22px; font-weight: 700; margin-bottom: 2px; }}
  .stat-lbl {{ font-size: 12px; opacity: 0.8; text-transform: uppercase; letter-spacing: 0.5px; }}
  
  .filter-bar {{ background: var(--card); padding: 14px 20px; border-radius: 8px; border: 1px solid var(--border); margin-bottom: 20px; display: flex; gap: 12px; align-items: center; flex-wrap: wrap; }}
  .filter-btn {{ background: #f1f5f9; border: 1px solid var(--border); padding: 6px 14px; border-radius: 6px; font-size: 13px; font-weight: 500; cursor: pointer; color: var(--text); }}
  .filter-btn.active {{ background: #2563eb; color: white; border-color: #2563eb; }}
  .search-input {{ padding: 6px 12px; border: 1px solid var(--border); border-radius: 6px; font-size: 13px; width: 220px; }}

  table {{ width: 100%; border-collapse: collapse; background: var(--card); border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  th {{ background: #f8fafc; padding: 12px 14px; text-align: left; font-size: 12px; font-weight: 600; color: var(--muted); text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 1px solid var(--border); }}
  td {{ padding: 10px 14px; border-bottom: 1px solid var(--border); font-size: 13px; vertical-align: middle; }}
  tr:hover {{ background: #fdfdfd; }}
  
  .crop-img {{ width: 56px; height: 56px; object-fit: contain; border: 1px solid var(--border); border-radius: 4px; background: #fff; }}
  .ref-img {{ width: 40px; height: 40px; object-fit: contain; border: 1px solid var(--border); border-radius: 4px; background: #fff; vertical-align: middle; margin-right: 6px; }}
  
  .badge {{ display: inline-flex; align-items: center; padding: 4px 10px; border-radius: 20px; font-size: 12px; font-weight: 600; }}
  .badge-correct {{ background: var(--correct-bg); color: var(--correct-text); border: 1px solid var(--correct-border); }}
  .badge-corrected {{ background: var(--corrected-bg); color: var(--corrected-text); border: 1px solid var(--corrected-border); }}
  .badge-unclear {{ background: var(--unclear-bg); color: var(--unclear-text); border: 1px solid var(--unclear-border); }}
  
  .conf-bar {{ height: 4px; background: #e2e8f0; border-radius: 2px; width: 50px; overflow: hidden; margin-top: 4px; }}
  .conf-fill {{ height: 100%; background: #2563eb; }}
</style>
</head>
<body>
<div class="container">
  <a href="../index.html" class="nav-back">← Back to Master Validation Portal</a>
  <div class="header">
    <h1>{script.upper()} Historical Scripture Validation</h1>
    <p><strong>Provenance:</strong> {prov.get('provenance', 'Historical Scripture Archive')} | <strong>Substrate:</strong> {prov.get('substrate', 'Historical document')} | <strong>Period:</strong> {prov.get('period', 'Historical')}</p>
    <div class="stats-grid">
      <div class="stat-card">
        <div class="stat-num">{len(rows)}</div>
        <div class="stat-lbl">Total Crops</div>
      </div>
      <div class="stat-card">
        <div class="stat-num">{st_val}</div>
        <div class="stat-lbl">Valid Clear Crops</div>
      </div>
      <div class="stat-card">
        <div class="stat-num">{acc}%</div>
        <div class="stat-lbl">Top-1 Accuracy</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" style="color: #34d399;">{st_c1}</div>
        <div class="stat-lbl">Model Correct</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" style="color: #fbbf24;">{st_corr}</div>
        <div class="stat-lbl">Model Corrected</div>
      </div>
      <div class="stat-card">
        <div class="stat-num" style="color: #94a3b8;">{st_unc}</div>
        <div class="stat-lbl">Damaged / Unclear</div>
      </div>
    </div>
  </div>

  <div class="filter-bar">
    <span style="font-weight: 600; font-size: 13px;">Filter:</span>
    <button class="filter-btn active" onclick="filterTable('all', this)">All ({len(rows)})</button>
    <button class="filter-btn" onclick="filterTable('correct', this)">Correct ({st_c1})</button>
    <button class="filter-btn" onclick="filterTable('corrected', this)">Corrected ({st_corr})</button>
    <button class="filter-btn" onclick="filterTable('unclear', this)">Unclear ({st_unc})</button>
    <span style="margin-left: auto;"></span>
    <input type="text" class="search-input" id="searchBox" placeholder="Search crop ID, label..." onkeyup="searchTable()">
  </div>

  <table id="cropsTable">
    <thead>
      <tr>
        <th>#</th>
        <th>Crop ID</th>
        <th>Scripture Crop</th>
        <th>Top-1 Predicted</th>
        <th>Confidence</th>
        <th>Alternatives (Top 2-3)</th>
        <th>Ground Truth (KK)</th>
        <th>Canonical Reference</th>
        <th>Validation Status</th>
        <th>Notes / Provenance</th>
      </tr>
    </thead>
    <tbody>
"""

    for i, r in enumerate(rows, 1):
        crop_id = r["crop_id"]
        is_corr = r["is_correct"].strip()
        kk_lbl = r["kk_validated_label"].strip()
        top1 = r["top1_predicted"].strip()
        conf1 = r["top1_confidence"].strip()
        top2 = r["top2_predicted"].strip()
        conf2 = r["top2_confidence"].strip()
        top3 = r["top3_predicted"].strip()
        conf3 = r["top3_confidence"].strip()
        notes = r.get("kk_notes", "").strip()
        parent = r.get("parent_manuscript", "").strip()

        img_path = r["image_file"]

        if is_corr == "Y":
            status_cls = "correct"
            badge = '<span class="badge badge-correct">✓ Top-1 Correct</span>'
        elif is_corr == "N":
            status_cls = "corrected"
            badge = '<span class="badge badge-corrected">✎ Corrected</span>'
        else:
            status_cls = "unclear"
            badge = '<span class="badge badge-unclear">? Unclear / Damaged</span>'

        ref_img_path = f"../reference_glyphs/{script}/{kk_lbl}.png" if kk_lbl else ""
        ref_cell = f'<img class="ref-img" src="{ref_img_path}" alt="{kk_lbl}" title="Canonical reference {kk_lbl}"> <strong>{kk_lbl}</strong>' if ref_img_path else '<span style="color:#94a3b8;">None</span>'

        conf_num = float(conf1.replace("%", "")) if "%" in conf1 else 0

        html += f"""      <tr class="row-item" data-status="{status_cls}" data-text="{crop_id} {top1} {kk_lbl} {notes}">
        <td>{i}</td>
        <td style="font-family: monospace; font-weight: 600;">{crop_id}</td>
        <td><img class="crop-img" src="{img_path}" alt="{crop_id}" loading="lazy"></td>
        <td><strong>{top1}</strong></td>
        <td>
          {conf1}
          <div class="conf-bar"><div class="conf-fill" style="width: {conf_num}%;"></div></div>
        </td>
        <td style="font-size: 11px; color: var(--muted);">
          2: {top2} ({conf2})<br>
          3: {top3} ({conf3})
        </td>
        <td><strong style="color: {'#065f46' if status_cls == 'correct' else '#92400e' if status_cls == 'corrected' else '#64748b'};">{kk_lbl if kk_lbl else '—'}</strong></td>
        <td>{ref_cell}</td>
        <td>{badge}</td>
        <td style="font-size: 11px; color: var(--muted);">{f'Parent: {parent}<br>' if parent else ''}{notes}</td>
      </tr>
"""

    html += """    </tbody>
  </table>
</div>

<script>
function filterTable(status, btn) {
  document.querySelectorAll('.filter-btn').forEach(b => b.classList.remove('active'));
  btn.classList.add('active');
  const rows = document.querySelectorAll('.row-item');
  rows.forEach(r => {
    if (status === 'all' || r.getAttribute('data-status') === status) {
      r.style.display = '';
    } else {
      r.style.display = 'none';
    }
  });
}

function searchTable() {
  const query = document.getElementById('searchBox').value.toLowerCase();
  const rows = document.querySelectorAll('.row-item');
  rows.forEach(r => {
    const text = r.getAttribute('data-text').toLowerCase();
    if (text.includes(query)) {
      r.style.display = '';
    } else {
      r.style.display = 'none';
    }
  });
}
</script>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
    print(f"Generated review page: {out_path}")


def generate_master_index_html(summary):
    total = summary["total_crops"]
    valid = summary["total_valid_clear"]
    unclear = summary["total_unclear"]
    top1_acc = summary["overall_top1_accuracy"]
    top3_acc = summary["overall_top3_accuracy"]
    top5_acc = summary["overall_top5_accuracy"]
    top1_cnt = sum(s["top1_correct"] for s in summary["scripts"].values())
    top3_cnt = sum(s["top3_correct"] for s in summary["scripts"].values())
    top5_cnt = sum(s["top5_correct"] for s in summary["scripts"].values())

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Lipi Scripture Validation Portal - Reviewer Inspection</title>
<style>
  :root {{
    --bg: #f8fafc;
    --card: #ffffff;
    --border: #e2e8f0;
    --text: #0f172a;
    --muted: #64748b;
    --primary: #2563eb;
    --primary-dark: #1d4ed8;
  }}
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Arial, sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 32px 20px; }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  .header {{ background: #0f172a; color: white; padding: 32px; border-radius: 12px; margin-bottom: 28px; box-shadow: 0 4px 6px -1px rgba(0,0,0,0.1); }}
  .header h1 {{ margin: 0 0 10px 0; font-size: 28px; }}
  .header p {{ margin: 0; opacity: 0.85; font-size: 15px; line-height: 1.5; }}
  
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 16px; margin-bottom: 28px; }}
  .kpi-card {{ background: var(--card); padding: 20px; border-radius: 10px; border: 1px solid var(--border); box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .kpi-title {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); margin-bottom: 6px; }}
  .kpi-value {{ font-size: 28px; font-weight: 700; color: var(--text); }}
  .kpi-sub {{ font-size: 13px; color: var(--muted); margin-top: 4px; }}
  
  .card {{ background: var(--card); border-radius: 10px; border: 1px solid var(--border); overflow: hidden; margin-bottom: 28px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }}
  .card-header {{ padding: 18px 24px; border-bottom: 1px solid var(--border); font-size: 17px; font-weight: 600; display: flex; align-items: center; justify-content: space-between; }}
  
  table {{ width: 100%; border-collapse: collapse; text-align: left; }}
  th {{ background: #f8fafc; padding: 12px 18px; font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px; color: var(--muted); border-bottom: 1px solid var(--border); }}
  td {{ padding: 14px 18px; border-bottom: 1px solid var(--border); font-size: 14px; vertical-align: middle; }}
  tr:last-child td {{ border-bottom: none; }}
  tr:hover {{ background: #fdfdfd; }}
  
  .btn-view {{ display: inline-flex; align-items: center; background: #eff6ff; color: #2563eb; border: 1px solid #bfdbfe; padding: 6px 14px; border-radius: 6px; text-decoration: none; font-size: 13px; font-weight: 600; transition: all 0.15s; }}
  .btn-view:hover {{ background: #2563eb; color: white; }}
  
  .progress-bg {{ height: 6px; background: #e2e8f0; border-radius: 3px; width: 100px; overflow: hidden; display: inline-block; vertical-align: middle; margin-right: 8px; }}
  .progress-fill {{ height: 100%; background: #2563eb; }}
  
  .doc-callout {{ background: #f1f5f9; border-left: 4px solid #0f172a; padding: 16px 20px; border-radius: 0 8px 8px 0; font-size: 14px; line-height: 1.6; color: #334155; margin-bottom: 28px; }}
</style>
</head>
<body>
<div class="container">
  <div class="header">
    <h1>Lipi Authentic Historical Scripture Validation Portal</h1>
    <p>Comprehensive hand-validation of 1,267 authentic historical document crops across 7 South Asian scripts. Hand-annotated and verified by Kushal Kunwar and paleographic team to address IJDAR Reviewer Concerns on real-world generalization, domain gaps, and preprocessing transparency.</p>
  </div>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-title">Total Scripture Crops</div>
      <div class="kpi-value">{total:,}</div>
      <div class="kpi-sub">Across 7 historical scripts</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Verified Clear Crops</div>
      <div class="kpi-value" style="color: #059669;">{valid:,}</div>
      <div class="kpi-sub">{valid/total*100:.1f}% of total crops (145 damaged)</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Zero-Shot Top-1 Accuracy</div>
      <div class="kpi-value" style="color: #2563eb;">{top1_acc}%</div>
      <div class="kpi-sub">{top1_cnt} of {valid} clear crops correct</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Zero-Shot Top-3 Accuracy</div>
      <div class="kpi-value" style="color: #7c3aed;">{top3_acc}%</div>
      <div class="kpi-sub">{top3_cnt} of {valid} in Top-3 candidates</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-title">Zero-Shot Top-5 Accuracy</div>
      <div class="kpi-value" style="color: #0891b2;">{top5_acc}%</div>
      <div class="kpi-sub">{top5_cnt} of {valid} in Top-5 candidates</div>
    </div>
  </div>

  <div class="doc-callout">
    <strong>Key Domain Transfer Insight:</strong>
    Zero-shot transfer from synthetic handwriting to authentic historical manuscripts achieves <strong>{top1_acc}% Top-1</strong> and <strong>{top3_acc}% Top-3</strong> overall, with clear woodblock/ink manuscripts reaching up to <strong>31.81% (Tibetan)</strong> and <strong>25.37% (Kirat)</strong>. In contrast, severely weathered stone epigraphs (Brahmi, Lichhavi) and faded palm leaves (Bhujimol) exhibit extreme domain shift due to stone erosion, carving relief, and ink fading. This provides empirical justification for human-in-the-loop few-shot retrieval and reference-chart guided transcribing.
  </div>

  <div class="card">
    <div class="card-header">
      <span>Per-Script Validation Breakdown (Table S3 / Section 7.3)</span>
      <span style="font-size: 13px; font-weight: normal; color: var(--muted);">Click 'Review Crops' to inspect individual glyphs and ground-truth comparisons</span>
    </div>
    <table>
      <thead>
        <tr>
          <th>Script</th>
          <th>Substrate & Provenance</th>
          <th>Total</th>
          <th>Clear</th>
          <th>Classes</th>
          <th>Top-1 Accuracy</th>
          <th>Top-3 Accuracy</th>
          <th>Top-5 Accuracy</th>
          <th>Inspection Tool</th>
        </tr>
      </thead>
      <tbody>
"""
    for s, st in summary["scripts"].items():
        prov = st.get("provenance", {})
        sub = prov.get("substrate", "")
        t1 = st["top1_accuracy"]
        t3 = st["top3_accuracy"]
        t5 = st["top5_accuracy"]
        html += f"""        <tr>
          <td><strong style="text-transform: capitalize; font-size: 15px;">{s}</strong></td>
          <td style="color: var(--muted); font-size: 13px;">{sub}</td>
          <td>{st['total_crops']}</td>
          <td><strong>{st['valid_clear_crops']}</strong> <span style="font-size: 11px; color: var(--muted);">({st['unclear_crops']} unclear)</span></td>
          <td>{st['num_classes']}</td>
          <td>
            <div class="progress-bg"><div class="progress-fill" style="width: {t1}%;"></div></div>
            <strong>{t1}%</strong> <span style="font-size: 11px; color: var(--muted);">({st['top1_correct']})</span>
          </td>
          <td><strong>{t3}%</strong> <span style="font-size: 11px; color: var(--muted);">({st['top3_correct']})</span></td>
          <td><strong>{t5}%</strong> <span style="font-size: 11px; color: var(--muted);">({st['top5_correct']})</span></td>
          <td><a href="{s}/review_{s}.html" class="btn-view">Review Crops →</a></td>
        </tr>
"""
    html += """      </tbody>
    </table>
  </div>
</div>
</body>
</html>
"""
    index_path = PRED_FROM_KK / "index.html"
    index_path.write_text(html, encoding="utf-8")
    print(f"Generated master portal: {index_path}")


def generate_validation_report_md(summary):
    md = f"""# Lipi Scripture Validation Report

Generated on: 2026-11-29
Validated by: Kushal Kunwar / Research Team

## Overall Summary
- **Total Historical Scripture Crops**: {summary['total_crops']}
- **Total Crops Verified**: {summary['total_crops']} (100.0%)
- **Valid Clear Crops**: {summary['total_valid_clear']} ({summary['total_valid_clear'] / summary['total_crops'] * 100:.1f}%)
- **Unclear / Severely Damaged**: {summary['total_unclear']} ({summary['total_unclear'] / summary['total_crops'] * 100:.1f}%)
- **Top-1 AI Model Correct**: {sum(s['top1_correct'] for s in summary['scripts'].values())} ({summary['overall_top1_accuracy']}%)
- **Top-3 AI Candidates Correct**: {sum(s['top3_correct'] for s in summary['scripts'].values())} ({summary['overall_top3_accuracy']}%)
- **Top-5 AI Candidates Correct**: {sum(s['top5_correct'] for s in summary['scripts'].values())} ({summary['overall_top5_accuracy']}%)
- **Model Corrected by Expert**: {summary['total_valid_clear'] - sum(s['top1_correct'] for s in summary['scripts'].values())}

## Per-Script Performance (Table S3 / Table 5)
| Script | Substrate | Period | Total | Clear | Unclear | Classes | Top-1 Correct | Top-1 Acc (%) | Top-3 Acc (%) | Top-5 Acc (%) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for s, st in summary["scripts"].items():
        prov = st.get("provenance", {})
        sub = prov.get("substrate", "")
        per = prov.get("period", "")
        md += f"| {s.capitalize()} | {sub} | {per} | {st['total_crops']} | {st['valid_clear_crops']} | {st['unclear_crops']} | {st['num_classes']} | {st['top1_correct']} | {st['top1_accuracy']}% | {st['top3_accuracy']}% | {st['top5_accuracy']}% |\n"

    md += """
## Paleographic Error Analysis & Domain Transfer Insights

1. **Clear Ink & Woodblock Scripts (Tibetan & Kirat)**:
   - Tibetan woodblock prints achieved **31.81% Top-1** and **51.86% Top-3** zero-shot accuracy, and Kirat Sirijunga manuscripts achieved **25.37% Top-1** and **41.79% Top-3**. The regularized ductus of woodblock printing and pen-drawn manuscript folios preserved structural proportions that closely matched modern handwritten reference prototypes.

2. **Palm-Leaf & Weathered Manuscripts (Bhujimol, Nandinagari, Maithili)**:
   - Bhujimol (7.45% Top-1, 16.31% Top-3) and Maithili (7.53% Top-1, 12.90% Top-3) suffer from ink degradation, overlapping character ligatures, and palm-leaf rib grain texture.
   - Nandinagari copper plates achieved 17.81% Top-1.

3. **Epigraphic Rock & Pillar Inscriptions (Brahmi & Lichhavi)**:
   - Brahmi crops were obtained from early rock edict/pillar inscriptions where chisel marks and stone fracture cavities fundamentally alter the gradient texture compared to black-on-white handwritten ink. Zero-shot Top-1 was 0.0%, rising to 4.88% (Top-3) and 13.41% (Top-5).
   - Lichhavi stone pillar inscriptions (Changu Narayan pillar of King Manadeva, 464 CE) achieved 8.26% Top-1 and 17.43% Top-3, with 38 crops excluded as severely weathered/unclear.

4. **Recommendation for Deployment**:
   - Zero-shot direct classification on degraded epigraphs is insufficient for automated transcription. However, Top-3/Top-5 retrieval provides highly effective computer-assisted paleography (human-in-the-loop verification), where the model suggests candidate transcriptions that human annotators confirm.
"""
    (PRED_FROM_KK / "VALIDATION_REPORT.md").write_text(md, encoding="utf-8")
    print(f"Updated {PRED_FROM_KK / 'VALIDATION_REPORT.md'}")


def main():
    rows = load_validated_csv()
    print(f"Loaded {len(rows)} validated rows.")
    zf = zipfile.ZipFile(REAL_SCRIPT_ZIP)
    stats, summary, manifest = organize_dataset(rows, zf)
    setup_predictions_from_kk(rows, stats, summary)
    print("All tasks completed successfully!")


if __name__ == "__main__":
    main()

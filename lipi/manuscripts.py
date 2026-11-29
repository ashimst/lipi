"""Validation on glyphs cropped from original manuscripts and inscriptions.

Crops are produced by tools/organize_kk_predictions.py and live in
    data/manuscripts/bare/<script>/<character>/*.png
    data/manuscripts/binarized/<script>/<character>/*.png

For each script we use the Conv-6 models that never saw that script in training
(the `loso` runs) and ask the deployment questions on verified ground-truth labels:
1. Episodic cross-script few-shot transfer (5-way 1-shot & 5-shot): with handwritten
   reference glyphs as support, how well are original crops recognized compared to
   clean handwritten queries on identical classes?
2. Full-alphabet zero-shot retrieval: comparing every crop against the canonical
   reference prototypes of all classes in that script.
3. Preprocessing comparison: original grayscale (`bare`) vs adaptive binarization.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import GlyphSet, data_dir, load_glyphs, read_gray, runs_dir, script_classes, to_input
from .episodes import build_classifier, seed_from, summarize
from .experiments import MAIN_SIZE, SEEDS
from .jobs import load_checkpoint
from .models import embed
from .train import pick_device


def load_crops(script: str, size: int, variant: str = "bare"):
    """Original crops of one script as a GlyphSet; classes need at least two crops."""
    root = data_dir() / "manuscripts" / variant / script
    if not root.exists():
        return None
    names, images, labels = [], [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        files = sorted(folder.glob("*.png"))
        if len(files) < 2:
            continue
        for f in files:
            images.append(np.asarray(read_gray(f, size)))
            labels.append(len(names))
        names.append(f"{script}/{folder.name}")
    n = len(labels)
    if n == 0:
        return None
    return GlyphSet(torch.from_numpy(np.stack(images)), labels, list(range(n)), [True] * n, names)


@torch.no_grad()
def score_retrieval(script: str, seed: int, device, variant: str = "bare") -> dict:
    """Evaluate full-alphabet zero-shot retrieval against canonical reference prototypes."""
    model, _ = load_checkpoint(f"loso_{script}-conv6-{MAIN_SIZE}px-s{seed}", device)
    classes = script_classes(script)
    hand = load_glyphs(classes, MAIN_SIZE)

    x = to_input(hand.images).to(device)
    feats = F.normalize(model(x).flatten(1), p=2, dim=1)

    protos = []
    labels = torch.tensor(hand.labels, device=device)
    orig_idx = [i for i, orig in enumerate(hand.is_original) if orig]
    for c in range(len(classes)):
        c_idx = [i for i in orig_idx if labels[i] == c]
        if not c_idx:
            c_idx = [i for i, l in enumerate(hand.labels) if l == c]
        p = feats[c_idx].mean(dim=0)
        protos.append(F.normalize(p, p=2, dim=0))
    protos = torch.stack(protos)  # [C, D]

    class_names = [c.split("/", 1)[-1] for c in classes]
    class_to_idx = {name: i for i, name in enumerate(class_names)}

    root = data_dir() / "manuscripts" / variant / script
    if not root.exists():
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {}

    crop_imgs, targets = [], []
    for folder in sorted(p for p in root.iterdir() if p.is_dir()):
        c_name = folder.name
        if c_name not in class_to_idx:
            continue
        c_idx = class_to_idx[c_name]
        for f in folder.glob("*.png"):
            crop_imgs.append(np.asarray(read_gray(f, MAIN_SIZE)))
            targets.append(c_idx)

    if not crop_imgs:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return {}

    crop_x = to_input(torch.from_numpy(np.stack(crop_imgs))).to(device)
    crop_feats = F.normalize(model(crop_x).flatten(1), p=2, dim=1)
    sims = crop_feats @ protos.T  # [N, C]

    t_target = torch.tensor(targets, device=device)
    top1 = (sims.argmax(dim=1) == t_target).float().mean().item() * 100
    top3 = (sims.topk(min(3, len(class_names)), dim=1).indices == t_target.unsqueeze(1)).any(dim=1).float().mean().item() * 100
    top5 = (sims.topk(min(5, len(class_names)), dim=1).indices == t_target.unsqueeze(1)).any(dim=1).float().mean().item() * 100

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "crops": len(targets),
        "classes": len(class_names),
        "top1": round(top1, 2),
        "top3": round(top3, 2),
        "top5": round(top5, 2)
    }


@torch.no_grad()
def score_script(script: str, seed: int, device, n_episodes: int = 1000, max_queries: int = 10,
                 variant: str = "bare") -> dict:
    """Score 5-way episodes comparing original crops to handwritten queries on identical classes."""
    crops = load_crops(script, MAIN_SIZE, variant=variant)
    if crops is None:
        return {}

    model, _ = load_checkpoint(f"loso_{script}-conv6-{MAIN_SIZE}px-s{seed}", device)
    hand = load_glyphs(crops.class_names, MAIN_SIZE)          # same classes, sorted the same way
    crop_feats = embed(model, crops.images, device)
    hand_feats = embed(model, hand.images, device)

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    def by_class(glyphs, originals_only=False):
        groups = {}
        for i, label in enumerate(glyphs.labels):
            if not originals_only or glyphs.is_original[i]:
                groups.setdefault(label, []).append(i)
        return groups

    hand_pool, crop_pool = by_class(hand, originals_only=True), by_class(crops)
    n_way = min(5, len(crops.class_names))
    classifier = build_classifier("protonet", torch.zeros(1))
    out = {"classes": len(crops.class_names), "crops": len(crops), "n_way": n_way}

    for n_shot in (1, 5):
        rng = random.Random(seed_from(f"manuscripts/{script}/{variant}/{n_shot}"))
        to_original, to_handwritten = [], []
        for _ in range(n_episodes):
            classes = rng.sample(sorted(crop_pool), n_way)
            support, hand_q, crop_q, q_lab = [], [], [], []
            for position, c in enumerate(classes):
                n_q = min(max_queries, len(crop_pool[c]))
                picked = rng.sample(hand_pool[c], n_shot + n_q)       # handwritten support and queries never overlap
                support += picked[:n_shot]
                hand_q += picked[n_shot:]
                crop_q += rng.sample(crop_pool[c], n_q)
                q_lab += [position] * n_q
            s_lab = torch.arange(n_way).repeat_interleave(n_shot)
            classifier.process_support_set(hand_feats[support], s_lab)
            truth = torch.tensor(q_lab)
            to_original.append((classifier(crop_feats[crop_q]).argmax(1) == truth).float().mean().item())
            to_handwritten.append((classifier(hand_feats[hand_q]).argmax(1) == truth).float().mean().item())
        out[f"{n_shot}shot"] = {"original_queries": summarize(to_original),
                                "handwritten_queries": summarize(to_handwritten)}
    return out


def run(n_episodes: int = 1000) -> dict:
    root = data_dir() / "manuscripts" / "bare"
    if not root.exists():
        raise SystemExit(f"no crops found under {root}; run tools/organize_kk_predictions.py first")
    device = pick_device()
    print(f"Running empirical manuscript evaluation on {device} ({n_episodes} episodes/seed)...")

    report = {"bare": {}, "binarized": {}, "retrieval": {"bare": {}, "binarized": {}}}
    scripts = sorted(p.name for p in root.iterdir() if p.is_dir())

    for script in scripts:
        seeds = [s for s in SEEDS if (runs_dir() / f"loso_{script}-conv6-{MAIN_SIZE}px-s{s}" / "checkpoint.pt").exists()]
        if not seeds:
            print(f"{script}: no finished loso checkpoints, skipped")
            continue

        print(f"\n--- {script.upper()} ---")

        # 1. Full-alphabet retrieval
        print(f"Evaluating zero-shot retrieval over full alphabet across {len(seeds)} seeds...")
        report["retrieval"]["bare"][script] = {f"s{s}": score_retrieval(script, s, device, variant="bare") for s in seeds}
        report["retrieval"]["binarized"][script] = {f"s{s}": score_retrieval(script, s, device, variant="binarized") for s in seeds}

        bare_t1 = [report["retrieval"]["bare"][script][f"s{s}"]["top1"] for s in seeds]
        print(f"Retrieval Top-1 (bare): {np.mean(bare_t1):.2f}% +/- {np.std(bare_t1):.2f}%")

        # 2. Episodic 5-way few-shot evaluation (bare)
        print(f"Evaluating {n_episodes} 5-way episodes (bare) across {len(seeds)} seeds...")
        report["bare"][script] = {f"s{s}": score_script(script, s, device, n_episodes, variant="bare") for s in seeds}

        bare_5s_orig = [report["bare"][script][f"s{s}"]["5shot"]["original_queries"]["acc"] for s in seeds]
        bare_5s_hand = [report["bare"][script][f"s{s}"]["5shot"]["handwritten_queries"]["acc"] for s in seeds]
        print(f"5-Shot bare: Original={np.mean(bare_5s_orig):.2f}% +/- {np.std(bare_5s_orig):.2f}%, "
              f"Handwritten={np.mean(bare_5s_hand):.2f}% +/- {np.std(bare_5s_hand):.2f}%")

        # 3. Episodic 5-way few-shot evaluation (binarized)
        print(f"Evaluating {n_episodes} 5-way episodes (binarized) across {len(seeds)} seeds...")
        report["binarized"][script] = {f"s{s}": score_script(script, s, device, n_episodes, variant="binarized") for s in seeds}
        bin_5s_orig = [report["binarized"][script][f"s{s}"]["5shot"]["original_queries"]["acc"] for s in seeds]
        print(f"5-Shot binarized: Original={np.mean(bin_5s_orig):.2f}% +/- {np.std(bin_5s_orig):.2f}%")

    out = runs_dir() / "manuscripts.json"
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {out}")
    return report


if __name__ == "__main__":
    run(1000)

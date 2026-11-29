"""
tools/generate_paper_figures.py

Generates publication-quality, camera-ready figures (PDF and 300 DPI PNG)
for Lipi IJDAR paper directly from:
- runs/summary.csv (192 jobs across 5 seeds)
- runs/genealogy.json (pairwise structural distances, cladistic trees, transfer matrices)
- runs/*/result.json (training histories, Conv-6 checkpoint for the t-SNE)

Figures generated in paper/figures/:
1. fig_resolution_conv6.pdf
2. fig_convergence_curves.pdf
3. fig2_structural_similarity_matrix.pdf
4. fig3_tree_vs_structural_correlation.pdf
5. fig_loso_matrix.pdf
6. fig_degradation_per_corruption.pdf
"""

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
FIG_DIR = REPO / 'paper' / 'figures'
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Styling configuration for publication
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 9,
    'axes.labelsize': 9.5,
    'axes.titlesize': 10,
    'xtick.labelsize': 8.5,
    'ytick.labelsize': 8.5,
    'legend.fontsize': 8,
    'figure.titlesize': 10.5,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

def load_summary():
    with open(REPO / 'runs' / 'summary.csv', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        data = list(reader)
    summary = {}
    for r in data:
        summary[(r['experiment'], r['metric'])] = {
            'mean': float(r['mean']),
            'sd': float(r['sd']) if r['sd'] != 'nan' else 0.0,
            'n': int(r['seeds']),
            'values': [float(v) for v in r['values'].split()] if r['values'] else []
        }
    return summary

def load_genealogy():
    with open(REPO / 'runs' / 'genealogy.json', encoding='utf-8') as f:
        return json.load(f)

# -------------------------------------------------------------------------
# Figure 1: Resolution Ablation (Flattened vs GAP across 28, 56, 84, 112, 128)
# -------------------------------------------------------------------------
def make_fig_resolution(summary):
    print("[*] Generating fig_resolution_conv6.pdf...")
    sizes = ['28', '56', '84', '112', '128']
    emb_dims = {'28': 64, '56': 576, '84': 1600, '112': 3136, '128': 4096}
    x = np.arange(len(sizes))

    flat_means = []
    flat_sds = []
    gap_means = []
    gap_sds = []

    for s in sizes:
        flat_k = (f'ancestry-conv6-{s}px', 'core/protonet/5w5s')
        gap_k = (f'ancestry-conv6_gap-{s}px', 'core/protonet/5w5s')
        flat_means.append(summary[flat_k]['mean'])
        flat_sds.append(summary[flat_k]['sd'])
        gap_means.append(summary[gap_k]['mean'])
        gap_sds.append(summary[gap_k]['sd'])

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    ax.errorbar(x, flat_means, yerr=flat_sds, marker='o', ms=4.5, lw=1.6, capsize=3,
                color='#1f4e79', label='Flattened (dim. grows)')
    ax.errorbar(x, gap_means, yerr=gap_sds, marker='s', ms=4.5, lw=1.6, capsize=3,
                color='#c55a11', ls='--', label='Global pooling (64-d)')

    best_idx = int(np.argmax(flat_means))
    ax.annotate(f'{flat_means[best_idx]:.2f}%', (x[best_idx], flat_means[best_idx]),
                textcoords='offset points', xytext=(0, 7),
                ha='center', fontsize=8.5, fontweight='bold', color='#1f4e79')

    ax.set_xticks(x)
    ax.set_xticklabels([f'{s}\n({emb_dims[s]:,})' for s in sizes], fontsize=8)
    ax.set_xlabel('Input resolution (px) & embedding dim.', fontsize=8.5)
    ax.set_ylabel('5-Way 5-Shot Accuracy (%)', fontsize=8.5)
    ax.set_ylim(87.5, 98.5)
    ax.grid(axis='y', alpha=0.3, lw=0.6)
    ax.legend(frameon=False, fontsize=8, loc='lower left')

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / 'fig_resolution_conv6.pdf')
    fig.savefig(FIG_DIR / 'fig_resolution_conv6.png', dpi=300)
    plt.close()
    print("    -> Saved fig_resolution_conv6.pdf")

# -------------------------------------------------------------------------
# Figure 2: Convergence Curves (Training loss and validation accuracy)
# -------------------------------------------------------------------------
def make_fig_convergence():
    print("[*] Generating fig_convergence_curves.pdf...")
    # training histories of the five Conv-6 seed runs (Protocol 1, 56 px)
    runs = []
    for seed in range(5):
        path = REPO / 'runs' / f'ancestry-conv6-56px-s{seed}' / 'result.json'
        if not path.exists():
            print(f"    [!] Warning: {path} not found, skipping convergence curves.")
            return
        runs.append(json.loads(path.read_text(encoding='utf-8'))['training'])

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(3.5, 2.0))
    longest = 0
    for i, t in enumerate(runs):
        ep = [h['epoch'] for h in t['history']]
        longest = max(longest, ep[-1])
        a1.plot(ep, [h['loss'] for h in t['history']], color='#1f4e79', lw=0.8, alpha=0.7)
        a2.plot(ep, [h['val_acc'] for h in t['history']], color='#c55a11', lw=0.8, alpha=0.7,
                label='five seeds' if i == 0 else None)
        a2.plot(t['best_epoch'], t['best_val_acc'], 'o', ms=2.5, color='0.2', label='selected' if i == 0 else None)
    a1.set_xlabel('Epoch', fontsize=8)
    a1.set_ylabel('Training Loss', fontsize=8)
    a2.set_xlabel('Epoch', fontsize=8)
    a2.set_ylabel('Val. Accuracy (%)', fontsize=8)
    a2.set_ylim(86, 100)
    a2.legend(fontsize=6.5, frameon=False, loc='lower right')

    for ax in (a1, a2):
        ax.axvline(50, color='0.7', lw=0.8, ls='--')
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlim(0, longest + 1)
    a1.text(51, a1.get_ylim()[1] * 0.90, 'lr ÷10', fontsize=7, color='0.4')

    fig.tight_layout(pad=0.3, w_pad=0.8)
    fig.savefig(FIG_DIR / 'fig_convergence_curves.pdf')
    fig.savefig(FIG_DIR / 'fig_convergence_curves.png', dpi=300)
    plt.close()
    print("    -> Saved fig_convergence_curves.pdf")

# -------------------------------------------------------------------------
# Figure 3: Structural Similarity Matrix Heatmap (26 Shared Characters)
# -------------------------------------------------------------------------
def make_fig_structural_matrix(genealogy):
    print("[*] Generating fig2_structural_similarity_matrix.pdf...")
    scripts = [s.capitalize() for s in genealogy['scripts']]
    struct_dist = np.array(genealogy['structural_distance'])
    # Convert distance to similarity percentage
    sim_matrix = (1.0 - struct_dist) * 100.0
    np.fill_diagonal(sim_matrix, 100.0)

    fig, ax = plt.subplots(figsize=(4.0, 3.4))
    sns.heatmap(
        sim_matrix,
        annot=True,
        fmt='.1f',
        cmap='Blues',
        xticklabels=scripts,
        yticklabels=scripts,
        cbar_kws={'label': 'Structural Similarity (%)', 'shrink': 0.85},
        linewidths=0.6,
        linecolor='white',
        annot_kws={'size': 7.5},
        ax=ax
    )
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)

    fig.tight_layout(pad=0.3)
    fig.savefig(FIG_DIR / 'fig2_structural_similarity_matrix.pdf')
    fig.savefig(FIG_DIR / 'fig2_structural_similarity_matrix.png', dpi=300)
    plt.close()
    print("    -> Saved fig2_structural_similarity_matrix.pdf")

# -------------------------------------------------------------------------
# Figure 4: Tree Distance vs Structural Distance Correlation
# -------------------------------------------------------------------------
def make_fig_tree_vs_structure(genealogy):
    print("[*] Generating fig3_tree_vs_structural_correlation.pdf...")
    tree_dist = np.array(genealogy['trees']['main']['tree_distance'])
    struct_dist = np.array(genealogy['structural_distance'])

    n = len(tree_dist)
    triu = np.triu_indices(n, k=1)
    x = tree_dist[triu]
    y = struct_dist[triu]

    stats_res = genealogy['trees']['main']['structure']
    r = stats_res['pearson_r']
    p = stats_res['pearson_p']
    m_p = stats_res['mantel_p']

    fig, ax = plt.subplots(figsize=(3.6, 2.7))
    sns.regplot(
        x=x, y=y, ax=ax,
        color='#1b7837',
        scatter_kws={'s': 38, 'alpha': 0.85, 'edgecolor': 'none'},
        line_kws={'lw': 1.6, 'color': '#762a83'}
    )
    ax.set_xlabel('Phylogenetic Tree Distance (Branch Steps)', fontsize=8.5)
    ax.set_ylabel('Orthographic Structural Distance', fontsize=8.5)
    ax.grid(alpha=0.3, lw=0.5)

    p_str = f"p = {p:.2f}" if p >= 0.01 else f"p = {p:.3f}"
    ax.text(0.05, 0.90, f"Pearson $r = {r:+.2f}$ ({p_str})\nMantel $p = {m_p:.2f}$",
            transform=ax.transAxes, fontsize=8,
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='0.8', alpha=0.9))

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / 'fig3_tree_vs_structural_correlation.pdf')
    fig.savefig(FIG_DIR / 'fig3_tree_vs_structural_correlation.png', dpi=300)
    plt.close()
    print("    -> Saved fig3_tree_vs_structural_correlation.pdf")

# -------------------------------------------------------------------------
# Figure 5: Leave-One-Script-Out (LOSO) Transfer Matrix Heatmap
# -------------------------------------------------------------------------
def make_fig_loso_matrix(genealogy):
    print("[*] Generating fig_loso_matrix.pdf...")
    scripts = [s.capitalize() for s in genealogy['scripts']]
    matrix = np.array(genealogy['transfer_matrices']['loso'])

    fig, ax = plt.subplots(figsize=(4.3, 3.6))
    sns.heatmap(
        matrix,
        annot=True,
        fmt='.2f',
        cmap='YlGnBu',
        xticklabels=scripts,
        yticklabels=scripts,
        cbar_kws={'label': '5-Way 5-Shot Accuracy (%)', 'shrink': 0.85},
        linewidths=0.6,
        linecolor='white',
        annot_kws={'size': 7.5},
        ax=ax,
        vmin=95.0,
        vmax=100.0
    )

    # Highlight diagonal (withheld from training)
    for i in range(len(scripts)):
        ax.add_patch(plt.Rectangle((i, i), 1, 1, fill=False, edgecolor='#d95f02', lw=2.0))

    ax.set_xlabel('Evaluated Script (Novel Classes)', fontsize=8.5)
    ax.set_ylabel('Withheld Script (Absent from Training)', fontsize=8.5)
    ax.tick_params(axis='x', rotation=45)
    ax.tick_params(axis='y', rotation=0)

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / 'fig_loso_matrix.pdf')
    fig.savefig(FIG_DIR / 'fig_loso_matrix.png', dpi=300)
    plt.close()
    print("    -> Saved fig_loso_matrix.pdf")

# -------------------------------------------------------------------------
# Figure 6: Synthetic Degradation Robustness across Severities
# -------------------------------------------------------------------------
def make_fig_degradation(summary):
    print("[*] Generating fig_degradation_per_corruption.pdf...")
    sev = [0.0, 0.25, 0.5, 0.75, 1.0]
    types = [
        ('erosion', 'Stroke erosion'),
        ('illumination', 'Illumination'),
        ('noise', 'Substrate noise'),
        ('ink_bleed', 'Ink bleed'),
        ('combined', 'Combined')
    ]
    cols = ['#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd', '#222222']

    fig, axs = plt.subplots(1, 2, figsize=(6.8, 2.7), sharey=True)
    models = [('ancestry-conv6-56px', 'Conv-6 (0.19M)'), ('ancestry-resnet12-56px', 'ResNet-12 (10.07M)')]

    for ax, (m, title) in zip(axs, models):
        clean_mean = summary[(m, 'degradation/clean')]['mean']
        clean_sd = summary[(m, 'degradation/clean')]['sd']

        for (t, lab), c in zip(types, cols):
            means = [clean_mean]
            sds = [clean_sd]
            for s in sev[1:]:
                k = (m, f'degradation/{t}/{s}')
                means.append(summary[k]['mean'])
                sds.append(summary[k]['sd'])

            means = np.array(means)
            sds = np.array(sds)
            ax.plot(sev, means, marker='o', ms=3.5, lw=1.8 if t == 'combined' else 1.3, color=c, label=lab)
            ax.fill_between(sev, means - sds, means + sds, color=c, alpha=0.15, lw=0)

        ax.text(0.04, 0.06, title, transform=ax.transAxes, fontsize=8.5, fontweight='bold')
        ax.set_xlabel('Severity $s$', fontsize=8.5)
        ax.set_xticks(sev)
        ax.grid(alpha=0.3, lw=0.5)

    axs[0].set_ylabel('5-Way 5-Shot Accuracy (%)', fontsize=8.5)
    axs[1].legend(fontsize=7.5, loc='lower left', bbox_to_anchor=(0.02, 0.12), frameon=False)

    fig.tight_layout(pad=0.4)
    fig.savefig(FIG_DIR / 'fig_degradation_per_corruption.pdf')
    fig.savefig(FIG_DIR / 'fig_degradation_per_corruption.png', dpi=300)
    plt.close()
    print("    -> Saved fig_degradation_per_corruption.pdf")

def make_fig_tsne(per_class=5, seed=0):
    """t-SNE of Conv-6 (seed 0) embeddings: five original glyphs of every class of all seven scripts."""
    import sys
    import torch
    from sklearn.manifold import TSNE

    sys.path.insert(0, str(REPO))
    from lipi.data import SCRIPTS, load_glyphs, script_classes
    from lipi.jobs import load_checkpoint
    from lipi.models import embed

    print("[*] Generating tsne_post_training_cognates.pdf...")
    device = torch.device('cpu')
    model, _ = load_checkpoint(f'ancestry-conv6-56px-s{seed}', device)
    classes = [c for s in SCRIPTS for c in script_classes(s)]
    glyphs = load_glyphs(classes, 56)
    keep, taken = [], {}
    for i, (label, original) in enumerate(zip(glyphs.labels, glyphs.is_original)):
        if original and taken.get(label, 0) < per_class:
            keep.append(i)
            taken[label] = taken.get(label, 0) + 1
    feats = embed(model, glyphs.images[keep], device).numpy()
    xy = TSNE(n_components=2, perplexity=30, random_state=42, init='pca').fit_transform(feats)
    names = [glyphs.class_names[glyphs.labels[i]] for i in keep]
    script = [n.split('/')[0] for n in names]
    char = [n.split('/')[1] for n in names]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 3.2))
    cmap = plt.get_cmap('tab10')
    for k, s in enumerate(SCRIPTS):
        idx = [i for i, v in enumerate(script) if v == s]
        a1.scatter(xy[idx, 0], xy[idx, 1], s=4, color=cmap(k), alpha=0.75, linewidths=0, label=s.capitalize())
    highlight = ['ka', 'ma', 'la', 'sa', 'ta']
    other = [i for i, c in enumerate(char) if c not in highlight]
    a2.scatter(xy[other, 0], xy[other, 1], s=3, color='#d9d9d9', alpha=0.5, linewidths=0, label='other')
    cset = plt.get_cmap('Set1')
    for k, c in enumerate(highlight):
        idx = [i for i, v in enumerate(char) if v == c]
        a2.scatter(xy[idx, 0], xy[idx, 1], s=10, color=cset(k), edgecolors='black', linewidths=0.3, label=f'/{c}/')
    for ax, title in ((a1, '(a) by script'), (a2, '(b) five characters, all scripts')):
        ax.set_xticks([]); ax.set_yticks([])
        ax.text(0.01, 0.99, title, transform=ax.transAxes, va='top', fontsize=8.5)
        for sp in ax.spines.values():
            sp.set_color('0.7')
    a1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=4, frameon=False, fontsize=6.5,
              markerscale=2.5, handletextpad=0.1, columnspacing=0.6)
    a2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=6.5,
              markerscale=1.5, handletextpad=0.1, columnspacing=0.6)
    fig.tight_layout(pad=0.3, w_pad=2.0)
    fig.savefig(FIG_DIR / 'tsne_post_training_cognates.pdf')
    fig.savefig(FIG_DIR / 'tsne_post_training_cognates.png', dpi=300)
    plt.close()
    print("    -> Saved tsne_post_training_cognates.pdf")


def main():
    print("=" * 60)
    print("GENERATING REVISED PUBLICATION FIGURES")
    print("=" * 60)
    summary = load_summary()
    genealogy = load_genealogy()

    make_fig_resolution(summary)
    make_fig_convergence()
    make_fig_structural_matrix(genealogy)
    make_fig_tree_vs_structure(genealogy)
    make_fig_loso_matrix(genealogy)
    make_fig_degradation(summary)
    make_fig_tsne()

    print("=" * 60)
    print("✓ ALL FIGURES SUCCESSFULLY GENERATED!")
    print("=" * 60)

if __name__ == '__main__':
    main()

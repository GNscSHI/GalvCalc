"""Reproduce SI Fig. S9 from saved, matched test predictions."""
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parent
MODELS = ['XGB_Wang_settings_refit', 'TabPFN_2.2.1']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path('paper_output'))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    files = ['xgb_predictions.csv', 'tabpfn_predictions.csv', 'xgb_metrics.csv', 'tabpfn_metrics.csv']
    predictions = pd.concat([pd.read_csv(BASE/'data'/f) for f in files[:2]])
    metrics = pd.concat([pd.read_csv(BASE/'data'/f) for f in files[2:]])
    metrics = metrics[metrics.model.isin(MODELS)]
    for seed in [42, 43, 44]:
        groups = [predictions[(predictions.model == model) & (predictions.seed == seed)].sort_values('row_0based') for model in MODELS]
        assert len(groups[0]) == len(groups[1]) == 206
        assert groups[0].row_0based.tolist() == groups[1].row_0based.tolist()
        assert np.allclose(groups[0].DFT_Eads_eV, groups[1].DFT_Eads_eV)
        for model, group in zip(MODELS, groups):
            error = np.abs(group.DFT_Eads_eV - group.predicted_Eads_eV).mean()
            assert np.isclose(error, metrics[(metrics.model == model) & (metrics.seed == seed)].MAE_eV.iloc[0])
    shown = predictions[(predictions.seed == 42) & predictions.model.isin(MODELS)]
    plt.rcParams.update({'font.family': 'Times New Roman', 'mathtext.fontset': 'stix',
                         'font.size': 11, 'axes.linewidth': 1, 'xtick.direction': 'in',
                         'ytick.direction': 'in', 'pdf.fonttype': 42, 'svg.fonttype': 'none'})
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.15))
    fig.subplots_adjust(left=.10, right=.985, bottom=.18, top=.88, wspace=.30)
    values = np.r_[shown.DFT_Eads_eV, shown.predicted_Eads_eV]
    low = np.floor(values.min()*2)/2 - .1
    high = np.ceil(values.max()*2)/2 + .1
    for ax, model, title, color, label in zip(axes, MODELS,
            ['XGB (Wang et al.)', 'TabPFN'], ['#B5663B', '#306C9D'], ['a', 'b']):
        group = shown[shown.model == model]
        row = metrics[(metrics.model == model) & (metrics.seed == 42)].iloc[0]
        ax.plot([low, high], [low, high], '--', color='.5', lw=.9, zorder=1)
        ax.scatter(group.DFT_Eads_eV, group.predicted_Eads_eV, s=15, color=color,
                   alpha=.65, edgecolor='white', linewidth=.25, zorder=2)
        ax.set(xlim=(low, high), ylim=(low, high), title=title,
               xlabel=r'DFT $E_{\mathrm{ads}}$ (eV)', ylabel=r'Predicted $E_{\mathrm{ads}}$ (eV)')
        ax.set_aspect('equal')
        ax.text(.05, .95, f'MAE = {row.MAE_eV:.3f} eV\n$R^2$ = {row.R2:.3f}',
                transform=ax.transAxes, va='top', fontsize=10)
        ax.text(-.20, 1.07, label, weight='bold', fontsize=14, transform=ax.transAxes)
    for suffix in ['png', 'pdf', 'svg']:
        fig.savefig(args.output/f'Fig_S9_ML.{suffix}', dpi=600)
    plt.close(fig)
    shown.to_csv(args.output/'Fig_S9_parity_source.csv', index=False)
    metrics.to_csv(args.output/'Fig_S9_holdout_metrics.csv', index=False)
    means = metrics.groupby('model').MAE_eV.mean()
    manifest = dict(source_sha256={f: hashlib.sha256((BASE/'data'/f).read_bytes()).hexdigest() for f in files},
        parity_seed=42, n_test=206, mean_MAE_eV=means.to_dict(),
        mean_MAE_reduction_percent=100*(1-means[MODELS[1]]/means[MODELS[0]]),
        scope='Supplemented data, matched sample holdouts. No compound-disjoint validation.',
        retraining=False)
    (args.output/'Fig_S9_manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
    print(json.dumps(manifest['mean_MAE_eV']))


if __name__ == '__main__':
    main()

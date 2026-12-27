"""Reproduce the supplied Nd/La k=1 and corrected-k cached current scans.

Uses the last nonempty plotting cells verbatim, including their three-point
linear Savitzky-Golay display smoothing. Raw 25-point data and actual plotted
coordinates are exported separately; quantitative data are never smoothed.
"""
from pathlib import Path
import argparse,hashlib,json,os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .reproduce_original import execute,DropSave,save

BASE=Path(__file__).resolve().parent

def reproduce(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True);inputs=[];notebooks=[]
    old=Path.cwd()
    try:
        os.chdir(BASE/'data')
        for phase,nb,k,cell,panel in [('Mg3Nd','Mg3Nd_plot_all',2,8,'Fig4c'),
                                       ('Mg12La','Mg12La_plot_all',3,6,'Fig4d')]:
            scans={}
            for factor in [1,k]:
                file=BASE/'data'/f'{phase}_wt_E_all_25_k{factor}_ulti.json'
                rows=json.loads(file.read_text(encoding='utf8'));inputs.append(file)
                assert len(rows)==25
                assert np.allclose([r['nd_wt_percent'] for r in rows],np.linspace(0,6,25))
                assert all(r['max_I_corr'] is not None and np.isfinite(r['max_I_corr']) for r in rows)
                scans[factor]=rows
                table=pd.DataFrame(rows)
                table['icorr_A_cm2']=10**table.max_I_corr
                table['potential_reference']='SCE'
                table.to_csv(output/f'{panel}_k{factor}_scan.csv',index=False)
                if factor==k:
                    table.to_csv(output/f'{panel}_scan.csv',index=False)
            assert np.allclose([r['vol_fraction'] for r in scans[k]],
                               np.array([r['vol_fraction'] for r in scans[1]])*k)
            scope={'np':np,'pd':pd,'plt':plt};plt.close('all')
            execute(nb,cell,scope,DropSave());fig=plt.gcf()
            matplotlib.rcParams['pdf.fonttype']=42;matplotlib.rcParams['svg.fonttype']='none'
            # Compare the line coordinates to the original plotting cell's output.
            lines=fig.axes[0].lines
            assert np.allclose(lines[0].get_ydata(),scope['y1_smooth'])
            assert np.allclose(lines[1].get_ydata(),scope[f'y{k}_smooth'])
            # Preserve both k curves in S8. Fig. 4 shows only the adjusted scan.
            save(fig,output,"FigS8"+panel[-1])
            ax=fig.axes[0]
            lines[0].remove()
            ax.lines[0].set(linestyle="-",label="Calculated")
            if panel=="Fig4c":
                # Approximate ordinate digitized from the manuscript panel.
                scope["data_all"]["Yuan et al."]=[(3.0,20.6)]
                ax.scatter([3.0],[20.6],label="Yuan et al.",marker="s",s=50,color="#A2D3A3")
            else:
                from matplotlib.markers import MarkerStyle
                tri=MarkerStyle("^")
                ax.collections[1].set_paths([tri.get_path().transformed(tri.get_transform())])
                ax.collections[1].set_color("#95BAC9")
            ax.legend(fontsize=18,frameon=False,loc="upper left")
            experiments=[dict(reference=label,solute_wt_percent=x,icorr_uA_cm2=y)
                         for label,points in scope['data_all'].items() for x,y in points]
            pd.DataFrame(experiments).to_csv(output/f'{panel}_experiments.csv',index=False)
            save(fig,output,panel)
            notebooks.append(BASE/'source_notebooks'/f'{nb}.json')
    finally:os.chdir(old);plt.close('all')
    manifest=dict(source='Supplied cached composition scans and original final plotting cells',
        points_per_scan=25,potential_reference='SCE',
        plotting_smoothing=dict(method='Savitzky-Golay',window_length=3,polynomial_order=1),
        quantitative_values='unsmoothed supplied data',
        source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs+notebooks})
    (output/'composition_scan_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('paper_output'))
    args=parser.parse_args();reproduce(args.output.resolve())
    print('Saved supplied Nd/La scans, original-style panels and experimental coordinates.')

if __name__=='__main__':main()

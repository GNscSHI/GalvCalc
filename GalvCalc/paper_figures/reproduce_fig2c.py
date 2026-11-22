"""Render the author's Fig. 2c source with its corrected SHE label.

Only the potential-axis label is corrected. Potential arrays, kinetic
parameters, currents and visual settings are taken from the source cells.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .reproduce_original import execute,DropSave,save

BASE=Path(__file__).resolve().parent

def reproduce(output):
    output=Path(output);output.mkdir(parents=True,exist_ok=True)
    plt.close('all');scope={'np':np,'plt':plt}
    execute('second_phase_comparison',0,scope,DropSave())
    execute('second_phase_comparison',11,scope,DropSave())
    fig=plt.gcf();ax=fig.axes[0]
    assert ax.get_ylabel()=='E (V vs. SHE)'
    assert len(ax.lines)==10
    # The original notebook plots U_c directly: no reference-potential shift.
    for line in ax.lines:assert np.allclose(line.get_ydata(),np.linspace(-3,0,3000))
    matplotlib.rcParams['pdf.fonttype']=42;matplotlib.rcParams['svg.fonttype']='none'
    save(fig,output,'Fig2c_SHE')
    source=BASE/'source_notebooks/second_phase_comparison.json'
    manifest=dict(potential_reference='SHE',label_only_correction=True,
        numerical_inputs_changed=False,figure_assembled=False,
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (output/'Fig2c_SHE_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
    return manifest

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=Path('paper_output'))
    args=parser.parse_args();reproduce(args.output.resolve())
    print('Rendered original Fig2c coordinates with the corrected SHE axis label.')

if __name__=='__main__':main()

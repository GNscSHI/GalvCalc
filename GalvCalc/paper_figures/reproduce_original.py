# -*- coding: utf-8 -*-
"""Notebook plotting helpers and original-style Fig. 3 and Fig. 4 panels."""
from pathlib import Path
import ast,json,contextlib,io
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.container import BarContainer
from GalvCalc.polarization import ElectrodeParameters as EP,PolarizationCurvePlotter

BASE=Path(__file__).resolve().parent

def source(nb,cell):
    return json.loads((BASE/'source_notebooks'/f'{nb}.json').read_text(encoding='utf8'))[str(cell)]

def execute(nb,cell,scope,transform=None):
    text=source(nb,cell).replace('matcorro.','GalvCalc.').replace(r'\regular',r'\mathregular')
    tree=ast.parse(text)
    if transform:tree=transform.visit(tree);ast.fix_missing_locations(tree)
    with contextlib.redirect_stdout(io.StringIO()):exec(compile(tree,f'{nb}:cell{cell}','exec'),scope)

class DropSave(ast.NodeTransformer):
    def visit_Expr(self,node):
        if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr in {'savefig','show'}:return None
        return self.generic_visit(node)

class FixedLabelPlot(DropSave):
    def visit_Expr(self, node):
        call = node.value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) and call.func.attr == "tight_layout":
            return None  # Apply layout after moving the annotations.
        return super().visit_Expr(node)

    def visit_ImportFrom(self, node):
        return None if node.module == "adjustText" else node


def parity_panel(table, current_column, energy_column):
    execute("cal_plot", 4, {
        "exp_i0": table.log10_i0_experimental.to_numpy(),
        "cal_i0": table[current_column].to_numpy(),
        "cal_G": table[energy_column].to_numpy(),
        "adjust_text": lambda *args, **kwargs: None,
    }, FixedLabelPlot())
    fig = plt.gcf()
    coordinates = np.asarray(fig.axes[0].collections[0].get_offsets())
    np.testing.assert_allclose(coordinates, table[
        ["log10_i0_experimental", current_column]
    ].to_numpy(), rtol=0, atol=1e-10)
    return fig


def save(fig,out,name):
    for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}.{ext}',dpi=300,bbox_inches='tight')
    # Export the actual plotted line/scatter coordinates for reproducibility.
    records=[]
    for ai,ax in enumerate(fig.axes):
        for li,line in enumerate(ax.lines):
            try:
                x,y=np.asarray(line.get_xdata(),dtype=float),np.asarray(line.get_ydata(),dtype=float)
                records.extend(dict(axes=ai,artist=f'line{li}',label=line.get_label(),x=float(xx),y=float(yy)) for xx,yy in zip(x,y))
            except (TypeError,ValueError):pass
        for ci,c in enumerate(ax.collections):
            try:records.extend(dict(axes=ai,artist=f'scatter{ci}',label=c.get_label(),x=float(x),y=float(y)) for x,y in c.get_offsets())
            except (TypeError,ValueError):pass
        for bi, container in enumerate(ax.containers):
            if isinstance(container, BarContainer):
                records.extend(dict(
                    axes=ai, artist=f"bar{bi}", label=container.get_label(),
                    x=bar.get_x() + bar.get_width() / 2, y=bar.get_height(),
                ) for bar in container)
    if records:pd.DataFrame(records).to_csv(out/f'{name}_source.csv',index=False)
    plt.close(fig)

def fig3(out):
    # Source cell numbers correspond to the supplied notebook's zero-based cells.
    for cell,name in [(47,'Fig3a'),(46,'Fig3b')]:
        execute('test_10.4',cell,{'np':np,'pd':pd,'plt':plt},DropSave());save(plt.gcf(),out,name)
    for metal,cell,name in [('fe',45,'Fig3c'),('mg',43,'Fig3d')]:
        def params(*args,**kw):kw['kinetic_form']=metal;return EP(*args,**kw)
        # Adapt imports by supplying an explicit electrode factory, preserving
        # the original plot styling and numerical values in each source cell.
        text=source('test_10.4',cell)
        if metal=='fe':text=text.split('# 放大图',1)[0]
        text='\n'.join(l for l in text.splitlines() if not l.startswith('from matcorro.polarization import'))
        text=text.replace('matcorro.','GalvCalc.')
        tree=DropSave().visit(ast.parse(text));ast.fix_missing_locations(tree)
        scope={'np':np,'pd':pd,'plt':plt,'ElectrodeParameters':params,'PolarizationCurvePlotter':PolarizationCurvePlotter}
        with contextlib.redirect_stdout(io.StringIO()):exec(compile(tree,'original_polarization','exec'),scope)
        fig=scope['fig'];ax=fig.axes[0]
        # Use the final Fe values in cell45, not the earlier cell44 iteration.
        # Main-panel and inset ranges follow the source's final saved views.
        if metal=='fe':
            ax.set_xlim(-11,1);ax.set_xticks([-11,-7,-3,1])
            ax.set_ylim(-.6,.6);ax.set_yticks([-.6,-.2,.2,.6])
        ax.set_xticklabels([rf'$10^{{{int(t)}}}$' for t in ax.get_xticks()],fontfamily='Times New Roman',fontsize=20)
        ax.set_yticklabels([f'{t:g}' for t in ax.get_yticks()],fontfamily='Times New Roman',fontsize=20)
        # Source final artwork contains a zoom view. Reuse the same computed
        # line coordinates; adding the inset never changes the main data.
        inset=ax.inset_axes([.55,.56,.40,.37])
        for line in ax.lines:inset.plot(line.get_xdata(),line.get_ydata(),color=line.get_color(),ls=line.get_linestyle(),lw=.8)
        xr,yr=((-5,-3),(-.45,-.25)) if metal=='fe' else ((-6,-4),(-1.5,-1.3))
        inset.set(xlim=xr,ylim=yr);inset.set_xticks([xr[0],sum(xr)/2,xr[1]])
        inset.set_xticklabels([rf'$10^{{{int(t)}}}$' for t in inset.get_xticks()],fontsize=9)
        inset.set_yticks([yr[0],sum(yr)/2,yr[1]]);inset.tick_params(labelsize=9,direction='in')
        save(fig,out,name)

def fig4_adapter(scope,capture):
    def draw(I_a0,E_a0,I_c0,E_c0,A,style='diff_wt',alpha_c=None,title=None,legend=None,
             linspace=2000,fontsize=15,include_mg=True,correction=-.14,**kw):
        if style!='diff_wt':raise ValueError('Only the final source diff_wt panel is used.')
        scope['figure_set'](**kw);u=np.linspace(-3,0,linspace);she=u+.241
        plot=PolarizationCurvePlotter('SHE')
        def forward(a,ee,alpha,area,anode):
            ep=EP(a,ee,alpha,kinetic_form='mg')
            # Original plot shows the anodic/cathodic forward Tafel branches;
            # package BV kernels supply the exponent and electron conventions.
            bv=plot._butler_volmer_anode(she,ep,1.) if anode else plot._butler_volmer_cathode(she,ep,1.)
            f=96485/(8.314*300)
            reverse=a*np.exp(-(1-alpha)*2*f*(she-ee)) if anode else a*np.exp(alpha*f*(she-ee))
            return area*(bv+reverse if anode else bv-reverse)
        if include_mg:
            cur=forward(6e-23,-2.37,.55,.16,True)+forward(10**-8.1,-.61,.77,.84,False)
            plt.plot(np.log10(abs(cur)),u,lw=1.5,color='k')
        colors=['#989EDC','#96BAC9','#A2D3A3','#E1CA82','#F0C7C6']
        for w,areas in enumerate(A):
            cur=forward(I_a0[w],E_a0[w],.55,areas[0],True)
            alphas=alpha_c[w] if np.ndim(alpha_c[w]) else [alpha_c[w]]
            for i,i0 in enumerate(I_c0[w]):cur+=forward(i0,E_c0,.77 if i==0 else alphas[i-1],areas[i+1],False)
            plt.plot(np.log10(abs(cur)),u,lw=1.5,c=colors[w])
            capture.append(dict(alloy=legend[w+1],matrix_i0=I_a0[w],cathode_i0s=I_c0[w],areas=areas,alpha_second=alphas))
        plt.legend(legend,frameon=False,loc='upper left',prop={'family':'Times New Roman','weight':'light','size':12})
        return 0
    return draw

def polarization_panels(out):
    """Render Fig. 4a,b and the corresponding supplementary comparison."""
    scope={'np':np,'pd':pd,'plt':plt}
    tree=ast.parse(source('Al_Y_Zn_Nd_La_all',0))
    tree.body=[n for n in tree.body if isinstance(n,(ast.Import,ast.ImportFrom)) or isinstance(n,ast.FunctionDef) and n.name=='figure_set']
    exec(compile(tree,'original_style','exec'),scope)
    capture=[];scope['plot_polarization_curve']=fig4_adapter(scope,capture)
    execute('Al_Y_Zn_Nd_La_all',21,scope,DropSave())
    save(plt.gcf(),out,'Fig4a')
    execute('Al_Y_Zn_Nd_La_all',22,scope,DropSave());save(plt.gcf(),out,'Fig4b')
    (out/'Fig4a_notebook_inputs.json').write_text(json.dumps(capture,indent=2),encoding='utf8')
    # S10(a,c) share the Fig. 4a,b coordinates. Only panel b needs a new run.
    import shutil
    for source_name, panel in (("Fig4a","FigS10a"),("Fig4b","FigS10c")):
        for suffix in (".png", ".pdf", ".svg", "_source.csv"):
            shutil.copyfile(out/(source_name+suffix),out/(panel+suffix))

    calculated = []
    draw = fig4_adapter(scope, calculated)

    def draw_s10b(ia, ea, ic, ec, areas, *args, **kwargs):
        # Figure-specific log10(i0 / (A cm^-2)) and matrix anodic shares.
        # The ternary Mg3Nd term differs from that of binary Mg-3Nd.
        inputs = {
            "Mg-3Nd": (0.26625, [-9.177]),
            "Mg-1La": (0.7987, [-8.492]),
            "Mg-5Y-0.5Nd": (0.9912, [-7.550, -9.455]),
        }
        for j, name in enumerate(kwargs["legend"][1:]):
            share, log_i = inputs[name]
            matrix = 1 - sum(areas[j][2:])
            areas[j][:2] = [matrix*share, matrix*(1-share)]
            ic[j][1:] = [10**value for value in log_i]
        return draw(ia, ea, ic, ec, areas, *args, **kwargs)

    scope["plot_polarization_curve"] = draw_s10b
    execute("Al_Y_Zn_Nd_La_all",21,scope,DropSave())
    save(plt.gcf(),out,"FigS10b")
    (out/"FigS10b_inputs.json").write_text(json.dumps(calculated,indent=2),encoding="utf8")


def fig4(out):
    polarization_panels(out)
    from .reproduce_composition_scans import reproduce as reproduce_cached_scans
    reproduce_cached_scans(out)

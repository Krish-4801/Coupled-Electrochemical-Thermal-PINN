"""Plot measured TEC replicates against the corresponding TFHM simulation."""
from pathlib import Path
import argparse, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_data(path):
    d=pd.read_csv(path,skiprows=[*range(15),16]).dropna(axis=1,how='all')
    temp_source='LogTempMid' if 'LogTempMid' in d else 'LogTemp001' if 'LogTemp001' in d else 'LogTempPositive'
    return d.rename(columns={'Prog Time':'time_s','Voltage':'voltage_V','Current':'current_A',temp_source:'temperature_C'})


def longest_discharge_segment(current,time):
    use=np.asarray(current,float)<-0.01
    starts=np.where(use & ~np.r_[False,use[:-1]])[0]
    ends=np.where(use & ~np.r_[use[1:],False])[0]+1
    if len(starts)==0: return np.zeros(len(use),dtype=bool)
    start,end=max(zip(starts,ends),key=lambda ab:time[ab[1]-1]-time[ab[0]])
    mask=np.zeros(len(use),dtype=bool);mask[start:end]=True
    return mask


def make_plot(rate,temp,tec_root,dataset,out,exclude_outliers=True):
    folder=tec_root/'data'/f'{temp}degC'
    pattern=re.compile(rf'Cell(\d+)_([0-9]+p?[0-9]*)C_{temp}degC\.csv$')
    records=[]
    ignored_cells = {'791'} if exclude_outliers else set()
    for f in sorted(folder.glob('*.csv')):
        m=pattern.match(f.name)
        if not m or abs(float(m.group(2).replace('p','.'))-rate)>1e-9: continue
        if m.group(1) in ignored_cells: continue
        d=read_data(f); discharge=longest_discharge_segment(d['current_A'].to_numpy(float),d['time_s'].to_numpy(float))
        if not discharge.any(): continue
        td=d.loc[discharge,'time_s'].to_numpy(float); td=td-td[0]
        z=d.loc[discharge]
        records.append((m.group(1),td/3600,z['voltage_V'].to_numpy(float),z['temperature_C'].to_numpy(float)))
    if not records: raise RuntimeError(f'No discharge records for {rate:g}C at {temp}C')
    sim_path=dataset/f'{rate:g}C_{temp}degC'/'simulation.npz'
    if not sim_path.exists(): raise FileNotFoundError(sim_path)
    sim=np.load(sim_path); ts=sim['time_s']/3600; vs=sim['voltage_V']; Tsim=sim['temperature_K']-273.15

    fig,axes=plt.subplots(2,1,figsize=(10.5,8),sharex=True,constrained_layout=True)
    colors=plt.get_cmap('tab10').colors
    for idx,(cell,t,v,T) in enumerate(records):
        color=colors[idx%len(colors)]
        axes[0].plot(t,v,color=color,alpha=.72,lw=1.15,label=f'Cell {cell}')
        axes[1].plot(t,T,color=color,alpha=.72,lw=1.15,label=f'Cell {cell}')
    axes[0].plot(ts,vs,color='#171717',lw=2.5,label='TFHM simulation')
    axes[1].plot(ts,Tsim,color='#171717',lw=2.5,label='TFHM simulation')
    axes[0].set_ylabel('Terminal voltage (V)')
    axes[1].set_ylabel('Cell temperature (°C)')
    axes[1].set_xlabel('Time since discharge start (h)')
    axes[0].set_title(f'LG M50 discharge: {rate:g}C, {temp}°C ambient — TEC measurements vs Ayush TFHM')
    for ax in axes:
        ax.grid(True,alpha=.25)
        ax.legend(ncol=3,frameon=False,fontsize=9,loc='best')
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=180,bbox_inches='tight')
    plt.close(fig)
    print(f'Saved {out} (plotted {len(records)} cell replicates)')


p=argparse.ArgumentParser();p.add_argument('--rate',type=float,default=1.0);p.add_argument('--temperature',type=int,default=25);p.add_argument('--tec-root',type=Path,default=Path('.tec-reduced-model'));p.add_argument('--dataset',type=Path,default=Path('dataset'));p.add_argument('--output',type=Path);p.add_argument('--include-outliers',action='store_true',default=False);a=p.parse_args()
out=a.output or Path('visualizations')/f'tec_vs_tfhm_{a.rate:g}C_{a.temperature}C.png'
make_plot(a.rate,a.temperature,a.tec_root,a.dataset,out,exclude_outliers=not a.include_outliers)


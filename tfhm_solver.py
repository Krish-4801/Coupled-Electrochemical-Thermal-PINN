"""PyBaMM solve/export helpers for Ayush TFHM cases."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pybamm
from tfhm_model import TFHMLithiumIonModel, make_geometry_and_mesh
from tfhm_parameters import PARAMETERS, initial_voltage

CORE_CASES = [(0.5,25),(1.0,25),(2.0,25),(1.0,0),(1.0,10)]


def tec_inventory(root: Path):
    """Read experimental CSV headers/metadata into observed (C-rate,temp) pairs."""
    import re
    out=[]
    for f in sorted((root/'data').glob('*degC/*.csv')):
        m=re.search(r'Cell(\d+)_([0-9]+p?[0-9]*)C_([0-9]+)degC',f.name)
        if not m: continue
        cell,rate,temp=m.groups()
        out.append({'cell_id':cell,'rate_C':float(rate.replace('p','.')),'temperature_C':int(temp),'path':str(f)})
    return out


def run_case(rate_C: float, temperature_C: float, resolution: int=1, dt_s: float=10.0):
    model=TFHMLithiumIonModel(temperature_C+273.15,resolution)
    geometry,submesh,var_pts,spatial=make_geometry_and_mesh(resolution)
    mesh=pybamm.Mesh(geometry,submesh,var_pts)
    pybamm.Discretisation(mesh,spatial).process_model(model)
    solver=pybamm.IDAKLUSolver(atol=1e-8,rtol=1e-6)
    current=rate_C*PARAMETERS['capacity_Ah']
    # Stop at cutoff; fixed-duration upper bound leaves cutoff event handling to PyBaMM.
    t_end=3600/rate_C*1.25
    sol=solver.solve(model,np.arange(0,t_end+dt_s,dt_s),inputs={'Applied current [A]':current,'Ambient temperature [K]':temperature_C+273.15})
    return model,sol,mesh,{'rate_C':rate_C,'temperature_C':temperature_C,'current_A':current,'resolution':resolution,'dt_s':dt_s,'solver':'IDAKLUSolver','atol':1e-8,'rtol':1e-6}


def _get(sol,name): return np.asarray(sol[name].entries)


def export_case(model,sol,mesh,scenario,out_dir: Path):
    out_dir.mkdir(parents=True,exist_ok=True)
    t=np.asarray(sol.t)
    xname=['Negative electrode coordinate [m]','Separator coordinate [m]','Positive electrode coordinate [m]']
    # Export the complete composite-domain profiles along with each region's coordinate.
    arrays={'time_s':t}
    for var in ['Solid lithium concentration [mol.m-3]','Electrolyte concentration [mol.m-3]','Log electrolyte concentration [-]','Solid potential [V]','Electrolyte potential [V]','Intercalation current density [A.m-3]']:
        key={'Solid lithium concentration [mol.m-3]':'solid_concentration','Electrolyte concentration [mol.m-3]':'electrolyte_concentration','Log electrolyte concentration [-]':'log_electrolyte_concentration','Solid potential [V]':'solid_potential','Electrolyte potential [V]':'electrolyte_potential','Intercalation current density [A.m-3]':'reaction_current_density'}[var]
        arrays[key]=_get(sol,var)
    for var,key in zip(xname,['x_negative_m','x_separator_m','x_positive_m']):
        coord=_get(sol,var)
        arrays[key]=coord[:,0] if coord.ndim > 1 else coord.reshape(-1)
    for var,key in [
        ('Terminal voltage [V]','voltage_V'),
        ('Cell temperature [K]','temperature_K'),
        ('Applied current [A]','current_A'),
        ('SOC by nominal-capacity coulomb count [-]','soc_nominal'),
        ('Heat generation [W]','heat_generation_W'),
        ('Negative integrated reaction current [A]','negative_reaction_current_A'),
        ('Positive integrated reaction current [A]','positive_reaction_current_A'),
        ('Reversible entropic heat [W]','heat_reversible_W'),
        ('Irreversible heat [W]','heat_irreversible_W'),
        ('Contact resistance heat [W]','heat_contact_W'),
        ('Reaction overpotential heat [W]','heat_reaction_W'),
        ('Entropic temperature derivative [V.K-1]','entropic_derivative_V_K'),
    ]:
        if var in sol.all_models[0].variables:
            arrays[key]=_get(sol,var).reshape(-1)
    np.savez_compressed(out_dir/'simulation.npz',**arrays)
    meta={'scenario':scenario,'parameters':PARAMETERS,'initial_ocv_at_reference_temperature_V':initial_voltage(),'mesh':{'points_per_region':{'negative':len(arrays['x_negative_m']),'separator':len(arrays['x_separator_m']),'positive':len(arrays['x_positive_m'])},'coordinate_names':['x_negative_m','x_separator_m','x_positive_m']},'solver':scenario,'correction_notes':[
      'Paper 296 K reference is retained despite 25 C wording.',
      'Initial electrolyte potential is shifted by -U_n to make zero initial Butler-Volmer overpotential with the specified solid-potential gauge.',
      'Published solid interface flux is implemented as region-averaged source terms; this preserves integrated source contribution but not pointwise interface flux.',
      'Electrolyte transport uses conservative divergence of concentration-dependent fluxes with corrected conductivity coupling.',
      'A 1e-20 numerical solid conductivity and diffusivity are used in the inactive separator with continuous Laplace potential interpolation.',
      'Entropic coefficient fits are interpreted in mV/K and converted to V/K before thermal coupling.',
      'No electrolyte activation energy is provided; printed concentration transport functions are used without additional temperature scaling.',
      'SOC is nominal-capacity coulomb count from the specified initial state; stoichiometric capacity bounds are not reported.'
    ],'arrays':{k:str(v.dtype) for k,v in arrays.items()},'array_units':{
      'time_s':'s','x_negative_m':'m','x_separator_m':'m','x_positive_m':'m',
      'solid_concentration':'mol m-3','electrolyte_concentration':'mol m-3','log_electrolyte_concentration':'dimensionless',
      'solid_potential':'V','electrolyte_potential':'V','reaction_current_density':'A m-3',
      'voltage_V':'V','temperature_K':'K','current_A':'A','soc_nominal':'dimensionless',
      'heat_generation_W':'W','negative_reaction_current_A':'A','positive_reaction_current_A':'A',
      'heat_reversible_W':'W','heat_irreversible_W':'W','heat_contact_W':'W','heat_reaction_W':'W',
      'entropic_derivative_V_K':'V K-1'
    }}
    (out_dir/'metadata.json').write_text(json.dumps(meta,indent=2,default=str))


def generate(output=Path('dataset'),tec_root=Path('.tec-reduced-model'),resolution=1,dt_s=30.0,overwrite=False):
    records=tec_inventory(tec_root)
    extra=sorted({(r['rate_C'],r['temperature_C']) for r in records}-set(CORE_CASES))
    cases=[(r,t,'ayush_core') for r,t in CORE_CASES]+[(r,t,'tec_extension') for r,t in extra]
    (output/'tec_inventory.json').write_text(json.dumps(records,indent=2))
    for rate,temp,kind in cases:
        name=f'{rate:g}C_{temp}degC'
        if not overwrite and (output/name/'simulation.npz').exists():
            print(name,'already generated; skipping',flush=True)
            continue
        model,sol,mesh,settings=run_case(rate,temp,resolution,dt_s)
        settings['case_type']=kind
        export_case(model,sol,mesh,settings,output/name)
        print(name,sol.termination,flush=True)


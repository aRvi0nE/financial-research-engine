"""Exercise the active adapter and joint inference, not a second runner."""
from pathlib import Path
from research.general.selection_pipeline import make_adapter, _entries
from research.general.parameter_refinement import coarse_configs
from research.general.inference import test_family

def screen(data,strategy,protocol,out):
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    adapter=make_adapter(strategy,protocol)
    bank={}; plan=[]
    for i,grid in enumerate(adapter.grids):
        for c,item in _entries(grid,coarse_configs(grid.study)).items():
            bank[f"{i}/{c}"]=item
            plan.extend((r,f"{i}/{c}",h) for r in grid.study.representations
                        for h in grid.study.return_windows if adapter.allowed(r,item["value"]))
    frozen=adapter.freeze(data,out)
    panels,targets,_=adapter.observations(data.loc[:frozen["evaluation_end"]],frozen,bank)
    return panels,targets,test_family(panels,targets,plan,protocol)

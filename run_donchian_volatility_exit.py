"""Compare independent early-exit variants using the unchanged research engine."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
import pandas as pd

from research.general import run_engine, ExecutionSpec
from research.general.weight_validation import compare_sharpes
from research.general.execution import sharpe
from research.hawkes_study import _load_training, DEFAULT_SOURCE
from strategies.definitions import donchian_spec
from strategies.volatility_donchian import volatility_indicators
from strategies.volatility_exit_donchian import volatility_exit_donchian_spec


def _read_daily(folder):
    df = pd.read_csv(Path(folder)/"daily.csv",index_col=0)
    df.index = pd.to_datetime(df.index,utc=True)
    return df


def compare(source):
    source = Path(source)
    if not source.is_dir():
        raise ValueError("Use the existing original split folder; no test partition is needed.")
    # Only train.csv and its original summary are read for the auxiliary gates.
    minute,_ = _load_training(source)
    gates = volatility_indicators(minute)
    del minute
    base = donchian_spec()
    print("Donchian candles:",base.frequencies,flush=True)
    execution = ExecutionSpec(position="long_cash")
    specs = [("Donchian",base),
             ("Donchian + Hawkes exit",volatility_exit_donchian_spec("hawkes",gates.hawkes,base)),
             ("Donchian + EWMA exit",volatility_exit_donchian_spec("ewma",gates.ewma,base))]
    data, rows = {},[]
    for name,spec in specs:
        print(f"\n=== {name} ===",flush=True)
        # Default wrapper performs the existing weight search and significance
        # validation; no extra volatility weights are optimized.
        folder = run_engine(source,spec,execution,stage="development")
        d = _read_daily(folder)
        if data:
            ref = data["Donchian"]
            if not d.index.equals(ref.index) or not np.array_equal(d.buy_and_hold,ref.buy_and_hold):
                raise ValueError("Strategies did not use identical evaluation days/prices.")
        data[name] = d
        sr = sharpe(d.strategy)
        rows.append(dict(strategy=name,net_sharpe=sr,result_folder=str(Path(folder).resolve())))
    reference = data["Donchian"].strategy
    tests = []
    for row in rows[1:]:
        t = compare_sharpes(reference,data[row["strategy"]].strategy,True)
        tests.append(t)
        row["delta_sharpe"] = t["delta_sharpe"]
        row["nominal_p"] = t["p_value"]
    # Holm correction for the two predefined improvements over original.
    rank = sorted(range(2),key=lambda j: (1. if tests[j]["p_value"] is None else tests[j]["p_value"],j))
    last = 0.
    for i,j in enumerate(rank):
        pv = tests[j]["p_value"]
        adjusted = max(last,min(1.,(2-i)*(1. if pv is None else pv)))
        last = adjusted
        rows[j+1]["adjusted_p"] = adjusted if pv is not None else np.nan
        rows[j+1]["significant_improvement"] = bool(
            tests[j]["significant_improvement"] and adjusted<0.05)
    out = Path("results")/("donchian_volatility_exit_comparison_"+
                           datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ"))
    out.mkdir(parents=True,exist_ok=False)
    report = pd.DataFrame(rows)
    report.to_csv(out/"comparison.csv",index=False)
    eq = pd.DataFrame({name:d.strategy for name,d in data.items()})
    eq["Buy and hold"] = data["Donchian"].buy_and_hold
    eq.to_csv(out/"daily.csv")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,ax = plt.subplots(figsize=(12,6))
    for name,color in zip(eq.columns,("#2668b8","#159447","#9333ea","#ea580c")):
        ax.plot(eq.index,eq[name],label=name,color=color)
    ax.axhline(1.,color="grey",ls="--",lw=.8)
    ax.set(title="Development — Donchian volatility early exits, net of modeled costs",
           ylabel="Equity (initial capital = 1)",xlabel="Evaluation date (UTC)")
    ax.legend()
    ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(out/"equity.png",dpi=180)
    plt.close(fig)
    print(report.drop(columns="result_folder").to_string(index=False),flush=True)
    print("Reserved test partition not opened. Results:",out.resolve(),flush=True)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default=DEFAULT_SOURCE)
    args = parser.parse_args()
    compare(args.data)

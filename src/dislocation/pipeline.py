"""Per-file energy tables with checkpointing.

Each dataset has one CSV in results/tables/. Files already present in the table are not
recomputed, so a long run can be interrupted and resumed, and notebooks run in seconds
once the tables exist. Delete a table to recompute it from the raw data.
"""
import sys
import time

import pandas as pd

from .datasets import DATASETS, TABLES, load_dataset
from .energy import stored_energy


def energy_table(key, pbc_orders=(0, 1, 2), ana_orders=(0, 1, 2), n_mc=50_000,
                 r0_factor=2.7, limit=None, verbose=True):
    TABLES.mkdir(parents=True, exist_ok=True)
    path = TABLES / f"energy_{key}.csv"
    cols = [f"PBC_{n}" for n in pbc_orders] + [f"ANA_x{n}" for n in ana_orders]
    table = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["file", "index"] + cols)
    missing = [c for c in cols if c not in table.columns]
    if missing:
        raise ValueError(f"{path.name} lacks columns {missing}; delete it to recompute")
    done = set(table["file"])
    cfgs = load_dataset(key, limit)
    todo = [c for c in cfgs if c.name not in done]
    t0 = time.time()
    for i, cfg in enumerate(todo, 1):
        res = stored_energy(cfg, n_mc=n_mc, seed_offset=DATASETS[key]["seed_offset"],
                            r0_factor=r0_factor, pbc_orders=pbc_orders, ana_orders=ana_orders)
        row = pd.DataFrame([{"file": cfg.name, "index": cfg.index, **res}])
        table = row if table.empty else pd.concat([table, row], ignore_index=True)
        table.sort_values("index").to_csv(path, index=False)
        if verbose:
            print(f"[{key}] {i}/{len(todo)} {cfg.name}  {time.time() - t0:.0f} s", flush=True)
    names = {c.name for c in cfgs}
    table = table[table["file"].isin(names)].sort_values("index").reset_index(drop=True)
    return table


if __name__ == "__main__":
    key = sys.argv[1]
    if key.startswith("dipoles") and key != "dipoles_fixed":
        energy_table(key, pbc_orders=(), ana_orders=(0, 1, 2))
    else:
        energy_table(key)

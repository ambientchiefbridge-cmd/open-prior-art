# Copyright 2026 Open Prior Art Contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0

"""Reproducible benchmark comparing Tanimoto-audited stratified scaffold splitting
against stratified random CV and standard greedy Bemis-Murcko scaffold splitting."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import sys

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from scaffold_splitter import (
    TanimotoAuditedScaffoldSplitter,
    generate_synthetic_congeneric_dataset,
    standard_bemis_murcko_cv,
    stratified_random_cv,
)


def main() -> None:
    records = generate_synthetic_congeneric_dataset(n_series=16, mols_per_series=24, seed=20261216)

    runs = [
        stratified_random_cv(records, n_folds=5, seed=20261216)[1],
        standard_bemis_murcko_cv(records, n_folds=5)[1],
        TanimotoAuditedScaffoldSplitter(n_folds=5, tau_max=0.65).split(records)[1],
        TanimotoAuditedScaffoldSplitter(n_folds=5, tau_max=0.55).split(records)[1],
    ]

    print(
        f"{'Splitter':<44} {'ScafOv':>6} {'MaxTan':>7} {'MeanNN':>7} "
        f"{'Leak%':>6} {'LblDev':>7} {'SizeStd':>7} {'kNNAcc':>7} {'ms':>7}"
    )
    print("-" * 108)
    for r in runs:
        print(
            f"{r.splitter_name:<44} {r.exact_scaffold_overlaps:>6d} "
            f"{r.max_cross_fold_tanimoto:>7.4f} {r.mean_nn_cross_fold_tanimoto:>7.4f} "
            f"{r.pct_test_ge_tau:>6.2f} {r.label_rate_max_dev:>7.4f} "
            f"{r.fold_size_std:>7.2f} {r.knn_cv_accuracy:>7.4f} {r.runtime_ms:>7.2f}"
        )

    print("\nJSON_RESULTS_BEGIN")
    print(json.dumps([asdict(r) for r in runs], indent=2))
    print("JSON_RESULTS_END")


if __name__ == "__main__":
    main()

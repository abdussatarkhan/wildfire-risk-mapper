"""Unit & spatial validation tests for Wildfire Risk Mapper."""

import numpy as np
import pandas as pd
from scripts.modeling import SpatialBlockKFold, WildfireRiskModeler
from scripts.utils import load_config


def test_spatial_block_kfold_prevents_block_leakage():
    X = pd.DataFrame({"elevation_m": np.arange(50.0), "slope_degrees": np.arange(50.0) * 0.5})
    y = pd.Series([0, 1] * 25)
    groups = np.repeat(np.arange(10), 5)  # 10 distinct geographic blocks

    splitter = SpatialBlockKFold(n_splits=5, shuffle=True, random_state=42)
    splits = list(splitter.split(X, y, groups=groups))
    assert len(splits) == 5

    all_test = set()
    for train_idx, test_idx in splits:
        assert set(train_idx).isdisjoint(set(test_idx))
        assert set(groups[train_idx]).isdisjoint(set(groups[test_idx]))
        all_test.update(test_idx)
    assert len(all_test) == len(X)


def test_modeler_initialization_and_config():
    cfg = load_config()
    assert isinstance(cfg, dict)
    modeler = WildfireRiskModeler(config=cfg)
    assert "elevation_m" in modeler.feature_cols

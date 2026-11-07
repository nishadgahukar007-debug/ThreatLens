import numpy as np
import pandas as pd
import pytest

import data_prep
import config


def test_preprocessing_reuses_training_transformer_and_ignores_unknown_category():
    train = pd.DataFrame({"bytes": [10, 20, np.nan, 40],
                          "protocol": ["tcp", "udp", "tcp", "udp"]})
    transformed, tools = data_prep.fit_preprocessing(train)
    incoming = pd.DataFrame({"bytes": [30], "protocol": ["icmp"]})
    result = data_prep.apply_preprocessing(incoming, tools)
    assert transformed.shape[1] == result.shape[1]
    assert np.isfinite(result).all()


def test_missing_required_feature_raises():
    train = pd.DataFrame({"a": [1, 2, 3], "b": [4, 5, 6]})
    _, tools = data_prep.fit_preprocessing(train)
    with pytest.raises(ValueError, match="missing"):
        data_prep.apply_preprocessing(pd.DataFrame({"a": [1]}), tools)


def test_target_validation_requires_target_column():
    with pytest.raises(ValueError, match="target column"):
        data_prep.validate_training_frame(pd.DataFrame({"feature": [1, 2]}))


def test_label_mapping_is_binary(monkeypatch):
    monkeypatch.setattr(config, "LABEL_COL", "Attack Type")
    monkeypatch.setattr(config, "NORMAL_LABEL", "Normal Traffic")
    frame = pd.DataFrame({"feature": [1, 2], "Attack Type": ["Normal Traffic", "DoS"]})
    _, y = data_prep.split_x_y(frame)
    assert y.tolist() == [0, 1]

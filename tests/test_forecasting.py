import numpy as np
import pandas as pd
from traffic_forecasting import load_data, resample_data, prepare_data, inverse_target, ROOT, INTERVALS


def test_real_data_windows():
    frame = load_data(ROOT / "data/finalwithbus.xlsx")
    for hours in INTERVALS:
        sampled = resample_data(frame, hours)
        X_train, X_test, y_train, y_test, scaler, timestamps = prepare_data(sampled)
        assert X_train.shape[1:] == (30, 2)
        assert len(X_test) == len(y_test) == len(timestamps)
        np.testing.assert_allclose(inverse_target(y_test, scaler), sampled.loc[timestamps, "traffic_flow"])


def test_scaler_excludes_test_rows():
    frame = pd.DataFrame({"duration in traffic": np.arange(100), "traffic_flow": np.arange(100)},
                         index=pd.date_range("2023-01-01", periods=100, freq="h"))
    _, _, _, y_test, scaler, _ = prepare_data(frame, 10)
    assert scaler.data_max_[-1] == 81
    assert y_test[-1] > 1

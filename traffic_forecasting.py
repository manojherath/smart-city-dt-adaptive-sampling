"""Traffic-flow forecasting at multiple sampling intervals."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.preprocessing import MinMaxScaler

ROOT = Path(__file__).resolve().parent
FEATURES = ["duration in traffic", "traffic_flow"]
INTERVALS = (1, 2, 3, 5, 6)


def load_data(path):
    """Load the supplied workbook and validate the required columns."""
    frame = pd.read_excel(path)
    missing = set(["DateTime1", *FEATURES]) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    frame["DateTime1"] = pd.to_datetime(frame["DateTime1"], errors="raise")
    frame = frame.drop_duplicates().sort_values("DateTime1")
    return frame


def resample_data(frame, hours):
    """Average the two model features in each sampling interval."""
    return frame.set_index("DateTime1")[FEATURES].resample(f"{hours}h").mean().dropna()


def prepare_data(frame, time_steps=30, train_fraction=0.8, legacy=False):
    """Create chronological windows; fit scaling on training rows only by default."""
    if time_steps < 1 or not 0 < train_fraction < 1:
        raise ValueError("Invalid window length or training fraction")
    count = len(frame) - time_steps
    split = int(count * train_fraction)
    if split < 1 or count - split < 1:
        raise ValueError("Not enough observations for training and testing")
    values = frame[FEATURES].to_numpy(dtype=float)
    scaler = MinMaxScaler().fit(values if legacy else values[:time_steps + split])
    scaled = scaler.transform(values)
    X = np.array([scaled[i-time_steps:i] for i in range(time_steps, len(scaled))])
    y = scaled[time_steps:, -1]
    return X[:split], X[split:], y[:split], y[split:], scaler, frame.index[time_steps + split:]


def build_model(input_shape):
    """Construct the original two-layer LSTM architecture."""
    from tensorflow import keras

    model = keras.Sequential([
        keras.Input(shape=input_shape),
        keras.layers.LSTM(48, return_sequences=True, activation="relu"),
        keras.layers.LSTM(48),
        keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer="adam", loss="mean_squared_error")
    return model


def inverse_target(values, scaler):
    """Undo scaling for the traffic-flow feature."""
    return (np.asarray(values).reshape(-1) - scaler.min_[-1]) / scaler.scale_[-1]


def run_experiment(frame, intervals=INTERVALS, time_steps=30, epochs=30,
                   batch_size=12, seed=42, legacy=False):
    """Train one model per interval and return predictions and error metrics."""
    from tensorflow import keras

    predictions, metrics = [], []
    hourly_scaler = None
    if legacy:
        hourly_scaler = prepare_data(resample_data(frame, 1), time_steps, legacy=True)[4]
    for hours in intervals:
        keras.backend.clear_session()
        keras.utils.set_random_seed(seed)
        sampled = resample_data(frame, hours)
        X_train, X_test, y_train, y_test, scaler, timestamps = prepare_data(
            sampled, time_steps, legacy=legacy)
        model = build_model(X_train.shape[1:])
        model.fit(X_train, y_train, epochs=epochs, batch_size=batch_size, verbose=0)
        decoder = hourly_scaler if legacy else scaler
        actual = inverse_target(y_test, decoder)
        predicted = inverse_target(model.predict(X_test, verbose=0), decoder)
        mse = mean_squared_error(actual, predicted)
        predictions.append(pd.DataFrame({"timestamp": timestamps, "interval_hours": hours,
                                         "actual": actual, "predicted": predicted}))
        metrics.append({"interval_hours": hours, "MAE": mean_absolute_error(actual, predicted),
                        "MSE": mse, "RMSE": np.sqrt(mse), "test_samples": len(actual)})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(metrics)


def save_results(predictions, metrics, output, payload_kb=50.836):
    """Export numeric results and figures generated from this run."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    metrics = metrics.copy()
    metrics["bandwidth_kbps"] = payload_kb * 8 / (3600 * metrics["interval_hours"])
    predictions.to_csv(output / "predictions.csv", index=False)
    metrics.to_csv(output / "metrics.csv", index=False)
    fig, ax = plt.subplots(figsize=(10, 5))
    for hours, group in predictions.groupby("interval_hours"):
        if hours == 1:
            ax.plot(group.timestamp, group.actual, color="black", label="Hourly actual")
        ax.plot(group.timestamp, group.predicted, "--", label=f"{hours} h prediction")
    ax.set(xlabel="Date and time", ylabel="Traffic flow")
    ax.legend(); ax.grid(alpha=0.3); fig.autofmt_xdate(); fig.tight_layout()
    fig.savefig(output / "predictions.png", dpi=200); plt.close(fig)
    ax = metrics.set_index("interval_hours")[["MAE", "MSE", "RMSE"]].plot.bar(figsize=(8, 5))
    ax.set(xlabel="Sampling interval (hours)", ylabel="Error")
    ax.figure.tight_layout(); ax.figure.savefig(output / "errors.png", dpi=200); plt.close(ax.figure)
    fig, ax = plt.subplots(figsize=(8, 5))
    for metric in ("MAE", "MSE", "RMSE"):
        ax.plot(metrics[metric], metrics.bandwidth_kbps, "o-", label=metric)
    ax.set(xlabel="Error metric", ylabel="Estimated bandwidth (kbps)")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    fig.savefig(output / "bandwidth.png", dpi=200); plt.close(fig)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/finalwithbus.xlsx")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--intervals", nargs="+", type=int, choices=INTERVALS, default=INTERVALS)
    parser.add_argument("--time-steps", type=int, default=30)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--legacy", action="store_true", help="Use historical scaling behavior")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1:
        parser.error("Epochs and batch size must be positive")
    predictions, metrics = run_experiment(load_data(args.data), args.intervals,
        args.time_steps, args.epochs, args.batch_size, args.seed, args.legacy)
    print(save_results(predictions, metrics, args.output).to_string(index=False))


if __name__ == "__main__":
    main()

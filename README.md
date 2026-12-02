# Smart City Digital Twin: Adaptive Sampling

Research code for investigating the trade-off between traffic-flow prediction accuracy and communication bandwidth in a Smart City Digital Twin, using traffic observations from Issy-les-Moulineaux, France.

[![Paper](https://img.shields.io/badge/IEEE-CNSM%202024-blue)](https://doi.org/10.23919/CNSM62983.2024.10814627)

## Associated publication

M. Herath, M. Alvi, R. Minerva, H. Dutta, N. Crespi, and S. M. Raza, **Smart City Digital Twins: A Modular and Adaptive Architecture for Real-Time Data-Driven Urban Management**, 2024 20th International Conference on Network and Service Management (CNSM), Prague, Czech Republic, pp. 1–7.

[IEEE Xplore](https://ieeexplore.ieee.org/document/10814627) · [DOI](https://doi.org/10.23919/CNSM62983.2024.10814627)

This repository contains the traffic prediction and sampling-frequency experiments, not the complete Digital Twin architecture or an operational adaptive sampling controller.

## Methodology

1. Load and deduplicate historical traffic observations.
2. Aggregate traffic duration and traffic flow at 1, 2, 3, 5 and 6-hour intervals.
3. Construct sequences of 30 observations to predict the next traffic-flow value.
4. Train a separate LSTM at each interval using a chronological 80/20 split of sequences.
5. Evaluate MAE, MSE and RMSE, and estimate bandwidth as a function of sampling interval.

The original architecture is retained: two LSTM layers of 48 units each, followed by a sigmoid dense output; Adam optimizer, MSE loss, 30 epochs and batch size 12. The default experiment fits feature scaling on training observations only and decodes each interval with its own scaler. Predictions use observed preceding windows (one-step forecasting), not recursive multi-step forecasts. A 30-observation window spans different durations at different intervals, and test timestamps may differ across intervals.

## Historical results

The following values are preserved from the original plotting notebook. They are historical inputs to figures, **not newly reproduced results**.

| Sampling interval | MAE | MSE | RMSE |
| --- | ---: | ---: | ---: |
| 1 h | 0.154 | 0.049 | 0.221 |
| 2 h | 0.226 | 0.084 | 0.290 |
| 3 h | 0.471 | 0.393 | 0.627 |
| 5 h | 0.627 | 0.513 | 0.716 |
| 6 h | 0.744 | 0.733 | 0.856 |

![Historical error comparison](figures/bar5.png)

![Historical bandwidth–error comparison](figures/cost_bw_3.png)

The original notebook estimates bandwidth as `50.836 × 8 / (3600 × interval_hours)` kbps, assuming a fixed payload of 50.836 kB per transmission and excluding protocol overhead. This is a modeled communication cost, not a measured network throughput.

## Repository structure

```text
smart-city-dt-adaptive-sampling/
├── README.md
├── CITATION.cff
├── requirements.txt
├── requirements-dev.txt
├── traffic_forecasting.py
├── notebooks/traffic_forecasting.ipynb
├── data/                       # Original workbooks
├── figures/                    # Original experiment figures
├── archive/                    # Unmodified original script and notebook
└── tests/test_forecasting.py
```

## Installation

Use Python 3.11 in a virtual environment (recommended; dependency ranges are not a verified lockfile).

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Running the experiments

From the repository root:

```bash
python traffic_forecasting.py
```

A quick single-interval run:

```bash
python traffic_forecasting.py --intervals 1 --epochs 1
```

Optional historical scaling behavior (separate output directory):

```bash
python traffic_forecasting.py --legacy --output results-legacy
```

The default workflow exports `predictions.csv`, `metrics.csv`, `predictions.png`, `errors.png` and `bandwidth.png` to `results/`. Use `--help` for configuration options. A fixed random seed is used by default; exact numerical reproducibility across hardware and software versions is not guaranteed.

For the interactive notebook and tests:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
jupyter lab
```

Open `notebooks/traffic_forecasting.ipynb`.

## Data

- `data/finalwithbus.xlsx`: 727 rows in the supplied workbook, with timestamps, traffic-related measurements, weather and bus-duration fields. The model uses `DateTime1`, `duration in traffic` and `traffic_flow`.
- `data/Data for Plot.xlsx`: original plotting workbook with timestamp series and error summaries.

Dataset provenance, measurement units and redistribution terms were not supplied with the repository. Verify these before public distribution. Missing aggregate bins are dropped, as in the original implementation; windows can therefore span gaps.

## Reproducibility and archival notes

The original code fit scalers on the complete dataset and decoded every sampling interval using the hourly scaler. Both behaviors are corrected in the default pipeline; the `--legacy` flag retains them for comparison. The original notebook also inserts manually supplied predictions and uses hard-coded error values in figures. These have not been treated as fresh predictions or silently mixed into the new pipeline. Original figures, notebook outputs and workbooks are retained for traceability. The legacy mode does not guarantee exact paper replication because the original environment and random state were not provided.

## Citation

Please cite the associated publication when using this repository.

```bibtex
@inproceedings{herath2024smartcity,
  author = {Herath, Manoj and Alvi, Maira and Minerva, Roberto and Dutta, Hrishikesh and Crespi, Noel and Raza, Syed Mohsan},
  title = {Smart City Digital Twins: A Modular and Adaptive Architecture for Real-Time Data-Driven Urban Management},
  booktitle = {2024 20th International Conference on Network and Service Management (CNSM)},
  year = {2024},
  pages = {1--7},
  doi = {10.23919/CNSM62983.2024.10814627}
}
```

## License

No software license was supplied. A license has not been assigned during cleanup. Confirm code and data rights with the relevant rights holders before reuse or redistribution.

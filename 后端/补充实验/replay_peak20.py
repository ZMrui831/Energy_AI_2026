"""Reproduce the 20th experiment from frozen 19th-experiment outputs."""

import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="另存完整复算结果到指定目录")
    args = parser.parse_args()
    supplement_dir = Path(__file__).resolve().parent
    project_root = supplement_dir.parents[1]
    sys.path.insert(0, str(supplement_dir / "experiments"))

    import numpy as np
    import pandas as pd
    import panama_peak20 as experiment

    data = project_root / "data" / "frozen" / "audit_event_twin_6x6x9"
    experiment.V19 = data / "service_twin2_20261130_223307_faa0f5"
    actual = experiment.dry_check()
    computed, _, _ = experiment.correct(actual)
    reference = pd.read_csv(data / "peak20_20261201_080833_54c722" / "hourly_predictions.csv",
                            parse_dates=["datetime"])
    if not computed.datetime.equals(reference.datetime):
        raise ValueError("20号复算时间戳与冻结结果不符")
    fields = ["y", "LSTM_NoTwin", "LSTM_ServiceTwin", "LSTM_Peak20", "correction_mw"]
    np.testing.assert_allclose(computed[fields], reference[fields], atol=1e-7, rtol=0)
    print(f"20号复算通过，逐时预测与冻结表一致（{len(computed)} 小时）。")
    if args.output is not None:
        experiment.ROOT = args.output.resolve()
        print(experiment.run_experiment(actual))


if __name__ == "__main__":
    main()

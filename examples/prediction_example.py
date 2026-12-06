"""Evaluate a local checkpoint on YAML validation bars; no data downloads.

Run from the repository root with python -m examples.prediction_example --help.
"""

from examples.local_inputs import history_window, prediction_inputs, show_prediction
from kronos_ops.forecast_chunks import forecast_in_chunks


def main():
    args, frame, predictor = prediction_inputs("Local XAUUSD forecast evaluation")
    history, history_time, future_time = history_window(frame, 0, args.lookback, args.horizon)
    # Upstream's call: one DataFrame, the mean over the sample paths.
    pred_df = predictor.predict(
        df=history, x_timestamp=history_time, y_timestamp=future_time,
        pred_len=args.horizon, T=1.0, top_p=0.9, sample_count=1, verbose=True,
        provenance=frame.attrs, timeframe=args.timeframe,
    )
    show_prediction(frame.iloc[:args.lookback + args.horizon], pred_df, plot=args.plot)

    # forecast() takes the same arguments and keeps every sampled path; forecast_in_chunks draws
    # more paths than one request may hold.
    result = forecast_in_chunks(
        predictor, df=history, x_timestamp=history_time, y_timestamp=future_time,
        pred_len=args.horizon, T=1.0, top_p=0.9, sample_count=args.samples, verbose=False,
        provenance=frame.attrs, timeframe=args.timeframe,
    )
    band = result.quantile_frame(0.1)[["close"]].join(result.quantile_frame(0.9)[["close"]], lsuffix="_q10", rsuffix="_q90")
    print(f"Close across {args.samples} sampled paths (10% and 90% quantiles):")
    print(band.to_string())


if __name__ == "__main__":
    main()

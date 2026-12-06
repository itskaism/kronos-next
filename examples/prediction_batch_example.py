"""Evaluate two disjoint YAML validation windows in one inference batch.

Run from the repository root with python -m examples.prediction_batch_example --help.
"""

from examples.local_inputs import history_window, prediction_inputs, show_prediction


def main():
    args, frame, predictor = prediction_inputs("Local batched XAUUSD evaluation", batches=2)
    stride = args.lookback + args.horizon
    windows = [history_window(frame, i * stride, args.lookback, args.horizon) for i in range(2)]
    histories, history_times, future_times = zip(*windows)
    pred_dfs = predictor.predict_batch(
        df_list=list(histories), x_timestamp_list=list(history_times),
        y_timestamp_list=list(future_times), pred_len=args.horizon,
        T=1.0, top_p=0.9, sample_count=1, verbose=True,
        provenance=frame.attrs, timeframes=[args.timeframe] * 2 if args.timeframe is not None else None,
    )
    for index, pred_df in enumerate(pred_dfs):
        print(f"Window {index + 1}")
        show_prediction(frame.iloc[index * stride:(index + 1) * stride], pred_df, plot=args.plot)


if __name__ == "__main__":
    main()

"""OHLC-only XAUUSD validation windows with explicitly absent volume and turnover.

Run from the repository root with python -m examples.prediction_wo_vol_example --help.
"""

from examples.local_inputs import history_window, prediction_inputs, show_prediction


def main():
    args, frame, predictor = prediction_inputs("Local OHLC-only XAUUSD evaluation", ohlc_only=True)
    history, history_time, future_time = history_window(frame, 0, args.lookback, args.horizon)
    pred_df = predictor.predict(
        df=history, x_timestamp=history_time, y_timestamp=future_time,
        pred_len=args.horizon, T=1.0, top_p=0.9, sample_count=1, verbose=True,
        provenance=frame.attrs, timeframe=args.timeframe,
    )
    # Absent decoded channels are not displayed as observed or forecast liquidity.
    show_prediction(frame.iloc[:args.lookback + args.horizon], pred_df, plot=args.plot)


if __name__ == "__main__":
    main()

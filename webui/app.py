import os
import pandas as pd
import numpy as np
import json
import plotly.graph_objects as go
import plotly.utils
from flask import Flask, render_template, request, jsonify
from flask.json.provider import DefaultJSONProvider
import sys
import warnings
from pathlib import Path
import gc
import threading
from functools import wraps
import hashlib
from io import BytesIO
warnings.filterwarnings('ignore')

# Add project root directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from .cors_config import configure_cors
    from .persistence import save_prediction_results, receipt_store
    from .safe_files import DEFAULT_DATA_DIR, list_data_files, resolve_data_file_id, training_provenance, read_training_frame
    from .windowing import select_prediction_window, validate_prediction_size, future_timestamps
    from .data_access import managed_file_id, managed_metadata, managed_prediction_window
    from .qdm_routes import bp as qdm_blueprint
    from .training_routes import bp as training_blueprint, training_manager
except ImportError:  # Allow running app.py directly from the webui directory.
    from cors_config import configure_cors
    from persistence import save_prediction_results, receipt_store
    from safe_files import DEFAULT_DATA_DIR, list_data_files, resolve_data_file_id, training_provenance, read_training_frame
    from windowing import select_prediction_window, validate_prediction_size, future_timestamps
    from data_access import managed_file_id, managed_metadata, managed_prediction_window
    from qdm_routes import bp as qdm_blueprint
    from training_routes import bp as training_blueprint, training_manager

from kronos_ops.forecast_receipt import build_forecast_receipt, compare_receipts, receipt_view
from kronos_ops.research_reports import (
    list_research_reports, load_research_report, research_report_view,
)
from kronos_ops.training_jobs import TrainingJobError
from kronos_ops.local_io import read_regular_bytes_nofollow
from kronos_ops.checkpoint_registry import PINNED_HUB_REVISIONS  # noqa: E402

try:
    from model import Kronos, KronosTokenizer, KronosPredictor
    MODEL_AVAILABLE = True
except ImportError:
    MODEL_AVAILABLE = False
    print("Warning: Kronos model cannot be imported; forecasting is unavailable")

class StrictJSONProvider(DefaultJSONProvider):
    """Reject non-finite values from every Flask JSON response."""

    def dumps(self, obj, **kwargs):
        kwargs["allow_nan"] = False
        return super().dumps(obj, **kwargs)


class StrictJSONFlask(Flask):
    json_provider_class = StrictJSONProvider


app = StrictJSONFlask(__name__)
_cors_origins = [origin.strip() for origin in os.getenv('KRONOS_CORS_ORIGINS', '').split(',') if origin.strip()]
configure_cors(app, _cors_origins)
app.config['KRONOS_RESEARCH_REPORT_DIR'] = os.getenv('KRONOS_RESEARCH_REPORT_DIR')
app.config['KRONOS_DATA_DIR'] = os.getenv('KRONOS_DATA_DIR') or str(DEFAULT_DATA_DIR)
app.register_blueprint(qdm_blueprint)
app.register_blueprint(training_blueprint)

# Global variables to store models
tokenizer = None
model = None
predictor = None
_model_lock = threading.RLock()
_loaded_model_identity = None
_loaded_model_key = None
_model_load_sequence = 0


def _model_binding():
    return {
        "model_key": _loaded_model_key if predictor is not None else None,
        "load_sequence": _model_load_sequence,
        "checkpoint_identity": (
            _loaded_model_identity or getattr(predictor, "_pinned_checkpoints", None)
        ) if predictor is not None else None,
    }


def _training_error(exc):
    status = {"invalid_request": 400, "not_found": 404, "busy": 409, "integrity": 409}.get(exc.code, 503)
    return jsonify(error=str(exc), error_code=exc.code), status


def _model_operation(*, requested_device=False):
    def decorate(function):
        @wraps(function)
        def guarded(*args, **kwargs):
            with _model_lock:
                if requested_device:
                    body = request.get_json(silent=True)
                    device = body.get("device", "cpu") if isinstance(body, dict) else "cpu"
                else:
                    device = str(predictor.device) if predictor is not None else "cpu"
                if str(device) in {"cpu", "mps", "mps:0"}:
                    return function(*args, **kwargs)
                try:
                    with training_manager().inference_guard(device):
                        return function(*args, **kwargs)
                except TrainingJobError as exc:
                    return _training_error(exc)
                except OSError:
                    return _training_error(TrainingJobError("storage", "CUDA lease storage is unavailable"))
        return guarded
    return decorate


def _release_forecast_gpu():
    global tokenizer, model, predictor, _loaded_model_identity
    with _model_lock:
        if predictor is None or not str(predictor.device).startswith("cuda"):
            return
        predictor = model = tokenizer = None
        _loaded_model_identity = None
        gc.collect()
        import torch
        torch.cuda.empty_cache()


app.config["KRONOS_TRAINING_BEFORE_START"] = _release_forecast_gpu

# Available model configurations
AVAILABLE_MODELS = {
    'kronos-mini': {
        'name': 'Kronos-mini',
        'model_id': 'NeoQuasar/Kronos-mini',
        'tokenizer_id': 'NeoQuasar/Kronos-Tokenizer-2k',
        'context_length': 2048,
        'params': '4.1M',
        'description': '4.1M parameters; context up to 2048 bars'
    },
    'kronos-small': {
        'name': 'Kronos-small',
        'model_id': 'NeoQuasar/Kronos-small',
        'tokenizer_id': 'NeoQuasar/Kronos-Tokenizer-base',
        'context_length': 512,
        'params': '24.7M',
        'description': '24.7M parameters; context up to 512 bars'
    },
    'kronos-base': {
        'name': 'Kronos-base',
        'model_id': 'NeoQuasar/Kronos-base',
        'tokenizer_id': 'NeoQuasar/Kronos-Tokenizer-base',
        'context_length': 512,
        'params': '102.3M',
        'description': '102.3M parameters; slower per forecast than the smaller models'
    }
}

def load_data_files():
    """Scan data directory and return available data files without exposing absolute paths."""
    return list_data_files(app.config['KRONOS_DATA_DIR'])

def _curated_attributes(curated):
    contract = curated['contract']
    attributes = {
        'instrument': contract['instrument'], 'source': 'QDM-derived training bars',
        'dataset_sha256': curated['sha256'], 'source_sha256': curated['source_sha256'],
        'volume_policy': 'absent; zero sentinel, not observed zero liquidity',
        'timestamp_semantics': contract['bar_timestamp'],
        'timeframe': curated.get('timeframe', contract['bar_interval']),
        'quality_issues': [curated.get('window_policy', 'Observed closed bars; gaps are not synthesized')],
    }
    if curated.get('schema_version') in (2, 3):
        attributes.update(
            schema_version=curated['schema_version'], training_schema_version=curated['schema_version'],
            conditioning_timeframe=curated['timeframe'],
            lookback=curated['lookback'], horizon=curated['horizon'],
            curated_identity=curated['identity'], parent_identity=curated['parent_identity'],
        )
    return attributes


def load_data_file(file_path):
    """Resolve the selection, then parse bytes from one no-follow file read."""
    try:
        try:
            resolved_path = resolve_data_file_id(file_path, app.config['KRONOS_DATA_DIR'])
            if managed_file_id(resolved_path, app.config['KRONOS_DATA_DIR']):
                return None, "Managed datasets require an indexed prediction window"
        except ValueError as e:
            return None, str(e)
        curated = training_provenance(resolved_path, app.config['KRONOS_DATA_DIR'])

        if curated:
            try:
                payload = read_regular_bytes_nofollow(resolved_path)
                if payload is None or hashlib.sha256(payload).hexdigest() != curated['sha256']:
                    return None, "Curated dataset changed during loading"
            except OSError:
                return None, "Curated dataset changed during loading"
            df = pd.read_csv(BytesIO(payload))
            del payload
        else:
            payload = read_regular_bytes_nofollow(resolved_path)
            if payload is None:
                return None, "Data file not found"
            if resolved_path.suffix.lower() == '.csv':
                df = pd.read_csv(BytesIO(payload))
            elif resolved_path.suffix.lower() == '.feather':
                df = pd.read_feather(BytesIO(payload))
            else:
                return None, "Unsupported file format"
            del payload
        
        # Check required columns
        required_cols = ['open', 'high', 'low', 'close']
        if not all(col in df.columns for col in required_cols):
            return None, f"Missing required columns: {required_cols}"
        
        # Process timestamp column
        if 'timestamps' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamps'])
        elif 'timestamp' in df.columns:
            df['timestamps'] = pd.to_datetime(df['timestamp'])
        elif 'date' in df.columns:
            # If column name is 'date', rename it to 'timestamps'
            df['timestamps'] = pd.to_datetime(df['date'])
        else:
            return None, "Missing timestamp column: provide timestamps, timestamp or date; timestamps are never fabricated"
        
        # Ensure numeric columns are numeric type
        for col in ['open', 'high', 'low', 'close']:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # Process volume column (optional)
        if 'volume' in df.columns:
            df['volume'] = pd.to_numeric(df['volume'], errors='coerce')
        
        # Process amount column (optional, but not used for prediction)
        if 'amount' in df.columns:
            df['amount'] = pd.to_numeric(df['amount'], errors='coerce')
        
        # Remove rows containing NaN values
        input_rows = len(df)
        df = df.dropna()
        df.attrs['quality_issues'] = (
            [f'Dropped {input_rows - len(df)} rows containing missing or nonnumeric values before selecting the forecast window']
            if input_rows != len(df) else []
        )
        if curated:
            if input_rows != len(df) or len(df) != curated['rows']:
                return None, "Curated dataset rows do not match its validated provenance"
            df.attrs.update(_curated_attributes(curated))
        
        return df, None
        
    except Exception as e:
        return None, f"Failed to load file: {str(e)}"

def create_prediction_chart(pred_df, prediction_window):
    """Chart the exact context and target timestamps used by the model."""
    historical_df = prediction_window.x_df
    historical_timestamps = prediction_window.x_timestamp
    pred_timestamps = prediction_window.y_timestamp
    actual_df = prediction_window.actual_df
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=historical_timestamps,
        open=historical_df['open'],
        high=historical_df['high'],
        low=historical_df['low'],
        close=historical_df['close'],
        name=f'Historical Data ({len(historical_df)} data points)',
        increasing_line_color='#26A69A',
        decreasing_line_color='#EF5350'
    ))

    if pred_df is not None and len(pred_df) > 0:
        
        fig.add_trace(go.Candlestick(
            x=pred_timestamps,
            open=pred_df['open'],
            high=pred_df['high'],
            low=pred_df['low'],
            close=pred_df['close'],
            name=f'Repaired path mean ({len(pred_df)} targets)<br>Not a sampled path',
            increasing_line_color='#66BB6A',
            decreasing_line_color='#FF7043'
        ))
    
    # Add actual data for comparison (if exists)
    if actual_df is not None and len(actual_df) > 0:
        actual_timestamps = actual_df['timestamps']
        
        fig.add_trace(go.Candlestick(
            x=actual_timestamps,
            open=actual_df['open'],
            high=actual_df['high'],
            low=actual_df['low'],
            close=actual_df['close'],
            name=f'Actual Data ({len(actual_df)} data points)',
            increasing_line_color='#FF9800',
            decreasing_line_color='#F44336'
        ))
    
    # Update layout
    fig.update_layout(
        xaxis_title='Time',
        yaxis_title='Price',
        template='plotly_white',
        height=600,
        showlegend=True,
        margin=dict(l=55, r=20, t=30, b=170),
        legend=dict(orientation='h', x=0, y=-0.2, yanchor='top')
    )
    
    all_timestamps = list(historical_timestamps) + list(pred_timestamps)
    if all_timestamps:
        fig.update_xaxes(
            range=[min(all_timestamps), max(all_timestamps)],
            rangeslider_visible=False,
            type='date'
        )
    
    return json.dumps(
        fig, cls=plotly.utils.PlotlyJSONEncoder, allow_nan=False
    )

def _available_accelerator():
    """The device the page preselects: CUDA, then MPS, then CPU."""
    try:
        import torch
    except ImportError:
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


@app.route('/')
def index():
    """Home page"""
    return render_template('index.html', default_device=_available_accelerator())

@app.get('/research')
def research():
    """Read-only research comparison, independent from forecasting controls."""
    return render_template('research.html')


@app.get('/api/research/reports')
def research_reports():
    directory = app.config.get('KRONOS_RESEARCH_REPORT_DIR')
    if not directory:
        return jsonify(error='Research report directory is not configured.', code='not_configured'), 503
    try:
        reports = list_research_reports(directory)
    except (OSError, ValueError, UnicodeError):
        return jsonify(error='Research reports are unavailable or failed integrity validation.', code='store_unavailable'), 503
    return jsonify(reports=research_report_view(reports))


@app.get('/api/research/reports/<report_hash>')
def research_report(report_hash):
    directory = app.config.get('KRONOS_RESEARCH_REPORT_DIR')
    if not directory:
        return jsonify(error='Research report directory is not configured.', code='not_configured'), 503
    try:
        report = load_research_report(directory, report_hash)
    except FileNotFoundError:
        return jsonify(error='Research report not found.', code='not_found'), 404
    except ValueError:
        return jsonify(error='Invalid report ID or report integrity validation failed.', code='invalid_report'), 400
    except (OSError, UnicodeError):
        return jsonify(error='Research report is unavailable.', code='report_unavailable'), 503
    return jsonify(report=research_report_view(report), integrity_verified=True, projection='paths_and_credentials_redacted')


@app.route('/api/data-files')
def get_data_files():
    """Get available data file list"""
    data_files = load_data_files()
    return jsonify(data_files)

@app.route('/api/load-data', methods=['POST'])
def load_data():
    """Load data file"""
    try:
        data = request.get_json()
        file_path = data.get('file_path')
        
        if not file_path:
            return jsonify({'error': 'File path cannot be empty'}), 400

        try:
            curated = read_training_frame(file_path, app.config['KRONOS_DATA_DIR'])
            if curated is not None:
                manifest = curated[0]
                info = {**manifest['summary'], **_curated_attributes(manifest), 'indexed': True}
                return jsonify(success=True, data_info=info,
                               message=f"Successfully loaded data, total {info['rows']} rows")
            resolved = resolve_data_file_id(file_path, app.config['KRONOS_DATA_DIR'])
            managed_id = managed_file_id(resolved, app.config['KRONOS_DATA_DIR'])
            if managed_id:
                info = managed_metadata(managed_id, Path(app.config['KRONOS_DATA_DIR']))
                return jsonify({
                    'success': True, 'data_info': info,
                    'message': f"Successfully loaded data, total {info['rows']} rows",
                })
        except ValueError as exc:
            return jsonify({'error': str(exc)}), 400
        
        df, error = load_data_file(file_path)
        if error:
            return jsonify({'error': error}), 400
        
        # Detect data time frequency
        def detect_timeframe(df):
            if len(df) < 2:
                return "Unknown"
            
            time_diffs = []
            for i in range(1, min(10, len(df))):  # Check first 10 time differences
                diff = df['timestamps'].iloc[i] - df['timestamps'].iloc[i-1]
                time_diffs.append(diff)
            
            if not time_diffs:
                return "Unknown"
            
            # Calculate average time difference
            avg_diff = sum(time_diffs, pd.Timedelta(0)) / len(time_diffs)
            
            # Convert to readable format
            if avg_diff < pd.Timedelta(minutes=1):
                return f"{avg_diff.total_seconds():.0f} seconds"
            elif avg_diff < pd.Timedelta(hours=1):
                return f"{avg_diff.total_seconds() / 60:.0f} minutes"
            elif avg_diff < pd.Timedelta(days=1):
                return f"{avg_diff.total_seconds() / 3600:.0f} hours"
            else:
                return f"{avg_diff.days} days"
        
        # Return data information
        data_info = {
            'rows': len(df),
            'columns': list(df.columns),
            'start_date': df['timestamps'].min().isoformat() if 'timestamps' in df.columns else 'N/A',
            'end_date': df['timestamps'].max().isoformat() if 'timestamps' in df.columns else 'N/A',
            'price_range': {
                'min': float(df[['open', 'high', 'low', 'close']].min().min()),
                'max': float(df[['open', 'high', 'low', 'close']].max().max())
            },
            'prediction_columns': ['open', 'high', 'low', 'close'] + (['volume'] if 'volume' in df.columns else []),
            'timeframe': df.attrs.get('timeframe') or detect_timeframe(df),
            **{key: df.attrs[key] for key in (
                'instrument', 'source', 'dataset_sha256', 'source_sha256', 'volume_policy',
                'timestamp_semantics', 'quality_issues', 'schema_version', 'training_schema_version', 'lookback', 'horizon',
                'conditioning_timeframe', 'curated_identity', 'parent_identity',
            ) if key in df.attrs},
        }
        
        return jsonify({
            'success': True,
            'data_info': data_info,
            'message': f'Successfully loaded data, total {len(df)} rows'
        })
        
    except Exception as e:
        return jsonify({'error': f'Failed to load data: {str(e)}'}), 500

@app.route('/api/predict', methods=['POST'])
@_model_operation()
def predict():
    """Perform prediction."""
    from kronos_ops.forecast_checks import forecast_checks

    try:
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify({'error': 'Prediction request must be a JSON object'}), 400
        file_path = data.get('file_path')
        lookback = data.get('lookback', 400)
        pred_len = data.get('pred_len', 120)
        sample_count = data.get('sample_count', 1)
        try:
            validate_prediction_size(lookback, pred_len, sample_count)
            temperature = float(data.get('temperature', 1.0))
            top_p = float(data.get('top_p', 0.9))
        except (TypeError, ValueError) as e:
            return jsonify({'error': str(e)}), 400
        start_date = data.get('start_date') or None

        if not file_path:
            return jsonify({'error': 'File path cannot be empty'}), 400
        if not MODEL_AVAILABLE or predictor is None:
            return jsonify({'error': 'Kronos model not loaded, please load model first'}), 400
        if 'model_key' in data and data['model_key'] != _loaded_model_key:
            return jsonify(error="Selected model does not match the loaded model. Load the selected model before predicting.",
                           **_model_binding()), 409

        try:
            curated = read_training_frame(file_path, app.config['KRONOS_DATA_DIR'], window={
                'lookback': data.get('lookback'), 'pred_len': data.get('pred_len'),
                'sample_count': sample_count, 'start_date': start_date,
            })
            if curated is not None:
                manifest, payload, offset, (lookback, pred_len) = curated
                df = pd.read_csv(BytesIO(payload))
                if list(df.columns) != manifest['summary']['columns']:
                    raise ValueError("Curated CSV header does not match its committed summary")
                df['timestamps'] = pd.to_datetime(df['timestamps'], utc=True)
                if not np.isfinite(df[['open', 'high', 'low', 'close']].to_numpy(dtype=float)).all():
                    raise ValueError("Curated window contains invalid prices")
                df.attrs.update(_curated_attributes(manifest))
                file_path = manifest['file_id']
                prediction_window = select_prediction_window(df, lookback, pred_len, start_date)
                prediction_window.historical_start_idx += offset
            else:
                resolved = resolve_data_file_id(file_path, app.config['KRONOS_DATA_DIR'])
                managed_id = managed_file_id(resolved, app.config['KRONOS_DATA_DIR'])
                if managed_id:
                    df, prediction_window = managed_prediction_window(
                        managed_id, Path(app.config['KRONOS_DATA_DIR']), lookback, pred_len, start_date,
                    )
                    file_path = managed_id
                else:
                    df, error = load_data_file(file_path)
                    if error:
                        return jsonify({'error': error}), 400
                    prediction_window = select_prediction_window(
                        df=df, lookback=lookback, pred_len=pred_len, start_date=start_date,
                    )
            if curated is None and not start_date and managed_id:
                prediction_window.y_timestamp = future_timestamps(df['timestamps'], pred_len, 'M1')
            supported = tuple(getattr(model, 'timeframes', ()))
            verified_timeframe = df.attrs.get('conditioning_timeframe')
            requested_timeframe = data.get('timeframe')
            if requested_timeframe is not None and requested_timeframe != verified_timeframe:
                raise ValueError("Requested timeframe does not match verified curated provenance")
            if requested_timeframe is not None and not supported:
                raise ValueError("Loaded model does not support timeframe conditioning")
            if supported and (verified_timeframe is None or verified_timeframe not in supported):
                raise ValueError("This model requires a supported timeframe from verified curated provenance")
        except ValueError as e:
            return jsonify({'error': str(e)}), 400

        try:
            # The predictor attends to its last max_context bars only; older rows are not passed and
            # the prediction type says so.
            requested_rows = len(prediction_window.x_df)
            consumed_rows = min(requested_rows, int(predictor.max_context))
            if consumed_rows < requested_rows:
                prediction_window.prediction_type += (
                    f"; the model's context holds {consumed_rows} of the {requested_rows} context bars "
                    "requested, older bars were not passed to it")
            forecast = predictor.forecast(
                df=prediction_window.x_df.iloc[-consumed_rows:],
                x_timestamp=prediction_window.x_timestamp.iloc[-consumed_rows:],
                y_timestamp=prediction_window.y_timestamp,
                pred_len=pred_len,
                T=temperature,
                top_p=top_p,
                sample_count=sample_count,
                provenance={
                    'source_file_id': file_path, 'calendar': 'unknown',
                    'instrument': df.attrs.get('instrument', 'unknown'),
                    **{key: df.attrs[key] for key in (
                        'source', 'dataset_sha256', 'source_sha256', 'volume_policy', 'timestamp_semantics',
                        'conditioning_timeframe', 'curated_identity', 'parent_identity',
                    ) if key in df.attrs},
                    **({"training_checkpoint": _loaded_model_identity} if _loaded_model_identity else {}),
                },
                **({'timeframe': verified_timeframe} if supported else {}),
            )
            pred_df = forecast.mean_frame(kind="repaired")
            if list(pred_df.index) != list(prediction_window.y_timestamp):
                raise ValueError("forecast target timestamps do not match the requested cohort")
        except Exception as e:
            return jsonify({'error': f'Kronos model prediction failed: {str(e)}'}), 500

        chart_json = create_prediction_chart(pred_df, prediction_window)
        
        forecast_timestamps = prediction_window.y_timestamp.reset_index(drop=True)
        prediction_results = []
        for i, (_, row) in enumerate(pred_df.iterrows()):
            prediction_results.append({
                'timestamp': forecast_timestamps.iloc[i].isoformat() if i < len(forecast_timestamps) else f"T{i}",
                'open': float(row['open']),
                'high': float(row['high']),
                'low': float(row['low']),
                'close': float(row['close']),
                'volume': float(row['volume']) if 'volume' in row else 0,
                'amount': float(row['amount']) if 'amount' in row else 0
            })
        
        provenance = {
            'source_file_id': file_path,
            'data_sha256': forecast.metadata.get('series', [{}])[0].get('data_sha256', 'unknown'),
            'origin': prediction_window.x_timestamp.iloc[-1].isoformat(),
            'calendar': 'unknown',
            'instrument': df.attrs.get('instrument', 'unknown'),
            **{key: df.attrs[key] for key in (
                'source', 'dataset_sha256', 'source_sha256', 'volume_policy', 'timestamp_semantics',
                'conditioning_timeframe', 'curated_identity', 'parent_identity',
            ) if key in df.attrs},
            **({"training_checkpoint": _loaded_model_identity} if _loaded_model_identity else {}),
            'timestamp_policy': ('observed targets or calendar-month boundaries; not an exchange calendar'
                                 if df.attrs.get('conditioning_timeframe') == 'MN1'
                                 else 'observed targets or inferred cadence; not an exchange calendar'),
            'prediction_type': prediction_window.prediction_type,
            'quality_issues': df.attrs.get('quality_issues', []),
            'forecast_checks': forecast_checks(
                forecast, context_closes=[prediction_window.x_df['close'].iloc[-consumed_rows:]]),
        }
        receipt = build_forecast_receipt(
            forecast, provenance=provenance, actual_data=prediction_window.actual_data,
        )
        receipt_id = None
        if os.getenv('KRONOS_SAVE_PREDICTIONS', 'false').lower() in {'1', 'true', 'yes'}:
            try:
                receipt_id = save_prediction_results(receipt)
            except Exception as e:
                return jsonify({'error': f'Failed to save prediction results: {e}'}), 500
        
        return jsonify({
            **receipt_view(receipt, lifecycle='live', persisted=receipt_id is not None),
            'success': True,
            'prediction_type': prediction_window.prediction_type,
            'chart': chart_json,
            'prediction_results': prediction_results,
            'has_comparison': len(prediction_window.actual_data) > 0,
            'message': f'Prediction completed, generated {pred_len} prediction points' + (f', including {len(prediction_window.actual_data)} actual data points for comparison' if len(prediction_window.actual_data) > 0 else '')
        })
        
    except Exception as e:
        return jsonify({'error': f'Prediction failed: {str(e)}'}), 500

@app.get('/api/forecast-receipts')
def list_forecast_receipts():
    try:
        return jsonify(receipt_store().list())
    except (OSError, ValueError) as exc:
        return jsonify({'state': 'invalid', 'items': [], 'quality_issues': [str(exc)]}), 422


@app.get('/api/forecast-receipts/compare')
def compare_forecast_receipts():
    try:
        store = receipt_store()
        result = compare_receipts(store.load(request.args.get('left')), store.load(request.args.get('right')))
        return jsonify(result), 200 if result['compatible'] else 409
    except FileNotFoundError as exc:
        return jsonify({'state': 'missing', 'error': str(exc)}), 404
    except (OSError, ValueError, TypeError, KeyError) as exc:
        return jsonify({'state': 'invalid', 'error': str(exc)}), 422


@app.get('/api/forecast-receipts/<receipt_id>')
def get_forecast_receipt(receipt_id):
    try:
        result = receipt_store().detail(receipt_id)
        return jsonify(result), {'missing': 404, 'invalid': 422}.get(result['state'], 200)
    except (OSError, ValueError) as exc:
        return jsonify({'state': 'invalid', 'quality_issues': [str(exc)]}), 422


@app.route('/api/load-model', methods=['POST'])
@_model_operation(requested_device=True)
def load_model():
    """Load Kronos model"""
    global tokenizer, model, predictor, _loaded_model_identity, _loaded_model_key, _model_load_sequence
    from kronos_ops.checkpoint_pairing import require_pair
    
    try:
        if not MODEL_AVAILABLE:
            return jsonify({'error': 'Kronos model library not available'}), 400
        
        data = request.get_json()
        if not isinstance(data, dict):
            return jsonify(error="Model request must be a JSON object"), 400
        model_key = data.get('model_key', 'kronos-small')
        device = data.get('device', 'cpu')
        if not isinstance(model_key, str):
            return jsonify(error="Model key must be a registered model identifier"), 400
        model_config = _available_model_catalog().get(model_key)
        if model_config is None:
            return jsonify(error="Model is not registered or its completed checkpoint is unavailable"), 400
        local_model = None
        backend = os.environ.get('KRONOS_WEB_FORECAST_BACKEND', 'torch')
        if backend not in {'native', 'torch'}:
            return jsonify(error="Invalid forecast backend in the private server configuration"), 503
        if backend == 'native' and device not in ('cpu', 'cuda', 'cuda:0'):
            return jsonify(error="Native web inference supports CPU and CUDA device zero"), 400
        if backend == 'native' and 'training_job_id' not in model_config:
            from webui.native_forecast import load_registered_native
            new_predictor = load_registered_native(model_config, device)
            new_tokenizer, new_model = None, new_predictor.model
        elif "training_job_id" in model_config:
            local_model = training_manager().resolve_model(model_config["training_job_id"])
            from kronos_ops.research_training import _load_models
            try:
                new_tokenizer, new_model = _load_models(
                    {key: local_model[key] for key in ("tokenizer", "predictor")},
                    local_model["checkpoint_identity"],
                )
                if tuple(getattr(new_model, "timeframes", ())) != tuple(local_model.get("timeframes", ())):
                    raise ValueError("Loaded checkpoint timeframe configuration differs from registered data")
            except (OSError, ValueError) as exc:
                raise TrainingJobError("integrity", "Registered checkpoint changed or could not be verified") from exc
        else:
            tokenizer_id, model_id = model_config["tokenizer_id"], model_config["model_id"]
            # strict: a checkpoint that does not fit the class fails instead of loading with random weights.
            new_tokenizer = KronosTokenizer.from_pretrained(
                tokenizer_id, revision=PINNED_HUB_REVISIONS.get(tokenizer_id), strict=True)
            new_model = Kronos.from_pretrained(model_id, revision=PINNED_HUB_REVISIONS.get(model_id), strict=True)
        if backend == 'torch' or local_model is not None:
            sources = ((local_model["predictor"], local_model["tokenizer"]) if local_model
                       else (model_config["model_id"], model_config["tokenizer_id"]))
            require_pair(new_model, new_tokenizer, model_source=sources[0], tokenizer_source=sources[1])
            if backend == 'torch':
                new_predictor = KronosPredictor(
                    new_model, new_tokenizer, device=device, max_context=model_config["context_length"],
                )
            else:
                from webui.native_forecast import load_trained_native
                try:
                    new_predictor = load_trained_native(local_model, model_config, device)
                except ValueError as exc:
                    raise TrainingJobError("integrity", "Native checkpoint differs from registered bytes") from exc
                new_model, new_tokenizer = new_predictor.model, None
        tokenizer, model, predictor = new_tokenizer, new_model, new_predictor
        _loaded_model_identity = local_model["checkpoint_identity"] if local_model else None
        _loaded_model_key = model_key
        _model_load_sequence += 1
        
        return jsonify({
            'success': True,
            **_model_binding(),
            'message': f'Model loaded successfully: {model_config["name"]} ({model_config["params"]}) on {device}',
            'model_info': {
                'name': model_config['name'],
                'params': model_config['params'],
                'context_length': model_config['context_length'],
                'description': model_config['description'],
                **{key: local_model[key] for key in ('timeframes', 'file_ids', 'file_id') if local_model and key in local_model},
            }
        })
        
    except TrainingJobError as exc:
        return _training_error(exc)
    except Exception:
        return jsonify(error="Model loading failed. Check the private server configuration."), 500

def _available_model_catalog():
    catalog = dict(AVAILABLE_MODELS)
    for job_id, entry in training_manager().completed_models().items():
        gate = entry.get("price_gate", "not_applied")
        description = "Historical fine-tune; price gate not applied. Manual selection only."
        if gate == "accepted":
            persistence = entry.get("persistence_ratio_macro")
            description = (
                f"Validation-accepted fine-tune: macro MAE ratio {entry['pretrained_ratio_macro']:.3f} vs pretrained, "
                + (f"{persistence:.3f} vs last-close." if isinstance(persistence, (int, float)) else "last-close ratio not reported.")
                + " Manual selection only."
            )
        catalog["trained-" + job_id] = {
            "name": entry["label"],
            "params": "fine-tuned",
            "context_length": 512,
            "description": description,
            "approved": entry.get("approved", False),
            "price_gate": gate,
            "training_job_id": job_id,
            "file_id": entry["file_id"],
            **{key: entry[key] for key in ('timeframes', 'file_ids', 'gate_policy',
               'pretrained_ratio_macro', 'persistence_ratio_macro', 'beats_persistence') if key in entry},
        }
    return catalog


@app.route('/api/available-models')
def get_available_models():
    """Get available model list"""
    return jsonify({
        'models': _available_model_catalog(),
        'model_available': MODEL_AVAILABLE
    })

@app.route('/api/model-status')
def get_model_status():
    """Get model status"""
    with _model_lock:
        if MODEL_AVAILABLE:
            if predictor is not None:
                return jsonify({
                    'available': True,
                    'loaded': True,
                    **_model_binding(),
                    'message': 'Kronos model loaded and available',
                    'current_model': {
                        'name': predictor.model.__class__.__name__,
                        'device': str(predictor.device),
                    },
                })
            active = training_manager().active_job()
            return jsonify({
                'available': True,
                'loaded': False,
                **_model_binding(),
                'training_active': active is not None,
                'message': (
                    'CUDA is reserved for training. Reload a forecast model after training finishes.'
                    if active else 'Kronos model available but not loaded'
                ),
            })
        return jsonify({
            'available': False,
            'loaded': False,
            **_model_binding(),
            'message': 'Kronos model library not available, please install related dependencies',
        })

if __name__ == '__main__':
    print("Starting Kronos Web UI...")
    print(f"Model availability: {MODEL_AVAILABLE}")
    if MODEL_AVAILABLE:
        print("Tip: You can load Kronos model through /api/load-model endpoint")
    else:
        print("Tip: Forecasting requires an available model; no simulated results are served")
    
    host = os.getenv('KRONOS_WEBUI_HOST', '127.0.0.1')
    port = int(os.getenv('KRONOS_WEBUI_PORT', '7070'))
    debug = os.getenv('KRONOS_WEBUI_DEBUG', 'false').lower() in {'1', 'true', 'yes'}
    print(f"Access URL: http://{host}:{port}")
    print("Set KRONOS_WEBUI_HOST=0.0.0.0 only for trusted networks; debug is disabled by default.")
    app.run(debug=debug, host=host, port=port)

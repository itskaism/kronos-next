#!/usr/bin/env python3
"""Kronos Web UI startup script."""

import os
import sys
import time
import webbrowser


def check_dependencies():
    """Check whether the required Web UI dependencies are installed."""
    required_modules = ["flask", "pandas", "numpy", "plotly"]
    if os.getenv('KRONOS_CORS_ORIGINS', '').strip():
        required_modules.append("flask_cors")

    missing = []
    for module_name in required_modules:
        try:
            __import__(module_name)
        except ImportError:
            missing.append(module_name)

    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print("Install them manually from webui/requirements.txt")
        return False

    print("All dependencies installed")
    return True


def main():
    """Start the local Web UI."""
    print("Starting Kronos Web UI...")
    print("=" * 50)

    if not check_dependencies():
        sys.exit(1)

    try:
        sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        from model import Kronos, KronosTokenizer, KronosPredictor  # noqa: F401
        print("Kronos model library available")
    except ImportError:
        print("Kronos model library not available; simulated prediction mode will be used")

    print("\nStarting Web server...")

    os.environ['FLASK_APP'] = 'app.py'
    os.environ.setdefault('FLASK_ENV', 'production')
    host = os.getenv('KRONOS_WEBUI_HOST', '127.0.0.1')
    port = int(os.getenv('KRONOS_WEBUI_PORT', '7070'))
    debug = os.getenv('KRONOS_WEBUI_DEBUG', 'false').lower() in {'1', 'true', 'yes'}

    try:
        from app import app
        print("Web server started successfully")
        display_host = '127.0.0.1' if host == '0.0.0.0' else host
        access_url = f"http://{display_host}:{port}"
        print(f"Access URL: {access_url}")
        print("Tip: Press Ctrl+C to stop the server")
        print("Default bind is local-only. Set KRONOS_WEBUI_HOST=0.0.0.0 only on trusted networks.")

        if os.getenv('KRONOS_WEBUI_OPEN_BROWSER', 'true').lower() not in {'0', 'false', 'no'}:
            time.sleep(2)
            webbrowser.open(access_url)

        app.run(debug=debug, host=host, port=port)

    except Exception as e:
        print(f"Startup failed: {e}")
        print("Check whether the configured port is already in use")
        sys.exit(1)


if __name__ == "__main__":
    main()

#!/bin/bash

# Kronos Web UI startup script

echo "🚀 Starting Kronos Web UI..."
echo "================================"

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "❌ Python3 not installed, please install Python3 first"
    exit 1
fi

# Check if in correct directory
if [ ! -f "app.py" ]; then
    echo "❌ Please run this script in the webui directory"
    exit 1
fi

# Check dependencies. Nothing is installed from here (webui/run.py does the same): the environment is the user's.
echo "📦 Checking dependencies..."
if ! python3 -c "import flask, flask_cors, pandas, numpy, plotly" &> /dev/null; then
    echo "Missing dependencies. Install them in the environment you chose, then start again:"
    echo "    python3 -m pip install -r requirements.txt"
    exit 1
fi
echo "✅ All dependencies installed"

# Start application
echo "🌐 Starting Web server..."
echo "Access URL: http://localhost:7070"
echo "Press Ctrl+C to stop server"
echo ""

python3 app.py

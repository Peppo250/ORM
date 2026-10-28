#!/bin/bash
# CA-HBRE GUI launcher — run from anywhere
cd "$(dirname "$0")"
pip install -r requirements.txt -q 2>/dev/null || pip install -r requirements.txt --break-system-packages -q
echo "Starting CA-HBRE server on http://localhost:8765"
python3 server.py &
sleep 3
open http://localhost:8765 2>/dev/null || xdg-open http://localhost:8765 2>/dev/null || echo "Open http://localhost:8765 in your browser"
wait

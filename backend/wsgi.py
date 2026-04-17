"""WSGI 入口：供 Waitress 加载（python run_waitress.py）。"""

import sys
from pathlib import Path

_backend = Path(__file__).resolve().parent
if str(_backend) not in sys.path:
    sys.path.insert(0, str(_backend))

from app import create_app

application = create_app()

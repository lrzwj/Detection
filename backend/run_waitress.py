"""
毕设 / 演示：Waitress 多线程 WSGI，适合「在线人数多、请求不密」。
默认 16 线程、通道超时 120s；答辩时多人挂页面、偶尔点审核够用。

  cd backend
  python run_waitress.py

环境变量：WAITRESS_LISTEN、WAITRESS_THREADS、WAITRESS_CHANNEL_TIMEOUT
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_BACKEND = Path(__file__).resolve().parent
if str(_BACKEND) not in sys.path:
    sys.path.insert(0, str(_BACKEND))

from waitress import serve  # noqa: E402
from wsgi import application  # noqa: E402


def main() -> None:
    listen = os.getenv("WAITRESS_LISTEN", f"0.0.0.0:{os.getenv('BACKEND_PORT', '5000')}")
    threads = int(os.getenv("WAITRESS_THREADS", "16"))
    ch_timeout = int(os.getenv("WAITRESS_CHANNEL_TIMEOUT", "120"))
    print(f"Waitress listen={listen} threads={threads} channel_timeout={ch_timeout}s", flush=True)
    serve(application, listen=listen, threads=threads, channel_timeout=ch_timeout)


if __name__ == "__main__":
    main()

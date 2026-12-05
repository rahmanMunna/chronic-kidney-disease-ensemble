"""
Save everything printed in the terminal to a text file as well.

Usage (first lines of a step script):
    from src.logger import start_log
    start_log("step6_gwo_optimize")
-> writes results/logs/step6_gwo_optimize_<date_time>.txt
"""
import sys
from datetime import datetime

import config as C


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()


def start_log(step_name):
    log_dir = C.RESULTS_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = log_dir / f"{step_name}_{stamp}.txt"
    f = open(path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)
    print(f"# {step_name}  |  run at {datetime.now():%Y-%m-%d %H:%M:%S}  |  seed = {C.SEED}")
    print(f"# log file: {path}\n")
    return path

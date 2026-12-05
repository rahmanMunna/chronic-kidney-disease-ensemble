"""
Save everything a step prints in the terminal to a text file in that step's folder.

Usage (first lines of a step script):
    from src.logger import start_log
    OUT = start_log(1, "load_and_clean")
-> creates results/step1_logs/ and writes step1_log_<date_time>.txt there.
   Returns the folder, so the step can save its CSVs and figures in it too.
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


def start_log(step_no, step_name):
    out_dir = C.step_dir(step_no)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path = out_dir / f"step{step_no}_log_{stamp}.txt"
    f = open(path, "w", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)
    print(f"# Step {step_no}: {step_name}  |  run at {datetime.now():%Y-%m-%d %H:%M:%S}"
          f"  |  seed = {C.SEED}")
    print(f"# outputs folder: {out_dir}\n")
    return out_dir

"""Regenerate all experiment figures under outputs/.

Creates:
  - batch_performance.png
  - alarm_timing.png
  - retraining_comparison.png

Run from this folder:  python generate_outputs.py
"""

from plots import main

if __name__ == "__main__":
    main()
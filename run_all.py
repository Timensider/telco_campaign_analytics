"""Run the whole pipeline: python run_all.py"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import download_data  # noqa: E402
import s01_load_clean, s02_segments, s03_churn_clv, s04_simulate_campaigns  # noqa: E402
import s05_analyse, s06_evaluate_vs_truth, s07_charts  # noqa: E402

if __name__ == "__main__":
    t0 = time.time()
    download_data.main()
    for step in [s01_load_clean, s02_segments, s03_churn_clv, s04_simulate_campaigns,
                 s05_analyse, s06_evaluate_vs_truth, s07_charts]:
        step.main()
    print(f"Done in {time.time() - t0:.0f} s. Results: outputs/")

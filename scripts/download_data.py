"""Download the IBM Telco Customer Churn CSV into data/raw/.

Source: IBM/telco-customer-churn-on-icp4d on GitHub (Apache-2.0 licensed repository).
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from config import RAW, RAW_FILE, SOURCE_URL  # noqa: E402


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if RAW_FILE.exists():
        print(f"Already there: {RAW_FILE}")
        return
    urllib.request.urlretrieve(SOURCE_URL, RAW_FILE)
    lines = RAW_FILE.read_text(encoding="utf-8").count("\n")
    print(f"Downloaded {RAW_FILE} ({lines} lines; 7,044 expected including the header)")


if __name__ == "__main__":
    main()

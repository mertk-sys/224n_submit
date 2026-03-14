import argparse
import json
import subprocess
import sys
from pathlib import Path

from mosa.config.config import MoSAConfig


class DataDownloader:

    def __init__(self, config: MoSAConfig):
        self.config   = config
        self.data_dir = Path(config.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download_financebench(self) -> None:
        fb_dir = self.data_dir / "financebench"
        target = fb_dir / "data" / "financebench_open_source.jsonl"
        if target.exists():
            print("  FinanceBench data already exists — skipping.")
            return
        fb_dir.mkdir(parents=True, exist_ok=True)
        print("  Cloning FinanceBench …")
        result = subprocess.run(
            ["git", "clone",
             "https://github.com/patronus-ai/financebench.git",
             str(fb_dir)],
            capture_output=True,
        )
        if result.returncode == 0:
            print("  ✓ FinanceBench downloaded.")
        else:
            print(f"  ✗ FinanceBench clone failed:\n    {result.stderr.decode().strip()}")

    def download_longhealth(self) -> None:
        lh_dir = self.data_dir / "longhealth"
        target = lh_dir / "data" / "benchmark_v5.json"
        if target.exists():
            print("  LongHealth data already exists — skipping.")
            return
        lh_dir.mkdir(parents=True, exist_ok=True)
        print("  Cloning LongHealth …")
        result = subprocess.run(
            ["git", "clone",
             "https://github.com/kbressem/LongHealth.git",
             str(lh_dir)],
            capture_output=True,
        )
        if result.returncode == 0:
            print("  ✓ LongHealth downloaded.")
        else:
            print(f"  ✗ LongHealth clone failed:\n    {result.stderr.decode().strip()}")

    def download_qasper(self) -> None:
        qasper_dir = self.data_dir / "qasper"
        target = qasper_dir / "qasper-dev-v0.3.json"
        if target.exists():
            print("  QASPER data already exists — skipping.")
            return
        qasper_dir.mkdir(parents=True, exist_ok=True)
        print("  Downloading QASPER from Allen AI …")
        try:
            import urllib.request
            url = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-dev-v0.3.json"
            urllib.request.urlretrieve(url, target)
            print("  ✓ QASPER downloaded.")
        except Exception as e:
            print(f"  ✗ QASPER download failed: {e}")
            print("    Fallback: trying HuggingFace datasets …")
            try:
                from datasets import load_dataset
                ds = load_dataset("allenai/qasper", split="validation")
                ds.to_json(str(target))
                print("  ✓ QASPER downloaded via HuggingFace.")
            except Exception as e2:
                print(f"  ✗ HuggingFace fallback also failed: {e2}")

    def download_all(self) -> None:
        print("\nDownloading all benchmarks …")
        self.download_financebench()
        self.download_longhealth()
        self.download_qasper()
        print()

    def _count_jsonl(self, path: Path) -> int:
        count = 0
        with open(path) as f:
            for _ in f:
                count += 1
        return count

    def inspect_data(self) -> dict:
        report = {}
        checks = {
            "financebench": self.data_dir / "financebench" / "data" / "financebench_open_source.jsonl",
            "longhealth":   self.data_dir / "longhealth"   / "data" / "benchmark_v5.json",
            "qasper":       self.data_dir / "qasper"       / "qasper-dev-v0.3.json",
        }
        for name, path in checks.items():
            if path.exists():
                try:
                    if path.suffix == ".jsonl":
                        count = self._count_jsonl(path)
                    else:
                        with open(path) as f:
                            data = json.load(f)
                        if isinstance(data, dict):
                            count = sum(
                                len(v.get("questions", v.get("qas", [])))
                                for v in data.values()
                                if isinstance(v, dict)
                            )
                        else:
                            count = len(data)
                    report[name] = {"file": str(path), "examples": count, "status": "OK"}
                except Exception as e:
                    report[name] = {"file": str(path), "status": "ERROR", "error": str(e)}
            else:
                report[name] = {"status": "NOT_FOUND", "expected": str(path)}
        return report


def main():
    parser = argparse.ArgumentParser(description="MoSA Data Downloader (M2)")
    parser.add_argument("--inspect-only", action="store_true",
                        help="Only inspect existing data, do not download")
    args = parser.parse_args()

    cfg        = MoSAConfig()
    downloader = DataDownloader(cfg)

    if not args.inspect_only:
        downloader.download_all()

    print("Data Inspection Report:")
    print("=" * 55)
    report = downloader.inspect_data()
    all_ok = True
    for benchmark, status in report.items():
        if status["status"] == "OK":
            print(f"  ✓ {benchmark:<15}  {status['examples']} examples")
        else:
            print(f"  ✗ {benchmark:<15}  {status['status']}")
            all_ok = False
    print("=" * 55)

    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())

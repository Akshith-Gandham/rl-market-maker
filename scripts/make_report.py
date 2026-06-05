import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.report.generate_pdf import generate_report

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate 4-page research PDF")
    parser.add_argument("--output", default="results/report.pdf")
    parser.add_argument("--tb-log-dir", default="tensorboard_logs/")
    parser.add_argument("--author", default="Veda Kumar Gandham")
    args = parser.parse_args()

    generate_report(
        output_path=args.output,
        tb_log_dir=args.tb_log_dir,
        author=args.author,
    )

"""
End-to-end PrePro Auto SDK example.

Make sure the API is running (uvicorn app.main:app --reload --port 8000),
then from the sdk/ folder:

    pip install -e .
    python example.py path/to/your.csv
"""

import sys

from prepro_auto_client import PreProAuto


def main(csv_path: str):
    pq = PreProAuto("http://localhost:8000")
    print("Health:", pq.health())

    # 1. Upload + profile
    job = pq.upload(csv_path)
    print(f"\nUploaded -> job {job.id}")
    prof = job.profile()
    print(f"Profiled: quality={prof['quality_score']} "
          f"shape=({prof['row_count']}x{prof['column_count']})")

    # 2. Run every stage, auto-approve, execute
    for stage in ["missing_values", "outliers", "scaling", "correlation", "encoding"]:
        run = job.run_stage(stage)
        n = run["cards_created"]
        approved = job.approve_all(stage=stage)
        ex = job.execute(stage)
        print(f"  {stage:15s}: {n} cards, approved {approved}, "
              f"applied {ex['applied']} -> snapshot v{ex['snapshot_version']}")

    # 3. Export everything
    job.download_clean("output_clean.csv")
    job.download_audit("output_audit.pdf")
    job.download_pipeline("output_pipeline.py")
    print("\nExported: output_clean.csv, output_audit.pdf, output_pipeline.py")
    print("Queue summary:", job.queue()["total_pending"], "pending")


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "data.csv"
    main(path)

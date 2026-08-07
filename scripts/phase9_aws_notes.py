"""Provide AWS deployment notes for the employee attrition project."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT / "reports" / "phase9_aws_integration.md"

print("AWS integration notes prepared.")
print(f"See: {REPORT_PATH}")

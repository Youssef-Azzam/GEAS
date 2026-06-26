import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
report_path = PROJECT_ROOT / "data" / "project_intelligence" / "doc_audit_report.json"

if not report_path.exists():
    print("Report file does not exist.")
    exit(1)

with open(report_path, "r", encoding="utf-8") as f:
    data = json.load(f)

print("--- SENSITIVE FINDINGS (EXCLUDING .AGENTS) ---")
count = 0
for file_item in data:
    if file_item["file"].startswith(".agents/"):
        continue
    for finding in file_item["findings"]:
        if finding["type"] in ("SENSITIVE_ABS_PATH", "SENSITIVE_SECRET", "SENSITIVE_HF_TOKEN", "SENSITIVE_USER_PATH"):
            print(f"File: {file_item['file']} (Line {finding['line']})")
            print(f"  Type: {finding['type']}")
            print(f"  Content: {finding['text']}")
            print("-" * 40)
            count += 1

print(f"Total sensitive findings outside .agents/: {count}")

"""產生供 GitHub Pages 靜態網頁直接開啟的 Dashboard 檔案 (docs/index.html + docs/data.json)。"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

from dashboard import build_prediction_payload

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
STATIC_INDEX = BASE_DIR / "static" / "index.html"


def build_pages(
    seed_text: str = "六合彩順遂",
    draw_id: str = "",
    draw_date: str = "",
    label: str = "",
) -> None:
    DOCS_DIR.mkdir(parents=True, exist_ok=True)
    payload = build_prediction_payload(
        seed_text=seed_text,
        demo_draws=0,
        draw_id=draw_id,
        draw_date=draw_date,
    )
    if label.strip():
        payload["source_label"] = f"{payload['source_label']}｜{label.strip()}"
        payload["draw_label"] = label.strip()
    payload["static_snapshot"] = True

    data_path = DOCS_DIR / "data.json"
    data_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    shutil.copyfile(STATIC_INDEX, DOCS_DIR / "index.html")
    print(f"已產生 GitHub Pages 靜態檔案：")
    print(f"  - {DOCS_DIR / 'index.html'}")
    print(f"  - {data_path}")
    print(f"  目標期號：{payload['draw_id']} ({payload['draw_date']})")
    print(f"  推薦正選：{[x['n'] for x in payload['ensemble_main']]} + 特別號：{payload['ensemble_special']['n']}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="建置 GitHub Pages 靜態 Dashboard")
    parser.add_argument("--seed-text", type=str, default="六合彩順遂")
    parser.add_argument("--draw-id", type=str, default="", help="留空時自動推斷下一期期號")
    parser.add_argument("--draw-date", type=str, default="", help="留空時自動推斷下一期日期 (YYYY-MM-DD)")
    parser.add_argument("--label", type=str, default="")
    args = parser.parse_args()
    build_pages(
        seed_text=args.seed_text,
        draw_id=args.draw_id,
        draw_date=args.draw_date,
        label=args.label,
    )

"""香港六合彩多方法綜合預測 Dashboard 後端伺服器 (零額外依賴，使用內建 http.server)。"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from datetime import datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict
from urllib.parse import parse_qs, urlparse

from src.common import DrawContext, ball_color, number_element
from src.data_loader import (
    HISTORY_CSV,
    append_draw,
    generate_simulated_history,
    infer_next_draw,
    load_history,
    save_history,
    try_fetch_hkjc_graphql,
    try_fetch_public_dataset,
)
from src.engine import run_walk_forward_and_predict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"


def build_prediction_payload(
    seed_text: str = "六合彩順遂",
    demo_draws: int = 0,
    draw_id: str = "",
    draw_date: str = "",
) -> Dict[str, Any]:
    if demo_draws > 0:
        history = generate_simulated_history(n_draws=demo_draws)
        source_label = f"模擬展示資料 ({demo_draws} 期)"
        is_demo = True
    else:
        history = load_history()
        source_label = f"本地真實 CSV ({HISTORY_CSV.name})"
        is_demo = False

    inferred_id, inferred_dt = infer_next_draw(history)
    target_id = draw_id.strip() or inferred_id
    if draw_date.strip():
        target_dt = datetime.strptime(draw_date.strip(), "%Y-%m-%d").replace(hour=21, minute=30)
    else:
        target_dt = inferred_dt

    ctx = DrawContext(draw_id=target_id, draw_dt=target_dt, seed_text=seed_text.strip() or "六合彩順遂")
    report = run_walk_forward_and_predict(history, ctx)

    # 計算 1..49 綜合機率分佈 (依權重加權平均)
    import numpy as np

    weights = np.array([r.weight for r in report.method_results], dtype=float)
    weights /= np.sum(weights)
    probs_mat = np.vstack([r.probs for r in report.method_results])
    ensemble_probs = weights @ probs_mat

    # 類別權重加總
    cat_weights: Dict[str, float] = {}
    for r in report.method_results:
        cat_weights[r.category] = cat_weights.get(r.category, 0.0) + r.weight

    # 近期歷史開獎紀錄 (最新在前)
    recent_rows = []
    for _, row in history.tail(15).iloc[::-1].iterrows():
        mains = [int(row[f"n{i}"]) for i in range(1, 7)]
        spec = int(row["special"])
        recent_rows.append(
            {
                "draw_id": str(row["draw_id"]),
                "draw_date": str(row["draw_date"]),
                "main": [{"n": n, "color": ball_color(n), "elem": number_element(n)} for n in mains],
                "special": {"n": spec, "color": ball_color(spec), "elem": number_element(spec)},
                "source": str(row["source"]),
            }
        )

    return {
        "source_label": source_label,
        "is_demo": is_demo,
        "draw_id": report.draw_id,
        "draw_date": report.draw_date,
        "seed_text": report.seed_text,
        "history_draws": report.history_draws,
        "backtest_draws": report.backtest_draws,
        "ensemble_avg_hits": round(report.ensemble_avg_hits, 4),
        "random_expected_hits": round(report.random_expected_hits, 4),
        "ensemble_main": [
            {"n": n, "prob": round(float(ensemble_probs[n - 1]), 6), "color": ball_color(n), "elem": number_element(n)}
            for n in report.ensemble_main
        ],
        "ensemble_special": {
            "n": report.ensemble_special,
            "prob": round(float(ensemble_probs[report.ensemble_special - 1]), 6),
            "color": ball_color(report.ensemble_special),
            "elem": number_element(report.ensemble_special),
        },
        "top12": [
            {"n": n, "prob": round(p, 6), "color": c, "elem": e}
            for n, p, c, e in report.top12_ranked
        ],
        "heatmap": [
            {
                "n": i + 1,
                "prob": round(float(ensemble_probs[i]), 6),
                "color": ball_color(i + 1),
                "elem": number_element(i + 1),
            }
            for i in range(49)
        ],
        "category_weights": [
            {"category": k, "weight": round(v, 4)}
            for k, v in sorted(cat_weights.items(), key=lambda kv: kv[1], reverse=True)
        ],
        "methods": [
            {
                "key": r.key,
                "name": r.name,
                "category": r.category,
                "weight": round(r.weight, 6),
                "avg_hits_top6": round(r.avg_hits_top6, 4),
                "top6": [
                    {"n": n, "color": ball_color(n)} for n in r.top6
                ],
                "note": r.note,
            }
            for r in report.method_results
        ],
        "recent_draws": recent_rows,
    }


class DashboardHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        print(f"[Dashboard] {self.address_string()} - {format % args}")

    def _send_json(self, data: Any, status: int = 200) -> None:
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_file(self, path: Path, content_type: str) -> None:
        if not path.exists():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        raw = path.read_bytes()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
            return

        if parsed.path == "/api/predict":
            qs = parse_qs(parsed.query)
            seed_text = qs.get("seed_text", ["六合彩順遂"])[0]
            try:
                demo_draws = int(qs.get("demo_draws", ["0"])[0])
            except ValueError:
                demo_draws = 0
            demo_draws = max(0, min(demo_draws, 200))
            draw_id = qs.get("draw_id", [""])[0]
            draw_date = qs.get("draw_date", [""])[0]
            try:
                payload = build_prediction_payload(
                    seed_text=seed_text,
                    demo_draws=demo_draws,
                    draw_id=draw_id,
                    draw_date=draw_date,
                )
                self._send_json(payload)
            except Exception as exc:
                traceback.print_exc()
                self._send_json({"error": str(exc)}, status=500)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode("utf-8") if length > 0 else "{}"

        if parsed.path == "/api/add-draw":
            try:
                data = json.loads(body)
                draw_id = str(data.get("draw_id", "")).strip()
                draw_date = str(data.get("draw_date", "")).strip()
                mains_raw = data.get("main", [])
                if isinstance(mains_raw, str):
                    mains = [int(x.strip()) for x in mains_raw.split(",") if x.strip()]
                else:
                    mains = [int(x) for x in mains_raw]
                special = int(data.get("special", 0))
                if not draw_id or not draw_date:
                    raise ValueError("期號與日期不可為空。")
                df = append_draw(draw_id, draw_date, mains, special, source="manual")
                self._send_json({"ok": True, "message": f"已新增第 {draw_id} 期開獎紀錄，共 {len(df)} 期。"})
            except Exception as exc:
                self._send_json({"ok": False, "error": str(exc)}, status=400)
            return

        if parsed.path == "/api/fetch":
            try:
                fetched, msg = try_fetch_public_dataset()
                if fetched.empty:
                    fetched, msg2 = try_fetch_hkjc_graphql()
                    msg = f"{msg}｜備援：{msg2}"
                if not fetched.empty:
                    import pandas as pd

                    current = load_history()
                    save_history(pd.concat([current, fetched], ignore_index=True))
                self._send_json({"ok": not fetched.empty, "message": msg})
            except Exception as exc:
                self._send_json({"ok": False, "message": str(exc)}, status=500)
            return

        self.send_error(HTTPStatus.NOT_FOUND, "Not found")


def main() -> None:
    parser = argparse.ArgumentParser(description="啟動六合彩多方法綜合預測 Dashboard")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="監聽位址")
    parser.add_argument("--port", type=int, default=8765, help="監聽埠號")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), DashboardHandler)
    url = f"http://{args.host}:{args.port}/"
    print("=" * 64)
    print(f"  香港六合彩多方法綜合預測 Dashboard 已啟動！")
    print(f"  請在瀏覽器開啟：{url}")
    print("  按 Ctrl+C 停止伺服器。")
    print("=" * 64)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n伺服器已關閉。")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

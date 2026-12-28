"""香港六合彩多方法綜合分析與滾動回測預測程式。"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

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
from src.engine import PredictionReport, run_walk_forward_and_predict

# 確保 Windows PowerShell 輸出繁體中文不亂碼
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def print_report(report: PredictionReport, source_label: str) -> None:
    print("=" * 72)
    print("  香港六合彩（Mark Six）多方法融合分析與預測系統")
    print("=" * 72)
    print(f"資料來源　　：{source_label}（共 {report.history_draws} 期，滾動回測 {report.backtest_draws} 期）")
    print(f"目標期號　　：第 {report.draw_id} 期（預估日期：{report.draw_date} 21:30）")
    print(f"測字／靈感詞：{report.seed_text}")
    print("-" * 72)
    main_str = "  ".join(f"{n:02d}({ball_color(n)}/{number_element(n)})" for n in report.ensemble_main)
    spec_str = f"{report.ensemble_special:02d}({ball_color(report.ensemble_special)}/{number_element(report.ensemble_special)})"
    print(f"★ 整合推薦正選 6 碼：{main_str}")
    print(f"☆ 整合推薦特別號碼：{spec_str}")
    print("-" * 72)
    print(
        f"滾動回測平均命中數：{report.ensemble_avg_hits:.3f} 顆 / 期"
        f"（完全隨機理論期望：{report.random_expected_hits:.3f} 顆 / 期）"
    )
    print("\n【前 12 高權重候選號碼】")
    for rank, (num, prob, color, elem) in enumerate(report.top12_ranked, start=1):
        bar = "█" * int(round(prob * 600))
        print(f"  {rank:2d}. 號碼 {num:02d} ({color}波/{elem}) | 機率 {prob*100:5.2f}% | {bar}")

    print("\n【32 種方法明細（依滾動回測後動態權重排序）】")
    for r in report.method_results:
        nums_str = ",".join(f"{x:02d}" for x in r.top6)
        print(
            f"  [{r.category:<7}] {r.name:<12} | 權重 {r.weight*100:4.2f}% "
            f"| 均中 {r.avg_hits_top6:.2f} | 選號: {nums_str} | {r.note}"
        )
    print("=" * 72)
    print("提醒：六合彩屬獨立隨機開獎，本程式僅供統計研究、文化術數娛樂與程式學習，切勿沉迷賭博。")


def save_report_files(report: PredictionReport, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "latest_prediction.json"
    payload = {
        "draw_id": report.draw_id,
        "draw_date": report.draw_date,
        "seed_text": report.seed_text,
        "history_draws": report.history_draws,
        "backtest_draws": report.backtest_draws,
        "ensemble_main": report.ensemble_main,
        "ensemble_special": report.ensemble_special,
        "ensemble_avg_hits": round(report.ensemble_avg_hits, 4),
        "random_expected_hits": round(report.random_expected_hits, 4),
        "top12": [
            {"number": n, "prob": round(p, 6), "color": c, "element": e}
            for n, p, c, e in report.top12_ranked
        ],
        "methods": [
            {
                "key": r.key,
                "name": r.name,
                "category": r.category,
                "weight": round(r.weight, 6),
                "avg_hits_top6": round(r.avg_hits_top6, 4),
                "top6": r.top6,
                "note": r.note,
            }
            for r in report.method_results
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="香港六合彩多方法綜合預測與滾動回測程式")
    parser.add_argument("--fetch", action="store_true", help="嘗試從 HKJC 公開 GraphQL 更新最新開獎資料")
    parser.add_argument("--demo-backtest", type=int, default=0, help="使用 N 期模擬歷史資料展示長時間滾動回測")
    parser.add_argument("--draw-id", type=str, default="", help="指定預測期號 (例如 26/136)")
    parser.add_argument("--draw-date", type=str, default="", help="指定預測日期 YYYY-MM-DD (例如 2026-12-24)")
    parser.add_argument("--seed-text", type=str, default="六合彩順遂", help="供測字 / Gematria / 靈籤 使用的字詞")
    parser.add_argument(
        "--add-draw",
        nargs=4,
        metavar=("DRAW_ID", "DATE", "MAIN6", "SPECIAL"),
        help='新增一期開獎結果，例如：--add-draw "26/136" "2026-12-24" "1,5,12,23,34,45" "7"',
    )
    parser.add_argument("--save-report", action="store_true", help="輸出 JSON 報告至 output/latest_prediction.json")
    args = parser.parse_args()

    if args.add_draw:
        did, ddate, main6_str, spec_str = args.add_draw
        mains = [int(x.strip()) for x in main6_str.split(",") if x.strip()]
        df = append_draw(did, ddate, mains, int(spec_str), source="manual")
        print(f"已新增第 {did} 期 ({ddate}) 開獎紀錄，目前本地共 {len(df)} 期。")

    source_label = f"本地 CSV ({HISTORY_CSV.name})"
    history = load_history()

    if args.fetch:
        fetched, msg = try_fetch_public_dataset()
        if fetched.empty:
            fetched, msg2 = try_fetch_hkjc_graphql()
            msg = f"{msg}｜備援：{msg2}"
        print(f"[抓數狀態] {msg}")
        if not fetched.empty:
            import pandas as pd
            combined = pd.concat([history, fetched], ignore_index=True)
            save_history(combined)
            history = load_history()
            source_label = "公開資料集 CSV + 本地 CSV"

    if args.demo_backtest > 0:
        history = generate_simulated_history(n_draws=args.demo_backtest)
        source_label = f"模擬展示資料 ({args.demo_backtest} 期)"

    inferred_id, inferred_dt = infer_next_draw(history)
    target_id = args.draw_id.strip() or inferred_id
    if args.draw_date.strip():
        target_dt = datetime.strptime(args.draw_date.strip(), "%Y-%m-%d").replace(hour=21, minute=30)
    else:
        target_dt = inferred_dt

    ctx = DrawContext(draw_id=target_id, draw_dt=target_dt, seed_text=args.seed_text)
    report = run_walk_forward_and_predict(history, ctx)
    print_report(report, source_label)

    if args.save_report:
        out_dir = Path(__file__).resolve().parent / "output"
        save_report_files(report, out_dir)
        print(f"\n已儲存 JSON 報告至：{out_dir / 'latest_prediction.json'}")


if __name__ == "__main__":
    main()

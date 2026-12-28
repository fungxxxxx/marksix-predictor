"""自動分析下一期香港六合彩並透過 Telegram Bot 發送通知。"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict

import pandas as pd

from src.common import DrawContext, ball_color, number_element
from src.data_loader import infer_next_draw, load_history, save_history, try_fetch_public_dataset
from src.engine import PredictionReport, run_walk_forward_and_predict

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

DEFAULT_ENV_PATH = Path(r"c:\Users\fz\Desktop\hkjc-top4-predictor\telegram-alert\.env")


def load_env_file(env_path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    if not env_path.exists():
        raise FileNotFoundError(f"找不到環境設定檔：{env_path}")
    for line in env_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def format_telegram_message(report: PredictionReport, fetch_note: str) -> str:
    main_balls = "  ".join(
        f"<b>{n:02d}</b>({ball_color(n)}/{number_element(n)})" for n in report.ensemble_main
    )
    sp = report.ensemble_special
    spec_str = f"<b>{sp:02d}</b>({ball_color(sp)}/{number_element(sp)})"

    top10_lines = [
        f"{idx:2d}. <code>{n:02d}</code> ({c}波/{e}) — {p*100:.2f}%"
        for idx, (n, p, c, e) in enumerate(report.top12_ranked[:10], start=1)
    ]
    top5_methods = [
        f"• {r.name} ({r.category})｜權重 {r.weight*100:.2f}%｜均中 {r.avg_hits_top6:.2f}"
        for r in report.method_results[:5]
    ]

    lines = [
        "🎯 <b>香港六合彩下一期綜合分析</b>",
        f"📌 期號：<b>第 {report.draw_id} 期</b>（{report.draw_date} 21:30）",
        f"📊 資料：真實歷史 {report.history_draws} 期（滾動回測最近 {report.backtest_draws} 期）",
        f"🔄 同步：{fetch_note}",
        "",
        f"★ <b>整合推薦正選 6 碼</b>",
        main_balls,
        f"☆ <b>特別號碼</b>：{spec_str}",
        "",
        "📈 <b>回測參考</b>",
        f"• 32法整合均中：<b>{report.ensemble_avg_hits:.3f}</b> 顆/期",
        f"• 隨機理論期望：<b>{report.random_expected_hits:.3f}</b> 顆/期",
        "",
        "🔥 <b>前 10 高權重候選號碼</b>",
        *top10_lines,
        "",
        "🏆 <b>目前權重前 5 方法</b>",
        *top5_methods,
        "",
        "⚠️ <i>提醒：六合彩屬獨立隨機攪珠，本分析僅供統計研究與娛樂參考，請理性對待。</i>",
    ]
    return "\n".join(lines)


def send_telegram_message(token: str, chat_id: str, html_text: str) -> dict:
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    payload = {
        "chat_id": chat_id,
        "text": html_text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="分析下一期六合彩並發送 Telegram 通知")
    parser.add_argument("--env-file", type=str, default=str(DEFAULT_ENV_PATH), help=".env 檔案路徑")
    parser.add_argument("--seed-text", type=str, default="六合彩順遂", help="測字／靈感詞")
    parser.add_argument("--draw-id", type=str, default="", help="指定目標期號 (例如 27/001)")
    parser.add_argument("--draw-date", type=str, default="", help="指定目標日期 YYYY-MM-DD (例如 2027-01-02)")
    parser.add_argument("--label", type=str, default="", help="額外標註 (例如 新年金多寶)")
    parser.add_argument("--no-fetch", action="store_true", help="略過抓取最新公開歷史紀錄")
    parser.add_argument("--only-if-tomorrow", action="store_true", help="僅當下一期攪珠日為明天 (香港時間) 時才發送")
    parser.add_argument("--dry-run", action="store_true", help="僅列印訊息，不實際發送")
    args = parser.parse_args()

    env_token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    env_chat_id = os.environ.get("TELEGRAM_CHAT_ID", "").strip()
    if env_token and env_chat_id:
        token, chat_id = env_token, env_chat_id
    else:
        env = load_env_file(Path(args.env_file))
        token = env_token or env.get("TELEGRAM_BOT_TOKEN", "")
        chat_id = env_chat_id or env.get("TELEGRAM_CHAT_ID", "")
    if not token or not chat_id:
        raise ValueError("缺少 TELEGRAM_BOT_TOKEN 或 TELEGRAM_CHAT_ID（請設定環境變數或提供 .env 檔）")

    history = load_history()
    fetch_note = "使用本地 CSV"
    if not args.no_fetch:
        fetched, msg = try_fetch_public_dataset()
        if not fetched.empty:
            save_history(pd.concat([history, fetched], ignore_index=True))
            history = load_history()
            fetch_note = f"已同步公開資料集（最新 {history.iloc[-1]['draw_id']}）"
        else:
            fetch_note = "同步失敗，沿用本地 CSV"

    inferred_id, inferred_dt = infer_next_draw(history)
    draw_id = args.draw_id.strip() or inferred_id
    if args.draw_date.strip():
        draw_dt = datetime.strptime(args.draw_date.strip(), "%Y-%m-%d").replace(hour=21, minute=30)
    else:
        draw_dt = inferred_dt
    if args.only_if_tomorrow:
        hkt = timezone(timedelta(hours=8))
        tomorrow_hkt = (datetime.now(hkt) + timedelta(days=1)).date()
        if draw_dt.date() != tomorrow_hkt:
            print(f"下一期日期為 {draw_dt.date()}，並非明天 ({tomorrow_hkt})，本次略過發送。")
            return

    ctx = DrawContext(draw_id=draw_id, draw_dt=draw_dt, seed_text=args.seed_text)
    report = run_walk_forward_and_predict(history, ctx, max_backtest_window=200)
    message = format_telegram_message(report, fetch_note)
    if args.label.strip():
        message = message.replace(
            f"第 {report.draw_id} 期",
            f"第 {report.draw_id} 期【{args.label.strip()}】",
            1,
        )

    if args.dry_run:
        print(message)
        return

    try:
        res = send_telegram_message(token, chat_id, message)
        if res.get("ok"):
            msg_id = (res.get("result") or {}).get("message_id")
            print(f"已成功發送 Telegram 通知！期號：{report.draw_id}，message_id={msg_id}")
            print(f"推薦正選：{report.ensemble_main} + 特別號：{report.ensemble_special}")
        else:
            print(f"Telegram API 回傳錯誤：{res.get('description', res)}")
            sys.exit(1)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")
        print(f"Telegram HTTP 錯誤 {exc.code}：{body}")
        sys.exit(1)


if __name__ == "__main__":
    main()

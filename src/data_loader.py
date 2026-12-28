"""歷史開獎資料載入、新增與模擬資料產生器。"""

from __future__ import annotations

import csv
import io
import json
import urllib.error
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
HISTORY_CSV = DATA_DIR / "marksix_history.csv"
COLUMNS = ["draw_id", "draw_date", "n1", "n2", "n3", "n4", "n5", "n6", "special", "source"]


def load_history(csv_path: Path = HISTORY_CSV) -> pd.DataFrame:
    """讀取本地歷史開獎資料並依日期排序去重。"""
    if not csv_path.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(csv_path, dtype={"draw_id": str, "source": str})
    for c in ["n1", "n2", "n3", "n4", "n5", "n6", "special"]:
        df[c] = df[c].astype(int)
    df["draw_date"] = pd.to_datetime(df["draw_date"]).dt.strftime("%Y-%m-%d")
    df = df.drop_duplicates(subset=["draw_id"], keep="last")
    df = df.sort_values(["draw_date", "draw_id"]).reset_index(drop=True)
    return df


def save_history(df: pd.DataFrame, csv_path: Path = HISTORY_CSV) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df = df.drop_duplicates(subset=["draw_id"], keep="last")
    df = df.sort_values(["draw_date", "draw_id"]).reset_index(drop=True)
    df[COLUMNS].to_csv(csv_path, index=False, encoding="utf-8")


def append_draw(
    draw_id: str,
    draw_date_str: str,
    main_numbers: List[int],
    special: int,
    source: str = "manual",
    csv_path: Path = HISTORY_CSV,
) -> pd.DataFrame:
    """新增一期真實開獎結果並儲存。"""
    if len(main_numbers) != 6:
        raise ValueError("正選號碼必須剛好 6 個。")
    nums = sorted(int(x) for x in main_numbers)
    if len(set(nums)) != 6 or any(x < 1 or x > 49 for x in nums):
        raise ValueError("正選號碼必須為 1..49 且不可重複。")
    if special < 1 or special > 49 or special in nums:
        raise ValueError("特別號碼必須為 1..49 且不可與正選重複。")

    df = load_history(csv_path)
    row = {
        "draw_id": draw_id.strip(),
        "draw_date": pd.to_datetime(draw_date_str).strftime("%Y-%m-%d"),
        "n1": nums[0],
        "n2": nums[1],
        "n3": nums[2],
        "n4": nums[3],
        "n5": nums[4],
        "n6": nums[5],
        "special": int(special),
        "source": source,
    }
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    save_history(df, csv_path)
    return load_history(csv_path)


def next_draw_date(last_date: date) -> date:
    """六合彩一般於逢星期二、四、六攪珠，推測下一期日期。"""
    d = last_date + timedelta(days=1)
    while d.weekday() not in (1, 3, 5):  # Tue=1, Thu=3, Sat=5
        d += timedelta(days=1)
    return d


def infer_next_draw(df: pd.DataFrame) -> Tuple[str, datetime]:
    """由最後一期推斷下一期期號與開獎時間 (香港時間 21:30)。"""
    if df.empty:
        today = date.today()
        return f"{today.year % 100:02d}/001", datetime(today.year, today.month, today.day, 21, 30)

    last = df.iloc[-1]
    last_dt = datetime.strptime(str(last["draw_date"]), "%Y-%m-%d").date()
    nd = next_draw_date(last_dt)
    last_id = str(last["draw_id"])
    parts = last_id.split("/")
    if len(parts) == 2 and parts[1].isdigit():
        yy = nd.year % 100
        num = int(parts[1]) + 1 if int(parts[0]) == yy else 1
        new_id = f"{yy:02d}/{num:03d}"
    else:
        new_id = f"{nd.year % 100:02d}/001"
    return new_id, datetime(nd.year, nd.month, nd.day, 21, 30)


def generate_simulated_history(n_draws: int = 80, seed: int = 20261224) -> pd.DataFrame:
    """
    產生僅供程式功能與回測展示用的模擬歷史資料 (不會覆寫真實 CSV)。
    """
    rng = np.random.default_rng(seed)
    # 模擬往回推算 n_draws 期
    d = date(2026, 12, 8)
    dates: List[date] = []
    while len(dates) < n_draws:
        if d.weekday() in (1, 3, 5):
            dates.append(d)
        d -= timedelta(days=1)
    dates.reverse()

    rows = []
    for idx, dt in enumerate(dates, start=1):
        draw = rng.choice(np.arange(1, 50), size=7, replace=False)
        mains = sorted(int(x) for x in draw[:6])
        spec = int(draw[6])
        rows.append(
            {
                "draw_id": f"{dt.year % 100:02d}/{idx:03d}",
                "draw_date": dt.isoformat(),
                "n1": mains[0],
                "n2": mains[1],
                "n3": mains[2],
                "n4": mains[3],
                "n5": mains[4],
                "n6": mains[5],
                "special": spec,
                "source": "simulated_demo",
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


PUBLIC_CSV_URL = "https://raw.githubusercontent.com/marksixdata/marksix-draws-dataset/main/data/hkjc.csv"


def _format_issue_to_draw_id(issue: str) -> str:
    s = issue.strip()
    if len(s) == 7 and s.isdigit():
        return f"{s[2:4]}/{s[4:]}"
    return s


def try_fetch_public_dataset(url: str = PUBLIC_CSV_URL) -> Tuple[pd.DataFrame, str]:
    """
    從公開 GitHub 資料集 (marksixdata/marksix-draws-dataset) 抓取香港六合彩歷史開獎紀錄。
    資料自 2020-01-02 起持續更新，無需直接連線 HKJC GraphQL 白名單端點。
    """
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            text = resp.read().decode("utf-8")
        reader = csv.DictReader(io.StringIO(text))
        rows = []
        for item in reader:
            issue = str(item.get("issue", "")).strip()
            d_str = str(item.get("date", "")).strip()[:10]
            try:
                mains = sorted(int(item[f"n{i}"]) for i in range(1, 7))
                spec = int(item["special"])
            except (KeyError, ValueError, TypeError):
                continue
            if len(set(mains)) != 6 or any(n < 1 or n > 49 for n in mains):
                continue
            if spec < 1 or spec > 49 or spec in mains:
                continue
            rows.append(
                {
                    "draw_id": _format_issue_to_draw_id(issue),
                    "draw_date": d_str,
                    "n1": mains[0],
                    "n2": mains[1],
                    "n3": mains[2],
                    "n4": mains[3],
                    "n5": mains[4],
                    "n6": mains[5],
                    "special": spec,
                    "source": "public_github_csv",
                }
            )
        if not rows:
            return pd.DataFrame(columns=COLUMNS), "公開資料集未包含有效開獎紀錄。"
        df = pd.DataFrame(rows, columns=COLUMNS)
        return df, f"成功從公開資料集取得 {len(df)} 期真實開獎紀錄（{df['draw_date'].min()} 至 {df['draw_date'].max()}）。"
    except (urllib.error.URLError, TimeoutError, ValueError) as exc:
        return pd.DataFrame(columns=COLUMNS), f"無法連線公開資料集：{exc}"


def try_fetch_hkjc_graphql(last_n: int = 20) -> Tuple[pd.DataFrame, str]:
    """
    嘗試連線 HKJC 公開 GraphQL 端點。
    註：HKJC 端點採 query whitelist 機制，若端點回傳 WHITELIST_ERROR，
    程式會安全降級至本地 CSV 資料並提示使用者可匯入 CSV 或使用 --add-draw 新增開獎。
    """
    url = "https://info.cld.hkjc.com/graphql/base/"
    payload = {
        "query": "{ lotteryDraws { id year no drawDate drawResult { drawnNo xDrawnNo } } }"
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0",
            "Origin": "https://bet.hkjc.com",
            "Referer": "https://bet.hkjc.com/marksix/",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        if data.get("errors"):
            msg = data["errors"][0].get("message", "Unknown GraphQL error")
            return pd.DataFrame(columns=COLUMNS), f"HKJC GraphQL 回傳限制：{msg}（已改用本地 CSV 資料）"
        draws = (data.get("data") or {}).get("lotteryDraws") or []
        if not draws:
            return pd.DataFrame(columns=COLUMNS), "HKJC GraphQL 未回傳開獎資料（已改用本地 CSV 資料）"
        rows = []
        for item in draws[:last_n]:
            res = item.get("drawResult") or {}
            drawn = sorted(int(x) for x in res.get("drawnNo", []))
            spec = int(res.get("xDrawnNo", 0))
            if len(drawn) == 6 and 1 <= spec <= 49:
                yr = str(item.get("year", ""))[-2:]
                no = int(item.get("no", 0))
                rows.append(
                    {
                        "draw_id": f"{yr}/{no:03d}",
                        "draw_date": str(item.get("drawDate", ""))[:10],
                        "n1": drawn[0],
                        "n2": drawn[1],
                        "n3": drawn[2],
                        "n4": drawn[3],
                        "n5": drawn[4],
                        "n6": drawn[5],
                        "special": spec,
                        "source": "hkjc_live",
                    }
                )
        return pd.DataFrame(rows, columns=COLUMNS), f"成功由 HKJC 取得 {len(rows)} 期資料。"
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
        return pd.DataFrame(columns=COLUMNS), f"無法即時連線 HKJC：{exc}（已改用本地 CSV 資料）"

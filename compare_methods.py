"""以真實歷史開獎紀錄嚴格比較 32 種預測方法的準確度 (Walk-Forward Backtest)。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from src.common import DrawContext
from src.data_loader import load_history
from src.engine import ALL_METHODS, MAIN_COLS, METHOD_CATEGORY

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def normal_two_tailed_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def run_comparison(window: int = 300, seed_text: str = "六合彩順遂", save_json: bool = True) -> None:
    history = load_history()
    T = len(history)
    if T < 10:
        raise RuntimeError(f"歷史資料不足 ({T} 期)，請先更新 data/marksix_history.csv")

    start_idx = max(1, T - window) if window > 0 else 1
    evaluated = T - start_idx

    keys = list(ALL_METHODS.keys())
    n_methods = len(keys)
    weights = np.array([1.35 if METHOD_CATEGORY[k] == "數理與AI" else 1.0 for k in keys], dtype=float)
    weights /= np.sum(weights)

    hits_matrix = np.zeros((evaluated, n_methods), dtype=int)
    log_prob_sums = np.zeros(n_methods, dtype=float)
    ensemble_hits = np.zeros(evaluated, dtype=int)

    print(f"正在對真實歷史資料共 {T} 期中，最近 {evaluated} 期（{history.iloc[start_idx]['draw_date']} 至 {history.iloc[-1]['draw_date']}）執行嚴格滾動回測...")

    for step, t in enumerate(range(start_idx, T)):
        past = history.iloc[:t]
        row = history.iloc[t]
        actual_main = set(int(row[c]) for c in MAIN_COLS)
        dt = datetime.strptime(str(row["draw_date"]), "%Y-%m-%d").replace(hour=21, minute=30)
        ctx_t = DrawContext(draw_id=str(row["draw_id"]), draw_dt=dt, seed_text=seed_text)

        probs_matrix = np.zeros((n_methods, 49), dtype=float)
        step_rewards = np.zeros(n_methods, dtype=float)

        for i, k in enumerate(keys):
            _, fn = ALL_METHODS[k]
            p, _ = fn(past, ctx_t)
            probs_matrix[i] = p
            top6 = set(int(x) + 1 for x in np.argsort(p)[-6:])
            h = len(top6 & actual_main)
            hits_matrix[step, i] = h
            actual_p = float(np.mean([p[n - 1] for n in actual_main]))
            log_prob_sums[i] += float(np.log(max(actual_p, 1e-9)))
            step_rewards[i] = h / 6.0 + 0.05 * np.log(max(actual_p * 49.0, 1e-6))

        ens_p = weights @ probs_matrix
        ens_top6 = set(int(x) + 1 for x in np.argsort(ens_p)[-6:])
        ensemble_hits[step] = len(ens_top6 & actual_main)

        weights = weights * np.exp(0.20 * (step_rewards - np.mean(step_rewards)))
        weights = np.clip(weights, 0.005, 1.0)
        weights /= np.sum(weights)

        if (step + 1) % 50 == 0 or (step + 1) == evaluated:
            print(f"  進度：{step + 1}/{evaluated} 期")

    # 超幾何分佈 (49 選 6 猜中 6 球) 理論期望與標準差
    mu = 36.0 / 49.0  # 0.734693877...
    var_single = 6.0 * (6.0 / 49.0) * (43.0 / 49.0) * (43.0 / 48.0)  # 0.5784...
    se = math.sqrt(var_single / evaluated)
    uniform_lp = math.log(1.0 / 49.0)

    results = []
    for i, k in enumerate(keys):
        name, _ = ALL_METHODS[k]
        col = hits_matrix[:, i]
        avg_h = float(np.mean(col))
        z = (avg_h - mu) / se
        p_val = normal_two_tailed_p(z)
        lp_lift = float(log_prob_sums[i] / evaluated - uniform_lp)
        results.append(
            {
                "key": k,
                "name": name,
                "category": METHOD_CATEGORY[k],
                "avg_hits": avg_h,
                "total_hits": int(np.sum(col)),
                "z_score": z,
                "p_value": p_val,
                "hit_ge2": int(np.sum(col >= 2)),
                "hit_ge3": int(np.sum(col >= 3)),
                "hit_ge4": int(np.sum(col >= 4)),
                "lp_lift": lp_lift,
                "final_weight": float(weights[i]),
            }
        )

    results.sort(key=lambda r: (r["avg_hits"], r["lp_lift"]), reverse=True)

    ens_avg = float(np.mean(ensemble_hits))
    ens_z = (ens_avg - mu) / se
    ens_p = normal_two_tailed_p(ens_z)

    # 類別平均
    cat_stats = {}
    for cat in ["數理與AI", "東方術數", "西洋與世界曆法"]:
        sub = [r for r in results if r["category"] == cat]
        cat_stats[cat] = float(np.mean([r["avg_hits"] for r in sub]))

    print("\n" + "=" * 96)
    print(f"  香港六合彩真實歷史回測排行榜（最近 {evaluated} 期，{history.iloc[start_idx]['draw_date']} ~ {history.iloc[-1]['draw_date']}）")
    print("=" * 96)
    print(f"完全隨機理論期望：{mu:.4f} 顆/期 | 標準誤 SE：{se:.4f} | 32法整合平均：{ens_avg:.4f} 顆/期 (z={ens_z:+.2f}, p={ens_p:.3f})")
    print(
        f"類別平均命中：數理與AI {cat_stats['數理與AI']:.4f} | 東方術數 {cat_stats['東方術數']:.4f} | 西洋與世界曆法 {cat_stats['西洋與世界曆法']:.4f}"
    )
    print("-" * 96)
    print(f"{'名次':<4} {'方法':<16} {'類別':<12} {'均中顆數':>8} {'總命中':>6} {'z-score':>8} {'p-value':>8} {'≥2/≥3/≥4':>10} {'權重':>6}")
    print("-" * 96)
    for rank, r in enumerate(results, start=1):
        flag = " *" if r["p_value"] < 0.05 else ""
        print(
            f"{rank:<4} {r['name']:<16} {r['category']:<12} "
            f"{r['avg_hits']:>8.4f} {r['total_hits']:>6d} {r['z_score']:>+8.2f} {r['p_value']:>8.3f}{flag}"
            f" {r['hit_ge2']:>2}/{r['hit_ge3']:>2}/{r['hit_ge4']:>2}  {r['final_weight']*100:>5.2f}%"
        )
    print("=" * 96)
    print("說明：* 代表 p < 0.05（但同時測試 32 種方法時，Bonferroni 顯著門檻約為 p < 0.00156）。")
    print("若無方法通過多重檢定門檻，代表各方法表現均落在公平隨機攪珠的統計波動範圍內。")

    if save_json:
        out_path = Path(__file__).resolve().parent / "output" / "method_comparison.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "total_history_draws": T,
                    "evaluated_draws": evaluated,
                    "date_from": str(history.iloc[start_idx]["draw_date"]),
                    "date_to": str(history.iloc[-1]["draw_date"]),
                    "random_expected_hits": round(mu, 6),
                    "standard_error": round(se, 6),
                    "ensemble_avg_hits": round(ens_avg, 6),
                    "ensemble_z_score": round(ens_z, 4),
                    "ensemble_p_value": round(ens_p, 4),
                    "category_avg_hits": {k: round(v, 6) for k, v in cat_stats.items()},
                    "results": results,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\n詳細比較結果已儲存至：{out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="比較 32 種六合彩預測方法在真實歷史紀錄的準確度")
    parser.add_argument("--window", type=int, default=300, help="回測最近 N 期 (0 = 全部)")
    parser.add_argument("--seed-text", type=str, default="六合彩順遂", help="測字 / Gematria 用字")
    args = parser.parse_args()
    run_comparison(window=args.window, seed_text=args.seed_text)

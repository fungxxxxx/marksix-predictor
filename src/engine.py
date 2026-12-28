"""整合預測引擎：滾動回測 (Walk-Forward Backtest)、權重動態更新 (Hedge) 與多方法融合。"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from .common import DrawContext, ball_color, number_element
from .eastern_divination import EASTERN_METHODS
from .stats_methods import STATS_METHODS
from .western_world import WESTERN_WORLD_METHODS

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]
ALL_METHODS: Dict[str, Tuple[str, Callable[[pd.DataFrame, DrawContext], Tuple[np.ndarray, str]]]] = {}
ALL_METHODS.update(STATS_METHODS)
ALL_METHODS.update(EASTERN_METHODS)
ALL_METHODS.update(WESTERN_WORLD_METHODS)

METHOD_CATEGORY: Dict[str, str] = {}
for k in STATS_METHODS:
    METHOD_CATEGORY[k] = "數理與AI"
for k in EASTERN_METHODS:
    METHOD_CATEGORY[k] = "東方術數"
for k in WESTERN_WORLD_METHODS:
    METHOD_CATEGORY[k] = "西洋與世界曆法"


@dataclass
class MethodResult:
    key: str
    name: str
    category: str
    weight: float
    avg_hits_top6: float
    avg_log_prob: float
    top6: List[int]
    probs: np.ndarray
    note: str


@dataclass
class PredictionReport:
    draw_id: str
    draw_date: str
    seed_text: str
    history_draws: int
    backtest_draws: int
    ensemble_main: List[int]
    ensemble_special: int
    top12_ranked: List[Tuple[int, float, str, str]]
    method_results: List[MethodResult]
    ensemble_avg_hits: float
    random_expected_hits: float


def _context_from_row(row: pd.Series, seed_text: str) -> DrawContext:
    dt = datetime.strptime(str(row["draw_date"]), "%Y-%m-%d").replace(hour=21, minute=30)
    return DrawContext(draw_id=str(row["draw_id"]), draw_dt=dt, seed_text=seed_text)


def run_walk_forward_and_predict(
    history: pd.DataFrame,
    target_ctx: DrawContext,
    learning_rate: float = 0.15,
    min_warmup: int = 1,
    max_backtest_window: int = 200,
) -> PredictionReport:
    """
    對歷史開獎執行嚴格時間順序的滾動回測 (只用當期以前的紀錄預測當期)，
    使用指數權重更新 (Hedge / Multiplicative Weights) 持續調整 32 種方法權重，
    最後融合所有方法預測下一期。
    """
    keys = list(ALL_METHODS.keys())
    n_methods = len(keys)
    # 初始給予現代統計類略高先驗權重，東方/西洋術數均等
    weights = np.array(
        [1.35 if k in STATS_METHODS else 1.0 for k in keys],
        dtype=float,
    )
    weights /= np.sum(weights)

    hit_counts = np.zeros(n_methods, dtype=float)
    log_prob_sums = np.zeros(n_methods, dtype=float)
    ensemble_hits = 0.0
    evaluated = 0

    T = len(history)
    start_idx = max(min_warmup, 0)
    if max_backtest_window > 0 and T - start_idx > max_backtest_window:
        start_idx = T - max_backtest_window
    if T > start_idx:
        for t in range(start_idx, T):
            past = history.iloc[:t]
            row = history.iloc[t]
            actual_main = set(int(row[c]) for c in MAIN_COLS)
            ctx_t = _context_from_row(row, target_ctx.seed_text)

            probs_matrix = np.zeros((n_methods, 49), dtype=float)
            step_rewards = np.zeros(n_methods, dtype=float)
            for i, k in enumerate(keys):
                _, fn = ALL_METHODS[k]
                p, _ = fn(past, ctx_t)
                probs_matrix[i] = p
                pred_top6 = set(int(x) + 1 for x in np.argsort(p)[-6:])
                hits = len(pred_top6 & actual_main)
                hit_counts[i] += hits
                actual_p = float(np.mean([p[n - 1] for n in actual_main]))
                log_prob_sums[i] += float(np.log(max(actual_p, 1e-9)))
                # 獎勵函數：命中顆數 + 對數機率增益
                step_rewards[i] = hits / 6.0 + 0.05 * np.log(max(actual_p * 49.0, 1e-6))

            # 記錄本輪整合預測命中數 (回測前先用舊權重預測)
            ens_p = weights @ probs_matrix
            ens_top6 = set(int(x) + 1 for x in np.argsort(ens_p)[-6:])
            ensemble_hits += len(ens_top6 & actual_main)
            evaluated += 1

            # 動態更新權重 (保持最小探索下限，避免單一方法完全歸零)
            weights = weights * np.exp(learning_rate * (step_rewards - np.mean(step_rewards)))
            weights = np.clip(weights, 0.005, 1.0)
            weights /= np.sum(weights)

    # 對目標下一期進行預測
    method_results: List[MethodResult] = []
    final_probs = np.zeros((n_methods, 49), dtype=float)
    for i, k in enumerate(keys):
        name, fn = ALL_METHODS[k]
        p, note = fn(history, target_ctx)
        final_probs[i] = p
        top6 = sorted(int(x) + 1 for x in np.argsort(p)[-6:])
        avg_hits = hit_counts[i] / evaluated if evaluated > 0 else 0.0
        avg_lp = log_prob_sums[i] / evaluated if evaluated > 0 else float(np.log(1.0 / 49.0))
        method_results.append(
            MethodResult(
                key=k,
                name=name,
                category=METHOD_CATEGORY[k],
                weight=float(weights[i]),
                avg_hits_top6=float(avg_hits),
                avg_log_prob=float(avg_lp),
                top6=top6,
                probs=p,
                note=note,
            )
        )

    ensemble_p = weights @ final_probs
    ranked_idx = np.argsort(ensemble_p)[::-1]
    ensemble_main = sorted(int(x) + 1 for x in ranked_idx[:6])
    ensemble_special = int(ranked_idx[6]) + 1
    top12_ranked = [
        (int(idx) + 1, float(ensemble_p[idx]), ball_color(int(idx) + 1), number_element(int(idx) + 1))
        for idx in ranked_idx[:12]
    ]

    method_results.sort(key=lambda r: r.weight, reverse=True)
    # 隨機從 49 選 6 命中 6 顆開獎號的理論期望值 = 6 * 6 / 49 ≈ 0.7347
    return PredictionReport(
        draw_id=target_ctx.draw_id,
        draw_date=target_ctx.draw_date.isoformat(),
        seed_text=target_ctx.seed_text,
        history_draws=T,
        backtest_draws=evaluated,
        ensemble_main=ensemble_main,
        ensemble_special=ensemble_special,
        top12_ranked=top12_ranked,
        method_results=method_results,
        ensemble_avg_hits=(ensemble_hits / evaluated) if evaluated > 0 else 0.0,
        random_expected_hits=36.0 / 49.0,
    )

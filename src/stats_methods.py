"""現代數理、統計與機器學習預測模組 (7 種方法)。"""

from __future__ import annotations

from typing import Callable, Dict, List, Tuple

import numpy as np
import pandas as pd

from .common import DrawContext, NUMBERS, deterministic_rng, normalize_scores

MAIN_COLS = ["n1", "n2", "n3", "n4", "n5", "n6"]
ALL_COLS = MAIN_COLS + ["special"]


def _draw_matrix(history: pd.DataFrame, include_special: bool = True) -> np.ndarray:
    """回傳 shape=(T, 49) 的 0/1 出現矩陣。"""
    if history.empty:
        return np.zeros((0, 49), dtype=float)
    cols = ALL_COLS if include_special else MAIN_COLS
    mat = np.zeros((len(history), 49), dtype=float)
    vals = history[cols].to_numpy(dtype=int)
    for t, row in enumerate(vals):
        for n in row:
            if 1 <= n <= 49:
                mat[t, n - 1] = 1.0
    return mat


def _omission_gaps(mat: np.ndarray) -> np.ndarray:
    """計算每個號碼距離上次開出的遺漏期數。"""
    T = mat.shape[0]
    gaps = np.full(49, float(T), dtype=float)
    for n in range(49):
        hits = np.where(mat[:, n] > 0)[0]
        if len(hits) > 0:
            gaps[n] = float(T - 1 - hits[-1])
    return gaps


def bayesian_posterior(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """貝氏機率：Dirichlet-Multinomial 共軛後驗分佈 (含時間衰減權重)。"""
    mat = _draw_matrix(history, include_special=True)
    if len(mat) == 0:
        return normalize_scores(np.ones(49)), "無歷史資料，採用均勻先驗分佈"
    T = len(mat)
    # 近期衰減權重
    weights = np.exp(-0.02 * np.arange(T - 1, -1, -1))
    alpha0 = 1.5  # 弱資訊均勻先驗
    weighted_counts = weights @ mat
    post = (alpha0 + weighted_counts) / (alpha0 * 49.0 + np.sum(weighted_counts))
    top3 = (np.argsort(post)[-3:][::-1] + 1).tolist()
    return normalize_scores(post), f"Dirichlet 先驗 α={alpha0}，後驗最高：{top3}"


def time_series_analysis(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """時間序列分析：EWMA 短期/長期動能 + 滯後自相關特徵。"""
    mat = _draw_matrix(history, include_special=False)
    if len(mat) < 3:
        return normalize_scores(np.ones(49)), "期數較少，採用平穩基線"
    T = len(mat)
    w_short = np.exp(-0.18 * np.arange(T - 1, -1, -1))
    w_short /= np.sum(w_short)
    w_long = np.exp(-0.03 * np.arange(T - 1, -1, -1))
    w_long /= np.sum(w_long)

    ewma_s = w_short @ mat
    ewma_l = w_long @ mat
    momentum = ewma_s - ewma_l

    # 滯後 1 期條件轉移加權
    last_draw = mat[-1]
    score = 0.55 * ewma_l + 0.30 * np.maximum(momentum, -0.05) + 0.15 * (1.0 - last_draw) / 49.0
    # 輕微結合同期/鄰號平滑
    smoothed = 0.8 * score + 0.1 * np.roll(score, 1) + 0.1 * np.roll(score, -1)
    top3 = (np.argsort(smoothed)[-3:][::-1] + 1).tolist()
    return normalize_scores(smoothed), f"EWMA 短長動能平滑，前 3：{top3}"


def monte_carlo_simulation(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """蒙地卡羅模擬：基於後驗與間隔分佈進行 20,000 次模擬抽球。"""
    rng = deterministic_rng("monte_carlo", ctx)
    bayes_p, _ = bayesian_posterior(history, ctx)
    mat = _draw_matrix(history, include_special=False)
    gaps = _omission_gaps(mat) if len(mat) > 0 else np.zeros(49)
    # 輕微調整抽樣機率 (結合遺漏回復與後驗)
    gap_factor = 1.0 + 0.08 * np.tanh((gaps - 7.0) / 6.0)
    p = bayes_p * gap_factor
    p = p / np.sum(p)

    n_sim = 20000
    # 使用 Gumbel-top-k 快速向量化無放回抽樣 (等效於依機率抽出 6 球)
    gumbel = -np.log(-np.log(np.clip(rng.random((n_sim, 49)), 1e-12, 1.0 - 1e-12)))
    scores_sim = np.log(np.clip(p, 1e-12, 1.0))[None, :] + gumbel
    top6_idx = np.argpartition(scores_sim, -6, axis=1)[:, -6:]
    counts = np.bincount(top6_idx.ravel(), minlength=49).astype(float)
    probs = counts / np.sum(counts)
    top3 = (np.argsort(probs)[-3:][::-1] + 1).tolist()
    return normalize_scores(probs), f"模擬 {n_sim:,} 次抽球，頻率最高：{top3}"


def game_theory_ev(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """
    博弈論 (反擁擠 / 期望值優化)：
    一般玩家偏好生日號 (1-31)、幸運尾數 (8,6) 與連號。
    六合彩每球中獎機率理論相等，避開熱門擁擠號可降低分獎人數、提高期望派彩。
    """
    crowding = np.zeros(49, dtype=float)
    for idx, n in enumerate(NUMBERS):
        # 生日偏好 1..31
        if n <= 31:
            crowding[idx] += 0.35
        if n <= 12:
            crowding[idx] += 0.10
        # 華人偏好尾數 8, 6, 9, 3；避開 4
        tail = n % 10
        if tail in (8, 6):
            crowding[idx] += 0.18
        elif tail in (9, 3):
            crowding[idx] += 0.08
        elif tail == 4:
            crowding[idx] -= 0.15
        # 重複疊字 (11, 22, 33, 44) 與整十
        if n in (11, 22, 33, 44):
            crowding[idx] += 0.12
        if n % 10 == 0:
            crowding[idx] += 0.08
        # 上期剛開出號碼往往有跟風效應
    if not history.empty:
        last_nums = history[ALL_COLS].iloc[-1].to_numpy(dtype=int)
        for n in last_nums:
            if 1 <= n <= 49:
                crowding[n - 1] += 0.22
    # 期望值與擁擠度成反比
    anti_crowd = np.exp(-crowding)
    top3 = (np.argsort(anti_crowd)[-3:][::-1] + 1).tolist()
    return normalize_scores(anti_crowd), f"反擁擠期望值策略 (低分獎風險)：{top3}"


def ml_online_ridge(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """
    AI／機器學習：L2 正則化線性/嶺回歸特徵評分器。
    特徵包含：短期頻率、長期頻率、遺漏期數、奇偶/大小/區段狀態、尾數頻率、鄰號效應。
    """
    mat = _draw_matrix(history, include_special=False)
    T = len(mat)

    def build_features(prefix_mat: np.ndarray) -> np.ndarray:
        t_len = len(prefix_mat)
        f = np.zeros((49, 8), dtype=float)
        if t_len == 0:
            return f
        # 1. 近 5 期頻率
        f[:, 0] = np.mean(prefix_mat[-min(5, t_len):], axis=0)
        # 2. 近 20 期頻率
        f[:, 1] = np.mean(prefix_mat[-min(20, t_len):], axis=0)
        # 3. 全期頻率
        f[:, 2] = np.mean(prefix_mat, axis=0)
        # 4. 正規化遺漏期數
        f[:, 3] = np.tanh(_omission_gaps(prefix_mat) / 10.0)
        # 5. 上一期鄰號共現指標
        last = prefix_mat[-1]
        f[:, 4] = 0.5 * (np.roll(last, 1) + np.roll(last, -1))
        # 6. 同尾數近 5 期熱度
        recent5 = np.sum(prefix_mat[-min(5, t_len):], axis=0)
        tail_heat = np.zeros(10, dtype=float)
        for i in range(49):
            tail_heat[(i + 1) % 10] += recent5[i]
        for i in range(49):
            f[i, 5] = tail_heat[(i + 1) % 10] / 5.0
        # 7. 奇偶趨勢均值回歸
        odd_ratio = np.mean(np.sum(prefix_mat[:, ::2], axis=1) / 6.0)
        f[:, 6] = np.array([(0.5 - odd_ratio) if (n % 2 == 1) else (odd_ratio - 0.5) for n in NUMBERS])
        # 8. 大小趨勢均值回歸 (25+ 為大)
        big_ratio = np.mean(np.sum(prefix_mat[:, 24:], axis=1) / 6.0)
        f[:, 7] = np.array([(0.5 - big_ratio) if (n >= 25) else (big_ratio - 0.5) for n in NUMBERS])
        return f

    if T < 6:
        # 歷史太少時使用先驗特徵權重
        feats = build_features(mat)
        prior_w = np.array([-0.15, 0.25, 0.30, 0.20, 0.15, 0.10, 0.25, 0.25])
        pred = feats @ prior_w + 6.0 / 49.0
        top3 = (np.argsort(pred)[-3:][::-1] + 1).tolist()
        return normalize_scores(pred), f"少樣本先驗特徵模型，前 3：{top3}"

    X_list: List[np.ndarray] = []
    y_list: List[np.ndarray] = []
    start = max(1, T - 60)
    for t in range(start, T):
        X_list.append(build_features(mat[:t]))
        y_list.append(mat[t])
    X = np.vstack(X_list)
    y = np.concatenate(y_list)
    # 嶺回歸閉式解 (X^T X + lam I) w = X^T y
    lam = 8.0
    xtx = X.T @ X + lam * np.eye(X.shape[1])
    xty = X.T @ y
    w = np.linalg.solve(xtx, xty)
    feats_now = build_features(mat)
    pred = feats_now @ w
    top3 = (np.argsort(pred)[-3:][::-1] + 1).tolist()
    return normalize_scores(pred), f"L2 嶺回歸在線訓練 ({len(y_list)} 期樣本)，前 3：{top3}"


def actuarial_hazard(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """
    精算學：生存分析與風險率 (Hazard Rate)。
    估算各號碼在目前遺漏期數下的經驗回復風險率與超額遺漏壓力。
    """
    mat = _draw_matrix(history, include_special=False)
    if len(mat) < 3:
        return normalize_scores(np.ones(49)), "期數較少，理論幾何分佈風險率 p=6/49≈0.1224"
    gaps = _omission_gaps(mat)
    p0 = 6.0 / 49.0
    # 經驗平均間隔 vs 理論間隔 (49/6 ≈ 8.17)
    counts = np.sum(mat, axis=0)
    mean_gap = (len(mat) + 1.0) / (counts + 1.0)
    # 簡化 Weibull 風險率傾向 h(t) ~ (t / scale)^(k-1)
    k = 1.15
    ratio = np.clip((gaps + 1.0) / np.maximum(mean_gap, 3.0), 0.1, 4.0)
    hazard = p0 * (ratio ** (k - 1.0))
    # 加入信度理論 (Credibility Theory) 收縮回 p0
    z = len(mat) / (len(mat) + 25.0)
    cred_rate = z * hazard + (1.0 - z) * p0
    top3 = (np.argsort(cred_rate)[-3:][::-1] + 1).tolist()
    return normalize_scores(cred_rate), f"信度係數 Z={z:.2f}，風險率前 3：{top3}"


def system_dynamics(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """
    系統動力學：存量-流量回饋迴路 (Stock-Flow Feedback)。
    把 49 球分為熱/溫/冷能量池，模擬短期耗散 (負回饋) 與長期累積 (正回饋) 平衡。
    """
    mat = _draw_matrix(history, include_special=True)
    stock = np.full(49, 1.0, dtype=float)
    inflow = 7.0 / 49.0
    decay = 0.06  # 耗散率
    drain = 0.45  # 開出後能量釋放 (負回饋)

    for row in mat[-min(40, len(mat)):]:
        # 正回饋累積 + 自然阻尼 + 開出消耗
        stock = stock + inflow - decay * (stock - 1.0) - drain * row * stock
        stock = np.clip(stock, 0.25, 2.5)

    # 加上 7 個相鄰區段的平均能量擴散
    diffused = 0.78 * stock + 0.11 * np.roll(stock, 1) + 0.11 * np.roll(stock, -1)
    top3 = (np.argsort(diffused)[-3:][::-1] + 1).tolist()
    return normalize_scores(diffused), f"存量-流量平衡模擬，高能量池前 3：{top3}"


STATS_METHODS: Dict[str, Tuple[str, Callable[[pd.DataFrame, DrawContext], Tuple[np.ndarray, str]]]] = {
    "bayesian": ("貝氏機率", bayesian_posterior),
    "time_series": ("時間序列分析", time_series_analysis),
    "monte_carlo": ("蒙地卡羅模擬", monte_carlo_simulation),
    "game_theory": ("博弈論", game_theory_ev),
    "ml_ridge": ("AI／機器學習", ml_online_ridge),
    "actuarial": ("精算學", actuarial_hazard),
    "system_dynamics": ("系統動力學", system_dynamics),
}

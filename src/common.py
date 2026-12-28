"""共用核心工具：干支曆法、五行、八卦、星座黃經近似計算與正規化。"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import date, datetime
from typing import Dict, List, Sequence

import numpy as np

NUMBERS = np.arange(1, 50, dtype=int)  # 1..49

# 十天干 & 五行
HEAVENLY_STEMS = ["甲", "乙", "丙", "丁", "戊", "己", "庚", "辛", "壬", "癸"]
STEM_ELEMENTS = ["木", "木", "火", "火", "土", "土", "金", "金", "水", "水"]

# 十二地支 & 五行 & 生肖
EARTHLY_BRANCHES = ["子", "丑", "寅", "卯", "辰", "巳", "午", "未", "申", "酉", "戌", "亥"]
BRANCH_ELEMENTS = ["水", "土", "木", "木", "土", "火", "火", "土", "金", "金", "土", "水"]
ZODIACS = ["鼠", "牛", "虎", "兔", "龍", "蛇", "馬", "羊", "猴", "雞", "狗", "豬"]

ELEMENTS = ["金", "木", "水", "火", "土"]
ELEMENT_IDX = {e: i for i, e in enumerate(ELEMENTS)}

# 先天八卦 (1-8): 乾1 兌2 離3 震4 巽5 坎6 艮7 坤8
BAGUA = ["乾", "兌", "離", "震", "巽", "坎", "艮", "坤"]
BAGUA_ELEMENTS = ["金", "金", "火", "木", "木", "水", "土", "土"]
# 八卦二進制 (由下至上, 1=陽, 0=陰)
BAGUA_BITS = [
    (1, 1, 1),  # 乾
    (1, 1, 0),  # 兌
    (1, 0, 1),  # 離
    (1, 0, 0),  # 震
    (0, 1, 1),  # 巽
    (0, 1, 0),  # 坎
    (0, 0, 1),  # 艮
    (0, 0, 0),  # 坤
]

# 六合彩號碼顏色 (官方紅/藍/綠波)
RED_BALLS = {1, 2, 7, 8, 12, 13, 18, 19, 23, 24, 29, 30, 34, 35, 40, 45, 46}
BLUE_BALLS = {3, 4, 9, 10, 14, 15, 20, 25, 26, 31, 36, 37, 41, 42, 47, 48}
GREEN_BALLS = {5, 6, 11, 16, 17, 21, 22, 27, 28, 32, 33, 38, 39, 43, 44, 49}

# 五行對應 1..49 (依河洛尾數簡化映射: 1,6水 2,7火 3,8木 4,9金 5,0土)
def number_element(n: int) -> str:
    last = n % 10
    if last in (1, 6):
        return "水"
    if last in (2, 7):
        return "火"
    if last in (3, 8):
        return "木"
    if last in (4, 9):
        return "金"
    return "土"


# 五行相生相剋關係: weight(target_element | source_element)
GENERATES = {"木": "火", "火": "土", "土": "金", "金": "水", "水": "木"}
OVERCOMES = {"木": "土", "土": "水", "水": "火", "火": "金", "金": "木"}


def element_affinity(source_elem: str, target_elem: str) -> float:
    if source_elem == target_elem:
        return 1.25  # 比和
    if GENERATES[source_elem] == target_elem:
        return 1.15  # 我生
    if GENERATES[target_elem] == source_elem:
        return 1.20  # 生我 (相生)
    if OVERCOMES[source_elem] == target_elem:
        return 0.90  # 我剋
    return 0.80  # 剋我


def ball_color(n: int) -> str:
    if n in RED_BALLS:
        return "紅"
    if n in BLUE_BALLS:
        return "藍"
    return "綠"


@dataclass(frozen=True)
class DrawContext:
    """預測目標期的統一上下文。"""
    draw_id: str
    draw_dt: datetime
    seed_text: str = "六合彩順遂"

    @property
    def draw_date(self) -> date:
        return self.draw_dt.date()

    @property
    def period_num(self) -> int:
        parts = self.draw_id.replace("-", "/").split("/")
        try:
            return int(parts[-1])
        except ValueError:
            return int(self.draw_dt.strftime("%j"))


@dataclass(frozen=True)
class FourPillars:
    """簡化四柱干支 (節氣交界採近似，供術數演算法運算使用)。"""
    year_stem: int
    year_branch: int
    month_stem: int
    month_branch: int
    day_stem: int
    day_branch: int
    hour_stem: int
    hour_branch: int

    def format_str(self) -> str:
        return (
            f"{HEAVENLY_STEMS[self.year_stem]}{EARTHLY_BRANCHES[self.year_branch]}年 "
            f"{HEAVENLY_STEMS[self.month_stem]}{EARTHLY_BRANCHES[self.month_branch]}月 "
            f"{HEAVENLY_STEMS[self.day_stem]}{EARTHLY_BRANCHES[self.day_branch]}日 "
            f"{HEAVENLY_STEMS[self.hour_stem]}{EARTHLY_BRANCHES[self.hour_branch]}時"
        )


def julian_day(dt: datetime) -> float:
    """計算儒略日 (Julian Day)。"""
    y, m = dt.year, dt.month
    d = dt.day + (dt.hour + dt.minute / 60.0 + dt.second / 3600.0) / 24.0
    if m <= 2:
        y -= 1
        m += 12
    a = y // 100
    b = 2 - a + a // 4
    return int(365.25 * (y + 4716)) + int(30.6001 * (m + 1)) + d + b - 1524.5


def approx_solar_longitude(dt: datetime) -> float:
    """近似太陽黃經 (度, 0..360)。"""
    d = julian_day(dt) - 2451545.0
    g = math.radians((357.529 + 0.98560028 * d) % 360.0)
    q = (280.459 + 0.98564736 * d) % 360.0
    lon = q + 1.915 * math.sin(g) + 0.020 * math.sin(2 * g)
    return lon % 360.0


def approx_lunar_longitude(dt: datetime) -> float:
    """近似月亮黃經 (度, 0..360)。"""
    d = julian_day(dt) - 2451545.0
    l0 = (218.316 + 13.176396 * d) % 360.0
    m = math.radians((134.963 + 13.064993 * d) % 360.0)
    lon = l0 + 6.289 * math.sin(m)
    return lon % 360.0


def approx_planet_longitudes(dt: datetime) -> Dict[str, float]:
    """簡化行星日心/地心近似黃經 (度, 0..360)。"""
    d = julian_day(dt) - 2451545.0
    return {
        "Sun": approx_solar_longitude(dt),
        "Moon": approx_lunar_longitude(dt),
        "Mercury": (252.25 + 4.09233445 * d) % 360.0,
        "Venus": (181.98 + 1.60213034 * d) % 360.0,
        "Mars": (355.43 + 0.52403295 * d) % 360.0,
        "Jupiter": (34.35 + 0.08309121 * d) % 360.0,
        "Saturn": (50.08 + 0.03345965 * d) % 360.0,
        "Uranus": (314.05 + 0.01172834 * d) % 360.0,
        "Neptune": (304.35 + 0.00598103 * d) % 360.0,
        "Pluto": (238.93 + 0.00396400 * d) % 360.0,
    }


def compute_four_pillars(dt: datetime) -> FourPillars:
    """以儒略日與近似太陽黃經計算四柱干支。"""
    # 年柱 (立春大約在太陽黃經 315°，1月下旬~2月上旬)
    year = dt.year
    if dt.month < 2 or (dt.month == 2 and dt.day < 4):
        year -= 1
    year_stem = (year - 4) % 10
    year_branch = (year - 4) % 12

    # 月柱 (依太陽黃經每 30° 換月，寅月從 315° 開始)
    lon = approx_solar_longitude(dt)
    month_idx = int(((lon - 315.0) % 360.0) // 30.0)  # 0=寅, 1=卯, ...
    month_branch = (month_idx + 2) % 12
    # 五虎遁起月干
    yin_stem = ((year_stem % 5) * 2 + 2) % 10
    month_stem = (yin_stem + month_idx) % 10

    # 日柱 (JDN 標準偏移: 2000-01-01 為戊午日, stem=4, branch=6)
    jdn = int(math.floor(julian_day(dt) + 0.5))
    offset = jdn - 2451545
    day_stem = (4 + offset) % 10
    day_branch = (6 + offset) % 12

    # 時柱 (子時 23:00-00:59)
    hour_branch = ((dt.hour + 1) // 2) % 12
    zi_stem = ((day_stem % 5) * 2) % 10
    hour_stem = (zi_stem + hour_branch) % 10

    return FourPillars(
        year_stem=year_stem,
        year_branch=year_branch,
        month_stem=month_stem,
        month_branch=month_branch,
        day_stem=day_stem,
        day_branch=day_branch,
        hour_stem=hour_stem,
        hour_branch=hour_branch,
    )


def normalize_scores(raw: Sequence[float], strength: float = 0.45) -> np.ndarray:
    """
    將 49 個號碼的分數正規化為校準過的機率分佈 (總和 1)。
    採用標準化 (z-score) + 溫和 softmax，避免原本減最小值加 1e-6 造成百萬倍極端峰谷比，
    既保留各方法完整的選號排序，也讓 32 法融合與對數機率權重更新保持公平穩定。
    """
    arr = np.asarray(raw, dtype=float)
    if arr.shape != (49,):
        raise ValueError(f"Expected 49 scores, got shape {arr.shape}")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    std = float(np.std(arr))
    if std < 1e-12:
        return np.full(49, 1.0 / 49.0)
    z = (arr - float(np.mean(arr))) / std
    z = np.clip(z, -3.5, 3.5)
    exp_z = np.exp(strength * z)
    return exp_z / float(np.sum(exp_z))


def deterministic_rng(tag: str, ctx: DrawContext) -> np.random.Generator:
    """依方法標籤與目標期別產生可重現的隨機數生成器。"""
    key = f"{tag}|{ctx.draw_id}|{ctx.draw_date.isoformat()}|{ctx.draw_dt.hour}|{ctx.seed_text}"
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    return np.random.default_rng(seed)


def bump_numbers(scores: np.ndarray, targets: Sequence[int], weight: float) -> None:
    """對指定號碼 (1..49) 加權。"""
    for n in targets:
        if 1 <= n <= 49:
            scores[n - 1] += weight


def gaussian_ring_scores(center: float, sigma: float = 4.5, amp: float = 1.0) -> np.ndarray:
    """在 1..49 圓環距離上給予高斯分佈加分。"""
    out = np.zeros(49, dtype=float)
    for idx, n in enumerate(NUMBERS):
        d = abs(n - center)
        d = min(d, 49.0 - d)
        out[idx] = amp * math.exp(-0.5 * (d / sigma) ** 2)
    return out

"""西洋星象、數理幾何、吠陀占星、瑪雅曆法與約魯巴伊法模組 (11 種方法)。"""

from __future__ import annotations

import math
from datetime import date
from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

from .common import (
    DrawContext,
    NUMBERS,
    approx_planet_longitudes,
    bump_numbers,
    deterministic_rng,
    gaussian_ring_scores,
    julian_day,
    normalize_scores,
)

ZODIAC_SIGNS = ["牡羊", "金牛", "雙子", "巨蟹", "獅子", "處女", "天秤", "天蠍", "射手", "摩羯", "水瓶", "雙魚"]


def _lon_to_num(lon_deg: float) -> float:
    return (lon_deg % 360.0) / 360.0 * 49.0 + 1.0


def western_astrology(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """西洋占星 (回歸黃道)：行星黃經度數與相位共振評分。"""
    planets = approx_planet_longitudes(ctx.draw_dt)
    weights = {"Sun": 1.3, "Moon": 1.3, "Jupiter": 1.1, "Venus": 1.0, "Mercury": 0.9, "Mars": 0.8, "Saturn": 0.7}
    scores = np.zeros(49, dtype=float)
    for name, w in weights.items():
        scores += gaussian_ring_scores(_lon_to_num(planets[name]), sigma=3.8, amp=w)
    sun_sign = ZODIAC_SIGNS[int(planets["Sun"] // 30) % 12]
    moon_sign = ZODIAC_SIGNS[int(planets["Moon"] // 30) % 12]
    return normalize_scores(scores), f"回歸黃道 日:{sun_sign} 月:{moon_sign}"


def horary_astrology(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """卜卦占星：起卦當刻上升點與月亮形成之三合/六合焦點。"""
    planets = approx_planet_longitudes(ctx.draw_dt)
    # 簡化上升點 (以香港經度 114.17°E 近似)
    lst = (planets["Sun"] + (ctx.draw_dt.hour - 12) * 15.0 + 114.17) % 360.0
    moon = planets["Moon"]
    scores = np.zeros(49, dtype=float)
    # 上升點與月亮及它們的吉相位 (60°, 120°)
    for angle in [0.0, 60.0, 120.0, 240.0, 300.0]:
        scores += gaussian_ring_scores(_lon_to_num(lst + angle), sigma=3.5, amp=0.6)
        scores += gaussian_ring_scores(_lon_to_num(moon + angle), sigma=3.5, amp=0.7)
    return normalize_scores(scores), f"上升點 {lst:.1f}°，月亮相位映射"


def electional_astrology(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """擇日占星：著重金星與木星吉星方位對開獎時刻之增益。"""
    planets = approx_planet_longitudes(ctx.draw_dt)
    scores = np.zeros(49, dtype=float)
    for name, w in [("Jupiter", 1.4), ("Venus", 1.3), ("Sun", 0.9), ("Moon", 0.9)]:
        scores += gaussian_ring_scores(_lon_to_num(planets[name]), sigma=4.2, amp=w)
    jup_sign = ZODIAC_SIGNS[int(planets["Jupiter"] // 30) % 12]
    ven_sign = ZODIAC_SIGNS[int(planets["Venus"] // 30) % 12]
    return normalize_scores(scores), f"擇日吉星 木:{jup_sign} 金:{ven_sign}"


def mundane_astrology(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """世運占星：以外行星 (木土天海冥) 大周期交會度數觀察群體氣運。"""
    planets = approx_planet_longitudes(ctx.draw_dt)
    outers = ["Jupiter", "Saturn", "Uranus", "Neptune", "Pluto"]
    scores = np.zeros(49, dtype=float)
    for p in outers:
        scores += gaussian_ring_scores(_lon_to_num(planets[p]), sigma=4.8, amp=1.0)
    # 中點共振 (Midpoints)
    mid = (planets["Jupiter"] + planets["Saturn"]) / 2.0
    scores += gaussian_ring_scores(_lon_to_num(mid), sigma=4.0, amp=0.8)
    return normalize_scores(scores), f"木土中點 {mid:.1f}°，五外行星周期共振"


def _digital_root(n: int) -> int:
    while n > 9:
        n = sum(int(d) for d in str(n))
    return n


def life_path_numerology(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """生命靈數：由開獎年月日計算主命數，加權同根數號碼。"""
    digits = ctx.draw_date.strftime("%Y%m%d")
    lp = _digital_root(sum(int(d) for d in digits))
    day_root = _digital_root(ctx.draw_dt.day)
    scores = np.ones(49, dtype=float) * 0.4
    for idx, n in enumerate(NUMBERS):
        r = _digital_root(int(n))
        if r == lp:
            scores[idx] += 1.2
        elif r == day_root:
            scores[idx] += 0.7
        elif abs(r - lp) in (1, 8):
            scores[idx] += 0.25
    return normalize_scores(scores), f"當日生命靈數 {lp}，日數 {day_root}"


def kabbalah_tree(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """卡巴拉生命之樹：10 個原質 (Sephiroth) 與 22 條路徑映射到 1..49。"""
    day_num = ctx.draw_date.toordinal()
    active_seph = (day_num + ctx.period_num) % 10 + 1
    active_path = (day_num + ctx.draw_dt.month * 3) % 22 + 1
    # 簡化共振號碼: 質點與路徑之倍數與對應
    scores = np.ones(49, dtype=float) * 0.35
    for idx, n in enumerate(NUMBERS):
        if n % 10 == active_seph % 10:
            scores[idx] += 0.85
        if n == active_path or n == active_path + 22:
            scores[idx] += 1.0
        if (n - active_seph) % 10 == 0:
            scores[idx] += 0.45
    return normalize_scores(scores), f"原質 Sephirah #{active_seph}，路徑 Path #{active_path}"


def gematria_sacred(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """聖數占卜 (Gematria)：依期號與字詞數碼總和取模、反轉與同餘映射。"""
    tag = f"{ctx.draw_id}{ctx.draw_date.strftime('%Y%m%d')}{ctx.seed_text}"
    val = sum((i + 1) * ord(ch) for i, ch in enumerate(tag))
    targets = [
        (val % 49) + 1,
        ((val // 3) % 49) + 1,
        ((val // 7) % 49) + 1,
        ((val * 3 + 11) % 49) + 1,
        (49 - (val % 49)),
    ]
    scores = np.ones(49, dtype=float) * 0.4
    bump_numbers(scores, targets, 1.05)
    scores += gaussian_ring_scores((val % 49) + 1, sigma=5.0, amp=0.5)
    return normalize_scores(scores), f"聖數總值 {val}，核心映射：{sorted(set(targets))}"


def geomancy_divination(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """地占術 (Geomancy)：四母卦生成四子卦，以點數奇偶合成 16 卦象。"""
    rng = deterministic_rng("geomancy", ctx)
    # 4 母卦，每卦 4 行 (1=單點奇數, 2=雙點偶數)
    mothers = rng.integers(1, 3, size=(4, 4))
    daughters = mothers.T  # 轉置生成四子卦
    # 合成裁判卦 (Judge)
    judge_bits = np.sum(mothers, axis=0) % 2
    judge_val = int(sum((int(b) << i) for i, b in enumerate(judge_bits)))  # 0..15
    fig_names = [
        "Populus", "Via", "Albus", "Conjunctio",
        "Puella", "Amissio", "Rubeus", "Puer",
        "Fortuna Major", "Fortuna Minor", "Acquisitio", "Carcer",
        "Tristitia", "Laetitia", "Caput Draconis", "Cauda Draconis",
    ]
    nums = [((int(np.sum(m)) * 6 + judge_val + i * 5) % 49) + 1 for i, m in enumerate(mothers)]
    nums += [((int(np.sum(d)) * 5 + judge_val) % 49) + 1 for d in daughters[:2]]
    scores = np.ones(49, dtype=float) * 0.4
    bump_numbers(scores, nums, 0.90)
    return normalize_scores(scores), f"裁判卦：{fig_names[judge_val]}"


def vedic_astrology(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """吠陀占星 (Jyotish)：恆星黃道 (減 Lahiri 歲差 ~24.2°)、重月亮與 27 星宿 (Nakshatra)。"""
    planets = approx_planet_longitudes(ctx.draw_dt)
    ayanamsa = 24.2  # 2026 年近似 Lahiri 歲差
    sid_moon = (planets["Moon"] - ayanamsa) % 360.0
    sid_sun = (planets["Sun"] - ayanamsa) % 360.0
    # 27 星宿每宿 13°20' (360/27)
    nakshatra_idx = int(sid_moon / (360.0 / 27.0)) % 27 + 1
    # 九分盤 (Navamsa D9)
    d9_moon = (sid_moon * 9.0) % 360.0
    scores = np.zeros(49, dtype=float)
    scores += gaussian_ring_scores(_lon_to_num(sid_moon), sigma=3.5, amp=1.4)
    scores += gaussian_ring_scores(_lon_to_num(d9_moon), sigma=4.0, amp=1.1)
    scores += gaussian_ring_scores(_lon_to_num(sid_sun), sigma=4.5, amp=0.9)
    bump_numbers(scores, [nakshatra_idx, (nakshatra_idx + 22) % 49 + 1], 0.7)
    return normalize_scores(scores), f"恆星黃道 月宿 #{nakshatra_idx}，D9分盤 {d9_moon:.1f}°"


def maya_tzolkin(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """瑪雅曆法／星系印記 (Tzolk'in 260 日周期)：13 調性 x 20 圖騰。"""
    # 已知錨點: 2012-12-21 為 4 Ahau (調性4, 圖騰20 -> Kin 160)
    anchor = date(2012, 12, 21)
    delta = (ctx.draw_date - anchor).days
    kin = ((160 - 1 + delta) % 260) + 1
    tone = ((4 - 1 + delta) % 13) + 1
    seal = ((20 - 1 + delta) % 20) + 1
    seals = [
        "紅龍", "白風", "藍夜", "黃種子", "紅蛇",
        "白世界橋", "藍手", "黃星星", "紅月", "白狗",
        "藍猴", "黃人", "紅天行者", "白巫師", "藍鷹",
        "黃戰士", "紅地球", "白鏡", "藍風暴", "黃太陽",
    ]
    scores = np.ones(49, dtype=float) * 0.4
    nums = [((kin % 49) + 1), tone, seal, ((tone + seal) % 49) + 1, ((tone * seal) % 49) + 1]
    bump_numbers(scores, nums, 0.95)
    scores += gaussian_ring_scores((kin % 49) + 1, sigma=5.5, amp=0.55)
    return normalize_scores(scores), f"Kin {kin}｜調性 {tone}｜{seals[seal - 1]}"


def yoruba_ifa(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """約魯巴伊法占卜 (Ifá)：以 8 次二元拋投產生 256 Odù Ifá 之一映射號碼。"""
    rng = deterministic_rng("yoruba_ifa", ctx)
    bits = rng.integers(0, 2, size=8)
    odu_idx = int(sum((int(b) << i) for i, b in enumerate(bits)))  # 0..255
    right_leg = odu_idx & 0x0F
    left_leg = (odu_idx >> 4) & 0x0F
    major_odus = [
        "Ogbè", "Ọ̀yẹ̀kú", "Ìwòrì", "Òdí", "Ìrosùn", "Ọ̀wọ́nrín", "Ọ̀bàrà", "Ọ̀kànràn",
        "Ògúndá", "Ọ̀sá", "Ìká", "Òtúúrúpọ̀n", "Òtúrá", "Ìrẹ̀tẹ̀", "Ọ̀ṣẹ́", "Òfún",
    ]
    nums = [
        (odu_idx % 49) + 1,
        ((right_leg * 3 + left_leg) % 49) + 1,
        ((left_leg * 3 + right_leg + 7) % 49) + 1,
        ((odu_idx // 5 + 1) % 49) + 1,
    ]
    scores = np.ones(49, dtype=float) * 0.4
    bump_numbers(scores, nums, 1.05)
    scores += gaussian_ring_scores((odu_idx % 49) + 1, sigma=5.0, amp=0.55)
    return normalize_scores(scores), f"Odù Ifá #{odu_idx}: {major_odus[right_leg]}-{major_odus[left_leg]}"


WESTERN_WORLD_METHODS: Dict[str, Tuple[str, Callable[[pd.DataFrame, DrawContext], Tuple[np.ndarray, str]]]] = {
    "western_astrology": ("西洋占星", western_astrology),
    "horary_astrology": ("卜卦占星", horary_astrology),
    "electional_astrology": ("擇日占星", electional_astrology),
    "mundane_astrology": ("世運占星", mundane_astrology),
    "life_path_numerology": ("生命靈數", life_path_numerology),
    "kabbalah": ("卡巴拉生命之樹", kabbalah_tree),
    "gematria": ("聖數占卜（Gematria）", gematria_sacred),
    "geomancy": ("地占術（Geomancy）", geomancy_divination),
    "vedic_astrology": ("吠陀占星", vedic_astrology),
    "maya_tzolkin": ("瑪雅曆法（Tzolk'in）", maya_tzolkin),
    "yoruba_ifa": ("約魯巴伊法占卜", yoruba_ifa),
}

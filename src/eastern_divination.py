"""東方傳統命理、術數與易學預測模組 (14 種方法)。"""

from __future__ import annotations

from typing import Callable, Dict, Tuple

import numpy as np
import pandas as pd

from .common import (
    BAGUA,
    BAGUA_BITS,
    BAGUA_ELEMENTS,
    BRANCH_ELEMENTS,
    DrawContext,
    EARTHLY_BRANCHES,
    ELEMENT_IDX,
    ELEMENTS,
    HEAVENLY_STEMS,
    NUMBERS,
    STEM_ELEMENTS,
    bump_numbers,
    compute_four_pillars,
    deterministic_rng,
    element_affinity,
    gaussian_ring_scores,
    normalize_scores,
    number_element,
)


def _score_by_element_weights(elem_w: Dict[str, float]) -> np.ndarray:
    scores = np.zeros(49, dtype=float)
    for idx, n in enumerate(NUMBERS):
        scores[idx] = elem_w.get(number_element(int(n)), 1.0)
    return scores


def bazi_four_pillars(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """八字（四柱）：依開獎時刻四柱干支五行旺衰取喜用神映射號碼。"""
    fp = compute_four_pillars(ctx.draw_dt)
    counts = {e: 0.0 for e in ELEMENTS}
    for s, w in [(fp.year_stem, 1.0), (fp.month_stem, 1.5), (fp.day_stem, 2.0), (fp.hour_stem, 1.0)]:
        counts[STEM_ELEMENTS[s]] += w
    for b, w in [(fp.year_branch, 1.0), (fp.month_branch, 2.2), (fp.day_branch, 1.5), (fp.hour_branch, 1.0)]:
        counts[BRANCH_ELEMENTS[b]] += w

    # 日主五行，平衡取最弱或生扶之五行
    dm_elem = STEM_ELEMENTS[fp.day_stem]
    weakest = min(ELEMENTS, key=lambda e: counts[e])
    elem_w = {e: element_affinity(dm_elem, e) + (0.35 if e == weakest else 0.0) for e in ELEMENTS}
    scores = _score_by_element_weights(elem_w)
    # 天干地支序數對應加權
    bump_numbers(scores, [fp.day_stem + 1, fp.day_branch + 1, (fp.year_stem + fp.year_branch) % 49 + 1], 0.45)
    bump_numbers(scores, [((fp.month_stem * 10 + fp.month_branch) % 49) + 1], 0.30)
    return normalize_scores(scores), f"{fp.format_str()}，日主「{dm_elem}」，調候補「{weakest}」"


def ziwei_doushu(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """紫微斗數：以農曆近似命宮、身宮與十四主星宮位映射 1..49。"""
    fp = compute_four_pillars(ctx.draw_dt)
    lunar_m = ((ctx.draw_dt.month - 1 + fp.month_branch) % 12) + 1
    ming_palace = (lunar_m - fp.hour_branch) % 12
    shen_palace = (lunar_m + fp.hour_branch) % 12
    stars = ["紫微", "天機", "太陽", "武曲", "天同", "廉貞", "天府", "太陰", "貪狼", "巨門", "天相", "天梁", "七殺", "破軍"]
    main_star_idx = (ctx.draw_dt.day + ming_palace) % len(stars)
    # 四化 (祿權科忌) 簡化映射到宮位號碼
    sihua_nums = [
        ((ming_palace * 4 + main_star_idx) % 49) + 1,
        ((shen_palace * 4 + fp.day_stem) % 49) + 1,
        ((ctx.period_num + ming_palace) % 49) + 1,
        ((fp.year_stem * 5 + shen_palace + 3) % 49) + 1,
    ]
    scores = np.ones(49, dtype=float) * 0.5
    bump_numbers(scores, sihua_nums[:3], 1.1)
    bump_numbers(scores, [sihua_nums[3]], 0.35)
    scores += gaussian_ring_scores(((ming_palace + 1) * 4) % 49, sigma=6.0, amp=0.5)
    return normalize_scores(scores), f"命宮{EARTHLY_BRANCHES[ming_palace]}，主星{stars[main_star_idx]}，四化焦點：{sihua_nums[:3]}"


def qizheng_siyu(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """七政四餘：日月金木水火土七政 + 羅計氣孛四餘周期共振評分。"""
    fp = compute_four_pillars(ctx.draw_dt)
    d_ord = ctx.draw_date.toordinal()
    # 近似周期 (日)
    periods = [365.25, 29.53, 87.97, 224.7, 686.98, 4332.59, 10759.22]
    positions = [(d_ord / p) * 49.0 % 49.0 + 1.0 for p in periods]
    # 四餘 (羅睺、計都、紫氣、月孛)
    siyu_pos = [
        (d_ord / 6793.5) * 49.0 % 49.0 + 1.0,
        ((d_ord / 6793.5) + 0.5) * 49.0 % 49.0 + 1.0,
        (d_ord / 10220.0) * 49.0 % 49.0 + 1.0,
        (d_ord / 3232.0) * 49.0 % 49.0 + 1.0,
    ]
    scores = np.zeros(49, dtype=float)
    for pos in positions:
        scores += gaussian_ring_scores(pos, sigma=3.8, amp=1.0)
    for pos in siyu_pos:
        scores += gaussian_ring_scores(pos, sigma=4.5, amp=0.55)
    elem = STEM_ELEMENTS[fp.day_stem]
    scores *= np.array([element_affinity(elem, number_element(int(n))) for n in NUMBERS])
    return normalize_scores(scores), f"七政四餘宮度共振，當值元素「{elem}」"


def tieban_shenshu(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """鐵板神數：四柱干支先天策數 (太玄數) 演繹皇極條文映射。"""
    fp = compute_four_pillars(ctx.draw_dt)
    # 簡化太玄數映射: 甲己9 乙庚8 丙辛7 丁壬6 戊癸5
    stem_taixuan = [9, 8, 7, 6, 5, 9, 8, 7, 6, 5]
    # 子午9 丑未8 寅申7 卯酉6 辰戌5 巳亥4
    branch_taixuan = [9, 8, 7, 6, 5, 4, 9, 8, 7, 6, 5, 4]
    y_val = stem_taixuan[fp.year_stem] * 1000 + branch_taixuan[fp.year_branch] * 100
    m_val = stem_taixuan[fp.month_stem] * 10 + branch_taixuan[fp.month_branch]
    d_val = stem_taixuan[fp.day_stem] * 100 + branch_taixuan[fp.day_branch] * 10
    h_val = stem_taixuan[fp.hour_stem] + branch_taixuan[fp.hour_branch]
    clause = (y_val + m_val + d_val + h_val + ctx.period_num * 37) % 12000 + 1
    nums = sorted({((clause // k + i * 7) % 49) + 1 for i, k in enumerate([1, 3, 7, 13, 29, 53])})
    scores = np.ones(49, dtype=float) * 0.4
    bump_numbers(scores, nums, 1.15)
    scores += gaussian_ring_scores((clause % 49) + 1, sigma=5.0, amp=0.6)
    return normalize_scores(scores), f"皇極策數條文 #{clause}，映射號：{nums}"


def heluo_lishu(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """河洛理數：河圖洛書生成數與天地數奇偶配對。"""
    fp = compute_four_pillars(ctx.draw_dt)
    # 河圖天地數: 天數(奇)之和25，地數(偶)之和30
    heaven = (fp.year_stem + fp.month_stem + fp.day_stem + ctx.period_num) % 25 + 1
    earth = (fp.year_branch + fp.month_branch + fp.day_branch + ctx.draw_dt.day) % 30 + 1
    upper_g = (heaven % 8) or 8
    lower_g = (earth % 8) or 8
    u_elem = BAGUA_ELEMENTS[upper_g - 1]
    l_elem = BAGUA_ELEMENTS[lower_g - 1]
    scores = np.zeros(49, dtype=float)
    for idx, n in enumerate(NUMBERS):
        ne = number_element(int(n))
        scores[idx] = 0.5 * (element_affinity(u_elem, ne) + element_affinity(l_elem, ne))
    # 洛書九宮 4 9 2 / 3 5 7 / 8 1 6 尾數調和
    lo_pair = {heaven % 10, earth % 10, (heaven + earth) % 10}
    for idx, n in enumerate(NUMBERS):
        if n % 10 in lo_pair:
            scores[idx] += 0.45
    return normalize_scores(scores), f"天數{heaven}({BAGUA[upper_g-1]}) 地數{earth}({BAGUA[lower_g-1]})"


def chenggu_fortune(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """秤骨算命：以開獎年月日時對應袁天罡秤骨兩錢加權。"""
    fp = compute_four_pillars(ctx.draw_dt)
    # 簡化兩錢權重表 (單位: 錢, 10錢=1兩)
    y_w = [12, 9, 6, 7, 12, 5, 9, 8, 7, 8, 15, 9][fp.year_branch]
    m_w = [6, 7, 18, 9, 5, 16, 9, 15, 18, 8, 9, 5][(ctx.draw_dt.month - 1) % 12]
    d_w = 5 + (ctx.draw_dt.day % 14)
    h_w = [16, 6, 7, 10, 9, 16, 10, 8, 8, 9, 6, 6][fp.hour_branch]
    total_qian = y_w + m_w + d_w + h_w
    liang, qian = divmod(total_qian, 10)
    center = (total_qian % 49) + 1
    scores = gaussian_ring_scores(center, sigma=6.5, amp=1.0)
    bump_numbers(scores, [total_qian % 49 + 1, (liang * 10 + qian) % 49 + 1, (y_w + d_w) % 49 + 1], 0.7)
    return normalize_scores(scores), f"當期骨重 {liang}兩{qian}錢，共振中心 {center}"


def taiyi_shenshu(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """太乙神數（看國運／大勢）：主算、客算、定算與十六神宮位推演。"""
    # 簡化太乙積年 (以上元甲子推算)
    ji_nian = ctx.draw_dt.year + 10153917
    taiyi_palace = (ji_nian // 3) % 16 + 1
    zhu_suan = (ji_nian + ctx.draw_dt.month * 7 + ctx.period_num) % 49 + 1
    ke_suan = (ji_nian + ctx.draw_dt.day * 5 + ctx.draw_dt.hour) % 49 + 1
    ding_suan = ((zhu_suan + ke_suan) // 2) % 49 + 1
    scores = np.zeros(49, dtype=float)
    scores += gaussian_ring_scores(zhu_suan, sigma=5.0, amp=1.0)
    scores += gaussian_ring_scores(ke_suan, sigma=5.5, amp=0.8)
    scores += gaussian_ring_scores(ding_suan, sigma=4.0, amp=0.9)
    bump_numbers(scores, [taiyi_palace, (taiyi_palace * 3) % 49 + 1], 0.5)
    return normalize_scores(scores), f"太乙第{taiyi_palace}宮，主算{zhu_suan} 客算{ke_suan} 定算{ding_suan}"


def liuyao_wenwang(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """六爻（文王卦）：六枚銅錢起本卦、動爻與變卦映射號碼。"""
    rng = deterministic_rng("liuyao", ctx)
    # 模擬 6 爻 (6=老陰變, 7=少陽, 8=少陰, 9=老陽變)
    throws = [int(np.sum(rng.integers(2, 4, size=3))) for _ in range(6)]
    yang_lines = [1 if t in (7, 9) else 0 for t in throws]
    moving = [i + 1 for i, t in enumerate(throws) if t in (6, 9)]
    hex_val = sum((b << i) for i, b in enumerate(yang_lines))  # 0..63
    changed_lines = [1 - b if (i + 1 in moving) else b for i, b in enumerate(yang_lines)]
    changed_val = sum((b << i) for i, b in enumerate(changed_lines))
    ben_num = (hex_val % 49) + 1
    bian_num = (changed_val % 49) + 1
    scores = gaussian_ring_scores(ben_num, sigma=5.5, amp=1.0) + gaussian_ring_scores(bian_num, sigma=5.5, amp=0.85)
    bump_numbers(scores, [((m * 7 + hex_val) % 49) + 1 for m in moving], 0.65)
    return normalize_scores(scores), f"本卦碼{hex_val}→變卦碼{changed_val}，動爻：{moving or ['靜卦']}"


def meihua_yishu(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """梅花易數：年月日時起上卦、下卦、互卦與動爻。"""
    fp = compute_four_pillars(ctx.draw_dt)
    y_num = fp.year_branch + 1
    m_num = ctx.draw_dt.month
    d_num = ctx.draw_dt.day
    h_num = fp.hour_branch + 1
    upper = ((y_num + m_num + d_num) % 8) or 8
    lower = ((y_num + m_num + d_num + h_num) % 8) or 8
    dong = ((y_num + m_num + d_num + h_num) % 6) or 6
    # 體用五行
    ti_elem = BAGUA_ELEMENTS[lower - 1] if dong > 3 else BAGUA_ELEMENTS[upper - 1]
    yong_elem = BAGUA_ELEMENTS[upper - 1] if dong > 3 else BAGUA_ELEMENTS[lower - 1]
    scores = np.zeros(49, dtype=float)
    for idx, n in enumerate(NUMBERS):
        ne = number_element(int(n))
        scores[idx] = 0.6 * element_affinity(ti_elem, ne) + 0.4 * element_affinity(yong_elem, ne)
    hex_id = ((upper - 1) * 8 + (lower - 1)) % 49 + 1
    bump_numbers(scores, [hex_id, (upper * lower + dong) % 49 + 1], 0.85)
    return normalize_scores(scores), f"上{BAGUA[upper-1]}下{BAGUA[lower-1]} 第{dong}爻動，體「{ti_elem}」用「{yong_elem}」"


def qimen_dunjia(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """奇門遁甲：依節氣定陰陽遁局、九宮飛布與八門映射。"""
    fp = compute_four_pillars(ctx.draw_dt)
    # 簡化: 夏至(6月)後陰遁，冬至(12月)後陽遁
    is_yang = ctx.draw_dt.month in (12, 1, 2, 3, 4, 5)
    ju = ((fp.day_stem + fp.day_branch + ctx.draw_dt.day) % 9) + 1
    gates = ["休", "生", "傷", "杜", "景", "死", "驚", "開"]
    auspicious_gate_idx = [0, 1, 7]  # 休生開三吉門
    zhi_shi = (ju + fp.hour_branch) % 8
    scores = np.ones(49, dtype=float) * 0.4
    for g in auspicious_gate_idx:
        palace = ((g + ju) % 9) + 1
        targets = [n for n in range(1, 50) if ((n - 1) % 9) + 1 == palace]
        bump_numbers(scores, targets, 0.75)
    dun_str = f"{'陽遁' if is_yang else '陰遁'}{ju}局"
    return normalize_scores(scores), f"{dun_str}，值使「{gates[zhi_shi]}門」，吉門宮位加權"


def daliuren(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """大六壬：月將加時起四課三傳 (初傳/中傳/末傳)。"""
    fp = compute_four_pillars(ctx.draw_dt)
    yue_jiang = (11 - fp.month_branch) % 12
    offset = (yue_jiang - fp.hour_branch) % 12
    # 三傳近似推算
    chu = (fp.day_branch + offset) % 12
    zhong = (chu + offset) % 12
    mo = (zhong + offset) % 12
    chuan_elems = [BRANCH_ELEMENTS[chu], BRANCH_ELEMENTS[zhong], BRANCH_ELEMENTS[mo]]
    scores = np.zeros(49, dtype=float)
    for idx, n in enumerate(NUMBERS):
        ne = number_element(int(n))
        scores[idx] = sum(w * element_affinity(e, ne) for w, e in zip([0.5, 0.3, 0.2], chuan_elems))
    bump_numbers(scores, [chu + 1, zhong + 1, mo + 1, chu + 13, zhong + 25, mo + 37], 0.5)
    return (
        normalize_scores(scores),
        f"三傳：{EARTHLY_BRANCHES[chu]}→{EARTHLY_BRANCHES[zhong]}→{EARTHLY_BRANCHES[mo]}",
    )


def xiaoliuren(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """小六壬（諸葛馬前課）：大安、留連、速喜、赤口、小吉、空亡。"""
    fp = compute_four_pillars(ctx.draw_dt)
    palaces = ["大安", "留連", "速喜", "赤口", "小吉", "空亡"]
    elems = ["木", "水", "火", "金", "水", "土"]
    weights = [1.25, 0.85, 1.30, 0.75, 1.28, 0.70]
    m_pos = (ctx.draw_dt.month - 1) % 6
    d_pos = (m_pos + ctx.draw_dt.day - 1) % 6
    h_pos = (d_pos + fp.hour_branch) % 6
    scores = np.ones(49, dtype=float) * 0.4
    for idx, n in enumerate(NUMBERS):
        ne = number_element(int(n))
        scores[idx] += weights[h_pos] * element_affinity(elems[h_pos], ne)
    targets = [n for n in range(1, 50) if ((n - 1) % 6) in (m_pos, d_pos, h_pos)]
    bump_numbers(scores, targets, 0.35)
    return normalize_scores(scores), f"落宮：{palaces[m_pos]}→{palaces[d_pos]}→{palaces[h_pos]}"


def lingqian_jiaobei(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """靈籤／擲筊：以擲筊 (聖筊/笑筊/陰筊) 確認百籤號，映射開獎候補號。"""
    rng = deterministic_rng("lingqian_jiaobei", ctx)
    # 模擬連續擲筊直到出現聖筊 (一正一反)，最多 3 次
    qian = int(rng.integers(1, 101))
    cups = []
    for _ in range(3):
        c1, c2 = int(rng.integers(0, 2)), int(rng.integers(0, 2))
        if c1 != c2:
            cups.append("聖筊")
            break
        cups.append("笑筊" if c1 == 0 else "陰筊")
    nums = sorted({((qian + i * 11) % 49) + 1 for i in range(6)})
    scores = np.ones(49, dtype=float) * 0.4
    bump_numbers(scores, nums, 0.95)
    scores += gaussian_ring_scores((qian % 49) + 1, sigma=5.5, amp=0.55)
    return normalize_scores(scores), f"求得第 {qian} 籤 ({'/'.join(cups)})"


def cezi_analysis(history: pd.DataFrame, ctx: DrawContext) -> Tuple[np.ndarray, str]:
    """測字：以輸入字詞的 Unicode 筆畫/碼點結構與五行數理測算號碼。"""
    text = ctx.seed_text.strip() or "六合彩順遂"
    codes = [ord(ch) for ch in text]
    total = sum(codes)
    # 將各字數碼摺疊到 1..49
    nums = [((c + idx * 7) % 49) + 1 for idx, c in enumerate(codes)]
    elem = ELEMENTS[total % 5]
    scores = np.zeros(49, dtype=float)
    for idx, n in enumerate(NUMBERS):
        scores[idx] = element_affinity(elem, number_element(int(n)))
    bump_numbers(scores, nums, 0.90)
    return normalize_scores(scores), f"測字「{text}」，字數{len(text)}，主氣「{elem}」"


EASTERN_METHODS: Dict[str, Tuple[str, Callable[[pd.DataFrame, DrawContext], Tuple[np.ndarray, str]]]] = {
    "bazi": ("八字（四柱）", bazi_four_pillars),
    "ziwei": ("紫微斗數", ziwei_doushu),
    "qizheng_siyu": ("七政四餘", qizheng_siyu),
    "tieban": ("鐵板神數", tieban_shenshu),
    "heluo": ("河洛理數", heluo_lishu),
    "chenggu": ("秤骨算命", chenggu_fortune),
    "taiyi": ("太乙神數", taiyi_shenshu),
    "liuyao": ("六爻（文王卦）", liuyao_wenwang),
    "meihua": ("梅花易數", meihua_yishu),
    "qimen": ("奇門遁甲", qimen_dunjia),
    "daliuren": ("大六壬", daliuren),
    "xiaoliuren": ("小六壬", xiaoliuren),
    "lingqian_jiaobei": ("靈籤／擲筊", lingqian_jiaobei),
    "cezi": ("測字", cezi_analysis),
}

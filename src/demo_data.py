"""
Realistic Korean Racing Authority (KRA / 한국마사회) dataset generator.

Covers all 4 KRA racecourses with authentic track characteristics:
- 1: Seoul (서울)           — Tight turns, ~400m stretch, front-runner/inside-gate friendly
- 2: Jeju (제주)            — Compact track, 800-1400m, Jeju/Halla breed, early speed bias
- 3: Busan-Gyeongnam (부경) — Long 500m homestretch, deeper sand, favors stalkers/closers
- 4: Yeongcheon (영천)      — New KRA international-standard track, ~450m stretch, balanced pace

Includes all 16 Korean handicapping factors:
Pedigree/Bloodline (말혈통), Jockey (기수), Training Fitness (훈련상태),
Running Style (선행/선입/추입), Weather (날씨), Track Condition (주로상태),
Moisture % (함수율), Gate Bias (출발 게이트이점), Distance Category (단거리/중거리/장거리),
Layoff Horse (휴양마), Odds (배당), and Track Characteristics (서울/부산/제주/영천 주로 특성).
"""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

TRACKS: dict[int, dict[str, Any]] = {
    1: {
        "meet": 1,
        "code": "seoul",
        "name_en": "Seoul",
        "name_ko": "서울",
        "distances": [1000, 1200, 1300, 1400, 1600, 1700, 1800, 2000],
        "grades": ["국6등급", "국5등급", "국4등급", "혼4등급", "국3등급", "2등급", "1등급"],
        "breed": "Thoroughbred",
        "stretch_m": 400,
        "pace_bias": "front",  # favors 선행/선입
        "inside_gate_bias": 0.055,
        "characteristics": "400m stretch • Tight turns • Favors 선행/선입 & inside gates",
    },
    2: {
        "meet": 2,
        "code": "jeju",
        "name_en": "Jeju",
        "name_ko": "제주",
        "distances": [800, 900, 1000, 1110, 1200, 1400],
        "grades": ["제6등급", "제5등급", "제4등급", "제3등급", "제2등급", "제1등급"],
        "breed": "Jeju / Halla",
        "stretch_m": 320,
        "pace_bias": "front",
        "inside_gate_bias": 0.050,
        "characteristics": "320m stretch • Compact turns • Strong early speed & weight impact",
    },
    3: {
        "meet": 3,
        "code": "busan",
        "name_en": "Busan-Gyeongnam",
        "name_ko": "부경",
        "distances": [1000, 1200, 1300, 1400, 1600, 1800, 2000],
        "grades": ["국6등급", "국5등급", "국4등급", "혼4등급", "국3등급", "2등급", "1등급"],
        "breed": "Thoroughbred",
        "stretch_m": 500,
        "pace_bias": "closer",  # long stretch favors 추입/선입
        "inside_gate_bias": 0.025,
        "characteristics": "500m long stretch • Deep sand • Strong 추입/선입 late-kick advantage",
    },
    4: {
        "meet": 4,
        "code": "yeongcheon",
        "name_en": "Yeongcheon",
        "name_ko": "영천",
        "distances": [1000, 1200, 1400, 1600, 1800, 2000],
        "grades": ["국6등급", "국5등급", "국4등급", "혼4등급", "국3등급", "2등급", "1등급"],
        "breed": "Thoroughbred",
        "stretch_m": 450,
        "pace_bias": "balanced",  # sweeping turns, balanced stalkers
        "inside_gate_bias": 0.032,
        "characteristics": "450m stretch • Wide sweeping turns • Balanced pace, favors 선입",
    },
}

TRACK_CONDITIONS = ["건조", "양호", "다습", "포화", "불량"]
TRACK_CONDITION_EN = {
    "건조": "Fast (Dry)",
    "양호": "Good",
    "다습": "Moist",
    "포화": "Muddy",
    "불량": "Sloppy",
}
MOISTURE_RANGE_BY_COND = {
    "건조": (2, 5),
    "양호": (6, 9),
    "다습": (10, 14),
    "포화": (15, 19),
    "불량": (20, 25),
}

WEATHERS = ["맑음", "흐림", "비", "눈"]
WEATHER_EN = {
    "맑음": "Sunny",
    "흐림": "Cloudy",
    "비": "Rain",
    "눈": "Snow",
}

RUNNING_STYLES = ["선행", "선입", "추입"]
RUNNING_STYLE_EN = {
    "선행": "Front-runner",
    "선입": "Stalker",
    "추입": "Closer",
}


def get_distance_category(rc_dist: int) -> tuple[str, str]:
    """Classify distance into 단거리 (Sprint), 중거리 (Middle), 장거리 (Long/Route)."""
    if rc_dist <= 1200:
        return "단거리", "Sprint"
    if rc_dist <= 1600:
        return "중거리", "Middle"
    return "장거리", "Long"


SEOUL_JOCKEYS = [
    "문세영", "김용근", "유승완", "박태종", "이혁", "송재철", "장추열",
    "임기원", "빅투아르", "안토니오", "김태희", "조인권", "정우주", "최범현",
]
BUSAN_JOCKEYS = [
    "서승운", "유현명", "최시대", "다실바", "김혜선", "정도윤", "진겸",
    "이효식", "박재이", "김도현", "채상현", "페로비치",
]
JEJU_JOCKEYS = [
    "문현진", "박성광", "전현준", "김준호", "김홍권", "강수한", "임재광",
    "원유일", "곽용남", "이동준", "안득수", "장우성",
]
YEONGCHEON_JOCKEYS = [
    "서승운", "문세영", "최시대", "김혜선", "박재이", "정도윤", "이혁",
    "송재철", "진겸", "김도현", "유승완", "조인권",
]

SEOUL_TRAINERS = [
    "박대흥", "송문길", "서인석", "김동균", "안병기", "이관호", "최용구",
    "토니", "박윤규", "전승규", "강성오", "정호익",
]
BUSAN_TRAINERS = [
    "김영관", "백광열", "토마스", "권승주", "민장기", "안우성", "문현철",
    "김길중", "이상영", "구영준",
]
JEJU_TRAINERS = [
    "강영진", "고영덕", "심도연", "한상배", "변용호", "김성오", "이태용",
    "박병진", "윤덕상", "고성동",
]
YEONGCHEON_TRAINERS = [
    "김영관", "박대흥", "백광열", "송문길", "권승주", "서인석", "민장기",
    "안우성", "이관호", "최용구",
]

# Authentic famous KRA sires (부마 / bloodline)
TOP_SIRES = [
    ("한센", "Sprint/Middle", 0.35),
    ("머스킷맨", "Middle/Long", 0.30),
    ("올드패션드", "Sprint", 0.25),
    ("테이크차지인디", "Middle/Long", 0.28),
    ("컬러즈플라잉", "Sprint", 0.18),
    ("포레스트캠프", "Sprint/Middle", 0.20),
    ("메니피", "Middle/Long", 0.38),
    ("콩코드포인트", "Middle", 0.15),
    ("피스룰즈", "Sprint", 0.12),
    ("페더럴리스트", "Long", 0.22),
    ("록하드텐", "Long", 0.16),
    ("투아너앤드서브", "Middle", 0.26),
]

HORSE_PREFIXES = [
    "청담", "라온", "위너", "골든", "스피드", "블랙", "썬더", "킹", "슈퍼",
    "그랜드", "럭키", "스타", "파워", "드림", "마이", "히어로", "글로벌",
    "코리아", "한라", "제주", "태양", "바람", "천마", "비상", "영광",
    "빅토리", "에이스", "로열", "매직", "실버", "레드", "블루", "화이트",
]
HORSE_SUFFIXES = [
    "도끼", "킹", "스타", "챔프", "러너", "포스", "윈드", "파이터", "드림",
    "스톰", "제왕", "질주", "신화", "돌풍", "전사", "보스", "퀸", "프린스",
    "골드", "플래시", "스피릿", "레전드", "블레이드", "호크", "타이거", "드래곤",
]


def _make_roster(rng: np.random.Generator, meet: int, n_horses: int = 90) -> dict[str, Any]:
    if meet == 1:
        jockeys, trainers, base_weight = SEOUL_JOCKEYS, SEOUL_TRAINERS, 485.0
    elif meet == 2:
        jockeys, trainers, base_weight = JEJU_JOCKEYS, JEJU_TRAINERS, 315.0
    elif meet == 3:
        jockeys, trainers, base_weight = BUSAN_JOCKEYS, BUSAN_TRAINERS, 480.0
    else:
        jockeys, trainers, base_weight = YEONGCHEON_JOCKEYS, YEONGCHEON_TRAINERS, 482.0

    jockey_skill = {j: float(rng.normal(0.0, 0.36)) for j in jockeys}
    jockey_skill[jockeys[0]] += 0.55
    jockey_skill[jockeys[1]] += 0.35
    jockey_skill[jockeys[2]] += 0.20

    trainer_skill = {t: float(rng.normal(0.0, 0.28)) for t in trainers}
    trainer_skill[trainers[0]] += 0.45
    trainer_skill[trainers[1]] += 0.25

    horses: list[dict[str, Any]] = []
    used_names: set[str] = set()
    distances = TRACKS[meet]["distances"]

    for idx in range(n_horses):
        while True:
            name = f"{rng.choice(HORSE_PREFIXES)}{rng.choice(HORSE_SUFFIXES)}"
            if name not in used_names:
                used_names.add(name)
                break
        sire_name, sire_apt, sire_bonus = TOP_SIRES[int(rng.integers(0, len(TOP_SIRES)))]
        base_skill = float(rng.normal(0.0, 0.80)) + sire_bonus * 0.65
        rating = int(np.clip(round(48 + base_skill * 20 + rng.normal(0, 6)), 15, 118))
        pref_dist = int(rng.choice(distances))
        pref_cond = str(rng.choice(TRACK_CONDITIONS))
        style = str(rng.choice(RUNNING_STYLES, p=[0.28, 0.42, 0.30]))
        horses.append(
            {
                "hr_no": f"KR{meet}{idx + 1001}",
                "hr_name": name,
                "sire_name": sire_name,
                "sire_apt": sire_apt,
                "running_style": style,
                "age": int(rng.integers(2, 8)),
                "sex": str(rng.choice(["수", "암", "거"], p=[0.42, 0.38, 0.20])),
                "base_skill": base_skill,
                "rating": rating,
                "pref_dist": pref_dist,
                "pref_cond": pref_cond,
                "base_weight": float(round(base_weight + rng.normal(0, 22), 1)),
                "trainer": str(rng.choice(trainers)),
            }
        )

    return {
        "horses": horses,
        "jockeys": jockeys,
        "trainers": trainers,
        "jockey_skill": jockey_skill,
        "trainer_skill": trainer_skill,
    }


def _simulate_race(
    rng: np.random.Generator,
    meet: int,
    rc_date: str,
    rc_no: int,
    roster: dict[str, Any],
    include_results: bool = True,
) -> list[dict[str, Any]]:
    track = TRACKS[meet]
    distance = int(rng.choice(track["distances"]))
    dist_cat_ko, dist_cat_en = get_distance_category(distance)
    grade = str(rng.choice(track["grades"]))
    cond = str(rng.choice(TRACK_CONDITIONS, p=[0.34, 0.30, 0.18, 0.12, 0.06]))
    m_lo, m_hi = MOISTURE_RANGE_BY_COND[cond]
    moisture_pct = int(rng.integers(m_lo, m_hi + 1))
    weather = (
        "비" if cond in ("포화", "불량") and rng.random() < 0.7
        else str(rng.choice(WEATHERS, p=[0.62, 0.28, 0.08, 0.02]))
    )
    n_runners = int(rng.integers(8, 12))

    all_horses = roster["horses"]
    target_rating = int(rng.integers(25, 95))
    sorted_by_closeness = sorted(
        all_horses,
        key=lambda h: abs(h["rating"] - target_rating) + float(rng.normal(0, 14)),
    )
    runners = sorted_by_closeness[:n_runners]
    rng.shuffle(runners)

    jockeys = list(rng.choice(roster["jockeys"], size=n_runners, replace=False))
    n_front_runners = sum(1 for h in runners if h["running_style"] == "선행")

    scores = []
    entries = []
    for gate_idx, (h, jk) in enumerate(zip(runners, jockeys), start=1):
        wg_budam = round(float(np.clip(51.0 + (h["rating"] - 40) * 0.08 + rng.normal(0, 1.3), 50.0, 59.0)), 1)
        wg_diff = int(round(float(rng.normal(0, 6.5))))
        wg_hr = round(h["base_weight"] + wg_diff, 1)
        training_score = round(float(np.clip(rng.normal(72, 12), 40, 99)), 1)
        # Occasional layoff horse (휴양마: 60+ days off)
        is_layoff_sim = rng.random() < 0.10

        dist_penalty = -abs(distance - h["pref_dist"]) / 650.0
        cond_bonus = 0.25 if cond == h["pref_cond"] else 0.0

        # Track-specific gate bias (stronger on sprints & Seoul/Jeju)
        gate_mult = track["inside_gate_bias"] * (1.35 if distance <= 1200 else 0.65)
        gate_effect = -gate_mult * (gate_idx - 1)

        # Pace & Track Characteristics interaction:
        # High moisture % firms up Korean sand -> boosts front-runners (선행)
        # Busan 500m stretch boosts closers (추입); hot pace (4+ front-runners) burns front-runners
        style = h["running_style"]
        pace_effect = 0.0
        if style == "선행":
            if n_front_runners == 1:
                pace_effect += 0.35  # Lone speed edge
            elif n_front_runners >= 4:
                pace_effect -= 0.30  # Pace meltdown
            if moisture_pct >= 12:
                pace_effect += 0.22  # Wet firm sand helps speed
            if track["pace_bias"] == "front":
                pace_effect += 0.16
        elif style == "선입":
            pace_effect += 0.12 if track["pace_bias"] == "balanced" else 0.05
        else:  # 추입 (Closer)
            if n_front_runners >= 4:
                pace_effect += 0.32  # Closers benefit from fast early pace
            if track["pace_bias"] == "closer":
                pace_effect += 0.24  # Busan 500m homestretch

        training_effect = 0.015 * (training_score - 70.0)
        layoff_effect = -0.35 if is_layoff_sim else 0.0
        weight_effect = -0.09 * (wg_budam - 54.0)
        cond_weight_effect = -0.025 * abs(wg_diff)
        jk_eff = roster["jockey_skill"][jk]
        tr_eff = roster["trainer_skill"][h["trainer"]]

        true_strength = (
            h["base_skill"]
            + 0.018 * (h["rating"] - 50)
            + dist_penalty
            + cond_bonus
            + gate_effect
            + pace_effect
            + training_effect
            + layoff_effect
            + weight_effect
            + cond_weight_effect
            + 0.65 * jk_eff
            + 0.45 * tr_eff
        )
        scores.append(true_strength)

        # Simulate early corner position (ord1c) consistent with running style
        if style == "선행":
            ord1c = int(rng.integers(1, min(4, n_runners) + 1))
        elif style == "선입":
            ord1c = int(rng.integers(max(2, n_runners // 3), max(4, int(n_runners * 0.65)) + 1))
        else:
            ord1c = int(rng.integers(max(4, int(n_runners * 0.65)), n_runners + 1))

        entries.append(
            {
                "race_id": f"{rc_date}_{meet}_{rc_no:02d}",
                "rc_date": rc_date,
                "meet": meet,
                "track_en": track["name_en"],
                "track_ko": track["name_ko"],
                "rc_no": rc_no,
                "rc_dist": distance,
                "dist_cat_ko": dist_cat_ko,
                "dist_cat_en": dist_cat_en,
                "grade": grade,
                "weather": weather,
                "track_cond": cond,
                "moisture_pct": moisture_pct,
                "chul_no": gate_idx,
                "hr_no": h["hr_no"],
                "hr_name": h["hr_name"],
                "sire_name": h["sire_name"],
                "running_style": style,
                "ord1c": ord1c,
                "training_score": training_score,
                "age": h["age"],
                "sex": h["sex"],
                "rating": h["rating"],
                "wg_budam": wg_budam,
                "wg_hr": wg_hr,
                "wg_diff": wg_diff,
                "jk_name": jk,
                "tr_name": h["trainer"],
                "_true_strength": true_strength,
            }
        )

    arr = np.array(scores, dtype=float)
    market_logits = (arr + rng.normal(0, 0.42, size=n_runners)) * 1.15
    market_logits -= market_logits.max()
    market_probs = np.exp(market_logits)
    market_probs /= market_probs.sum()
    win_odds = np.clip(np.round(0.80 / market_probs, 1), 1.1, 99.9)

    for entry, odds in zip(entries, win_odds):
        entry["win_odds"] = float(odds)

    if include_results:
        realized = arr + rng.normal(0, 0.85, size=n_runners)
        order = np.argsort(-realized)
        ranks = np.empty(n_runners, dtype=int)
        ranks[order] = np.arange(1, n_runners + 1)

        base_sec = distance / 16.0 if meet != 2 else distance / 13.8
        best_score = realized[order[0]]
        for idx, entry in enumerate(entries):
            rank_i = int(ranks[idx])
            rc_t = round(float(base_sec + (best_score - realized[idx]) * 0.35), 2)
            st = entry["running_style"]
            s1f_base = 13.3 if st == "선행" else (13.8 if st == "선입" else 14.3)
            g1f_base = 13.4 if st == "선행" else (13.0 if st == "선입" else 12.6)
            g3f_base = 38.2 if st == "선행" else (37.6 if st == "선입" else 37.0)
            entry["ord"] = rank_i
            entry["rc_time"] = rc_t
            entry["s1f"] = round(float(s1f_base + rng.normal(0, 0.25)), 1)
            entry["g3f"] = round(float(g3f_base + (rank_i - 5) * 0.12 + rng.normal(0, 0.35)), 1)
            entry["g1f"] = round(float(g1f_base + (rank_i - 5) * 0.08 + rng.normal(0, 0.2)), 1)
            o1 = entry["ord1c"]
            entry["ord2c"] = int(np.clip(round(o1 * 0.8 + rank_i * 0.2), 1, n_runners))
            entry["ord3c"] = int(np.clip(round(o1 * 0.55 + rank_i * 0.45), 1, n_runners))
            entry["ord4c"] = int(np.clip(round(o1 * 0.3 + rank_i * 0.7), 1, n_runners))
            del entry["_true_strength"]
    else:
        for entry in entries:
            entry["ord"] = None
            entry["rc_time"] = None
            del entry["_true_strength"]

    return entries


def generate_demo_dataset(seed: int = 42) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """
    Returns:
        history_df: Historical KRA race results DataFrame across Seoul, Jeju, Busan, Yeongcheon.
        upcoming_races: List of upcoming demo race dicts (12 races, 3 per track).
    """
    rng = np.random.default_rng(seed)
    rosters = {meet: _make_roster(rng, meet, n_horses=90) for meet in (1, 2, 3, 4)}

    start_date = date(2026, 3, 1)
    history_rows: list[dict[str, Any]] = []

    # 36 race days x 4 tracks x 3 races = 432 races (~4,100 entries)
    for day_idx in range(36):
        rc_date = (start_date + timedelta(days=day_idx * 7)).strftime("%Y%m%d")
        for meet in (1, 2, 3, 4):
            for rc_no in range(1, 4):
                history_rows.extend(
                    _simulate_race(rng, meet, rc_date, rc_no, rosters[meet], include_results=True)
                )

    history_df = pd.DataFrame(history_rows)

    upcoming_date = (start_date + timedelta(days=36 * 7 + 7)).strftime("%Y%m%d")
    upcoming_races: list[dict[str, Any]] = []
    for meet in (1, 2, 3, 4):
        for rc_no in range(1, 4):
            entries = _simulate_race(
                rng, meet, upcoming_date, rc_no, rosters[meet], include_results=False
            )
            first = entries[0]
            upcoming_races.append(
                {
                    "race_id": first["race_id"],
                    "rc_date": upcoming_date,
                    "meet": meet,
                    "track_en": first["track_en"],
                    "track_ko": first["track_ko"],
                    "track_characteristics": TRACKS[meet]["characteristics"],
                    "rc_no": rc_no,
                    "rc_dist": first["rc_dist"],
                    "dist_cat_ko": first["dist_cat_ko"],
                    "dist_cat_en": first["dist_cat_en"],
                    "grade": first["grade"],
                    "weather": first["weather"],
                    "weather_en": WEATHER_EN.get(first["weather"], first["weather"]),
                    "track_cond": first["track_cond"],
                    "track_cond_en": TRACK_CONDITION_EN.get(first["track_cond"], first["track_cond"]),
                    "moisture_pct": first["moisture_pct"],
                    "n_runners": len(entries),
                    "source": "demo",
                    "entries": entries,
                }
            )

    return history_df, upcoming_races

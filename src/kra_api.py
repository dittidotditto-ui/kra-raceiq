"""
Official Korea Racing Authority (KRA / 한국마사회) Open API client (data.go.kr).

Supports:
- Race entry sheets / racecards (출전표 상세정보: API26_2/entrySheet_2)
  - Single race OR full race day schedule (all races R1..R12)
- Historical & finished race results (경주성적표: API214_1/raceDetailResult_1)
  - Single race day OR smart Fri/Sat/Sun date range sync

Track (`meet`) codes used by KRA:
- 1: Seoul (서울)           — typically Sat & Sun
- 2: Jeju (제주)            — typically Fri & Sat
- 3: Busan-Gyeongnam (부경) — typically Fri & Sun
"""

from __future__ import annotations

import asyncio
import os
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from datetime import date, datetime, timedelta, timezone
from typing import Any

import httpx

from .demo_data import (
    MOISTURE_RANGE_BY_COND,
    TRACK_CONDITION_EN,
    TRACKS,
    WEATHER_EN,
    get_distance_category,
)
from .storage import get_saved_api_key

KST = timezone(timedelta(hours=9))


def today_kst() -> date:
    return datetime.now(KST).date()


# Exact GPS coordinates of all 4 KRA racecourses for real-time local weather & moisture estimation
TRACK_COORDS: dict[int, tuple[float, float]] = {
    1: (37.4480, 127.0145),  # Seoul (과천 렛츠런파크)
    2: (33.4315, 126.4046),  # Jeju (제주 렛츠런파크)
    3: (35.1518, 128.8825),  # Busan-Gyeongnam (부경 렛츠런파크)
    4: (35.9154, 128.9182),  # Yeongcheon (영천 경마공원)
}

# 30-minute cache: meet -> (timestamp, {weather, track_cond, moisture_pct, precip_24h_mm, moisture_estimated})
_WEATHER_CACHE: dict[int, tuple[float, dict[str, Any]]] = {}


def _derive_track_moisture(weather: str, precip_mm: float, rh: float) -> dict[str, Any]:
    if precip_mm >= 25.0:
        moisture_pct = min(24, int(round(20 + (precip_mm - 25.0) * 0.15)))
        track_cond = "불량"
    elif precip_mm >= 12.0:
        moisture_pct = int(round(15 + (precip_mm - 12.0) * 0.35))
        track_cond = "포화"
    elif precip_mm >= 4.0:
        moisture_pct = int(round(10 + (precip_mm - 4.0) * 0.55))
        track_cond = "다습"
    elif precip_mm >= 0.5 or rh >= 75:
        moisture_pct = int(round(6 + min(precip_mm * 0.8, 2.5) + (1 if rh >= 80 else 0)))
        track_cond = "양호"
    else:
        moisture_pct = 3 if rh < 45 else (4 if rh < 60 else 5)
        track_cond = "건조"

    return {
        "weather": weather,
        "track_cond": track_cond,
        "moisture_pct": int(max(2, min(25, moisture_pct))),
        "precip_24h_mm": round(precip_mm, 1),
        "moisture_estimated": True,
    }


async def fetch_track_live_weather(meet: int, client: httpx.AsyncClient | None = None) -> dict[str, Any] | None:
    """
    Fetch real-time local weather & rainfall for the exact KRA racecourse:
    1) Primary: Open-Meteo (exact 24h rainfall + humidity)
    2) Fallback: MET Norway (api.met.no — never rate-limits cloud IPs like Render)
    """
    now = time.time()
    cached = _WEATHER_CACHE.get(meet)
    if cached and (now - cached[0]) < 1800:
        return cached[1]

    lat, lon = TRACK_COORDS.get(meet, TRACK_COORDS[1])

    async def _get_json(url: str, headers: dict[str, str] | None = None) -> dict[str, Any]:
        if client is not None:
            r = await client.get(url, headers=headers, timeout=10.0)
        else:
            async with httpx.AsyncClient(timeout=10.0) as c:
                r = await c.get(url, headers=headers)
        r.raise_for_status()
        return r.json()

    # 1. Try Open-Meteo
    try:
        om_url = (
            f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
            "&current=weather_code,relative_humidity_2m,precipitation"
            "&hourly=precipitation&past_days=1&forecast_days=1&timezone=Asia%2FSeoul"
        )
        data = await _get_json(om_url)
        cur = data.get("current", {})
        wmo = int(cur.get("weather_code", 0) or 0)
        rh = float(cur.get("relative_humidity_2m", 55) or 55)
        hourly_p = data.get("hourly", {}).get("precipitation", []) or []
        precip_24h = sum(float(x or 0.0) for x in hourly_p[-24:]) if hourly_p else float(cur.get("precipitation", 0.0) or 0.0)
        if wmo in (71, 73, 75, 77, 85, 86):
            weather = "눈"
        elif wmo in (51, 53, 55, 56, 57, 61, 63, 65, 66, 67, 80, 81, 82, 95, 96, 99):
            weather = "비"
        elif wmo in (2, 3, 45, 48):
            weather = "흐림"
        else:
            weather = "맑음"
        result = _derive_track_moisture(weather, precip_24h, rh)
        _WEATHER_CACHE[meet] = (now, result)
        return result
    except Exception:
        pass

    # 2. Fallback: MET Norway (reliable on cloud hosting IPs like Render)
    try:
        met_url = f"https://api.met.no/weatherapi/locationforecast/2.0/compact?lat={lat}&lon={lon}"
        data = await _get_json(
            met_url,
            headers={"User-Agent": "KRARaceIQ/2.0 https://github.com/dittidotditto-ui/kra-raceiq"},
        )
        ts0 = data["properties"]["timeseries"][0]["data"]
        rh = float(ts0["instant"]["details"].get("relative_humidity", 55) or 55)
        n1 = ts0.get("next_1_hours") or ts0.get("next_6_hours") or {}
        n6 = ts0.get("next_6_hours") or n1
        sym = str(n1.get("summary", {}).get("symbol_code", "")).lower()
        precip = float(n6.get("details", {}).get("precipitation_amount", 0.0) or 0.0)
        if "snow" in sym or "sleet" in sym:
            weather = "눈"
        elif "rain" in sym or "drizzle" in sym:
            weather = "비"
        elif "cloud" in sym or "fog" in sym:
            weather = "흐림"
        else:
            weather = "맑음"
        result = _derive_track_moisture(weather, precip, rh)
        _WEATHER_CACHE[meet] = (now, result)
        return result
    except Exception:
        return cached[1] if cached else None

KRA_BASE_URL = "https://apis.data.go.kr/B551015"
ENTRY_SHEET_ENDPOINT = f"{KRA_BASE_URL}/API26_2/entrySheet_2"
# KRA Race Result endpoints:
# - API4_3 / API4_2 (한국마사회 경주성적정보): includes real 1C-4C corners (ord1c..ord4c) + S1F/G3F/G1F
# - racedetailresult/getracedetailresult (한국마사회 경주별상세성적표): verified fallback (rcTime, plc, hrRating)
RACE_RESULT_CORNER_ENDPOINTS = (
    f"{KRA_BASE_URL}/API4_3/raceResult_3",
    f"{KRA_BASE_URL}/API4_2/raceResult_2",
)
RACE_RESULT_ENDPOINT = f"{KRA_BASE_URL}/racedetailresult/getracedetailresult"

# KRA weekly schedule: weekday() -> Monday=0 ... Sunday=6
KRA_WEEKDAY_MEETS: dict[int, list[int]] = {
    4: [2, 3],     # Friday: Jeju, Busan-Gyeongnam
    5: [1, 2],     # Saturday: Seoul, Jeju
    6: [1, 3],     # Sunday: Seoul, Busan-Gyeongnam
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        if val is None or val == "":
            return default
        s = re.sub(r"[^0-9.\-+]", "", str(val).replace(",", "").strip())
        if not s or s in ("-", "+", "."):
            return default
        return float(s)
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    try:
        if val is None or val == "":
            return default
        return int(round(_safe_float(val, float(default))))
    except (ValueError, TypeError):
        return default


def _parse_kra_response(resp: httpx.Response) -> tuple[list[dict[str, Any]], int]:
    """
    Parse KRA data.go.kr response (JSON or XML fallback).
    Raises descriptive RuntimeError if data.go.kr returns an auth/quota error XML.
    Returns (items_list, total_count).
    """
    text = resp.text.strip()
    if not text:
        return [], 0

    # Handle JSON response
    if text.startswith("{"):
        data = resp.json()
        header = data.get("response", {}).get("header", {})
        code = str(header.get("resultCode", "00"))
        if code not in ("00", "0", "None", ""):
            raise RuntimeError(
                f"KRA API error ({code}): {header.get('resultMsg', 'Unknown error')}"
            )
        body = data.get("response", {}).get("body", {})
        total_count = _safe_int(body.get("totalCount"), 0)
        items = body.get("items", {})
        if isinstance(items, str) or not items:
            return [], total_count
        if isinstance(items, list):
            return items, total_count
        item = items.get("item", [])
        if isinstance(item, dict):
            return [item], total_count
        if isinstance(item, list):
            return item, total_count
        return [], total_count

    # Handle XML response (data.go.kr often returns XML on key errors even if _type=json)
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise RuntimeError(f"Unexpected non-JSON KRA API response: {text[:180]}") from exc

    err_msg = root.findtext(".//returnAuthMsg") or root.findtext(".//resultMsg")
    err_code = root.findtext(".//returnReasonCode") or root.findtext(".//resultCode")
    if err_code and err_code not in ("00", "0"):
        hint = ""
        if "SERVICE_KEY_IS_NOT_REGISTERED" in str(err_msg):
            hint = " (Tip: Newly issued data.go.kr keys can take 10–30 min to activate, or try the other Encoding/Decoding key.)"
        raise RuntimeError(f"KRA API error ({err_code}): {err_msg}{hint}")

    items_out: list[dict[str, Any]] = []
    for item_el in root.findall(".//item"):
        items_out.append({child.tag: (child.text or "").strip() for child in item_el})
    total_count = _safe_int(root.findtext(".//totalCount"), len(items_out))
    return items_out, total_count


def _parse_race_time_sec(val: Any) -> float | None:
    """Parse KRA race time from '1:13.4', \"1'13\\\"4\", '1분13.4초', '73.4', or '1134' into seconds."""
    if val is None or val == "":
        return None
    s = str(val).strip()
    if not s or s in ("0", "0.0", "0:00.0", "-"):
        return None
    # Handle 1:13.4, 1'13"4, 1분13.4초
    m = re.match(r"^(\d+)\s*[:'분]\s*(\d+(?:\.\d+)?)\s*(?:[\"초]\s*(\d+))?", s)
    if m:
        mins = float(m.group(1))
        secs = float(m.group(2))
        if m.group(3):
            secs = float(f"{int(secs)}.{m.group(3)}")
        total = mins * 60.0 + secs
        return round(total, 2) if 15.0 <= total <= 300.0 else None
    f = _safe_float(s, 0.0)
    if 15.0 <= f <= 300.0:
        return round(f, 2)
    # Compact 4-digit KRA format like 1134 -> 1 min 13.4 sec (73.4s)
    if 1000.0 <= f <= 3599.0 and f == int(f):
        iv = int(f)
        mins = iv // 1000
        secs = (iv % 1000) / 10.0
        total = mins * 60.0 + secs
        if 40.0 <= total <= 260.0:
            return round(total, 2)
    return None


def _normalize_entry(it: dict[str, Any], clean_date: str, meet: int, default_rc_no: int, idx: int) -> dict[str, Any]:
    # Case-insensitive lookup helper so uppercase/lowercase/snake_case KRA tags all match
    it_l = {str(k).lower(): v for k, v in it.items()}

    def _get(*keys: str) -> Any:
        for k in keys:
            v = it_l.get(k.lower())
            if v is not None and str(v).strip() != "":
                return v
        return None

    track = TRACKS.get(meet, TRACKS[1])
    rc_no = _safe_int(_get("rcNo", "rc_no"), default_rc_no)
    chul_no = _safe_int(_get("chulNo", "chul_no", "hrNoSeq"), idx)
    rating = _safe_int(_get("hrRating", "rating"), 50)
    wg_budam = _safe_float(_get("wgBudam", "wg_budam"), 54.0)
    wg_hr_raw = _get("wgHr", "wg_hr") or ""
    wg_hr = _safe_float(str(wg_hr_raw).split("(")[0], 475.0 if meet != 2 else 310.0)
    wg_diff = _safe_int(_get("wgHrChg", "wg_diff", "wgHrDiff"), 0)
    if wg_diff == 0 and "(" in str(wg_hr_raw):
        m = re.search(r"\(([+\-]?\d+)\)", str(wg_hr_raw))
        if m:
            wg_diff = int(m.group(1))
    win_odds = _safe_float(_get("winOdds", "win_odds", "win"), 0.0)
    # IMPORTANT: NEVER use `plc` as finish rank! In KRA getracedetailresult, `plc` is Place Odds (연승 배당, e.g. 1.4).
    # Real finish rank is `ord` (API4_3) or `stOrd` (getracedetailresult), cross-verified against `rcTime` below.
    ord_raw = _get("ord", "stOrd", "rk", "rcOrd", "ordNo", "finishOrd", "rkNo")
    ord_int = _safe_int(ord_raw, 0)
    # Fallback: if `rank` is a pure small integer (1..20) and `ord` wasn't found, treat it as finish rank
    if ord_int <= 0:
        rk_val = str(_get("rank") or "").strip()
        if rk_val.isdigit() and 1 <= int(rk_val) <= 20:
            ord_int = int(rk_val)

    rc_time = _parse_race_time_sec(_get("rcTime", "rc_time", "recTime", "rcTm", "rTime", "hrTime", "rcTime1", "bestTime"))
    s1f = _safe_float(_get("s1f", "s1fAccTime", "seS1fAccTime", "s1fTime", "s1f_time"), 0.0)
    g3f = _safe_float(_get("g3f", "g3fAccTime", "seG3fAccTime", "g3fTime", "g3f_time"), 0.0)
    g1f = _safe_float(_get("g1f", "g1fAccTime", "seG1fAccTime", "g1fTime", "g1f_time"), 0.0)
    # Real corner passing orders (1C, 2C, 3C, 4C) — DO NOT use `stOrd` (start/sort order, not a corner!)
    ord1c_real = _safe_int(_get("ord1c", "passOrd1c", "ord_1c", "ordB1f"), 0)
    ord2c = _safe_int(_get("ord2c", "passOrd2c", "ord_2c"), 0)
    ord3c = _safe_int(_get("ord3c", "passOrd3c", "ord_3c"), 0)
    ord4c = _safe_int(_get("ord4c", "passOrd4c", "ord_4c"), 0)
    # Earliest available real corner position (for sprints where 1C/2C are 0, use 3C or 4C)
    early_corner = 0
    for c_val in (ord1c_real, ord2c, ord3c, ord4c):
        if c_val > 0:
            early_corner = c_val
            break

    running_style = str(_get("running_style") or "").strip()
    if not running_style and early_corner > 0:
        if early_corner <= 3:
            running_style = "선행"
        elif early_corner <= 6:
            running_style = "선입"
        else:
            running_style = "추입"
    track_cond_raw = str(_get("track", "track_cond") or "").strip()
    track_cond = ""
    for cond_key in TRACK_CONDITION_EN:
        if cond_key in track_cond_raw:
            track_cond = cond_key
            break

    moisture_pct = _safe_int(_get("water", "moisture_pct"), -1)
    if moisture_pct < 0 and track_cond_raw:
        m_pct = re.search(r"(\d+)\s*%", track_cond_raw)
        if m_pct:
            moisture_pct = int(m_pct.group(1))

    weather_raw = str(_get("weath", "weather") or "").strip()
    weather = ""
    for w_key in WEATHER_EN:
        if w_key in weather_raw:
            weather = w_key
            break

    has_official_weather = bool(weather)
    has_official_moisture = moisture_pct >= 0

    if not track_cond:
        track_cond = "양호"
    if not weather:
        weather = "맑음"
    if moisture_pct < 0:
        lo, hi = MOISTURE_RANGE_BY_COND.get(track_cond, (6, 9))
        moisture_pct = (lo + hi) // 2

    sire_name = str(
        _get("sireName", "buName", "fHrName", "fatherName", "hrSire", "sire_name") or ""
    ).strip()

    tr_raw = _get("training_score", "trCnt", "trnCnt")
    training_score = _safe_float(tr_raw, 0.0) if tr_raw not in (None, "", "0", 0) else 0.0
    rc_dist = _safe_int(_get("rcDist", "rc_dist"), 1200)
    dist_cat_ko, dist_cat_en = get_distance_category(rc_dist)

    hr_name_str = str(_get("hrName", "hr_name") or f"Horse #{chul_no}").strip()
    jk_name_str = str(_get("jkName", "jk_name") or "미정").strip()
    chul_yn_str = str(_get("chulYn", "chul_yn") or "").strip().upper()
    is_scratched = (
        chul_yn_str in ("N", "0", "F", "FALSE", "취소", "제외")
        or any(k in hr_name_str for k in ("취소", "제외"))
        or any(k in jk_name_str for k in ("취소", "제외"))
    )

    return {
        "race_id": f"{clean_date}_{meet}_{rc_no:02d}",
        "rc_date": clean_date,
        "meet": meet,
        "track_en": track["name_en"],
        "track_ko": track["name_ko"],
        "rc_no": rc_no,
        "rc_dist": rc_dist,
        "dist_cat_ko": dist_cat_ko,
        "dist_cat_en": dist_cat_en,
        "grade": str(_get("rank", "grade") or "국5등급").strip(),
        "weather": weather,
        "track_cond": track_cond,
        "moisture_pct": moisture_pct,
        "_has_official_weather": has_official_weather,
        "_has_official_moisture": has_official_moisture,
        "_scratched": is_scratched,
        "chul_no": chul_no,
        "hr_no": str(_get("hrNo", "hr_no") or f"KRA{meet}_{chul_no}").strip(),
        "hr_name": hr_name_str,
        "sire_name": sire_name,
        "running_style": running_style,
        "ord1c": ord1c_real if ord1c_real > 0 else None,
        "ord2c": ord2c if ord2c > 0 else None,
        "ord3c": ord3c if ord3c > 0 else None,
        "ord4c": ord4c if ord4c > 0 else None,
        "s1f": round(s1f, 2) if s1f > 0 else None,
        "g3f": round(g3f, 2) if g3f > 0 else None,
        "g1f": round(g1f, 2) if g1f > 0 else None,
        "training_score": training_score,
        "age": _safe_int(_get("age"), 4),
        "sex": str(_get("sex") or "수").strip()[:1] or "수",
        "rating": rating,
        "wg_budam": wg_budam,
        "wg_hr": wg_hr,
        "wg_diff": wg_diff,
        "jk_name": jk_name_str,
        "tr_name": str(_get("trName", "tr_name") or "미정").strip(),
        "rc_cnt_t": _safe_int(_get("rcCntT", "rc_cnt_t"), 0),
        "ord1_cnt_t": _safe_int(_get("ord1CntT", "ord1_cnt_t"), 0),
        "ord2_cnt_t": _safe_int(_get("ord2CntT", "ord2_cnt_t"), 0),
        "ord3_cnt_t": _safe_int(_get("ord3CntT", "ord3_cnt_t"), 0),
        "rc_cnt_y": _safe_int(_get("rcCntY", "rc_cnt_y"), 0),
        "ord1_cnt_y": _safe_int(_get("ord1CntY", "ord1_cnt_y"), 0),
        "win_odds": win_odds if win_odds > 1.0 else None,
        "ord": ord_int if ord_int > 0 else None,
        "rc_time": rc_time,
    }


def _group_entries_into_races(entries: list[dict[str, Any]], source: str) -> list[dict[str, Any]]:
    by_race: dict[str, list[dict[str, Any]]] = {}
    for e in entries:
        by_race.setdefault(e["race_id"], []).append(e)

    races: list[dict[str, Any]] = []
    for race_id in sorted(by_race.keys()):
        group = sorted(by_race[race_id], key=lambda r: r["chul_no"])
        first = group[0]
        dist_ko, dist_en = get_distance_category(first["rc_dist"])
        track_info = TRACKS.get(first["meet"], TRACKS[1])
        races.append(
            {
                "race_id": race_id,
                "rc_date": first["rc_date"],
                "meet": first["meet"],
                "track_en": first["track_en"],
                "track_ko": first["track_ko"],
                "track_characteristics": track_info["characteristics"],
                "rc_no": first["rc_no"],
                "rc_dist": first["rc_dist"],
                "dist_cat_ko": dist_ko,
                "dist_cat_en": dist_en,
                "grade": first["grade"],
                "weather": first.get("weather", "맑음"),
                "weather_en": WEATHER_EN.get(first.get("weather", "맑음"), first.get("weather", "맑음")),
                "track_cond": first["track_cond"],
                "track_cond_en": TRACK_CONDITION_EN.get(first["track_cond"], first["track_cond"]),
                "moisture_pct": first.get("moisture_pct", 7),
                "moisture_estimated": bool(first.get("_moisture_estimated", False)),
                "n_runners": len(group),
                "source": source,
                "entries": group,
            }
        )
    return races


def get_upcoming_kra_dates(days_ahead: int = 14) -> list[dict[str, Any]]:
    """Return upcoming KRA race days (Fri/Sat/Sun) starting from today (KST)."""
    today = today_kst()
    out = []
    for offset in range(days_ahead + 1):
        d = today + timedelta(days=offset)
        meets = KRA_WEEKDAY_MEETS.get(d.weekday())
        if meets:
            out.append(
                {
                    "rc_date": d.strftime("%Y%m%d"),
                    "label": d.strftime("%Y-%m-%d (%a)"),
                    "meets": meets,
                    "tracks": [TRACKS[m]["name_en"] for m in meets],
                }
            )
    return out


class KRAOpenAPIClient:
    def __init__(self, service_key: str | None = None, timeout: float = 25.0) -> None:
        self.service_key = (service_key or get_saved_api_key() or os.getenv("KRA_API_KEY", "")).strip()
        self.timeout = timeout

    def _build_url(self, endpoint: str, params: dict[str, Any]) -> str:
        key = self.service_key
        if "%" not in key:
            key = urllib.parse.quote(key, safe="")
        query_parts = [f"serviceKey={key}"]
        for k, v in params.items():
            if v is not None and v != "":
                query_parts.append(f"{urllib.parse.quote(str(k))}={urllib.parse.quote(str(v))}")
        return f"{endpoint}?{'&'.join(query_parts)}"

    async def _fetch_paginated(
        self,
        client: httpx.AsyncClient,
        endpoint: str,
        params: dict[str, Any],
        max_pages: int = 6,
    ) -> list[dict[str, Any]]:
        all_items: list[dict[str, Any]] = []
        for page in range(1, max_pages + 1):
            p = {**params, "numOfRows": 100, "pageNo": page, "_type": "json"}
            url = self._build_url(endpoint, p)
            resp = None
            for attempt in range(2):
                try:
                    resp = await client.get(url)
                    if resp.status_code in (500, 502, 503, 504) and attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    resp.raise_for_status()
                    break
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt == 0:
                        await asyncio.sleep(1.5)
                        continue
                    raise
            if resp is None:
                break
            items, total_count = _parse_kra_response(resp)
            if not items:
                break
            all_items.extend(items)
            if len(all_items) >= total_count or len(items) < 100:
                break
        return all_items

    async def test_key(self) -> dict[str, Any]:
        """Verify that the data.go.kr API key is accepted by KRA gateway."""
        if not self.service_key:
            raise ValueError("No KRA API key provided.")
        # Find most recent Sunday (Seoul race day) in KST
        today = today_kst()
        days_since_sun = (today.weekday() - 6) % 7
        if days_since_sun == 0:
            days_since_sun = 7
        recent_sun = (today - timedelta(days=days_since_sun)).strftime("%Y%m%d")

        last_err: Exception | None = None
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for endpoint in (*RACE_RESULT_CORNER_ENDPOINTS, RACE_RESULT_ENDPOINT):
                try:
                    url = self._build_url(
                        endpoint,
                        {"meet": 1, "rc_date": recent_sun, "numOfRows": 1, "pageNo": 1, "_type": "json"},
                    )
                    resp = await client.get(url)
                    resp.raise_for_status()
                    items, total_count = _parse_kra_response(resp)
                    return {
                        "ok": True,
                        "endpoint": endpoint.rsplit("/", 2)[-2],
                        "total_records_available": total_count,
                        "sample_received": len(items) > 0,
                        "tested_date": recent_sun,
                        "sample_keys": sorted(list(items[0].keys()))[:35] if items else [],
                    }
                except Exception as exc:
                    last_err = exc
                    continue
        if last_err:
            raise last_err
        raise RuntimeError("KRA test failed.")

    async def fetch_entry_sheet(
        self,
        rc_date: str,
        meet: int,
        rc_no: int,
    ) -> dict[str, Any]:
        """Fetch a single KRA racecard (출전표)."""
        if not self.service_key:
            raise ValueError("Missing KRA Open API service key (data.go.kr).")

        clean_date = rc_date.replace("-", "").strip()
        async with httpx.AsyncClient(timeout=self.timeout) as client:
            items = await self._fetch_paginated(
                client,
                ENTRY_SHEET_ENDPOINT,
                {"meet": meet, "rc_date": clean_date, "rc_no": rc_no},
                max_pages=2,
            )

        if not items:
            raise LookupError(
                f"No KRA entry sheet found for date={clean_date}, meet={meet}, race={rc_no}."
            )

        entries = [
            e
            for idx, it in enumerate(items, start=1)
            for e in [_normalize_entry(it, clean_date, meet, rc_no, idx)]
            if not e.get("_scratched")
        ]
        if entries and not entries[0].get("_has_official_moisture"):
            live_w = await fetch_track_live_weather(meet)
            if live_w:
                for e in entries:
                    if not e.get("_has_official_weather"):
                        e["weather"] = live_w["weather"]
                    e["track_cond"] = live_w["track_cond"]
                    e["moisture_pct"] = live_w["moisture_pct"]
                    e["_moisture_estimated"] = True
        races = _group_entries_into_races(entries, source="kra_open_api")
        return races[0]

    async def fetch_day_schedule(
        self,
        rc_date: str,
        meet: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all upcoming/scheduled races for a given date (one track or all tracks)."""
        if not self.service_key:
            raise ValueError("Missing KRA Open API service key (data.go.kr).")

        clean_date = rc_date.replace("-", "").strip()
        if meet is not None:
            meets_to_query = [meet]
        else:
            try:
                dt = datetime.strptime(clean_date[:8], "%Y%m%d").date()
                meets_to_query = KRA_WEEKDAY_MEETS.get(dt.weekday(), [1, 2, 3])
            except ValueError:
                meets_to_query = [1, 2, 3]
        all_races: list[dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            for m in meets_to_query:
                try:
                    items = await self._fetch_paginated(
                        client,
                        ENTRY_SHEET_ENDPOINT,
                        {"meet": m, "rc_date": clean_date},
                        max_pages=4,
                    )
                except Exception:
                    # Never discard other tracks' races if one track errors or times out
                    continue
                if not items:
                    continue
                entries = [
                    e
                    for idx, it in enumerate(items, start=1)
                    for e in [_normalize_entry(it, clean_date, m, 1, idx)]
                    if not e.get("_scratched")
                ]
                if entries and not entries[0].get("_has_official_moisture"):
                    live_w = await fetch_track_live_weather(m, client=client)
                    if live_w:
                        for e in entries:
                            if not e.get("_has_official_weather"):
                                e["weather"] = live_w["weather"]
                            e["track_cond"] = live_w["track_cond"]
                            e["moisture_pct"] = live_w["moisture_pct"]
                            e["_moisture_estimated"] = True
                all_races.extend(_group_entries_into_races(entries, source="kra_open_api"))

        return all_races

    async def fetch_race_results_day(
        self,
        rc_date: str,
        meet: int,
        client: httpx.AsyncClient | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch all finished race results for one date + track (API214_1)."""
        if not self.service_key:
            raise ValueError("Missing KRA Open API service key (data.go.kr).")

        clean_date = rc_date.replace("-", "").strip()

        async def _run(c: httpx.AsyncClient) -> list[dict[str, Any]]:
            # Probe corner-rich API4_3 / API4_2 once; if unsupported on this key, skip straight to getracedetailresult
            items: list[dict[str, Any]] = []
            if not getattr(self, "_skip_corner_endpoints", False):
                for ep in RACE_RESULT_CORNER_ENDPOINTS:
                    try:
                        items = await self._fetch_paginated(
                            c,
                            ep,
                            {"meet": meet, "rc_date": clean_date},
                            max_pages=4,
                        )
                        if items:
                            break
                    except Exception:
                        continue
                if not items:
                    self._skip_corner_endpoints = True
            if not items:
                items = await self._fetch_paginated(
                    c,
                    RACE_RESULT_ENDPOINT,
                    {"meet": meet, "rc_date": clean_date},
                    max_pages=4,
                )
            if not items:
                return []
            entries = [
                e
                for idx, it in enumerate(items, start=1)
                for e in [_normalize_entry(it, clean_date, meet, 1, idx)]
                if not e.get("_scratched")
            ]
            # Cross-verify finish order per race using rc_time so we NEVER misread start order or odds as finish rank
            by_race: dict[str, list[dict[str, Any]]] = {}
            for e in entries:
                by_race.setdefault(e["race_id"], []).append(e)
            verified: list[dict[str, Any]] = []
            for race_group in by_race.values():
                timed = [e for e in race_group if e.get("rc_time") and float(e["rc_time"]) > 15.0]
                if len(timed) >= 3:
                    timed_sorted = sorted(timed, key=lambda x: float(x["rc_time"]))
                    fastest = timed_sorted[0]
                    ones = [e for e in race_group if e.get("ord") == 1]
                    # If fastest runner isn't ord==1 or multiple non-tied runners have ord==1, derive exact ord from rc_time
                    if fastest.get("ord") != 1 or len(ones) != 1:
                        prev_t = None
                        cur_rank = 0
                        for pos_i, e in enumerate(timed_sorted, start=1):
                            t_val = float(e["rc_time"])
                            if prev_t is None or t_val > prev_t + 1e-6:
                                cur_rank = pos_i
                                prev_t = t_val
                            e["ord"] = cur_rank
                        # Untimed / DNF runners go after timed finishers
                        next_r = len(timed_sorted) + 1
                        for e in race_group:
                            if e not in timed_sorted:
                                e["ord"] = next_r
                                next_r += 1
                verified.extend([e for e in race_group if e.get("ord") is not None and int(e["ord"]) > 0])
            return verified

        if client is not None:
            return await _run(client)
        async with httpx.AsyncClient(timeout=self.timeout) as c:
            return await _run(c)

    async def fetch_results_range(
        self,
        start_date: str,
        end_date: str,
        meets: list[int] | None = None,
        skip_pairs: set[tuple[str, int]] | None = None,
        max_calls: int = 220,
    ) -> tuple[list[dict[str, Any]], int]:
        """
        Smartly iterate over KRA race days (Fri/Sat/Sun) between start_date and end_date
        and fetch finished race results, skipping already-synced (date, meet) pairs
        to preserve data.go.kr daily quota.
        Returns (rows, api_calls_made). Also sets self.last_remaining_pairs.
        """
        if not self.service_key:
            raise ValueError("Missing KRA Open API service key (data.go.kr).")

        d_start = datetime.strptime(start_date.replace("-", "").strip()[:8], "%Y%m%d").date()
        d_end = datetime.strptime(end_date.replace("-", "").strip()[:8], "%Y%m%d").date()
        allowed_meets = set(meets or [1, 2, 3])
        today_str = today_kst().strftime("%Y%m%d")
        skip = skip_pairs or set()

        # Walk newest -> oldest so recent form is always prioritized within max_calls
        tasks_spec: list[tuple[str, int]] = []
        cur = d_end
        while cur >= d_start:
            d_str = cur.strftime("%Y%m%d")
            day_meets = KRA_WEEKDAY_MEETS.get(cur.weekday(), [])
            for m in day_meets:
                if m in allowed_meets:
                    if d_str != today_str and (d_str, m) in skip:
                        continue
                    tasks_spec.append((d_str, m))
            cur -= timedelta(days=1)

        total_pending = len(tasks_spec)
        if max_calls > 0 and len(tasks_spec) > max_calls:
            tasks_spec = tasks_spec[:max_calls]
        self.last_remaining_pairs = max(0, total_pending - len(tasks_spec))

        all_rows: list[dict[str, Any]] = []
        sem = asyncio.Semaphore(4)  # polite concurrency against data.go.kr

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            async def _fetch_one(d_str: str, m: int) -> list[dict[str, Any]]:
                async with sem:
                    return await self.fetch_race_results_day(d_str, m, client=client)

            results = await asyncio.gather(
                *[_fetch_one(d_str, m) for d_str, m in tasks_spec],
                return_exceptions=True,
            )

        first_err: Exception | None = None
        for res in results:
            if isinstance(res, Exception):
                if first_err is None:
                    first_err = res
                continue
            all_rows.extend(res)

        if first_err and not all_rows:
            raise first_err

        return all_rows, len(tasks_spec)

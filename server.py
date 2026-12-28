import asyncio
import base64
import gc
import json
import os
import re
import urllib.parse
import zlib
import numpy as np
import fastf1
import pandas as pd
import requests
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, Body
from fastapi.responses import FileResponse

try:
    import websockets
    HAS_WEBSOCKETS = True
except ImportError:
    HAS_WEBSOCKETS = False

app = FastAPI()

os.makedirs("cache", exist_ok=True)
os.makedirs(os.path.join("cache", "circuits"), exist_ok=True)
fastf1.Cache.enable_cache("cache")

state = {
    "session_name": "Ładowanie...",
    "t_start": 0.0,
    "t_end": 100.0,
    "max_lap": 1,
    "drivers": {},
    "weather": None,
    "pit_loss_green": 22.5,
    "pit_loss_sc": 14.0,
    "track_path": "",
    "track_sectors": None,
    "track_loop": None,
    "start_pos": None,
    "track_status": [],
    "rc_messages": [],
    "replay_loading": False,
    "replay_error": "",
    "replay_version": 0,
    "is_quali": False,
    "is_practice": False,
    "practice_label": "",
    "quali_segments": [],
    "selection": {"year": 2026, "gp": "Qatar Grand Prix", "session_type": "R"},
}

schedule_cache = {}
load_lock = asyncio.Lock()

# (zielona flaga, SC/VSC) w sekundach
TRACK_PIT_LOSS = {
    "bahrain": (23.0, 14.5), "saudi": (20.5, 13.0), "australia": (20.0, 12.5),
    "japan": (23.0, 14.5), "china": (23.5, 15.0), "miami": (20.0, 12.5),
    "imola": (28.0, 19.0), "emilia": (28.0, 19.0), "monaco": (19.5, 12.0),
    "canada": (19.0, 12.0), "spain": (22.0, 14.0), "austria": (20.5, 13.0),
    "british": (20.5, 13.0), "silverstone": (20.5, 13.0), "hungary": (21.0, 13.5),
    "belgium": (22.5, 14.5), "dutch": (21.5, 13.5), "italy": (24.0, 15.5),
    "monza": (24.0, 15.5), "azerbaijan": (20.5, 13.0), "singapore": (28.5, 19.5),
    "united states": (20.5, 13.0), "mexico": (22.0, 14.0), "sao paulo": (21.0, 13.5),
    "brazil": (21.0, 13.5), "las vegas": (21.0, 13.5), "qatar": (23.5, 14.5),
    "abu dhabi": (21.5, 13.5), "madrid": (22.0, 14.0),
}

TRACK_STATUS_MAP = {
    "1": ("GREEN", "green"),
    "2": ("YELLOW FLAG", "yellow"),
    "4": ("SAFETY CAR", "sc"),
    "5": ("RED FLAG", "red"),
    "6": ("VSC DEPLOYED", "sc"),
    "7": ("VSC ENDING", "yellow"),
}


def fmt_time(sec):
    if sec is None or np.isnan(sec):
        return "-"
    mins = int(sec // 60)
    rem = sec % 60
    if mins > 0:
        return f"{mins}:{rem:06.3f}"
    return f"{rem:.3f}"


def parse_lap_time(val: str):
    if not val or not isinstance(val, str):
        return None
    val = val.strip()
    m = re.match(r"^(?:(\d+):)?(\d+\.\d+)$", val)
    if not m:
        return None
    mins = int(m.group(1)) if m.group(1) else 0
    secs = float(m.group(2))
    return mins * 60.0 + secs


def parse_gap_sec(val):
    if not val:
        return None
    s = str(val).strip().upper()
    if "L" in s or s in ("-", "LEADER", "OUT"):
        return None
    s = s.replace("+", "").replace("S", "").strip()
    try:
        return float(s)
    except ValueError:
        return None


def fmt_running_lap(sec):
    if sec is None or np.isnan(sec):
        return "-"
    sec = max(0.0, float(sec))
    mins = int(sec // 60)
    rem = sec % 60
    return f"{mins}:{rem:04.1f}"


def build_live_attempt_entry(
    pos, abbr, color, status, cur_lap_rec, last_completed, t_now,
    pb_s1, pb_s2, pb_s3, pb_lap, sb_s1, sb_s2, sb_s3, sb_lap,
    last_completed_valid=True,
):
    """Buduje wpis do tabeli bieżących przejazdów na żywo (oddzielonej od Best Lap w głównej tabeli)."""
    is_live_run = status in ("FLY", "LONG RUN") and cur_lap_rec is not None

    # Jeśli kierowca przed chwilą ukończył pomiarowe okrążenie, pokaż je przez chwilę (FIN)
    if (
        last_completed_valid
        and last_completed is not None
        and last_completed["lap_time"] is not None
        and last_completed["pit_in"] is None
        and last_completed["pit_out"] is None
    ):
        since_fin = t_now - last_completed["t1"]
        hold_sec = 6.0 if is_live_run else 10.0
        if 0.0 <= since_fin <= hold_sec:
            return {
                "driver": abbr,
                "color": color,
                "status": status,
                "stage": "FIN",
                "s1": fmt_time(last_completed["s1"]),
                "s1_c": sector_color(last_completed["s1"], pb_s1, sb_s1),
                "s2": fmt_time(last_completed["s2"]),
                "s2_c": sector_color(last_completed["s2"], pb_s2, sb_s2),
                "s3": fmt_time(last_completed["s3"]),
                "s3_c": sector_color(last_completed["s3"], pb_s3, sb_s3),
                "live_time": fmt_time(last_completed["lap_time"]),
                "lap_c": sector_color(last_completed["lap_time"], pb_lap, sb_lap),
                "_sort": (0, 0, pos),
            }

    if not is_live_run:
        return None

    in_s1 = t_now < cur_lap_rec["s1_t"]
    in_s2 = (not in_s1) and (t_now < cur_lap_rec["s2_t"])
    in_s3 = t_now >= cur_lap_rec["s2_t"]

    ls1 = cur_lap_rec["s1"] if not in_s1 else None
    ls2 = cur_lap_rec["s2"] if in_s3 else None

    stage = "S3" if in_s3 else ("S2" if in_s2 else "S1")
    stage_rank = 0 if in_s3 else (1 if in_s2 else 2)
    type_rank = 1 if status == "FLY" else 2

    return {
        "driver": abbr,
        "color": color,
        "status": status,
        "stage": stage,
        "s1": fmt_time(ls1) if not in_s1 else "···",
        "s1_c": sector_color(ls1, pb_s1, sb_s1) if not in_s1 else "none",
        "s2": fmt_time(ls2) if in_s3 else ("···" if in_s2 else "-"),
        "s2_c": sector_color(ls2, pb_s2, sb_s2) if in_s3 else "none",
        "s3": "···" if in_s3 else "-",
        "s3_c": "none",
        "live_time": fmt_running_lap(t_now - cur_lap_rec["t0"]),
        "lap_c": "none",
        "_sort": (type_rank, stage_rank, pos),
    }


def sector_color(val, pb, sb):
    if val is None or np.isnan(val):
        return "none"
    if sb is not None and val <= sb + 1e-6:
        return "purple"
    if pb is not None and val <= pb + 1e-6:
        return "green"
    return "yellow"


def calc_tyre_stats(laps_list, t_now):
    """Buduje historię stintów oraz analizę degradacji aktualnego kompletu opon do chwili t_now."""
    stints = []
    cur_stint_clean_times = []
    prev_comp = None
    prev_life = None

    for rec in laps_list:
        if rec["t0"] > t_now:
            break
        comp = rec["compound"]
        life = rec["tyre_life"]
        # Nowy stint, gdy zmienia się mieszanka albo spada wiek opony (świeży komplet tej samej mieszanki)
        is_new_stint = (
            not stints
            or comp != prev_comp
            or (prev_life is not None and life < prev_life)
        )
        if is_new_stint:
            stints.append({"compound": comp, "laps": 1, "current": False})
            cur_stint_clean_times = []
        else:
            stints[-1]["laps"] += 1

        prev_comp = comp
        prev_life = life

        # Czyste ukończone okrążenia na aktualnym komplecie (bez PIT)
        if rec["t1"] <= t_now and rec["lap_time"] is not None:
            if rec["pit_in"] is None and rec["pit_out"] is None:
                cur_stint_clean_times.append(rec["lap_time"])

    if stints:
        stints[-1]["current"] = True

    # Filtrowanie anomalii (SC/VSC > 107% najszybszego okrążenia na tym komplecie)
    if cur_stint_clean_times:
        fastest_raw = min(cur_stint_clean_times)
        clean = [t for t in cur_stint_clean_times if t <= fastest_raw * 1.07]
    else:
        clean = []

    best_lap = None
    top3_avg = None
    cur_pace = None
    deg_vs_best = None
    deg_vs_top3 = None

    if len(clean) >= 2:
        sorted_clean = sorted(clean)
        best_lap = sorted_clean[0]
        top3 = sorted_clean[:3]
        top3_avg = sum(top3) / len(top3)

        # Aktualne tempo na tym komplecie: średnia ważona z ostatnich max 3 czystych okrążeń
        recent = clean[-3:]
        weights = list(range(1, len(recent) + 1))
        cur_pace = sum(t * w for t, w in zip(recent, weights)) / sum(weights)

        deg_vs_best = round(cur_pace - best_lap, 3)
        deg_vs_top3 = round(cur_pace - top3_avg, 3)

    return {
        "stints": stints,
        "clean_laps": len(clean),
        "best_lap": fmt_time(best_lap),
        "top3_avg": fmt_time(top3_avg),
        "cur_pace": fmt_time(cur_pace),
        "deg_vs_best": deg_vs_best,
        "deg_vs_top3": deg_vs_top3,
    }


def calc_tyre_stats_live(stints_obj, stint_times):
    """Analiza opon i historii stintów dla trybu LIVE (SignalR)."""
    stints = []
    if isinstance(stints_obj, dict) and stints_obj:
        for k in sorted(stints_obj.keys(), key=lambda x: int(x) if str(x).isdigit() else 0):
            st = stints_obj[k]
            if isinstance(st, dict):
                stints.append({
                    "compound": str(st.get("Compound") or "UNKNOWN"),
                    "laps": int(st.get("TotalLaps") or 0),
                    "current": False,
                })
    elif isinstance(stints_obj, list) and stints_obj:
        for st in stints_obj:
            if isinstance(st, dict):
                stints.append({
                    "compound": str(st.get("Compound") or "UNKNOWN"),
                    "laps": int(st.get("TotalLaps") or 0),
                    "current": False,
                })
    if stints:
        stints[-1]["current"] = True

    if stint_times:
        fastest_raw = min(stint_times)
        clean = [t for t in stint_times if t <= fastest_raw * 1.07]
    else:
        clean = []

    best_lap = top3_avg = cur_pace = deg_vs_best = deg_vs_top3 = None
    if len(clean) >= 2:
        sorted_clean = sorted(clean)
        best_lap = sorted_clean[0]
        top3 = sorted_clean[:3]
        top3_avg = sum(top3) / len(top3)
        recent = clean[-3:]
        weights = list(range(1, len(recent) + 1))
        cur_pace = sum(t * w for t, w in zip(recent, weights)) / sum(weights)
        deg_vs_best = round(cur_pace - best_lap, 3)
        deg_vs_top3 = round(cur_pace - top3_avg, 3)

    return {
        "stints": stints,
        "clean_laps": len(clean),
        "best_lap": fmt_time(best_lap),
        "top3_avg": fmt_time(top3_avg),
        "cur_pace": fmt_time(cur_pace),
        "deg_vs_best": deg_vs_best,
        "deg_vs_top3": deg_vs_top3,
    }


def analyze_practice_stints(laps_list, t_now):
    """Analizuje programy / stinty kierowcy w treningach (FP1-FP3) do chwili t_now.
    Rozpoznaje przejazdy typu Quali Sim (1-3 czyste okr.), Long Run (>=4 czyste okr.) i Out/In.
    """
    runs = []
    prev_comp = None
    prev_life = None

    for rec in laps_list:
        if rec["t0"] > t_now:
            break
        comp = rec["compound"]
        life = rec["tyre_life"]
        is_new_run = (
            not runs
            or rec["pit_out"] is not None
            or comp != prev_comp
            or (prev_life is not None and life < prev_life)
        )
        if is_new_run:
            runs.append({
                "run_num": len(runs) + 1,
                "compound": comp,
                "fresh": bool(rec.get("fresh_tyre", False)),
                "total_laps": 1,
                "timed_laps": [],
                "consec_timed": 0,
            })
        else:
            runs[-1]["total_laps"] += 1

        prev_comp = comp
        prev_life = life

        # Czyste ukończone okrążenia pomiarowe (bez PIT)
        if rec["t1"] <= t_now and rec["lap_time"] is not None:
            if rec["pit_in"] is None and rec["pit_out"] is None:
                runs[-1]["timed_laps"].append((rec["lap"], rec["lap_time"]))
                runs[-1]["consec_timed"] += 1
            else:
                runs[-1]["consec_timed"] = 0

    analyzed = []
    for idx, r in enumerate(runs):
        raw_times = [t for _, t in r["timed_laps"]]
        clean = []
        if raw_times:
            fastest_raw = min(raw_times)
            near_pace = [t for t in raw_times if t <= fastest_raw * 1.15]
            if near_pace:
                med = float(np.median(near_pace))
                clean = [t for t in near_pace if med * 0.96 <= t <= med * 1.05]
            if not clean:
                clean = [fastest_raw]

        best_val = min(raw_times) if raw_times else None
        avg_val = (sum(clean) / len(clean)) if clean else None
        deg_slope = None
        spread = None

        if len(clean) >= 4:
            run_type = "long_run"
            xs = np.arange(len(clean), dtype=float)
            deg_slope = round(float(np.polyfit(xs, np.array(clean, dtype=float), 1)[0]), 3)
            spread = round(float(max(clean) - min(clean)), 3)
        elif raw_times:
            run_type = "short_run"
        else:
            run_type = "install"

        analyzed.append({
            "run_num": r["run_num"],
            "compound": r["compound"],
            "fresh": r["fresh"],
            "total_laps": r["total_laps"],
            "clean_laps": len(clean),
            "run_type": run_type,
            "best_lap": fmt_time(best_val),
            "best_lap_val": round(best_val, 3) if best_val is not None else None,
            "avg_pace": fmt_time(avg_val),
            "avg_pace_val": round(avg_val, 3) if avg_val is not None else None,
            "deg_slope": deg_slope,
            "spread": spread,
            "current": idx == len(runs) - 1,
            "consec_timed": r["consec_timed"],
        })

    return analyzed


def calc_clean_pace(laps_list, max_lap_num):
    """Liczy średnią ważoną z ostatnich 4 czystych okrążeń do wskazanego okrążenia."""
    if not max_lap_num or max_lap_num < 2:
        return None
    clean = []
    for rec in laps_list:
        if rec["lap"] <= max_lap_num and rec["lap_time"] is not None:
            if rec["pit_in"] is None and rec["pit_out"] is None:
                clean.append(rec["lap_time"])
    if len(clean) < 2:
        return None
    recent = clean[-5:]
    fastest = min(recent)
    filtered = [t for t in recent if t <= fastest * 1.07][-4:]
    if not filtered:
        return None
    weights = list(range(1, len(filtered) + 1))
    return sum(t * w for t, w in zip(filtered, weights)) / sum(weights)


def calc_clean_pace_from_values(values):
    """Liczy średnią ważoną z listy czystych czasów okrążeń (tryb LIVE)."""
    if len(values) < 2:
        return None
    recent = values[-5:]
    fastest = min(recent)
    filtered = [t for t in recent if t <= fastest * 1.07][-4:]
    if not filtered:
        return None
    weights = list(range(1, len(filtered) + 1))
    return sum(t * w for t, w in zip(filtered, weights)) / sum(weights)


def detect_pit_loss_by_name(name_str: str):
    low = (name_str or "").lower()
    for key, vals in TRACK_PIT_LOSS.items():
        if key in low:
            return vals
    return 22.5, 14.0


def build_track_svg_from_xy(rx, ry, split_indices=None, split_xy=None):
    """Normalizuje współrzędne FIA X/Y do SVG 320x260 i opcjonalnie wyznacza sektory S1/S2/S3."""
    svg_w, svg_h, pad = 320.0, 260.0, 22.0
    rx = np.asarray(rx, dtype=float)
    ry = np.asarray(ry, dtype=float)
    valid = ~np.isnan(rx) & ~np.isnan(ry) & ((rx != 0) | (ry != 0))
    rx, ry = rx[valid], ry[valid]
    if len(rx) < 10:
        return None

    min_x, max_x = float(rx.min()), float(rx.max())
    min_y, max_y = float(ry.min()), float(ry.max())
    span_x = max(1.0, max_x - min_x)
    span_y = max(1.0, max_y - min_y)
    scale = min((svg_w - 2 * pad) / span_x, (svg_h - 2 * pad) / span_y)
    off_x = (svg_w - span_x * scale) / 2.0
    off_y = (svg_h - span_y * scale) / 2.0

    all_sx = (rx - min_x) * scale + off_x
    all_sy = svg_h - ((ry - min_y) * scale + off_y)

    step = max(1, len(rx) // 140)
    sx = all_sx[::step]
    sy = all_sy[::step]
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(sx, sy))
    pts += f" {sx[0]:.1f},{sy[0]:.1f}"
    start_pos = {"x": round(float(all_sx[0]), 1), "y": round(float(all_sy[0]), 1)}

    idx1 = idx2 = None
    if split_indices is not None:
        i1, i2 = int(split_indices[0]), int(split_indices[1])
        if 0 < i1 < i2 < len(rx) - 1:
            idx1, idx2 = i1, i2
    elif split_xy is not None:
        (x1, y1), (x2, y2) = split_xy
        i1 = int(np.argmin((rx - x1) ** 2 + (ry - y1) ** 2))
        i2 = int(np.argmin((rx - x2) ** 2 + (ry - y2) ** 2))
        if 0 < i1 < i2 < len(rx) - 1:
            idx1, idx2 = i1, i2

    track_sectors = None
    if idx1 is not None and idx2 is not None:
        def _slice_pts(a_xs, a_ys, close_pt=None):
            st = max(1, len(a_xs) // 50)
            xs = a_xs[::st].tolist()
            ys = a_ys[::st].tolist()
            if xs[-1] != float(a_xs[-1]) or ys[-1] != float(a_ys[-1]):
                xs.append(float(a_xs[-1]))
                ys.append(float(a_ys[-1]))
            if close_pt is not None:
                xs.append(close_pt[0])
                ys.append(close_pt[1])
            return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)), xs, ys

        p0 = (float(all_sx[0]), float(all_sy[0]))
        s1_str, s1_xs, s1_ys = _slice_pts(all_sx[: idx1 + 1], all_sy[: idx1 + 1])
        s2_str, s2_xs, s2_ys = _slice_pts(all_sx[idx1 : idx2 + 1], all_sy[idx1 : idx2 + 1])
        s3_str, s3_xs, s3_ys = _slice_pts(all_sx[idx2:], all_sy[idx2:], close_pt=p0)

        cx, cy = float(np.mean(all_sx)), float(np.mean(all_sy))

        def _label_pos(xs, ys):
            mid = len(xs) // 2
            mx, my = float(xs[mid]), float(ys[mid])
            dx, dy = mx - cx, my - cy
            norm = max(1.0, float(np.hypot(dx, dy)))
            lx = min(svg_w - 16.0, max(16.0, mx + (dx / norm) * 13.0))
            ly = min(svg_h - 14.0, max(14.0, my + (dy / norm) * 13.0))
            return round(lx, 1), round(ly, 1)

        l1x, l1y = _label_pos(s1_xs, s1_ys)
        l2x, l2y = _label_pos(s2_xs, s2_ys)
        l3x, l3y = _label_pos(s3_xs, s3_ys)

        track_sectors = {
            "s1": s1_str,
            "s2": s2_str,
            "s3": s3_str,
            "split1": {"x": round(float(all_sx[idx1]), 1), "y": round(float(all_sy[idx1]), 1)},
            "split2": {"x": round(float(all_sx[idx2]), 1), "y": round(float(all_sy[idx2]), 1)},
            "labels": [
                {"name": "S1", "x": l1x, "y": l1y, "color": "#ef4444"},
                {"name": "S2", "x": l2x, "y": l2y, "color": "#38bdf8"},
                {"name": "S3", "x": l3x, "y": l3y, "color": "#facc15"},
            ],
        }

    return {
        "bounds": [min_x, max_x, min_y, max_y],
        "track_path": pts,
        "start_pos": start_pos,
        "track_sectors": track_sectors,
    }


def fetch_multiviewer_circuit(circuit_key, year=2026):
    """Pobiera geometrię toru z API MultiViewer (z lokalnym cache w cache/circuits/)."""
    if not circuit_key:
        return None
    try:
        ckey = int(circuit_key)
    except (ValueError, TypeError):
        return None
    try:
        yr_base = int(year)
    except (ValueError, TypeError):
        yr_base = 2026

    circuits_dir = os.path.join("cache", "circuits")
    os.makedirs(circuits_dir, exist_ok=True)

    for yr in (yr_base, yr_base - 1, yr_base - 2):
        cache_file = os.path.join(circuits_dir, f"{ckey}_{yr}.json")
        if os.path.exists(cache_file):
            try:
                with open(cache_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data.get("x") and data.get("y") and len(data["x"]) >= 20:
                    return data
            except Exception:
                pass

    for yr in (yr_base, yr_base - 1, yr_base - 2):
        url = f"https://api.multiviewer.app/api/v1/circuits/{ckey}/{yr}"
        try:
            resp = requests.get(url, headers={"User-Agent": "f1-pitwall/1.0"}, timeout=8)
            if resp.status_code == 200:
                data = resp.json()
                if isinstance(data, dict) and data.get("x") and data.get("y") and len(data["x"]) >= 20:
                    cache_file = os.path.join(circuits_dir, f"{ckey}_{yr}.json")
                    try:
                        with open(cache_file, "w", encoding="utf-8") as f:
                            json.dump(data, f)
                    except Exception:
                        pass
                    return data
        except Exception:
            continue
    return None


def load_track_from_local_fastf1_cache(meeting_name: str, preferred_year=None):
    """Bez sieci: szuka zapisanej sesji FastF1 w cache/ dla tego GP i wyciąga obrys toru + granice sektorów FIA."""
    if not meeting_name:
        return None
    target_norm = re.sub(r"[^a-z0-9]+", "", meeting_name.lower())
    if not target_norm:
        return None

    sess_name_map = {
        "qualifying": "Q",
        "sprint_qualifying": "SQ",
        "sprint_shootout": "SQ",
        "race": "R",
        "sprint": "S",
        "practice_3": "FP3",
        "practice_2": "FP2",
        "practice_1": "FP1",
    }

    candidates = []
    if not os.path.isdir("cache"):
        return None
    for yr_dir in os.listdir("cache"):
        if not yr_dir.isdigit():
            continue
        yr_path = os.path.join("cache", yr_dir)
        if not os.path.isdir(yr_path):
            continue
        yr_int = int(yr_dir)
        for gp_dir in os.listdir(yr_path):
            gp_path = os.path.join(yr_path, gp_dir)
            if not os.path.isdir(gp_path):
                continue
            gp_clean = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", gp_dir)
            gp_norm = re.sub(r"[^a-z0-9]+", "", gp_clean.lower())
            if target_norm not in gp_norm and gp_norm not in target_norm:
                continue
            for s_dir in os.listdir(gp_path):
                s_path = os.path.join(gp_path, s_dir)
                if not os.path.isdir(s_path):
                    continue
                if not (
                    os.path.exists(os.path.join(s_path, "position_data.ff1pkl"))
                    and os.path.exists(os.path.join(s_path, "_extended_timing_data.ff1pkl"))
                ):
                    continue
                s_clean = re.sub(r"^\d{4}-\d{2}-\d{2}_", "", s_dir).lower()
                s_code = sess_name_map.get(s_clean)
                if not s_code:
                    continue
                yr_score = 1000 if (preferred_year and yr_int == int(preferred_year)) else yr_int
                candidates.append((yr_score, gp_clean.replace("_", " "), yr_int, s_code))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)

    for _, gp_name, yr_int, s_code in candidates[:2]:
        try:
            sess = fastf1.get_session(yr_int, gp_name, s_code)
            sess.load(telemetry=True, weather=False, messages=False)
            laps = sess.laps
            if laps is None or laps.empty:
                continue
            ref_lap = laps.pick_fastest()
            if ref_lap is None or pd.isna(ref_lap.get("Sector1SessionTime")) or pd.isna(ref_lap.get("Sector2SessionTime")):
                valid_l = laps[laps["Sector1SessionTime"].notna() & laps["Sector2SessionTime"].notna() & laps["LapTime"].notna()]
                if not valid_l.empty:
                    ref_lap = valid_l.sort_values("LapTime").iloc[0]
            if ref_lap is None:
                continue
            pos_ref = ref_lap.get_pos_data()
            if pos_ref is None or pos_ref.empty:
                continue
            rx = pos_ref["X"].to_numpy(dtype=float)
            ry = pos_ref["Y"].to_numpy(dtype=float)
            rt = pos_ref["SessionTime"].dt.total_seconds().to_numpy(dtype=float)
            valid = ~np.isnan(rx) & ~np.isnan(ry) & ~np.isnan(rt) & ((rx != 0) | (ry != 0))
            rx, ry, rt = rx[valid], ry[valid], rt[valid]
            if len(rx) < 10:
                continue

            split_xy = None
            s1_ts = ref_lap.get("Sector1SessionTime")
            s2_ts = ref_lap.get("Sector2SessionTime")
            if pd.notna(s1_ts) and pd.notna(s2_ts):
                s1_t = float(s1_ts.total_seconds())
                s2_t = float(s2_ts.total_seconds())
                if rt[0] < s1_t < s2_t < rt[-1]:
                    _, u_idx = np.unique(rt, return_index=True)
                    rt_u, rx_u, ry_u = rt[u_idx], rx[u_idx], ry[u_idx]
                    sp1 = (float(np.interp(s1_t, rt_u, rx_u)), float(np.interp(s1_t, rt_u, ry_u)))
                    sp2 = (float(np.interp(s2_t, rt_u, rx_u)), float(np.interp(s2_t, rt_u, ry_u)))
                    split_xy = (sp1, sp2)

            svg_data = build_track_svg_from_xy(rx, ry, split_xy=split_xy)
            if svg_data:
                svg_data["split_xy"] = split_xy
                return svg_data
        except Exception:
            continue
    return None


def detect_pit_loss(session):
    name = f"{session.event['EventName']} {session.event.get('Location', '')}".lower()
    green, sc = detect_pit_loss_by_name(name)

    try:
        laps = session.laps
        clean_laps = laps[laps["PitInTime"].isna() & laps["PitOutTime"].isna()]["LapTime"].dropna().dt.total_seconds()
        if not clean_laps.empty:
            med_lap = float(clean_laps.median())
            pit_in = laps[laps["PitInTime"].notna()]
            losses = []
            for _, row in pit_in.iterrows():
                drv, l_num = row["Driver"], row["LapNumber"]
                out_row = laps[(laps["Driver"] == drv) & (laps["LapNumber"] == l_num + 1)]
                if not out_row.empty and pd.notna(row["LapTime"]) and pd.notna(out_row.iloc[0]["LapTime"]):
                    loss = (row["LapTime"].total_seconds() + out_row.iloc[0]["LapTime"].total_seconds()) - (2 * med_lap)
                    if 15.0 <= loss <= 35.0:
                        losses.append(loss)
            if len(losses) >= 3:
                green = round(float(np.median(losses)) * 2) / 2
                sc = round((green * 0.62) * 2) / 2
    except Exception:
        pass
    return green, sc


def classify_rc_message(msg: str, flag: str):
    m = (msg or "").upper()
    f = (flag or "").upper()
    if "LAP DELETED" in m or "TRACK LIMITS" in m or "DELETED" in m:
        return "deleted"
    if "RED" in f or "RED FLAG" in m:
        return "red"
    if "SAFETY CAR" in m or "VSC" in m:
        return "sc"
    if "PENALTY" in m or "INVESTIGATION" in m or "NOTED" in m:
        return "penalty"
    if "YELLOW" in f or "YELLOW" in m:
        return "yellow"
    if "GREEN" in f or "CLEAR" in f:
        return "green"
    return "info"


def deep_merge(target, patch):
    """Rekurencyjne scalanie aktualizacji z F1 SignalR (obsługuje listy->słowniki dla Sectors/Stints)."""
    if not isinstance(patch, dict):
        return patch
    if isinstance(target, list):
        target = {str(i): v for i, v in enumerate(target)}
    if not isinstance(target, dict):
        target = {}
    for k, v in patch.items():
        if isinstance(v, dict):
            target[k] = deep_merge(target.get(k, {}), v)
        elif isinstance(v, list):
            if v and all(isinstance(item, dict) for item in v):
                target[k] = {str(i): item for i, item in enumerate(v)}
            else:
                target[k] = v
        else:
            target[k] = v
    return target


# ==============================================================================
# SILNIK LIVE TIMING (OFICJALNY STRUMIEŃ F1 SIGNALR)
# ==============================================================================
class F1LiveClient:
    NEGOTIATE_URL = "https://livetiming.formula1.com/signalr/negotiate"
    WS_BASE_URL = "wss://livetiming.formula1.com/signalr/connect"
    TOPICS = [
        "Heartbeat",
        "ExtrapolatedClock",
        "TimingData",
        "TimingAppData",
        "DriverList",
        "TrackStatus",
        "RaceControlMessages",
        "WeatherData",
        "LapCount",
        "SessionInfo",
        "Position.z",
    ]

    def __init__(self):
        self.task = None
        self.active_clients = 0
        self.reset_state()

    def reset_state(self):
        self.connected = False
        self.status_msg = "Gotowy do połączenia z F1 SignalR"
        self.session_info = {}
        self.clock = "00:00:00"
        self.lap = 0
        self.max_lap = 0
        self.weather = {"air": "-", "track": "-", "rain": False}
        self.track_status = {"label": "GREEN", "kind": "green"}
        self.driver_list = {}
        self.timing_data = {}
        self.timing_app = {}
        self.rc_messages = []
        self.lap_history = {}       # drv_num -> list[(lap_num, lap_time_sec)]
        self.stint_laps = {}        # drv_num -> list[lap_time_sec] dla bieżącego kompletu
        self.stint_count = {}       # drv_num -> liczba stintów (do wykrycia zmiany opon)
        self.last_seen_lap = {}     # drv_num -> str(LastLapTime.Value)
        self.last_best_lap = {}     # drv_num -> str(BestLapTime.Value)
        self.best_lap_sectors = {}  # drv_num -> dict z sektorami z najlepszego okrążenia
        self.raw_positions = {}     # drv_num -> (x, y)
        self.trace_points = []      # lista (x, y) — fallback rysowania toru w locie
        self.bounds = None          # (min_x, max_x, min_y, max_y)
        self.static_track_path = ""
        self.static_start_pos = None
        self.static_track_sectors = None
        self.static_track_source = ""
        self.mv_raw_xy = None       # (rx, ry) z MultiViewer API
        self.mv_mini_sectors = []   # miniSectorsIndexes z MultiViewer API
        self.mv_pit_loss = None     # (green, sc) z MultiViewer API
        self._circuit_load_key = None
        self._circuit_task = None

    def ensure_started(self):
        if self.task is None or self.task.done():
            self.task = asyncio.create_task(self._run_loop())

    def request_reconnect(self):
        if self.task and not self.task.done():
            self.task.cancel()
        if self._circuit_task and not self._circuit_task.done():
            self._circuit_task.cancel()
        self.reset_state()
        self.task = asyncio.create_task(self._run_loop())

    def stop_if_unused(self):
        if self.active_clients <= 0 and self.task and not self.task.done():
            self.task.cancel()
            if self._circuit_task and not self._circuit_task.done():
                self._circuit_task.cancel()
            self.connected = False
            self.status_msg = "Rozłączono (tryb REPLAY)"

    def _negotiate_sync(self):
        conn_data = json.dumps([{"name": "Streaming"}])
        params = {"clientProtocol": "1.5", "connectionData": conn_data}
        headers = {
            "User-Agent": "BestHTTP",
            "Accept-Encoding": "gzip, identity",
        }
        resp = requests.get(self.NEGOTIATE_URL, params=params, headers=headers, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        token = data["ConnectionToken"]
        cookies = resp.headers.get("Set-Cookie", "")
        return token, cookies

    async def _run_loop(self):
        if not HAS_WEBSOCKETS:
            self.connected = False
            self.status_msg = "Brak biblioteki 'websockets' — uruchom w cmd: pip install websockets"
            return

        while True:
            try:
                self.connected = False
                self.status_msg = "Negocjacja połączenia z F1 SignalR..."
                token, cookies = await asyncio.to_thread(self._negotiate_sync)

                conn_data = json.dumps([{"name": "Streaming"}])
                qs = urllib.parse.urlencode({
                    "clientProtocol": "1.5",
                    "transport": "webSockets",
                    "connectionToken": token,
                    "connectionData": conn_data,
                })
                ws_url = f"{self.WS_BASE_URL}?{qs}"
                headers = {
                    "User-Agent": "BestHTTP",
                    "Accept-Encoding": "gzip, identity",
                }
                if cookies:
                    headers["Cookie"] = cookies

                self.status_msg = "Łączenie ze strumieniem F1..."
                try:
                    ws_ctx = websockets.connect(ws_url, additional_headers=headers, ping_interval=20, ping_timeout=20)
                except TypeError:
                    ws_ctx = websockets.connect(ws_url, extra_headers=headers, ping_interval=20, ping_timeout=20)

                async with ws_ctx as ws:
                    self.connected = True
                    self.status_msg = "Połączono z F1 Live Timing — subskrypcja kanałów..."
                    sub_msg = {
                        "H": "Streaming",
                        "M": "Subscribe",
                        "A": [self.TOPICS],
                        "I": 1,
                    }
                    await ws.send(json.dumps(sub_msg))

                    async for raw_msg in ws:
                        if not raw_msg or raw_msg == "{}":
                            continue
                        try:
                            pkt = json.loads(raw_msg)
                        except json.JSONDecodeError:
                            continue

                        # Początkowy zrzut stanu (R)
                        if "R" in pkt and isinstance(pkt["R"], dict):
                            for topic, payload in pkt["R"].items():
                                self._handle_topic(topic, payload)
                            if self.timing_data:
                                self.status_msg = "LIVE • Odbieranie danych F1 w czasie rzeczywistym"
                            else:
                                self.status_msg = "Połączono z F1 SignalR • Brak aktywnej sesji na torze"

                        # Przyrostowe aktualizacje (M)
                        if "M" in pkt and isinstance(pkt["M"], list):
                            for item in pkt["M"]:
                                if item.get("M") == "feed":
                                    args = item.get("A", [])
                                    if len(args) >= 2:
                                        self._handle_topic(args[0], args[1])

            except asyncio.CancelledError:
                self.connected = False
                break
            except Exception as e:
                self.connected = False
                self.status_msg = f"Błąd strumienia F1 ({type(e).__name__}) — ponowne łączenie za 5s..."
                await asyncio.sleep(5)

    def _handle_topic(self, topic: str, payload):
        if payload is None:
            return

        if topic == "SessionInfo" and isinstance(payload, dict):
            self.session_info = deep_merge(self.session_info, payload)
            self._schedule_circuit_load()

        elif topic == "ExtrapolatedClock" and isinstance(payload, dict):
            rem = payload.get("Remaining")
            if rem:
                self.clock = str(rem)

        elif topic == "LapCount" and isinstance(payload, dict):
            if "CurrentLap" in payload:
                self.lap = int(payload["CurrentLap"])
            if "TotalLaps" in payload:
                self.max_lap = int(payload["TotalLaps"])

        elif topic == "WeatherData" and isinstance(payload, dict):
            if "AirTemp" in payload:
                try:
                    self.weather["air"] = round(float(payload["AirTemp"]), 1)
                except ValueError:
                    pass
            if "TrackTemp" in payload:
                try:
                    self.weather["track"] = round(float(payload["TrackTemp"]), 1)
                except ValueError:
                    pass
            if "Rainfall" in payload:
                self.weather["rain"] = str(payload["Rainfall"]) not in ("0", "False", "false", "")

        elif topic == "TrackStatus" and isinstance(payload, dict):
            code = str(payload.get("Status", "1"))
            label, kind = TRACK_STATUS_MAP.get(code, ("GREEN", "green"))
            self.track_status = {"label": label, "kind": kind}

        elif topic == "DriverList" and isinstance(payload, dict):
            self.driver_list = deep_merge(self.driver_list, payload)

        elif topic == "TimingAppData" and isinstance(payload, dict):
            lines = payload.get("Lines")
            if isinstance(lines, dict):
                self.timing_app = deep_merge(self.timing_app, lines)
                for drv_num, app_line in self.timing_app.items():
                    if isinstance(app_line, dict):
                        stints = app_line.get("Stints")
                        cnt = len(stints) if isinstance(stints, (dict, list)) else 0
                        if cnt > self.stint_count.get(drv_num, 0):
                            self.stint_count[drv_num] = cnt
                            self.stint_laps[drv_num] = []

        elif topic == "TimingData" and isinstance(payload, dict):
            lines = payload.get("Lines")
            if isinstance(lines, dict):
                self.timing_data = deep_merge(self.timing_data, lines)
                # Zbieranie czystych czasów okrążeń dla Catch Predictora
                for drv_num, line in self.timing_data.items():
                    if not isinstance(line, dict):
                        continue
                    llt = line.get("LastLapTime", {})
                    val = llt.get("Value") if isinstance(llt, dict) else None
                    if val and val != self.last_seen_lap.get(drv_num):
                        self.last_seen_lap[drv_num] = val
                        if not line.get("InPit") and not line.get("PitOut"):
                            sec = parse_lap_time(val)
                            lap_n = int(line.get("NumberOfLaps") or 0)
                            if sec and sec > 40.0:
                                hist = self.lap_history.setdefault(drv_num, [])
                                hist.append((lap_n, sec))
                                if len(hist) > 15:
                                    del hist[:-15]
                                s_hist = self.stint_laps.setdefault(drv_num, [])
                                s_hist.append(sec)
                    # Zapamiętaj sektory należące do BestLapTime (żeby w Quali/FP nie mieszały się z bieżącym okr.)
                    blt = line.get("BestLapTime", {})
                    b_val = blt.get("Value") if isinstance(blt, dict) else None
                    if b_val and b_val != self.last_best_lap.get(drv_num):
                        self.last_best_lap[drv_num] = b_val
                        secs = line.get("Sectors", {})
                        if isinstance(secs, list):
                            secs = {str(i): v for i, v in enumerate(secs)}
                        if isinstance(secs, dict):
                            s0 = secs.get("0", {}) if isinstance(secs.get("0"), dict) else {}
                            s1 = secs.get("1", {}) if isinstance(secs.get("1"), dict) else {}
                            s2 = secs.get("2", {}) if isinstance(secs.get("2"), dict) else {}
                            if s0.get("Value") and s1.get("Value") and s2.get("Value"):
                                self.best_lap_sectors[drv_num] = {
                                    "s1": s0.get("Value"),
                                    "s1_val": parse_lap_time(s0.get("Value")),
                                    "s1_c": self._live_sector_color(s0),
                                    "s2": s1.get("Value"),
                                    "s2_val": parse_lap_time(s1.get("Value")),
                                    "s2_c": self._live_sector_color(s1),
                                    "s3": s2.get("Value"),
                                    "s3_val": parse_lap_time(s2.get("Value")),
                                    "s3_c": self._live_sector_color(s2),
                                }
                if self.mv_raw_xy is not None and self.mv_mini_sectors and self.static_track_sectors is None:
                    self._try_resolve_mv_sectors_from_timing()

        elif topic == "RaceControlMessages" and isinstance(payload, dict):
            msgs = payload.get("Messages")
            items = []
            if isinstance(msgs, list):
                items = msgs
            elif isinstance(msgs, dict):
                items = list(msgs.values())
            for m in items:
                if not isinstance(m, dict):
                    continue
                text = str(m.get("Message", "")).strip()
                if not text:
                    continue
                flag = str(m.get("Flag", ""))
                lap_v = m.get("Lap")
                try:
                    lap_v = int(lap_v) if lap_v is not None else None
                except (ValueError, TypeError):
                    lap_v = None
                entry = {"lap": lap_v, "msg": text, "kind": classify_rc_message(text, flag)}
                if not self.rc_messages or self.rc_messages[0]["msg"] != text:
                    self.rc_messages.insert(0, entry)
                    if len(self.rc_messages) > 20:
                        self.rc_messages = self.rc_messages[:20]

        elif topic == "Position.z" and isinstance(payload, str):
            try:
                raw_bytes = zlib.decompress(base64.b64decode(payload), -zlib.MAX_WBITS)
                pos_json = json.loads(raw_bytes.decode("utf-8"))
                pos_list = pos_json.get("Position", [])
                if pos_list:
                    entries = pos_list[-1].get("Entries", {})
                    for drv_num, coords in entries.items():
                        x = coords.get("X")
                        y = coords.get("Y")
                        if x is not None and y is not None and (x != 0 or y != 0):
                            fx, fy = float(x), float(y)
                            self.raw_positions[str(drv_num)] = (fx, fy)
                            if not self.static_track_path:
                                self._update_bounds(fx, fy)
                    # Fallback: zapisujemy ślad lidera tylko gdy brak statycznej geometrii toru
                    if not self.static_track_path and self.timing_data:
                        leader_num = min(
                            self.timing_data.keys(),
                            key=lambda k: int(self.timing_data[k].get("Position") or 99),
                        )
                        if leader_num in self.raw_positions:
                            pt = self.raw_positions[leader_num]
                            if not self.trace_points or (
                                (pt[0] - self.trace_points[-1][0]) ** 2
                                + (pt[1] - self.trace_points[-1][1]) ** 2
                            ) > 15000:
                                self.trace_points.append(pt)
                                if len(self.trace_points) > 260:
                                    self.trace_points.pop(0)
            except Exception:
                pass

    def _schedule_circuit_load(self):
        meeting = self.session_info.get("Meeting", {}) if isinstance(self.session_info, dict) else {}
        circuit = meeting.get("Circuit", {}) if isinstance(meeting, dict) else {}
        circuit_key = circuit.get("Key") if isinstance(circuit, dict) else None
        meeting_name = meeting.get("Name") or ""
        start_date = str(self.session_info.get("StartDate") or meeting.get("StartDate") or "")
        m_yr = re.match(r"^(\d{4})", start_date)
        year = int(m_yr.group(1)) if m_yr else 2026

        if not circuit_key and not meeting_name:
            return
        load_key = (circuit_key, meeting_name, year)
        if load_key == self._circuit_load_key:
            return
        self._circuit_load_key = load_key

        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        if self._circuit_task and not self._circuit_task.done():
            self._circuit_task.cancel()
        self._circuit_task = loop.create_task(self._load_static_circuit(circuit_key, meeting_name, year))

    def _get_timing_sector_segment_counts(self):
        """Odczytuje z TimingData liczbę mini-sektorów w S1 i S2 (np. 8 i 7)."""
        for line in self.timing_data.values():
            if not isinstance(line, dict):
                continue
            sectors = line.get("Sectors")
            if isinstance(sectors, list):
                sectors = {str(i): v for i, v in enumerate(sectors)}
            if not isinstance(sectors, dict):
                continue
            s1 = sectors.get("0")
            s2 = sectors.get("1")
            if not (isinstance(s1, dict) and isinstance(s2, dict)):
                continue
            seg1 = s1.get("Segments")
            seg2 = s2.get("Segments")
            n1 = len(seg1) if isinstance(seg1, (list, dict)) else 0
            n2 = len(seg2) if isinstance(seg2, (list, dict)) else 0
            if n1 > 0 and n2 > 0:
                return n1, n2
        return None

    def _try_resolve_mv_sectors_from_timing(self):
        if self.mv_raw_xy is None or not self.mv_mini_sectors:
            return False
        counts = self._get_timing_sector_segment_counts()
        if not counts:
            return False
        n1, n2 = counts
        if n1 <= 0 or n2 <= 0 or (n1 + n2) >= len(self.mv_mini_sectors):
            return False
        idx1 = int(self.mv_mini_sectors[n1 - 1])
        idx2 = int(self.mv_mini_sectors[n1 + n2 - 1])
        rx, ry = self.mv_raw_xy
        svg = build_track_svg_from_xy(rx, ry, split_indices=(idx1, idx2))
        if svg and svg.get("track_sectors"):
            self.bounds = svg["bounds"]
            self.static_track_path = svg["track_path"]
            self.static_start_pos = svg["start_pos"]
            self.static_track_sectors = svg["track_sectors"]
            return True
        return False

    async def _load_static_circuit(self, circuit_key, meeting_name, year):
        """Ładuje gotową mapę toru LIVE: 1) MultiViewer API (+cache dyskowy), 2) lokalny cache FastF1."""
        try:
            mv = await asyncio.to_thread(fetch_multiviewer_circuit, circuit_key, year) if circuit_key else None
            if mv:
                rx = np.asarray(mv["x"], dtype=float)
                ry = np.asarray(mv["y"], dtype=float)
                self.mv_raw_xy = (rx, ry)
                self.mv_mini_sectors = [int(i) for i in (mv.get("miniSectorsIndexes") or [])]

                pl = mv.get("pitLoss")
                if isinstance(pl, dict):
                    try:
                        p_norm = round(float(pl["normal"]) * 2) / 2
                        p_sc = round(float(pl.get("sc") or p_norm * 0.62) * 2) / 2
                        if 12.0 <= p_norm <= 38.0:
                            self.mv_pit_loss = (p_norm, p_sc)
                    except (ValueError, TypeError, KeyError):
                        pass

                svg = build_track_svg_from_xy(rx, ry)
                if svg:
                    self.bounds = svg["bounds"]
                    self.static_track_path = svg["track_path"]
                    self.static_start_pos = svg["start_pos"]
                    self.static_track_source = "multiviewer"
                    self._try_resolve_mv_sectors_from_timing()
                    print(f"[LIVE] Mapa toru załadowana z MultiViewer (circuitKey={circuit_key}, sektory={'TAK' if self.static_track_sectors else 'oczekiwanie'})")

            # Fallback / uzupełnienie granic sektorów FIA z lokalnego cache FastF1 (bez pobierania z sieci)
            if (not self.static_track_path or self.static_track_sectors is None) and meeting_name:
                cached = await asyncio.to_thread(load_track_from_local_fastf1_cache, meeting_name, year)
                if cached:
                    if not self.static_track_path:
                        self.bounds = cached["bounds"]
                        self.static_track_path = cached["track_path"]
                        self.static_start_pos = cached["start_pos"]
                        self.static_track_sectors = cached["track_sectors"]
                        self.static_track_source = "fastf1_cache"
                        print(f"[LIVE] Mapa toru załadowana z lokalnego cache FastF1 ({meeting_name})")
                    elif self.static_track_sectors is None and cached.get("split_xy") and self.mv_raw_xy is not None:
                        rx, ry = self.mv_raw_xy
                        svg = build_track_svg_from_xy(rx, ry, split_xy=cached["split_xy"])
                        if svg and svg.get("track_sectors"):
                            self.static_track_sectors = svg["track_sectors"]
                            print(f"[LIVE] Granice sektorów S1/S2/S3 uzupełnione z lokalnego cache FastF1 ({meeting_name})")
        except asyncio.CancelledError:
            pass
        except Exception as e:
            print(f"[LIVE] Uwaga: błąd ładowania statycznej mapy toru ({e})")

    def _update_bounds(self, x: float, y: float):
        if self.bounds is None:
            self.bounds = [x, x, y, y]
        else:
            if x < self.bounds[0]:
                self.bounds[0] = x
            if x > self.bounds[1]:
                self.bounds[1] = x
            if y < self.bounds[2]:
                self.bounds[2] = y
            if y > self.bounds[3]:
                self.bounds[3] = y

    def _project_xy(self, x: float, y: float):
        if not self.bounds:
            return None, None
        svg_w, svg_h, pad = 320.0, 260.0, 22.0
        min_x, max_x, min_y, max_y = self.bounds
        span_x = max(100.0, max_x - min_x)
        span_y = max(100.0, max_y - min_y)
        scale = min((svg_w - 2 * pad) / span_x, (svg_h - 2 * pad) / span_y)
        off_x = (svg_w - span_x * scale) / 2.0
        off_y = (svg_h - span_y * scale) / 2.0
        sx = (x - min_x) * scale + off_x
        sy = svg_h - ((y - min_y) * scale + off_y)
        return round(sx, 1), round(sy, 1)

    def _live_sector_color(self, sec_obj):
        if not isinstance(sec_obj, dict) or not sec_obj.get("Value"):
            return "none"
        if sec_obj.get("OverallFastest"):
            return "purple"
        if sec_obj.get("PersonalFastest"):
            return "green"
        return "yellow"

    def build_live_frame(self):
        meeting = self.session_info.get("Meeting", {}) if isinstance(self.session_info, dict) else {}
        s_name = meeting.get("Name") or "F1 LIVE TIMING"
        s_type = self.session_info.get("Name") or ""
        full_name = f"{s_name} • {s_type}".strip(" •") if s_type else s_name
        pit_green, pit_sc = self.mv_pit_loss or detect_pit_loss_by_name(f"{s_name} {meeting.get('Location', '')}")

        low_name = full_name.lower()
        is_quali_live = "quali" in low_name or "shootout" in low_name
        is_practice_live = (not is_quali_live) and (
            "practice" in low_name or bool(re.search(r"\bfp[123]\b", low_name))
        )
        practice_label = ""
        if is_practice_live:
            m_fp = re.search(r"(?:practice\s*|fp)([123])", low_name)
            practice_label = f"FP{m_fp.group(1)}" if m_fp else "FP"

        # Składamy listę kierowców posortowaną po pozycji
        entries = []
        for drv_num, line in self.timing_data.items():
            if not isinstance(line, dict):
                continue
            try:
                pos = int(line.get("Position") or 99)
            except (ValueError, TypeError):
                pos = 99
            entries.append((pos, str(drv_num), line))
        entries.sort(key=lambda x: x[0])

        rows = []
        live_attempts_live = []
        live_long_runs = []
        live_sb_s1 = live_sb_s2 = live_sb_s3 = None
        for idx, (pos, drv_num, line) in enumerate(entries):
            d_info = self.driver_list.get(drv_num, {})
            abbr = d_info.get("Tla") or drv_num
            raw_col = d_info.get("TeamColour") or "525252"
            color = f"#{raw_col}" if not str(raw_col).startswith("#") else raw_col

            retired = bool(line.get("Retired") or line.get("Stopped"))
            in_pit = bool(line.get("InPit"))
            pit_out = bool(line.get("PitOut"))
            laps_done = int(line.get("NumberOfLaps") or 0)

            sectors = line.get("Sectors", {})
            if isinstance(sectors, list):
                sectors = {str(i): v for i, v in enumerate(sectors)}
            s1_obj = sectors.get("0", {}) if isinstance(sectors, dict) else {}
            s2_obj = sectors.get("1", {}) if isinstance(sectors, dict) else {}
            s3_obj = sectors.get("2", {}) if isinstance(sectors, dict) else {}
            s1_val = parse_lap_time(s1_obj.get("Value")) if isinstance(s1_obj, dict) else None
            s2_val = parse_lap_time(s2_obj.get("Value")) if isinstance(s2_obj, dict) else None
            s3_val = parse_lap_time(s3_obj.get("Value")) if isinstance(s3_obj, dict) else None
            if s1_val is not None and (live_sb_s1 is None or s1_val < live_sb_s1):
                live_sb_s1 = s1_val
            if s2_val is not None and (live_sb_s2 is None or s2_val < live_sb_s2):
                live_sb_s2 = s2_val
            if s3_val is not None and (live_sb_s3 is None or s3_val < live_sb_s3):
                live_sb_s3 = s3_val

            llt_obj = line.get("LastLapTime", {})
            blt_obj = line.get("BestLapTime", {})
            if is_practice_live and isinstance(blt_obj, dict) and blt_obj.get("Value"):
                lap_str = blt_obj.get("Value")
                lap_c_obj = blt_obj
            else:
                lap_str = llt_obj.get("Value") if isinstance(llt_obj, dict) and llt_obj.get("Value") else "-"
                lap_c_obj = llt_obj
            lap_val = parse_lap_time(lap_str)

            # Opona z TimingAppData
            app_line = self.timing_app.get(drv_num, {})
            stints = app_line.get("Stints", {}) if isinstance(app_line, dict) else {}
            compound = "UNKNOWN"
            tyre_age = 0
            fresh_tyre = False
            if isinstance(stints, dict) and stints:
                last_key = sorted(stints.keys(), key=lambda x: int(x) if str(x).isdigit() else 0)[-1]
                st = stints[last_key]
                if isinstance(st, dict):
                    compound = str(st.get("Compound") or "UNKNOWN")
                    tyre_age = int(st.get("TotalLaps") or 0)
                    fresh_tyre = str(st.get("New", "")).lower() == "true" or tyre_age <= 1
            elif isinstance(stints, list) and stints:
                st = stints[-1]
                if isinstance(st, dict):
                    compound = str(st.get("Compound") or "UNKNOWN")
                    tyre_age = int(st.get("TotalLaps") or 0)
                    fresh_tyre = str(st.get("New", "")).lower() == "true" or tyre_age <= 1

            if is_practice_live:
                raw_diff = line.get("TimeDiffToFastest") or line.get("GapToLeader") or ""
                parsed_diff = parse_gap_sec(raw_diff)
                if pos == 1 and lap_val is not None:
                    int_str = "P1"
                    int_val = 0.0
                elif lap_val is None:
                    int_str = "BRAK"
                    int_val = 999.0
                elif parsed_diff is not None:
                    int_val = round(parsed_diff, 3)
                    int_str = f"+{int_val:.3f}s"
                else:
                    int_val = 999.0
                    int_str = str(raw_diff) if raw_diff else "-"
                gap_str = f"{laps_done} okr."
                gap_val = float(laps_done)
            elif pos == 1:
                int_str = "LEADER"
                int_val = 999.0
                gap_str = "LEADER"
                gap_val = 0.0
            elif retired:
                int_str = "OUT"
                int_val = 999.0
                gap_str = "OUT"
                gap_val = 9999.0
            else:
                iv_obj = line.get("IntervalToPositionAhead", {})
                raw_int = iv_obj.get("Value") if isinstance(iv_obj, dict) else ""
                parsed_int = parse_gap_sec(raw_int)
                int_val = round(parsed_int, 3) if parsed_int is not None else 999.0
                int_str = f"+{int_val:.3f}s" if parsed_int is not None else (str(raw_int) if raw_int else "-")

                raw_gap = line.get("GapToLeader", "")
                parsed_gap = parse_gap_sec(raw_gap)
                gap_val = round(parsed_gap, 3) if parsed_gap is not None else 9999.0
                gap_str = f"+{gap_val:.3f}s" if parsed_gap is not None else (str(raw_gap) if raw_gap else "-")

            # Synchronizacja tempa z bolidem przed nami dla Catch Predictora
            pace_self = pace_ahead = None
            if idx > 0:
                _, ahead_num, _ = entries[idx - 1]
                h_self = [t for _, t in self.lap_history.get(drv_num, [])]
                h_ahead = [t for _, t in self.lap_history.get(ahead_num, [])]
                p_self = calc_clean_pace_from_values(h_self)
                p_ahead = calc_clean_pace_from_values(h_ahead)
                if p_self and p_ahead:
                    pace_self = round(p_self, 3)
                    pace_ahead = round(p_ahead, 3)

            stint_times_live = self.stint_laps.get(drv_num, [])
            p_status = None
            practice_runs_live = []
            if is_practice_live:
                if in_pit:
                    p_status = "PIT"
                elif pit_out:
                    p_status = "OUT LAP"
                elif len(stint_times_live) >= 4:
                    p_status = "LONG RUN"
                else:
                    p_status = "FLY"

                t_stats = calc_tyre_stats_live(stints, stint_times_live)
                for s_idx, st_item in enumerate(t_stats["stints"]):
                    is_cur = st_item["current"]
                    c_laps = len(stint_times_live) if is_cur else 0
                    avg_v = None
                    deg_v = None
                    best_v = None
                    if is_cur and stint_times_live:
                        f_raw = min(stint_times_live)
                        near = [t for t in stint_times_live if t <= f_raw * 1.15]
                        med_l = float(np.median(near)) if near else f_raw
                        clean_l = [t for t in near if med_l * 0.96 <= t <= med_l * 1.05] or [f_raw]
                        c_laps = len(clean_l)
                        best_v = min(stint_times_live)
                        avg_v = sum(clean_l) / len(clean_l)
                        if len(clean_l) >= 4:
                            deg_v = round(float(np.polyfit(np.arange(len(clean_l), dtype=float), np.array(clean_l, dtype=float), 1)[0]), 3)
                            live_long_runs.append({
                                "driver": abbr,
                                "color": color,
                                "run_num": s_idx + 1,
                                "compound": st_item["compound"],
                                "clean_laps": len(clean_l),
                                "total_laps": st_item["laps"],
                                "avg_pace": fmt_time(avg_v),
                                "avg_pace_val": round(avg_v, 3),
                                "best_lap": fmt_time(best_v),
                                "deg_slope": deg_v,
                                "spread": round(float(max(clean_l) - min(clean_l)), 3),
                                "active": not in_pit,
                            })
                    r_type = "long_run" if c_laps >= 4 else ("short_run" if c_laps >= 1 or st_item["laps"] >= 2 else "install")
                    practice_runs_live.append({
                        "run_num": s_idx + 1,
                        "compound": st_item["compound"],
                        "fresh": fresh_tyre if is_cur else False,
                        "total_laps": st_item["laps"],
                        "clean_laps": c_laps,
                        "run_type": r_type,
                        "best_lap": fmt_time(best_v),
                        "best_lap_val": round(best_v, 3) if best_v is not None else None,
                        "avg_pace": fmt_time(avg_v),
                        "avg_pace_val": round(avg_v, 3) if avg_v is not None else None,
                        "deg_slope": deg_v,
                        "spread": None,
                        "current": is_cur,
                    })

            mx = my = None
            if drv_num in self.raw_positions and not retired and (not is_practice_live or not in_pit):
                mx, my = self._project_xy(*self.raw_positions[drv_num])

            # W treningach/kwalifikacjach główna tabela pokazuje sektory z Best Lap, a bieżący przejazd trafia do live_attempts
            bsec = self.best_lap_sectors.get(drv_num) if (is_practice_live or is_quali_live) else None
            disp_s1 = bsec["s1"] if bsec else (s1_obj.get("Value") or "-")
            disp_s1_val = bsec["s1_val"] if bsec else s1_val
            disp_s1_c = bsec["s1_c"] if bsec else self._live_sector_color(s1_obj)
            disp_s2 = bsec["s2"] if bsec else (s2_obj.get("Value") or "-")
            disp_s2_val = bsec["s2_val"] if bsec else s2_val
            disp_s2_c = bsec["s2_c"] if bsec else self._live_sector_color(s2_obj)
            disp_s3 = bsec["s3"] if bsec else (s3_obj.get("Value") or "-")
            disp_s3_val = bsec["s3_val"] if bsec else s3_val
            disp_s3_c = bsec["s3_c"] if bsec else self._live_sector_color(s3_obj)

            if (is_practice_live or is_quali_live) and not retired and not in_pit and not pit_out:
                cur_s1_str = s1_obj.get("Value") or "···"
                cur_s2_str = s2_obj.get("Value") or ("···" if s1_obj.get("Value") else "-")
                cur_s3_str = s3_obj.get("Value") or ("···" if s2_obj.get("Value") else "-")
                st_live = p_status or "FLY"
                live_attempts_live.append({
                    "driver": abbr,
                    "color": color,
                    "status": st_live,
                    "stage": "FIN" if s3_obj.get("Value") else ("S3" if s2_obj.get("Value") else ("S2" if s1_obj.get("Value") else "S1")),
                    "s1": cur_s1_str,
                    "s1_c": self._live_sector_color(s1_obj) if s1_obj.get("Value") else "none",
                    "s2": cur_s2_str,
                    "s2_c": self._live_sector_color(s2_obj) if s2_obj.get("Value") else "none",
                    "s3": cur_s3_str,
                    "s3_c": self._live_sector_color(s3_obj) if s3_obj.get("Value") else "none",
                    "live_time": (llt_obj.get("Value") if isinstance(llt_obj, dict) and llt_obj.get("Value") else "-"),
                    "lap_c": self._live_sector_color(llt_obj),
                })

            rows.append({
                "pos": pos,
                "driver": abbr,
                "color": color,
                "p_status": p_status,
                "laps_done": laps_done,
                "int": int_str,
                "int_val": int_val,
                "gap": gap_str,
                "gap_val": gap_val,
                "lap": lap_str,
                "lap_val": round(lap_val, 3) if lap_val is not None else None,
                "lap_c": self._live_sector_color(lap_c_obj),
                "pace_self": pace_self,
                "pace_ahead": pace_ahead,
                "s1": disp_s1,
                "s1_val": round(disp_s1_val, 3) if disp_s1_val is not None else None,
                "s1_c": disp_s1_c,
                "s2": disp_s2,
                "s2_val": round(disp_s2_val, 3) if disp_s2_val is not None else None,
                "s2_c": disp_s2_c,
                "s3": disp_s3,
                "s3_val": round(disp_s3_val, 3) if disp_s3_val is not None else None,
                "s3_c": disp_s3_c,
                "ideal_lap": "-",
                "ideal_lap_val": None,
                "potential_gain": None,
                "tire": compound,
                "tire_age": tyre_age,
                "fresh_tyre": fresh_tyre,
                "best_tire": compound,
                "tyre_stats": calc_tyre_stats_live(stints, stint_times_live),
                "practice_runs": practice_runs_live,
                "in_pit": in_pit,
                "retired": retired,
                "x": mx,
                "y": my,
            })

        if self.static_track_path:
            track_pts = self.static_track_path
            start_pos_live = self.static_start_pos
            track_sectors_live = self.static_track_sectors
        else:
            track_pts = ""
            start_pos_live = None
            track_sectors_live = None
            if len(self.trace_points) >= 5 and self.bounds:
                proj = [self._project_xy(px, py) for px, py in self.trace_points]
                track_pts = " ".join(f"{x},{y}" for x, y in proj if x is not None)

        practice_info_live = None
        if is_practice_live:
            live_long_runs.sort(key=lambda r: r["avg_pace_val"])
            p1_row = rows[0] if rows and rows[0]["lap_val"] is not None else None
            teor_l = (live_sb_s1 + live_sb_s2 + live_sb_s3) if (live_sb_s1 and live_sb_s2 and live_sb_s3) else None
            practice_info_live = {
                "label": practice_label,
                "leader": p1_row["driver"] if p1_row else "-",
                "leader_time": p1_row["lap"] if p1_row else "-",
                "leader_tire": p1_row["tire"] if p1_row else "UNKNOWN",
                "teor_best": fmt_time(teor_l),
                "on_track": sum(1 for r in rows if r["p_status"] != "PIT"),
                "total_drivers": len(rows),
                "traffic": {
                    "flying": sum(1 for r in rows if r["p_status"] == "FLY"),
                    "long_run": sum(1 for r in rows if r["p_status"] == "LONG RUN"),
                    "out_in": sum(1 for r in rows if r["p_status"] in ("OUT LAP", "IN LAP")),
                    "pit": sum(1 for r in rows if r["p_status"] == "PIT"),
                },
                "long_runs": live_long_runs,
            }

        return {
            "mode": "live",
            "is_quali": is_quali_live,
            "is_practice": is_practice_live,
            "practice_info": practice_info_live,
            "live_connected": self.connected,
            "live_status": self.status_msg,
            "session": full_name,
            "race_clock": self.clock,
            "t_now": 0.0,
            "t_start": 0.0,
            "t_end": 100.0,
            "lap": self.lap,
            "max_lap": self.max_lap,
            "weather": self.weather,
            "pit_loss_green": pit_green,
            "pit_loss_sc": pit_sc,
            "track_path": track_pts,
            "track_sectors": track_sectors_live,
            "start_pos": start_pos_live,
            "track_status": self.track_status,
            "rc_messages": self.rc_messages[:15],
            "live_attempts": live_attempts_live,
            "drivers": rows,
        }


live_client = F1LiveClient()


# ==============================================================================
# SILNIK REPLAY (FASTF1)
# ==============================================================================
def load_race(year: int = 2026, gp: str = "Qatar", session_type: str = "R"):
    print(f"Pobieranie danych + telemetrii + Race Control ({year} {gp} [{session_type}])...")
    session = fastf1.get_session(year, gp, session_type)
    session.load(telemetry=True, weather=True, messages=True)

    laps = session.laps
    if laps is None or laps.empty:
        raise ValueError("Brak danych okrążeń dla wybranej sesji.")

    s_type_up = str(session_type).upper()
    is_quali = s_type_up in ("Q", "SQ")
    is_practice = s_type_up in ("FP1", "FP2", "FP3")
    quali_segments = []
    if is_quali:
        prefix = "SQ" if s_type_up == "SQ" else "Q"
        total_q_drivers = int(laps["Driver"].dropna().nunique())
        q1_cutoff = 16 if (int(year) >= 2026 or total_q_drivers >= 21) else 15
        cutoffs = [q1_cutoff, 10, 1]

        # 1. Dokładne okna czasowe i pauzy (Red Flag) z oficjalnego SessionStatus FIA
        ss_segs = []
        try:
            ss = session.session_status
            if ss is not None and not ss.empty:
                cur_intervals = []
                active_start = None
                for _, srow in ss.iterrows():
                    if pd.isna(srow["Time"]):
                        continue
                    t_s = float(srow["Time"].total_seconds())
                    st_s = str(srow["Status"])
                    if st_s == "Started":
                        active_start = t_s
                    elif st_s == "Aborted":
                        if active_start is not None and t_s > active_start:
                            cur_intervals.append((active_start, t_s))
                        active_start = None
                    elif st_s == "Finished":
                        if active_start is not None and t_s > active_start:
                            cur_intervals.append((active_start, t_s))
                        active_start = None
                        if cur_intervals:
                            ss_segs.append({
                                "t_start": cur_intervals[0][0],
                                "t_end": cur_intervals[-1][1],
                                "intervals": cur_intervals,
                            })
                            cur_intervals = []
                if active_start is not None:
                    last_t = float(laps["Time"].dropna().max().total_seconds())
                    if last_t > active_start:
                        cur_intervals.append((active_start, last_t))
                if cur_intervals:
                    ss_segs.append({
                        "t_start": cur_intervals[0][0],
                        "t_end": cur_intervals[-1][1],
                        "intervals": cur_intervals,
                    })
        except Exception as e:
            print(f"Uwaga: nie udało się odczytać session_status ({e})")

        # 2. Lista kierowców w każdym segmencie z split_qualifying_sessions()
        part_drivers = []
        part_fallback_bounds = []
        try:
            parts = laps.split_qualifying_sessions()
            for seg_df in parts:
                if seg_df is not None and not seg_df.empty:
                    part_drivers.append(sorted(seg_df["Driver"].dropna().unique().tolist()))
                    # Bezpieczny start segmentu bez LapStartTime z poprzedniego segmentu (out-lap z garażu)
                    eff_starts = seg_df["PitOutTime"].combine_first(seg_df["LapStartTime"]).dropna()
                    s_ends = seg_df["Time"].dropna()
                    if not eff_starts.empty and not s_ends.empty:
                        part_fallback_bounds.append((
                            float(eff_starts.min().total_seconds()),
                            float(s_ends.max().total_seconds()),
                        ))
                    else:
                        part_fallback_bounds.append(None)
        except Exception as e:
            print(f"Uwaga: nie udało się podzielić Q1/Q2/Q3 ({e})")

        if ss_segs:
            for idx_p, s_info in enumerate(ss_segs[:3]):
                if idx_p < len(part_drivers):
                    seg_drivers = part_drivers[idx_p]
                else:
                    next_t = ss_segs[idx_p + 1]["t_start"] if (idx_p + 1) < len(ss_segs) else float("inf")
                    eff_t0_col = laps["PitOutTime"].combine_first(laps["LapStartTime"]).dt.total_seconds()
                    seg_mask = (eff_t0_col >= s_info["t_start"] - 5.0) & (eff_t0_col < next_t - 5.0)
                    seg_drivers = sorted(laps.loc[seg_mask, "Driver"].dropna().unique().tolist())
                quali_segments.append({
                    "name": f"{prefix}{idx_p + 1}",
                    "t_start": s_info["t_start"],
                    "t_end": s_info["t_end"],
                    "intervals": s_info["intervals"],
                    "cutoff": cutoffs[idx_p] if idx_p < len(cutoffs) else 1,
                    "drivers": seg_drivers,
                })
        else:
            for idx_p, bnd in enumerate(part_fallback_bounds[:3]):
                if bnd is not None:
                    quali_segments.append({
                        "name": f"{prefix}{idx_p + 1}",
                        "t_start": bnd[0],
                        "t_end": bnd[1],
                        "intervals": [(bnd[0], bnd[1])],
                        "cutoff": cutoffs[idx_p] if idx_p < len(cutoffs) else 1,
                        "drivers": part_drivers[idx_p],
                    })

    new_data = {
        "session_name": f"{session.event['EventName']} {session.event.year} • {session.name}",
        "pit_loss_green": 22.5,
        "pit_loss_sc": 14.0,
        "max_lap": int(laps["LapNumber"].max()) if pd.notna(laps["LapNumber"].max()) else 1,
        "t_start": 0.0,
        "t_end": 100.0,
        "weather": None,
        "track_status": [],
        "rc_messages": [],
        "track_path": "",
        "track_sectors": None,
        "track_loop": None,
        "start_pos": None,
        "drivers": {},
        "is_quali": is_quali,
        "is_practice": is_practice,
        "practice_label": s_type_up if is_practice else "",
        "quali_segments": quali_segments,
        "selection": {
            "year": int(year),
            "gp": str(session.event["EventName"]),
            "session_type": str(session_type),
        },
    }
    new_data["pit_loss_green"], new_data["pit_loss_sc"] = detect_pit_loss(session)

    valid_starts = laps["LapStartTime"].dropna()
    valid_ends = laps["Time"].dropna()
    if valid_starts.empty or valid_ends.empty:
        raise ValueError("Brak znaczników czasu okrążeń w tej sesji.")
    new_data["t_start"] = float(valid_starts.min().total_seconds())
    new_data["t_end"] = float(valid_ends.max().total_seconds())
    if is_quali:
        if new_data["quali_segments"]:
            new_data["t_start"] = new_data["quali_segments"][0]["t_start"]
        else:
            q1_cut = 16 if (int(year) >= 2026 or int(laps["Driver"].dropna().nunique()) >= 21) else 15
            new_data["quali_segments"].append({
                "name": "Q1",
                "t_start": new_data["t_start"],
                "t_end": new_data["t_end"],
                "intervals": [(new_data["t_start"], new_data["t_end"])],
                "cutoff": q1_cut,
                "drivers": sorted(laps["Driver"].dropna().unique().tolist()),
            })

    try:
        wd = session.weather_data
        if wd is not None and not wd.empty:
            w = wd.copy()
            w["t_sec"] = w["Time"].dt.total_seconds()
            new_data["weather"] = w
    except Exception:
        pass

    # --- STATUS TORU (Track Status) ---
    ts_list = []
    try:
        ts_df = session.track_status
        if ts_df is not None and not ts_df.empty:
            for _, row in ts_df.iterrows():
                if pd.notna(row["Time"]):
                    t_sec = float(row["Time"].total_seconds())
                    code = str(row["Status"])
                    label, kind = TRACK_STATUS_MAP.get(code, ("GREEN", "green"))
                    ts_list.append({"t": t_sec, "label": label, "kind": kind})
            ts_list.sort(key=lambda x: x["t"])
    except Exception:
        pass
    new_data["track_status"] = ts_list

    # --- KOMUNIKATY SĘDZIÓW (Race Control) ---
    rc_list = []
    try:
        rcm = session.race_control_messages
        t0_date = getattr(session, "t0_date", None)
        if rcm is not None and not rcm.empty and t0_date is not None:
            t0_naive = pd.Timestamp(t0_date).tz_localize(None)
            rc_times = pd.to_datetime(rcm["Time"]).dt.tz_localize(None)
            for (_, row), rt in zip(rcm.iterrows(), rc_times):
                if pd.isna(rt):
                    continue
                t_sec = float((rt - t0_naive).total_seconds())
                msg_text = str(row.get("Message", "")).strip()
                if not msg_text:
                    continue
                flag = str(row.get("Flag", "")) if pd.notna(row.get("Flag")) else ""
                lap_val = int(row["Lap"]) if "Lap" in row and pd.notna(row["Lap"]) else None
                rc_list.append({
                    "t": t_sec,
                    "lap": lap_val,
                    "msg": msg_text,
                    "kind": classify_rc_message(msg_text, flag),
                })
            rc_list.sort(key=lambda x: x["t"])
    except Exception as e:
        print(f"Uwaga: nie udało się wczytać Race Control ({e})")
    new_data["rc_messages"] = rc_list

    # --- MAPA TORU (normalizacja X/Y do SVG 320x260) + SEKTORY FIA ---
    svg_w, svg_h, pad = 320.0, 260.0, 22.0
    map_transform = None
    try:
        ref_lap = laps.pick_fastest()
        if ref_lap is None or pd.isna(ref_lap.get("Sector1SessionTime")) or pd.isna(ref_lap.get("Sector2SessionTime")):
            valid_sec_laps = laps[laps["Sector1SessionTime"].notna() & laps["Sector2SessionTime"].notna() & laps["LapTime"].notna()]
            if not valid_sec_laps.empty:
                ref_lap = valid_sec_laps.sort_values("LapTime").iloc[0]
        pos_ref = ref_lap.get_pos_data() if ref_lap is not None else None
        if pos_ref is not None and not pos_ref.empty:
            rx_all = pos_ref["X"].to_numpy(dtype=float)
            ry_all = pos_ref["Y"].to_numpy(dtype=float)
            rt_all = pos_ref["SessionTime"].dt.total_seconds().to_numpy(dtype=float)
            valid = ~np.isnan(rx_all) & ~np.isnan(ry_all) & ~np.isnan(rt_all) & ((rx_all != 0) | (ry_all != 0))
            rx, ry, rt = rx_all[valid], ry_all[valid], rt_all[valid]
            if len(rx) >= 10:
                min_x, max_x = float(rx.min()), float(rx.max())
                min_y, max_y = float(ry.min()), float(ry.max())
                span_x = max(1.0, max_x - min_x)
                span_y = max(1.0, max_y - min_y)
                scale = min((svg_w - 2 * pad) / span_x, (svg_h - 2 * pad) / span_y)
                off_x = (svg_w - span_x * scale) / 2.0
                off_y = (svg_h - span_y * scale) / 2.0
                map_transform = (min_x, min_y, scale, off_x, off_y, svg_h)

                all_sx = (rx - min_x) * scale + off_x
                all_sy = svg_h - ((ry - min_y) * scale + off_y)

                step = max(1, len(rx) // 140)
                sx = all_sx[::step]
                sy = all_sy[::step]
                pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(sx, sy))
                pts += f" {sx[0]:.1f},{sy[0]:.1f}"
                new_data["track_path"] = pts
                new_data["start_pos"] = {"x": round(float(sx[0]), 1), "y": round(float(sy[0]), 1)}

                # Podział na sektory S1 / S2 / S3 z rzeczywistych czasów FIA
                s1_ts = ref_lap.get("Sector1SessionTime")
                s2_ts = ref_lap.get("Sector2SessionTime")
                if pd.notna(s1_ts) and pd.notna(s2_ts):
                    s1_t = float(s1_ts.total_seconds())
                    s2_t = float(s2_ts.total_seconds())
                    if rt[0] < s1_t < s2_t < rt[-1]:
                        _, u_idx = np.unique(rt, return_index=True)
                        rt_u, sx_u, sy_u = rt[u_idx], all_sx[u_idx], all_sy[u_idx]
                        sp1_x = float(np.interp(s1_t, rt_u, sx_u))
                        sp1_y = float(np.interp(s1_t, rt_u, sy_u))
                        sp2_x = float(np.interp(s2_t, rt_u, sx_u))
                        sp2_y = float(np.interp(s2_t, rt_u, sy_u))

                        def _seg_pts(mask, start_pt, end_pt):
                            seg_x = all_sx[mask]
                            seg_y = all_sy[mask]
                            st = max(1, len(seg_x) // 50)
                            xs = [start_pt[0]] + seg_x[::st].tolist() + [end_pt[0]]
                            ys = [start_pt[1]] + seg_y[::st].tolist() + [end_pt[1]]
                            return " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys)), xs, ys

                        p0 = (float(all_sx[0]), float(all_sy[0]))
                        p1 = (sp1_x, sp1_y)
                        p2 = (sp2_x, sp2_y)
                        s1_str, s1_xs, s1_ys = _seg_pts(rt < s1_t, p0, p1)
                        s2_str, s2_xs, s2_ys = _seg_pts((rt >= s1_t) & (rt < s2_t), p1, p2)
                        s3_str, s3_xs, s3_ys = _seg_pts(rt >= s2_t, p2, p0)

                        cx, cy = float(np.mean(all_sx)), float(np.mean(all_sy))

                        def _label_pos(xs, ys):
                            mid = len(xs) // 2
                            mx, my = float(xs[mid]), float(ys[mid])
                            dx, dy = mx - cx, my - cy
                            norm = max(1.0, float(np.hypot(dx, dy)))
                            lx = min(svg_w - 16.0, max(16.0, mx + (dx / norm) * 13.0))
                            ly = min(svg_h - 14.0, max(14.0, my + (dy / norm) * 13.0))
                            return round(lx, 1), round(ly, 1)

                        l1x, l1y = _label_pos(s1_xs, s1_ys)
                        l2x, l2y = _label_pos(s2_xs, s2_ys)
                        l3x, l3y = _label_pos(s3_xs, s3_ys)

                        new_data["track_sectors"] = {
                            "s1": s1_str,
                            "s2": s2_str,
                            "s3": s3_str,
                            "split1": {"x": round(sp1_x, 1), "y": round(sp1_y, 1)},
                            "split2": {"x": round(sp2_x, 1), "y": round(sp2_y, 1)},
                            "labels": [
                                {"name": "S1", "x": l1x, "y": l1y, "color": "#ef4444"},
                                {"name": "S2", "x": l2x, "y": l2y, "color": "#38bdf8"},
                                {"name": "S3", "x": l3x, "y": l3y, "color": "#facc15"},
                            ],
                        }
    except Exception as e:
        print(f"Uwaga: nie udało się wygenerować mapy toru ({e})")

    # Fallback dla Replay: jeśli telemetria nie miała danych pozycji, pobierz geometrię z MultiViewer API
    if not new_data["track_path"]:
        try:
            si = getattr(session, "session_info", {}) or {}
            ckey = si.get("Meeting", {}).get("Circuit", {}).get("Key")
            mv = fetch_multiviewer_circuit(ckey, year) if ckey else None
            if mv:
                svg = build_track_svg_from_xy(mv["x"], mv["y"])
                if svg:
                    min_x, max_x, min_y, max_y = svg["bounds"]
                    span_x = max(1.0, max_x - min_x)
                    span_y = max(1.0, max_y - min_y)
                    scale = min((svg_w - 2 * pad) / span_x, (svg_h - 2 * pad) / span_y)
                    off_x = (svg_w - span_x * scale) / 2.0
                    off_y = (svg_h - span_y * scale) / 2.0
                    map_transform = (min_x, min_y, scale, off_x, off_y, svg_h)
                    new_data["track_path"] = svg["track_path"]
                    new_data["start_pos"] = svg["start_pos"]
                    # Zbuduj sparametryzowaną pętlę [0..1] do animacji bolidów bez pos_data
                    mv_rx = np.asarray(mv["x"], dtype=float)
                    mv_ry = np.asarray(mv["y"], dtype=float)
                    lsx = ((mv_rx - min_x) * scale + off_x).astype(np.float32)
                    lsy = (svg_h - ((mv_ry - min_y) * scale + off_y)).astype(np.float32)
                    lsx = np.append(lsx, lsx[0])
                    lsy = np.append(lsy, lsy[0])
                    ds = np.hypot(np.diff(lsx), np.diff(lsy))
                    cum = np.concatenate(([0.0], np.cumsum(ds)))
                    if cum[-1] > 0:
                        new_data["track_loop"] = ((cum / cum[-1]).astype(np.float32), lsx, lsy)
        except Exception:
            pass

    try:
        car_data_map = session.car_data or {}
    except Exception:
        car_data_map = {}
    try:
        pos_data_map = session.pos_data or {}
    except Exception:
        pos_data_map = {}

    # --- KIEROWCY + TELEMETRIA + POZYCJE X/Y ---
    for drv_num in session.drivers:
        info = session.get_driver(drv_num)
        abbr = info["Abbreviation"]
        raw_color = info.get("TeamColor", "525252")
        color = f"#{raw_color}" if raw_color and not str(raw_color).startswith("#") else "#525252"

        drv_laps = laps[laps["DriverNumber"] == drv_num].sort_values("LapNumber")
        if drv_laps.empty:
            continue

        car_df = car_data_map.get(drv_num)
        if car_df is not None and not car_df.empty:
            cd_t = car_df["SessionTime"].dt.total_seconds().to_numpy()
            cd_v = car_df["Speed"].fillna(0).to_numpy()
        else:
            cd_t, cd_v = None, None

        pos_t = pos_sx = pos_sy = None
        if map_transform is not None:
            pos_df = pos_data_map.get(drv_num)
            if pos_df is not None and not pos_df.empty:
                min_x, min_y, scale, off_x, off_y, h_svg = map_transform
                pt = pos_df["SessionTime"].dt.total_seconds().to_numpy()
                px = pos_df["X"].to_numpy(dtype=float)
                py = pos_df["Y"].to_numpy(dtype=float)
                valid_p = ~np.isnan(pt) & ~np.isnan(px) & ~np.isnan(py) & ((px != 0) | (py != 0))
                if np.any(valid_p):
                    pt, px, py = pt[valid_p], px[valid_p], py[valid_p]
                    _, uidx = np.unique(pt, return_index=True)
                    pos_t = pt[uidx].astype(np.float32)
                    pos_sx = ((px[uidx] - min_x) * scale + off_x).astype(np.float32)
                    pos_sy = (h_svg - ((py[uidx] - min_y) * scale + off_y)).astype(np.float32)

        t_points = []
        p_points = []
        lap_records = []

        for _, row in drv_laps.iterrows():
            l_num = int(row["LapNumber"])
            t0 = row["LapStartTime"].total_seconds() if pd.notna(row["LapStartTime"]) else None
            t1 = row["Time"].total_seconds() if pd.notna(row["Time"]) else None

            if t0 is None or t1 is None or t1 <= t0:
                continue

            lap_records.append({
                "lap": l_num,
                "t0": t0,
                "t1": t1,
                "lap_time": row["LapTime"].total_seconds() if pd.notna(row["LapTime"]) else None,
                "s1": row["Sector1Time"].total_seconds() if pd.notna(row["Sector1Time"]) else None,
                "s2": row["Sector2Time"].total_seconds() if pd.notna(row["Sector2Time"]) else None,
                "s3": row["Sector3Time"].total_seconds() if pd.notna(row["Sector3Time"]) else None,
                "s1_t": row["Sector1SessionTime"].total_seconds() if pd.notna(row["Sector1SessionTime"]) else t1,
                "s2_t": row["Sector2SessionTime"].total_seconds() if pd.notna(row["Sector2SessionTime"]) else t1,
                "compound": str(row["Compound"]) if pd.notna(row["Compound"]) else "UNKNOWN",
                "tyre_life": int(row["TyreLife"]) if pd.notna(row["TyreLife"]) else 0,
                "fresh_tyre": bool(row["FreshTyre"]) if "FreshTyre" in row and pd.notna(row["FreshTyre"]) else (int(row["TyreLife"]) <= 1 if pd.notna(row["TyreLife"]) else False),
                "pit_in": row["PitInTime"].total_seconds() if pd.notna(row["PitInTime"]) else None,
                "pit_out": row["PitOutTime"].total_seconds() if pd.notna(row["PitOutTime"]) else None,
            })

            if cd_t is not None:
                mask = (cd_t >= t0) & (cd_t <= t1)
                seg_t = cd_t[mask]
                seg_v = cd_v[mask]
                if len(seg_t) >= 2:
                    dt = np.diff(seg_t)
                    dist = np.concatenate(([0.0], np.cumsum(seg_v[:-1] * dt)))
                    total_dist = dist[-1]
                    if total_dist > 0:
                        frac = dist / total_dist
                        t_points.append(seg_t)
                        p_points.append((l_num - 1) + frac)
                        continue

            t_points.append(np.array([t0, t1]))
            p_points.append(np.array([float(l_num - 1), float(l_num)]))

        if not t_points:
            continue

        all_t = np.concatenate(t_points)
        all_p = np.concatenate(p_points)
        _, unique_idx = np.unique(all_t, return_index=True)

        # Dokładne przedziały czasowe pobytu w alei serwisowej [PitInTime, PitOutTime]
        pit_windows = []
        open_in = None
        for rec in lap_records:
            p_in = rec["pit_in"]
            p_out = rec["pit_out"]
            if p_out is not None and open_in is not None and p_out >= open_in:
                pit_windows.append((open_in, p_out))
                open_in = None
            elif p_out is not None and open_in is None and rec["lap"] == 1:
                pit_windows.append((rec["t0"], p_out))
            if p_in is not None:
                if open_in is not None:
                    pit_windows.append((open_in, open_in + 30.0))
                open_in = p_in
                if p_out is not None and p_out >= p_in:
                    pit_windows.append((open_in, p_out))
                    open_in = None
        if open_in is not None:
            pit_windows.append((open_in, open_in + 30.0))

        new_data["drivers"][abbr] = {
            "driver": abbr,
            "color": color,
            "times": all_t[unique_idx].astype(np.float32),
            "progress": all_p[unique_idx].astype(np.float32),
            "t_min": float(all_t[unique_idx][0]),
            "t_max": float(all_t[unique_idx][-1]),
            "laps": lap_records,
            "pit_windows": pit_windows,
            "pos_t": pos_t,
            "pos_sx": pos_sx,
            "pos_sy": pos_sy,
        }

    if not new_data["drivers"]:
        raise ValueError("Nie udało się wczytać danych żadnego kierowcy.")

    state.update(new_data)
    state["replay_version"] += 1
    state["replay_error"] = ""
    del session, laps
    gc.collect()

    print(
        f"Gotowe! Załadowano {len(state['drivers'])} kierowców ({state['session_name']}), "
        f"{len(state['rc_messages'])} komunikatów RC. "
        f"Pit loss: {state['pit_loss_green']}s (SC: {state['pit_loss_sc']}s)."
    )


def build_quali_frame(t_now: float):
    segs = state["quali_segments"]
    active_idx = 0
    for i, seg in enumerate(segs):
        if t_now >= seg["t_start"]:
            active_idx = i
    active_seg = segs[active_idx] if segs else {
        "name": "Q1", "t_start": state["t_start"], "t_end": state["t_end"],
        "intervals": [(state["t_start"], state["t_end"])],
        "cutoff": 15, "drivers": list(state["drivers"].keys()),
    }

    seg_name = active_seg["name"]
    seg_t0 = active_seg["t_start"]
    seg_t1 = active_seg["t_end"]
    next_seg_t0 = segs[active_idx + 1]["t_start"] if (active_idx + 1) < len(segs) else (state["t_end"] + 300.0)
    cutoff = active_seg["cutoff"]

    # Dokładne odliczanie z uwzględnieniem przerw na czerwoną flagę (Aborted -> Started)
    intervals = active_seg.get("intervals") or [(seg_t0, seg_t1)]
    rem_sec = 0.0
    in_active_iv = False
    for iv_s, iv_e in intervals:
        if t_now <= iv_s:
            rem_sec += max(0.0, iv_e - iv_s)
        elif t_now < iv_e:
            rem_sec += (iv_e - t_now)
            in_active_iv = True

    rem_min = rem_sec / 60.0
    rem_whole = max(0, int(round(rem_sec)))
    m_rem, s_rem = rem_whole // 60, rem_whole % 60
    clock_str = f"{m_rem:02d}:{s_rem:02d}"

    # Faza segmentu (running / paused / finished / break)
    q_phase = "running"
    q_phase_note = ""
    if t_now >= seg_t1:
        if (active_idx + 1) < len(segs):
            until_next = max(0, int(next_seg_t0 - t_now))
            if t_now > seg_t1 + 95.0 and until_next > 0:
                q_phase = "break"
                q_phase_note = f"Przerwa • {segs[active_idx + 1]['name']} za {until_next // 60:02d}:{until_next % 60:02d}"
            else:
                q_phase = "finished"
                q_phase_note = f"🏁 Koniec {seg_name}"
        else:
            q_phase = "finished"
            q_phase_note = f"🏁 Koniec {seg_name}"
    elif not in_active_iv and t_now > seg_t0:
        q_phase = "paused"
        q_phase_note = "🔴 Zegar zatrzymany"

    # Pogoda, status toru, Race Control
    w_info = {"air": "-", "track": "-", "rain": False}
    if state["weather"] is not None:
        w = state["weather"]
        idx = (w["t_sec"] - t_now).abs().idxmin()
        w_row = w.loc[idx]
        w_info = {
            "air": round(float(w_row["AirTemp"]), 1),
            "track": round(float(w_row["TrackTemp"]), 1),
            "rain": bool(w_row["Rainfall"]),
        }

    t_status = {"label": "GREEN", "kind": "green"}
    for st in state["track_status"]:
        if st["t"] <= t_now:
            t_status = {"label": st["label"], "kind": st["kind"]}
        else:
            break

    rc_recent = []
    for m in reversed(state["rc_messages"]):
        if m["t"] <= t_now:
            rc_recent.append({"lap": m["lap"], "msg": m["msg"], "kind": m["kind"]})
            if len(rc_recent) >= 15:
                break

    # Rekordy sesji w aktywnym segmencie do t_now
    sb_s1 = sb_s2 = sb_s3 = sb_lap = None
    driver_data = []
    evo_samples = []

    # Baza z poprzedniego segmentu (np. P10 z Q1 dla Q2, P1 z Q2 dla Q3)
    prev_seg_times = []
    if active_idx > 0:
        prev_seg = segs[active_idx - 1]
        for abbr, d in state["drivers"].items():
            best_p = None
            for rec in d["laps"]:
                eff_t0 = rec["pit_out"] if rec["pit_out"] is not None else rec["t0"]
                if prev_seg["t_start"] - 5.0 <= eff_t0 < seg_t0 - 5.0 and rec["t1"] <= t_now:
                    if rec["lap_time"] is not None and rec["pit_in"] is None and rec["pit_out"] is None:
                        if best_p is None or rec["lap_time"] < best_p:
                            best_p = rec["lap_time"]
            if best_p is not None:
                prev_seg_times.append(best_p)
        prev_seg_times.sort()

    for abbr, d in state["drivers"].items():
        # Czy kierowca odpadł we wcześniejszym segmencie?
        elim_seg = None
        if active_idx > 0 and abbr not in active_seg.get("drivers", []):
            for prev_i in range(active_idx):
                if abbr in segs[prev_i].get("drivers", []):
                    elim_seg = segs[prev_i]["name"]

        # Okrążenia kierowcy w aktywnym segmencie (lub w jego ostatnim segmencie jeśli odpadł)
        seg_best_rec = None
        pb_s1 = pb_s2 = pb_s3 = pb_lap = None
        all_best_s1 = all_best_s2 = all_best_s3 = None
        clean_seg_runs = []  # (t1, lap_time)

        cur_lap_rec = None
        last_completed = None

        for rec in d["laps"]:
            eff_t0 = rec["pit_out"] if rec["pit_out"] is not None else rec["t0"]
            if eff_t0 > t_now:
                continue
            if eff_t0 <= t_now <= rec["t1"]:
                cur_lap_rec = rec
            elif rec["t1"] < t_now:
                last_completed = rec

            # Ogólne najlepsze sektory kierowcy do t_now (do projekcji LIVE)
            if rec["s1"] is not None and rec["s1_t"] <= t_now:
                if all_best_s1 is None or rec["s1"] < all_best_s1:
                    all_best_s1 = rec["s1"]
            if rec["s2"] is not None and rec["s2_t"] <= t_now:
                if all_best_s2 is None or rec["s2"] < all_best_s2:
                    all_best_s2 = rec["s2"]
            if rec["s3"] is not None and rec["t1"] <= t_now:
                if all_best_s3 is None or rec["s3"] < all_best_s3:
                    all_best_s3 = rec["s3"]

            in_active_seg = (seg_t0 - 5.0 <= eff_t0 < next_seg_t0 - 5.0)
            if in_active_seg and elim_seg is None:
                if rec["s1"] is not None and rec["s1_t"] <= t_now:
                    if pb_s1 is None or rec["s1"] < pb_s1:
                        pb_s1 = rec["s1"]
                    if sb_s1 is None or rec["s1"] < sb_s1:
                        sb_s1 = rec["s1"]
                if rec["s2"] is not None and rec["s2_t"] <= t_now:
                    if pb_s2 is None or rec["s2"] < pb_s2:
                        pb_s2 = rec["s2"]
                    if sb_s2 is None or rec["s2"] < sb_s2:
                        sb_s2 = rec["s2"]
                if rec["t1"] <= t_now:
                    if rec["s3"] is not None:
                        if pb_s3 is None or rec["s3"] < pb_s3:
                            pb_s3 = rec["s3"]
                        if sb_s3 is None or rec["s3"] < sb_s3:
                            sb_s3 = rec["s3"]
                    if rec["lap_time"] is not None and rec["pit_in"] is None and rec["pit_out"] is None:
                        clean_seg_runs.append((rec["t1"], rec["lap_time"]))
                        if pb_lap is None or rec["lap_time"] < pb_lap:
                            pb_lap = rec["lap_time"]
                            seg_best_rec = rec
                        if sb_lap is None or rec["lap_time"] < sb_lap:
                            sb_lap = rec["lap_time"]

        # Ewolucja toru: poprawa między pierwszym a ostatnim czystym kółkiem w tym segmencie
        if len(clean_seg_runs) >= 2:
            dt_min = (clean_seg_runs[-1][0] - clean_seg_runs[0][0]) / 60.0
            imp = clean_seg_runs[0][1] - clean_seg_runs[-1][1]
            if dt_min >= 1.5 and 0.0 < imp < 2.5:
                evo_samples.append(imp / dt_min)

        # Dla wyeliminowanych: najlepszy czas z ich ostatniego segmentu
        elim_best_lap = None
        if elim_seg is not None:
            for rec in d["laps"]:
                if rec["t1"] <= t_now and rec["lap_time"] is not None and rec["pit_in"] is None and rec["pit_out"] is None:
                    if elim_best_lap is None or rec["lap_time"] < elim_best_lap:
                        elim_best_lap = rec["lap_time"]
                        seg_best_rec = rec

        # Status na torze
        in_pit = any(t_in <= t_now <= t_out for t_in, t_out in d["pit_windows"])
        if elim_seg is not None:
            q_status = f"OUT ({elim_seg})"
        elif cur_lap_rec is None or in_pit:
            q_status = "PIT"
        elif cur_lap_rec["pit_out"] is not None:
            q_status = "OUT LAP"
        elif cur_lap_rec["pit_in"] is not None:
            q_status = "IN LAP"
        else:
            q_status = "FLY"

        # Główna tabela zawsze pokazuje sektory tworzące Best Lap (bieżący przejazd trafia do osobnej tabeli live_attempts)
        disp_s1 = seg_best_rec["s1"] if seg_best_rec else None
        disp_s2 = seg_best_rec["s2"] if seg_best_rec else None
        disp_s3 = seg_best_rec["s3"] if seg_best_rec else None

        # Live projekcja okrążenia z sektorów (tylko dla kierowcy na FLY)
        proj_lap = None
        if q_status == "FLY" and cur_lap_rec is not None:
            has_s1 = cur_lap_rec["s1"] is not None and t_now >= cur_lap_rec["s1_t"]
            has_s2 = cur_lap_rec["s2"] is not None and t_now >= cur_lap_rec["s2_t"]
            if has_s1 and has_s2 and all_best_s3 is not None:
                proj_lap = cur_lap_rec["s1"] + cur_lap_rec["s2"] + all_best_s3
            elif has_s1 and all_best_s2 is not None and all_best_s3 is not None:
                proj_lap = cur_lap_rec["s1"] + all_best_s2 + all_best_s3

        ref = cur_lap_rec or seg_best_rec or last_completed or d["laps"][0]
        mx = my = None
        if elim_seg is None and q_status != "PIT":
            if d["pos_t"] is not None:
                mx = round(float(np.interp(t_now, d["pos_t"], d["pos_sx"])), 1)
                my = round(float(np.interp(t_now, d["pos_t"], d["pos_sy"])), 1)
            elif state.get("track_loop") is not None and cur_lap_rec is not None:
                lp_f, lp_x, lp_y = state["track_loop"]
                frac = max(0.0, min(1.0, (t_now - cur_lap_rec["t0"]) / max(1.0, cur_lap_rec["t1"] - cur_lap_rec["t0"])))
                mx = round(float(np.interp(frac, lp_f, lp_x)), 1)
                my = round(float(np.interp(frac, lp_f, lp_y)), 1)

        last_comp_in_seg = (
            last_completed is not None
            and seg_t0 - 5.0 <= (last_completed["pit_out"] if last_completed["pit_out"] is not None else last_completed["t0"]) < next_seg_t0 - 5.0
        )

        driver_data.append({
            "driver": abbr,
            "color": d["color"],
            "elim_seg": elim_seg,
            "best_lap_val": pb_lap if elim_seg is None else elim_best_lap,
            "q_status": q_status,
            "cur_lap_rec": cur_lap_rec,
            "last_completed": last_completed,
            "last_comp_in_seg": last_comp_in_seg,
            "proj_lap": proj_lap,
            "s1_val": disp_s1,
            "s2_val": disp_s2,
            "s3_val": disp_s3,
            "pb_s1": pb_s1,
            "pb_s2": pb_s2,
            "pb_s3": pb_s3,
            "pb_lap": pb_lap,
            "tire": ref["compound"],
            "tire_age": ref["tyre_life"],
            "fresh_tyre": ref.get("fresh_tyre", False),
            "in_pit": q_status == "PIT",
            "x": mx,
            "y": my,
        })

    # Sortowanie: aktywni z czasem -> aktywni bez czasu -> wyeliminowani w Q2 -> wyeliminowani w Q1
    def sort_key(item):
        if item["elim_seg"] is None:
            if item["best_lap_val"] is not None:
                return (0, item["best_lap_val"])
            return (1, 9999.0)
        elim_rank = 2 if "2" in item["elim_seg"] else 3
        return (elim_rank, item["best_lap_val"] if item["best_lap_val"] is not None else 9999.0)

    driver_data.sort(key=sort_key)

    # Aktywne czasy w tym segmencie
    active_times = [x["best_lap_val"] for x in driver_data if x["elim_seg"] is None and x["best_lap_val"] is not None]
    p1_time = active_times[0] if active_times else None
    bubble_time = active_times[cutoff - 1] if len(active_times) >= cutoff else None

    # --- HYBRYDOWY PRZELICZNIK CZASU (CUT-OFF / POLE) + LIVE KOREKTA Z SEKTORÓW ---
    evo_rate = float(np.median(evo_samples)) if evo_samples else 0.035
    evo_rate = max(0.01, min(0.08, evo_rate))

    target_time = None
    target_source = "Brak danych"
    live_corr_note = ""
    teor_best = (sb_s1 + sb_s2 + sb_s3) if (sb_s1 and sb_s2 and sb_s3) else None

    if cutoff > 1:
        # Q1 / Q2 Cut-off Predictor
        if bubble_time is not None:
            base_t = bubble_time
            target_source = f"P{cutoff} + ewolucja toru"
        elif len(active_times) >= 3:
            pct = 75 if cutoff == 15 else 67
            base_t = float(np.percentile(active_times, pct))
            target_source = f"Percentyl {pct}% (mało okrążeń)"
        elif prev_seg_times and len(prev_seg_times) >= cutoff:
            base_t = prev_seg_times[cutoff - 1] - 0.25
            target_source = f"Baza z poprzedniego segmentu"
        else:
            base_t = None

        if base_t is not None:
            target_time = base_t - (evo_rate * rem_min * 0.6)

            # Live korekta z sektorów: czy ktoś spoza strefy awansu jedzie szybciej?
            live_threats = []
            for idx_d, item in enumerate(driver_data):
                if item["elim_seg"] is None and idx_d >= cutoff and item["proj_lap"] is not None:
                    if item["proj_lap"] < base_t:
                        live_threats.append((item["proj_lap"], item["driver"]))
            if live_threats:
                sim_times = sorted(active_times + [t for t, _ in live_threats])
                if len(sim_times) >= cutoff:
                    live_cut = sim_times[cutoff - 1]
                    if live_cut < target_time:
                        target_time = live_cut
                    best_threat = min(live_threats, key=lambda x: x[0])
                    live_corr_note = f"⚡ LIVE: {best_threat[1]} na tempie {fmt_time(best_threat[0])}"
    else:
        # Q3 Pole Predictor
        if p1_time is not None:
            if rem_min > 1.5:
                evo_pole = p1_time - (evo_rate * rem_min * 0.5)
                target_time = min(evo_pole, teor_best) if teor_best else evo_pole
                target_source = "Teor. Best + ewolucja" if teor_best else "P1 + ewolucja"
            else:
                target_time = p1_time - 0.05
                target_source = "Końcówka Q3"
        elif prev_seg_times:
            target_time = prev_seg_times[0] - 0.30
            target_source = "Baza P1 z Q2 (-0.30s)"

        if target_time is not None:
            pole_threats = [
                (item["proj_lap"], item["driver"])
                for item in driver_data
                if item["elim_seg"] is None and item["proj_lap"] is not None and item["proj_lap"] < target_time
            ]
            if pole_threats:
                best_threat = min(pole_threats, key=lambda x: x[0])
                target_time = best_threat[0]
                live_corr_note = f"⚡ LIVE POLE: {best_threat[1]} na tempie {fmt_time(best_threat[0])}"

    # Statystyki ruchu na torze
    traffic = {
        "flying": sum(1 for x in driver_data if x["q_status"] == "FLY"),
        "out_in": sum(1 for x in driver_data if x["q_status"] in ("OUT LAP", "IN LAP")),
        "pit": sum(1 for x in driver_data if x["q_status"] == "PIT"),
    }

    rows = []
    live_attempts = []
    for pos_idx, item in enumerate(driver_data):
        pos = pos_idx + 1
        bl = item["best_lap_val"]
        is_elim = item["elim_seg"] is not None

        if not is_elim:
            la = build_live_attempt_entry(
                pos, item["driver"], item["color"], item["q_status"],
                item["cur_lap_rec"], item["last_completed"], t_now,
                item["pb_s1"], item["pb_s2"], item["pb_s3"], item["pb_lap"],
                sb_s1, sb_s2, sb_s3, sb_lap,
                last_completed_valid=item["last_comp_in_seg"],
            )
            if la is not None:
                live_attempts.append(la)

        if bl is None:
            gap_p1_str = "-"
            gap_p1_val = 9999.0
        elif pos == 1 and not is_elim:
            gap_p1_str = "POLE"
            gap_p1_val = 0.0
        elif p1_time is not None:
            diff_p1 = bl - p1_time
            gap_p1_str = f"+{diff_p1:.3f}s" if diff_p1 >= 0 else f"{diff_p1:.3f}s"
            gap_p1_val = round(diff_p1, 3)
        else:
            gap_p1_str = "-"
            gap_p1_val = 9999.0

        # Kolumna BUBBLE (strata/zapas do linii odcięcia)
        if is_elim:
            bubble_str = "---"
            bubble_val = 999.0
        elif bl is None:
            bubble_str = "BRAK"
            bubble_val = 999.0
        elif cutoff > 1 and bubble_time is not None:
            if pos == cutoff:
                bubble_str = "BUBBLE"
                bubble_val = 0.0
            else:
                db = bl - bubble_time
                bubble_str = f"+{db:.3f}s" if db > 0 else f"{db:.3f}s"
                bubble_val = round(db, 3)
        elif cutoff == 1 and target_time is not None:
            db = bl - target_time
            bubble_str = f"+{db:.3f}s" if db > 0 else f"{db:.3f}s"
            bubble_val = round(db, 3)
        else:
            bubble_str = "-"
            bubble_val = 0.0

        rows.append({
            "pos": pos,
            "driver": item["driver"],
            "color": item["color"],
            "q_status": item["q_status"],
            "elim": is_elim,
            "int": bubble_str,
            "int_val": bubble_val,
            "gap": gap_p1_str,
            "gap_val": gap_p1_val,
            "lap": fmt_time(bl),
            "lap_val": round(bl, 3) if bl is not None else None,
            "lap_c": "none" if is_elim else sector_color(bl, item["pb_lap"], sb_lap),
            "s1": fmt_time(item["s1_val"]),
            "s1_val": round(item["s1_val"], 3) if item["s1_val"] is not None else None,
            "s1_c": "none" if is_elim else sector_color(item["s1_val"], item["pb_s1"], sb_s1),
            "s2": fmt_time(item["s2_val"]),
            "s2_val": round(item["s2_val"], 3) if item["s2_val"] is not None else None,
            "s2_c": "none" if is_elim else sector_color(item["s2_val"], item["pb_s2"], sb_s2),
            "s3": fmt_time(item["s3_val"]),
            "s3_val": round(item["s3_val"], 3) if item["s3_val"] is not None else None,
            "s3_c": "none" if is_elim else sector_color(item["s3_val"], item["pb_s3"], sb_s3),
            "tire": item["tire"],
            "tire_age": item["tire_age"],
            "fresh_tyre": item["fresh_tyre"],
            "in_pit": item["in_pit"],
            "retired": is_elim,
            "x": item["x"],
            "y": item["y"],
        })

    live_attempts.sort(key=lambda x: x["_sort"])
    for la in live_attempts:
        la.pop("_sort", None)

    return {
        "mode": "replay",
        "is_quali": True,
        "is_practice": False,
        "live_connected": False,
        "live_status": "",
        "replay_loading": state["replay_loading"],
        "replay_error": state["replay_error"],
        "selection": state["selection"],
        "session": state["session_name"],
        "race_clock": clock_str,
        "t_now": t_now,
        "t_start": state["t_start"],
        "t_end": state["t_end"],
        "lap": 0,
        "max_lap": 0,
        "weather": w_info,
        "pit_loss_green": state["pit_loss_green"],
        "pit_loss_sc": state["pit_loss_sc"],
        "track_path": state["track_path"],
        "track_sectors": state["track_sectors"],
        "start_pos": state["start_pos"],
        "track_status": t_status,
        "rc_messages": rc_recent,
        "live_attempts": live_attempts,
        "quali_info": {
            "segment": seg_name,
            "cutoff": cutoff,
            "phase": q_phase,
            "phase_note": q_phase_note,
            "segments": [{"name": s["name"], "t_start": round(s["t_start"], 1)} for s in segs],
            "bubble_now": fmt_time(bubble_time) if cutoff > 1 else fmt_time(p1_time),
            "target_time": fmt_time(target_time),
            "target_source": target_source,
            "teor_best": fmt_time(teor_best),
            "live_corr": live_corr_note,
            "evo_rate": round(evo_rate, 3),
            "traffic": traffic,
        },
        "drivers": rows,
    }


def build_practice_frame(t_now: float):
    rem_sec = max(0.0, state["t_end"] - t_now)
    m_rem, s_rem = int(rem_sec) // 60, int(rem_sec) % 60
    clock_str = f"{m_rem:02d}:{s_rem:02d}"

    # Pogoda, status toru, Race Control
    w_info = {"air": "-", "track": "-", "rain": False}
    if state["weather"] is not None:
        w = state["weather"]
        idx = (w["t_sec"] - t_now).abs().idxmin()
        w_row = w.loc[idx]
        w_info = {
            "air": round(float(w_row["AirTemp"]), 1),
            "track": round(float(w_row["TrackTemp"]), 1),
            "rain": bool(w_row["Rainfall"]),
        }

    t_status = {"label": "GREEN", "kind": "green"}
    for st in state["track_status"]:
        if st["t"] <= t_now:
            t_status = {"label": st["label"], "kind": st["kind"]}
        else:
            break

    rc_recent = []
    for m in reversed(state["rc_messages"]):
        if m["t"] <= t_now:
            rc_recent.append({"lap": m["lap"], "msg": m["msg"], "kind": m["kind"]})
            if len(rc_recent) >= 15:
                break

    sb_s1 = sb_s2 = sb_s3 = sb_lap = None
    driver_data = []
    all_long_runs = []

    for abbr, d in state["drivers"].items():
        pb_s1 = pb_s2 = pb_s3 = pb_lap = None
        best_rec = None
        cur_lap_rec = None
        last_completed = None
        laps_done = 0

        for rec in d["laps"]:
            eff_t0 = rec["pit_out"] if rec["pit_out"] is not None else rec["t0"]
            if eff_t0 > t_now:
                continue
            if eff_t0 <= t_now <= rec["t1"]:
                cur_lap_rec = rec
            elif rec["t1"] < t_now:
                last_completed = rec
                laps_done += 1

            if rec["s1"] is not None and rec["s1_t"] <= t_now:
                if pb_s1 is None or rec["s1"] < pb_s1:
                    pb_s1 = rec["s1"]
                if sb_s1 is None or rec["s1"] < sb_s1:
                    sb_s1 = rec["s1"]
            if rec["s2"] is not None and rec["s2_t"] <= t_now:
                if pb_s2 is None or rec["s2"] < pb_s2:
                    pb_s2 = rec["s2"]
                if sb_s2 is None or rec["s2"] < sb_s2:
                    sb_s2 = rec["s2"]
            if rec["t1"] <= t_now:
                if rec["s3"] is not None:
                    if pb_s3 is None or rec["s3"] < pb_s3:
                        pb_s3 = rec["s3"]
                    if sb_s3 is None or rec["s3"] < sb_s3:
                        sb_s3 = rec["s3"]
                if rec["lap_time"] is not None and rec["pit_in"] is None and rec["pit_out"] is None:
                    if pb_lap is None or rec["lap_time"] < pb_lap:
                        pb_lap = rec["lap_time"]
                        best_rec = rec
                    if sb_lap is None or rec["lap_time"] < sb_lap:
                        sb_lap = rec["lap_time"]

        runs = analyze_practice_stints(d["laps"], t_now)
        cur_run = runs[-1] if runs else None

        # Status na torze
        in_pit = any(t_in <= t_now <= t_out for t_in, t_out in d["pit_windows"])
        if cur_lap_rec is None or in_pit:
            p_status = "PIT"
        elif cur_lap_rec["pit_out"] is not None:
            p_status = "OUT LAP"
        elif cur_lap_rec["pit_in"] is not None:
            p_status = "IN LAP"
        elif cur_run is not None and cur_run["consec_timed"] >= 3:
            p_status = "LONG RUN"
        else:
            p_status = "FLY"

        # Główna tabela zawsze pokazuje sektory tworzące Best Lap (bieżący przejazd trafia do osobnej tabeli live_attempts)
        disp_s1 = best_rec["s1"] if best_rec else None
        disp_s2 = best_rec["s2"] if best_rec else None
        disp_s3 = best_rec["s3"] if best_rec else None

        ideal_lap = (pb_s1 + pb_s2 + pb_s3) if (pb_s1 and pb_s2 and pb_s3) else None
        potential_gain = round(pb_lap - ideal_lap, 3) if (pb_lap is not None and ideal_lap is not None) else None

        ref = cur_lap_rec or last_completed or best_rec or d["laps"][0]
        mx = my = None
        if p_status != "PIT":
            if d["pos_t"] is not None:
                mx = round(float(np.interp(t_now, d["pos_t"], d["pos_sx"])), 1)
                my = round(float(np.interp(t_now, d["pos_t"], d["pos_sy"])), 1)
            elif state.get("track_loop") is not None and cur_lap_rec is not None:
                lp_f, lp_x, lp_y = state["track_loop"]
                frac = max(0.0, min(1.0, (t_now - cur_lap_rec["t0"]) / max(1.0, cur_lap_rec["t1"] - cur_lap_rec["t0"])))
                mx = round(float(np.interp(frac, lp_f, lp_x)), 1)
                my = round(float(np.interp(frac, lp_f, lp_y)), 1)

        # Zbieramy długie przejazdy do rankingu tempa wyścigowego
        for r in runs:
            if r["run_type"] == "long_run" and r["avg_pace_val"] is not None:
                all_long_runs.append({
                    "driver": abbr,
                    "color": d["color"],
                    "run_num": r["run_num"],
                    "compound": r["compound"],
                    "clean_laps": r["clean_laps"],
                    "total_laps": r["total_laps"],
                    "avg_pace": r["avg_pace"],
                    "avg_pace_val": r["avg_pace_val"],
                    "best_lap": r["best_lap"],
                    "deg_slope": r["deg_slope"],
                    "spread": r["spread"],
                    "active": bool(r["current"] and p_status != "PIT"),
                })

        driver_data.append({
            "driver": abbr,
            "color": d["color"],
            "best_lap_val": pb_lap,
            "best_tire": best_rec["compound"] if best_rec else ref["compound"],
            "p_status": p_status,
            "cur_lap_rec": cur_lap_rec,
            "last_completed": last_completed,
            "laps_done": laps_done,
            "s1_val": disp_s1,
            "s2_val": disp_s2,
            "s3_val": disp_s3,
            "pb_s1": pb_s1,
            "pb_s2": pb_s2,
            "pb_s3": pb_s3,
            "pb_lap": pb_lap,
            "ideal_lap": ideal_lap,
            "potential_gain": potential_gain,
            "tire": ref["compound"],
            "tire_age": ref["tyre_life"],
            "fresh_tyre": ref.get("fresh_tyre", False),
            "in_pit": p_status == "PIT",
            "practice_runs": runs,
            "x": mx,
            "y": my,
        })

    # Sortowanie: najszybsze okrążenie, potem kierowcy bez czasu wg liczby okrążeń
    driver_data.sort(key=lambda item: (
        0 if item["best_lap_val"] is not None else 1,
        item["best_lap_val"] if item["best_lap_val"] is not None else 9999.0,
        -item["laps_done"],
        item["driver"],
    ))

    p1_item = driver_data[0] if (driver_data and driver_data[0]["best_lap_val"] is not None) else None
    p1_time = p1_item["best_lap_val"] if p1_item else None
    teor_best = (sb_s1 + sb_s2 + sb_s3) if (sb_s1 and sb_s2 and sb_s3) else None

    all_long_runs.sort(key=lambda r: r["avg_pace_val"])

    traffic = {
        "flying": sum(1 for x in driver_data if x["p_status"] == "FLY"),
        "long_run": sum(1 for x in driver_data if x["p_status"] == "LONG RUN"),
        "out_in": sum(1 for x in driver_data if x["p_status"] in ("OUT LAP", "IN LAP")),
        "pit": sum(1 for x in driver_data if x["p_status"] == "PIT"),
    }

    rows = []
    live_attempts = []
    for pos_idx, item in enumerate(driver_data):
        pos = pos_idx + 1
        bl = item["best_lap_val"]

        la = build_live_attempt_entry(
            pos, item["driver"], item["color"], item["p_status"],
            item["cur_lap_rec"], item["last_completed"], t_now,
            item["pb_s1"], item["pb_s2"], item["pb_s3"], item["pb_lap"],
            sb_s1, sb_s2, sb_s3, sb_lap,
        )
        if la is not None:
            live_attempts.append(la)

        if bl is None:
            diff_str = "BRAK"
            diff_val = 999.0
        elif pos == 1:
            diff_str = "P1"
            diff_val = 0.0
        elif p1_time is not None:
            diff = bl - p1_time
            diff_str = f"+{diff:.3f}s"
            diff_val = round(diff, 3)
        else:
            diff_str = "-"
            diff_val = 999.0

        rows.append({
            "pos": pos,
            "driver": item["driver"],
            "color": item["color"],
            "p_status": item["p_status"],
            "laps_done": item["laps_done"],
            "int": diff_str,
            "int_val": diff_val,
            "gap": f"{item['laps_done']} okr.",
            "gap_val": float(item["laps_done"]),
            "lap": fmt_time(bl),
            "lap_val": round(bl, 3) if bl is not None else None,
            "lap_c": sector_color(bl, item["pb_lap"], sb_lap),
            "s1": fmt_time(item["s1_val"]),
            "s1_val": round(item["s1_val"], 3) if item["s1_val"] is not None else None,
            "s1_c": sector_color(item["s1_val"], item["pb_s1"], sb_s1),
            "s2": fmt_time(item["s2_val"]),
            "s2_val": round(item["s2_val"], 3) if item["s2_val"] is not None else None,
            "s2_c": sector_color(item["s2_val"], item["pb_s2"], sb_s2),
            "s3": fmt_time(item["s3_val"]),
            "s3_val": round(item["s3_val"], 3) if item["s3_val"] is not None else None,
            "s3_c": sector_color(item["s3_val"], item["pb_s3"], sb_s3),
            "pb_s1_val": round(item["pb_s1"], 3) if item["pb_s1"] is not None else None,
            "pb_s2_val": round(item["pb_s2"], 3) if item["pb_s2"] is not None else None,
            "pb_s3_val": round(item["pb_s3"], 3) if item["pb_s3"] is not None else None,
            "ideal_lap": fmt_time(item["ideal_lap"]),
            "ideal_lap_val": round(item["ideal_lap"], 3) if item["ideal_lap"] is not None else None,
            "potential_gain": item["potential_gain"],
            "tire": item["tire"],
            "tire_age": item["tire_age"],
            "fresh_tyre": item["fresh_tyre"],
            "best_tire": item["best_tire"],
            "practice_runs": item["practice_runs"],
            "in_pit": item["in_pit"],
            "retired": False,
            "x": item["x"],
            "y": item["y"],
        })

    live_attempts.sort(key=lambda x: x["_sort"])
    for la in live_attempts:
        la.pop("_sort", None)

    return {
        "mode": "replay",
        "is_quali": False,
        "is_practice": True,
        "live_connected": False,
        "live_status": "",
        "replay_loading": state["replay_loading"],
        "replay_error": state["replay_error"],
        "selection": state["selection"],
        "session": state["session_name"],
        "race_clock": clock_str,
        "t_now": t_now,
        "t_start": state["t_start"],
        "t_end": state["t_end"],
        "lap": 0,
        "max_lap": 0,
        "weather": w_info,
        "pit_loss_green": state["pit_loss_green"],
        "pit_loss_sc": state["pit_loss_sc"],
        "track_path": state["track_path"],
        "track_sectors": state["track_sectors"],
        "start_pos": state["start_pos"],
        "track_status": t_status,
        "rc_messages": rc_recent,
        "live_attempts": live_attempts,
        "practice_info": {
            "label": state.get("practice_label") or "FP",
            "leader": p1_item["driver"] if p1_item else "-",
            "leader_time": fmt_time(p1_time),
            "leader_tire": p1_item["best_tire"] if p1_item else "UNKNOWN",
            "teor_best": fmt_time(teor_best),
            "on_track": len(driver_data) - traffic["pit"],
            "total_drivers": len(driver_data),
            "traffic": traffic,
            "long_runs": all_long_runs,
        },
        "drivers": rows,
    }


def build_frame(t_now: float):
    if not state["drivers"]:
        return {
            "mode": "replay",
            "is_quali": False,
            "is_practice": False,
            "live_connected": False,
            "live_status": "",
            "replay_loading": state["replay_loading"],
            "replay_error": state["replay_error"],
            "selection": state["selection"],
            "session": state["session_name"],
            "race_clock": "00:00:00",
            "t_now": 0.0,
            "t_start": 0.0,
            "t_end": 100.0,
            "lap": 0,
            "max_lap": 0,
            "weather": {"air": "-", "track": "-", "rain": False},
            "pit_loss_green": state["pit_loss_green"],
            "pit_loss_sc": state["pit_loss_sc"],
            "track_path": "",
            "track_sectors": None,
            "start_pos": None,
            "track_status": {"label": "GREEN", "kind": "green"},
            "rc_messages": [],
            "live_attempts": [],
            "drivers": [],
        }
    if state.get("is_quali"):
        return build_quali_frame(t_now)
    if state.get("is_practice"):
        return build_practice_frame(t_now)
    active_list = []

    sb_s1 = sb_s2 = sb_s3 = sb_lap = None
    pb_map = {}

    for abbr, d in state["drivers"].items():
        if t_now < d["t_min"]:
            prog = 0.0
            retired = False
        elif t_now > d["t_max"] + 15.0:
            prog = float(d["progress"][-1])
            retired = True
        else:
            prog = float(np.interp(t_now, d["times"], d["progress"]))
            retired = False

        pb_s1 = pb_s2 = pb_s3 = pb_lap = None
        for rec in d["laps"]:
            if rec["t0"] > t_now:
                break
            if rec["s1"] is not None and rec["s1_t"] <= t_now:
                if pb_s1 is None or rec["s1"] < pb_s1:
                    pb_s1 = rec["s1"]
                if sb_s1 is None or rec["s1"] < sb_s1:
                    sb_s1 = rec["s1"]
            if rec["s2"] is not None and rec["s2_t"] <= t_now:
                if pb_s2 is None or rec["s2"] < pb_s2:
                    pb_s2 = rec["s2"]
                if sb_s2 is None or rec["s2"] < sb_s2:
                    sb_s2 = rec["s2"]
            if rec["t1"] <= t_now:
                if rec["s3"] is not None:
                    if pb_s3 is None or rec["s3"] < pb_s3:
                        pb_s3 = rec["s3"]
                    if sb_s3 is None or rec["s3"] < sb_s3:
                        sb_s3 = rec["s3"]
                if rec["lap_time"] is not None:
                    if pb_lap is None or rec["lap_time"] < pb_lap:
                        pb_lap = rec["lap_time"]
                    if sb_lap is None or rec["lap_time"] < sb_lap:
                        sb_lap = rec["lap_time"]

        pb_map[abbr] = (pb_s1, pb_s2, pb_s3, pb_lap)
        active_list.append((prog, retired, d))

    active_list.sort(key=lambda x: x[0], reverse=True)

    leader_prog, _, leader_d = active_list[0]
    current_lap = min(state["max_lap"], max(1, int(leader_prog) + 1))

    w_info = {"air": "-", "track": "-", "rain": False}
    if state["weather"] is not None:
        w = state["weather"]
        idx = (w["t_sec"] - t_now).abs().idxmin()
        w_row = w.loc[idx]
        w_info = {
            "air": round(float(w_row["AirTemp"]), 1),
            "track": round(float(w_row["TrackTemp"]), 1),
            "rain": bool(w_row["Rainfall"]),
        }

    t_status = {"label": "GREEN", "kind": "green"}
    for st in state["track_status"]:
        if st["t"] <= t_now:
            t_status = {"label": st["label"], "kind": st["kind"]}
        else:
            break

    rc_recent = []
    for m in reversed(state["rc_messages"]):
        if m["t"] <= t_now:
            rc_recent.append({"lap": m["lap"], "msg": m["msg"], "kind": m["kind"]})
            if len(rc_recent) >= 15:
                break

    rows = []
    for pos_idx, (prog, retired, d) in enumerate(active_list):
        pos = pos_idx + 1

        if pos == 1:
            int_val = None
            int_str = "LEADER"
            gap_str = "LEADER"
            gap_val = 0.0
        else:
            ahead_prog, _, ahead_d = active_list[pos_idx - 1]
            if retired:
                int_val = None
                int_str = "OUT"
                gap_str = "OUT"
                gap_val = 9999.0
            else:
                lap_diff_ahead = ahead_prog - prog
                if lap_diff_ahead >= 1.0:
                    int_val = None
                    int_str = f"+{int(lap_diff_ahead)}L"
                else:
                    t_ahead = float(np.interp(prog, ahead_d["progress"], ahead_d["times"]))
                    int_val = max(0.0, t_now - t_ahead)
                    int_str = f"+{int_val:.3f}s"

                lap_diff_leader = leader_prog - prog
                if lap_diff_leader >= 1.0:
                    gap_str = f"+{int(lap_diff_leader)}L"
                    gap_val = 9999.0
                else:
                    t_leader = float(np.interp(prog, leader_d["progress"], leader_d["times"]))
                    gap_val = max(0.0, t_now - t_leader)
                    gap_str = f"+{gap_val:.3f}s"

        cur_lap_rec = None
        last_completed = None
        for rec in d["laps"]:
            if rec["t0"] <= t_now <= rec["t1"]:
                cur_lap_rec = rec
                break
            if rec["t1"] < t_now:
                last_completed = rec

        ref = cur_lap_rec or last_completed or d["laps"][0]
        in_pit = any(t_in <= t_now <= t_out for t_in, t_out in d["pit_windows"])

        s1 = ref["s1"] if (cur_lap_rec and t_now >= cur_lap_rec["s1_t"]) else (last_completed["s1"] if last_completed else None)
        s2 = ref["s2"] if (cur_lap_rec and t_now >= cur_lap_rec["s2_t"]) else (last_completed["s2"] if last_completed else None)
        s3 = last_completed["s3"] if last_completed else None
        last_lap_time = last_completed["lap_time"] if last_completed else None

        pb_s1, pb_s2, pb_s3, pb_lap = pb_map[d["driver"]]

        mx = my = None
        if not retired:
            if d["pos_t"] is not None:
                mx = round(float(np.interp(t_now, d["pos_t"], d["pos_sx"])), 1)
                my = round(float(np.interp(t_now, d["pos_t"], d["pos_sy"])), 1)
            elif state.get("track_loop") is not None:
                lp_f, lp_x, lp_y = state["track_loop"]
                frac = float(prog % 1.0)
                mx = round(float(np.interp(frac, lp_f, lp_x)), 1)
                my = round(float(np.interp(frac, lp_f, lp_y)), 1)

        cur_done = last_completed["lap"] if last_completed else 0
        pace_self, pace_ahead = None, None
        if pos_idx > 0:
            _, _, ahead_d = active_list[pos_idx - 1]
            ahead_done = 0
            for rec in ahead_d["laps"]:
                if rec["t1"] < t_now:
                    ahead_done = rec["lap"]
            sync_lap = min(cur_done, ahead_done)
            p_self = calc_clean_pace(d["laps"], sync_lap)
            p_ahead = calc_clean_pace(ahead_d["laps"], sync_lap)
            if p_self and p_ahead:
                pace_self = round(p_self, 3)
                pace_ahead = round(p_ahead, 3)

        rows.append({
            "pos": pos,
            "driver": d["driver"],
            "color": d["color"],
            "int": int_str,
            "int_val": round(int_val, 3) if int_val is not None else 999.0,
            "gap": gap_str,
            "gap_val": round(gap_val, 3),
            "lap": fmt_time(last_lap_time),
            "lap_c": sector_color(last_lap_time, pb_lap, sb_lap),
            "pace_self": pace_self,
            "pace_ahead": pace_ahead,
            "s1": fmt_time(s1),
            "s1_c": sector_color(s1, pb_s1, sb_s1),
            "s2": fmt_time(s2),
            "s2_c": sector_color(s2, pb_s2, sb_s2),
            "s3": fmt_time(s3),
            "s3_c": sector_color(s3, pb_s3, sb_s3),
            "tire": ref["compound"],
            "tire_age": ref["tyre_life"],
            "tyre_stats": calc_tyre_stats(d["laps"], t_now),
            "in_pit": in_pit,
            "retired": retired,
            "x": mx,
            "y": my,
        })

    elapsed = max(0, int(t_now - state["t_start"]))
    h, m, s = elapsed // 3600, (elapsed % 3600) // 60, elapsed % 60

    return {
        "mode": "replay",
        "is_quali": False,
        "is_practice": False,
        "live_connected": False,
        "live_status": "",
        "replay_loading": state["replay_loading"],
        "replay_error": state["replay_error"],
        "selection": state["selection"],
        "session": state["session_name"],
        "race_clock": f"{h:02d}:{m:02d}:{s:02d}",
        "t_now": t_now,
        "t_start": state["t_start"],
        "t_end": state["t_end"],
        "lap": current_lap,
        "max_lap": state["max_lap"],
        "weather": w_info,
        "pit_loss_green": state["pit_loss_green"],
        "pit_loss_sc": state["pit_loss_sc"],
        "track_path": state["track_path"],
        "track_sectors": state["track_sectors"],
        "start_pos": state["start_pos"],
        "track_status": t_status,
        "rc_messages": rc_recent,
        "live_attempts": [],
        "drivers": rows,
    }


async def _startup_load():
    """Ładuje domyślną sesję asynchronicznie w tle, aby serwer odpowiadał natychmiast (healthcheck HF Spaces)."""
    async with load_lock:
        state["replay_loading"] = True
        state["replay_error"] = ""
        state["session_name"] = "Ładowanie domyślnej sesji FastF1..."
        try:
            await asyncio.to_thread(load_race)
        except Exception as e:
            state["replay_error"] = f"Nie udało się wczytać sesji startowej: {e}"
            state["session_name"] = "Wybierz sesję powyżej"
            print(state["replay_error"])
        finally:
            state["replay_loading"] = False


@app.on_event("startup")
async def startup_event():
    asyncio.create_task(_startup_load())


@app.get("/health")
def health_check():
    return {"ok": True, "loading": state["replay_loading"], "session": state["session_name"]}


@app.get("/")
def get_index():
    return FileResponse("index.html")


@app.get("/api/schedule/{year}")
async def get_schedule(year: int):
    if year in schedule_cache:
        return {"year": year, "events": schedule_cache[year]}
    try:
        def _fetch():
            sched = fastf1.get_event_schedule(year, include_testing=False)
            events = []
            for _, row in sched.iterrows():
                r_num = int(row["RoundNumber"]) if pd.notna(row["RoundNumber"]) else 0
                if r_num <= 0:
                    continue
                events.append({
                    "round": r_num,
                    "name": str(row["EventName"]),
                    "location": str(row.get("Location", "")),
                    "format": str(row.get("EventFormat", "conventional")),
                })
            return events
        events = await asyncio.to_thread(_fetch)
        schedule_cache[year] = events
        return {"year": year, "events": events}
    except Exception as e:
        return {"year": year, "events": [], "error": str(e)}


@app.post("/api/load_session")
async def api_load_session(payload: dict = Body(...)):
    year = int(payload.get("year", 2026))
    gp = str(payload.get("gp", "Qatar"))
    session_type = str(payload.get("session_type", "R"))

    if load_lock.locked():
        return {"ok": False, "error": "Trwa już ładowanie innej sesji..."}

    async with load_lock:
        state["replay_loading"] = True
        state["replay_error"] = ""
        # Zwolnij starą sesję przed wczytaniem nowej, aby nie przekroczyć 512 MB RAM (np. Render Free)
        state["drivers"] = {}
        state["weather"] = None
        gc.collect()
        try:
            await asyncio.to_thread(load_race, year, gp, session_type)
            return {"ok": True, "session": state["session_name"]}
        except Exception as e:
            err_msg = f"Nie udało się wczytać ({year} {gp} {session_type}): {e}"
            state["replay_error"] = err_msg
            print(err_msg)
            return {"ok": False, "error": err_msg}
        finally:
            state["replay_loading"] = False


def compact_ws_frame(frame: dict, cache: dict) -> dict:
    """Delta-kompresja ramki WebSocket: nie wysyła ponownie niezmiennych ciężkich pól (mapa, sektory, RC, stinty)."""
    out = dict(frame)

    for key in ("track_path", "track_sectors", "start_pos", "rc_messages"):
        if key in out:
            sig = json.dumps(out[key], sort_keys=True, separators=(",", ":"))
            if cache.get(key) == sig:
                out.pop(key, None)
            else:
                cache[key] = sig

    pi = out.get("practice_info")
    if isinstance(pi, dict) and "long_runs" in pi:
        lr_sig = json.dumps(pi["long_runs"], sort_keys=True, separators=(",", ":"))
        if cache.get("long_runs") == lr_sig:
            pi_copy = dict(pi)
            pi_copy.pop("long_runs", None)
            out["practice_info"] = pi_copy
        else:
            cache["long_runs"] = lr_sig

    drvs = out.get("drivers")
    if isinstance(drvs, list):
        drv_cache = cache.setdefault("drv_extra", {})
        compact_drvs = []
        for d in drvs:
            abbr = d.get("driver")
            d_copy = None
            for extra_key in ("tyre_stats", "practice_runs"):
                if extra_key in d:
                    ck = (abbr, extra_key)
                    sig = json.dumps(d[extra_key], sort_keys=True, separators=(",", ":"))
                    if drv_cache.get(ck) == sig:
                        if d_copy is None:
                            d_copy = dict(d)
                        d_copy.pop(extra_key, None)
                    else:
                        drv_cache[ck] = sig
            compact_drvs.append(d_copy if d_copy is not None else d)
        out["drivers"] = compact_drvs

    return out


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()
    mode = "replay"
    client_ver = state["replay_version"]
    t_now = state["t_start"]
    speed = 1.0
    playing = True
    tick = 0.5
    ws_cache = {}

    async def receiver():
        nonlocal mode, t_now, speed, playing
        try:
            while True:
                msg = await websocket.receive_json()
                if "mode" in msg:
                    new_mode = "live" if msg["mode"] == "live" else "replay"
                    if new_mode != mode:
                        ws_cache.clear()
                        if new_mode == "live":
                            live_client.active_clients += 1
                            live_client.ensure_started()
                        else:
                            live_client.active_clients = max(0, live_client.active_clients - 1)
                            live_client.stop_if_unused()
                        mode = new_mode
                if msg.get("reconnect_live") and mode == "live":
                    ws_cache.clear()
                    live_client.request_reconnect()
                if "playing" in msg:
                    playing = bool(msg["playing"])
                if "speed" in msg:
                    speed = float(msg["speed"])
                if "seek" in msg:
                    t_now = float(msg["seek"])
        except WebSocketDisconnect:
            pass

    recv_task = asyncio.create_task(receiver())
    try:
        while True:
            if mode == "live":
                frame = live_client.build_live_frame()
            else:
                if state["replay_version"] != client_ver:
                    client_ver = state["replay_version"]
                    t_now = state["t_start"]
                    ws_cache.clear()
                frame = build_frame(t_now)
                if playing and not state["replay_loading"] and state["drivers"]:
                    t_now += tick * speed
                    if t_now > state["t_end"]:
                        t_now = state["t_start"]
            await websocket.send_json(compact_ws_frame(frame, ws_cache))
            await asyncio.sleep(tick)
    except WebSocketDisconnect:
        if mode == "live":
            live_client.active_clients = max(0, live_client.active_clients - 1)
            live_client.stop_if_unused()
        recv_task.cancel()

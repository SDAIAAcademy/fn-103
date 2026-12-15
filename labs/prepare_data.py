# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy>=2.0"]
# ///
"""The synthetic log of a seawater desalination plant (the case organisation), and of a second plant for the capstone.

    uv run python prepare_data.py

Fixed seeds: the same bytes on every run. Everything is invented; no real plant, pump or person.
The planted problems are listed in solutions/answer_key.md. The embeddings of lab 2.4 are not
written here: _tools/make_embeddings.py computes them once from data/notes.json.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
SEED = 103

CHANNELS = ["flow_m3h", "pressure_bar", "power_kw", "current_a",
            "vibration_mms", "bearing_temp_c", "speed_rpm", "run_hours_k"]
TAGS = ["flow_m3h", "suction_bar", "discharge_bar", "dp_bar", "current_a", "power_kw",
        "vibration_mms", "bearing_temp_c", "feed_temp_c", "conductivity_us"]
KW_PER_AMP = 9.374  # sqrt(3) x 6.6 kV x power factor 0.82


def write_csv(name: str, header: list[str], rows, exact: bool = False) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    with open(DATA / name, "w", newline="\n", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(header)
        for row in rows:
            w.writerow([repr(float(v)) if exact and isinstance(v, (float, np.floating)) else v for v in row])


def write_json(name: str, obj) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    (DATA / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")


def pump_table(rng, n_intake: int, n_hp: int, n_transfer: int, worn: str | None):
    """One row per pump: the month's mean of eight channels. Three kinds of pump."""
    kinds = ["intake"] * n_intake + ["high-pressure"] * n_hp + ["transfer"] * n_transfer
    base = {  # flow, pressure, efficiency factor, vibration, bearing temp, speed
        "intake": (900, 4.0, 0.80, 2.0, 55, 990),
        "high-pressure": (420, 62.0, 0.83, 2.8, 66, 2980),
        "transfer": (600, 9.0, 0.78, 1.8, 50, 1485),
    }
    rows = []
    for i, kind in enumerate(kinds):
        f0, p0, eff, v0, t0, s0 = base[kind]
        flow = f0 * (1 + 0.06 * rng.standard_normal())
        pressure = p0 * (1 + 0.04 * rng.standard_normal())
        power = flow * pressure / 36.0 / eff * (1 + 0.02 * rng.standard_normal())  # hydraulic kW over efficiency
        volts = 6.6 if kind == "high-pressure" else 0.4
        current = power / (np.sqrt(3) * volts * 0.82) * (1 + 0.01 * rng.standard_normal())
        hours = rng.uniform(2, 30)
        vibration = v0 + 0.03 * hours + 0.25 * rng.standard_normal()
        temp = t0 + 0.25 * hours + 1.5 * rng.standard_normal()
        speed = s0 + 6 * rng.standard_normal()
        name = f"P{i + 1:02d}"
        if name == worn:  # planted: one worn high-pressure pump
            hours, vibration, temp = 41.0, 7.1, 88.0
        rows.append([name, kind, round(flow, 1), round(pressure, 2), round(power, 1), round(current, 1),
                     round(vibration, 2), round(temp, 1), round(speed, 0), round(hours, 1)])
    return rows


def pumps() -> None:
    rng = np.random.default_rng(SEED)
    write_csv("pumps.csv", ["pump", "kind"] + CHANNELS, pump_table(rng, 12, 16, 12, worn="P22"))


def vibration_xy() -> None:
    """Pump P17: a two-axis vibration sensor mounted 30 degrees off. Planted for lab 1.2."""
    rng = np.random.default_rng(SEED + 1)
    n = 240
    true = np.column_stack([3.0 * rng.standard_normal(n), 0.8 * rng.standard_normal(n)])  # horizontal, vertical
    a = np.deg2rad(30)
    R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    measured = true @ R.T
    write_csv("vibration_xy.csv", ["vx_mms", "vy_mms"], [[round(x, 3), round(y, 3)] for x, y in measured])


def hourly() -> None:
    """High-pressure train A, 720 hours, ten tags. Two are computed from others (planted, lab 1.4)."""
    rng = np.random.default_rng(SEED + 2)
    n = 720
    t = np.arange(n)

    def smooth(scale, rho=0.9):
        e = rng.standard_normal(n)
        out = np.zeros(n)
        for i in range(1, n):
            out[i] = rho * out[i - 1] + e[i]
        return scale * out * np.sqrt(1 - rho ** 2)

    flow = 420 + 18 * np.sin(2 * np.pi * t / 24) + smooth(6)
    suction = 3.0 + smooth(0.15)
    discharge = 62 + 0.02 * (flow - 420) + smooth(1.2)
    current = 95 + 0.09 * (flow - 420) + 0.4 * (discharge - 62) + smooth(1.0)
    vibration = 2.8 + smooth(0.2) + 0.002 * (flow - 420)
    bearing = 66 + 0.004 * t + smooth(1.0)
    feed = 27 + 3 * np.sin(2 * np.pi * t / 720) + smooth(0.4)
    conductivity = 310 + 6 * (feed - 27) + smooth(8)
    dp = discharge - suction            # planted: a derived tag
    power = KW_PER_AMP * current        # planted: a derived tag
    cols = [flow, suction, discharge, dp, current, power, vibration, bearing, feed, conductivity]
    write_csv("hourly.csv", TAGS, zip(*cols), exact=True)


def daily(name: str, seed: int, days: int, a: float, b: float, noise: float) -> None:
    """Plant totals per day: flow (thousand cubic metres), two flow meters, energy (MWh)."""
    rng = np.random.default_rng(seed)
    t = np.arange(days)
    q = 10 + 2.6 * np.sin(2 * np.pi * t / 45) + 1.2 * rng.standard_normal(days)
    q = np.clip(q, 5.5, 14.5)
    ft_a = q * (1 + 0.0020 * rng.standard_normal(days))
    ft_b = q * (1 + 0.0020 * rng.standard_normal(days)) + 0.01
    energy = a + b * q ** 2 + noise * rng.standard_normal(days)
    write_csv(name, ["day", "flow_km3", "ft_a_km3", "ft_b_km3", "energy_mwh"],
              [[i + 1, round(q[i], 3), round(ft_a[i], 3), round(ft_b[i], 3), round(energy[i], 2)] for i in range(days)])


def alarms() -> None:
    rates = {"detection_rate": 0.95, "false_alarm_rate": 0.04, "fault_rate": 0.01,
             "unit": "one pump on one day",
             "note": "Stated by the supplier of the vibration alarm. Synthetic."}
    write_json("alarm_rates.json", rates)
    rng = np.random.default_rng(SEED + 4)
    rows = []
    for day in range(1, 366):
        fault = rng.random(40) < rates["fault_rate"]
        alarm = np.where(fault, rng.random(40) < rates["detection_rate"], rng.random(40) < rates["false_alarm_rate"])
        rows += [[day, f"P{p + 1:02d}", int(fault[p]), int(alarm[p])] for p in range(40)]
    write_csv("alarm_log.csv", ["day", "pump", "fault", "alarm"], rows)


def distributions() -> None:
    rng = np.random.default_rng(SEED + 5)
    counts = rng.binomial(40, 0.02, size=365)  # 40 pumps, each fails on a day with probability 0.02
    write_csv("failures_daily.csv", ["day", "failures"], [[i + 1, int(c)] for i, c in enumerate(counts)])
    noise = rng.normal(0.0, 0.12, size=2000)   # transmitter reading minus the reference gauge, bar
    write_csv("pressure_noise.csv", ["error_bar"], [[round(float(x), 4)] for x in noise])
    write_json("fault_types.json", {"types": ["bearing", "seal", "electrical", "other"],
                                    "probabilities": [0.45, 0.30, 0.15, 0.10]})
    write_json("downtime_model.json", {
        "failures_per_day": 0.8, "days": 30,
        "repair_hours": [2, 6, 12], "repair_probabilities": [0.5, 0.3, 0.2],
        "note": "Failures per day are Poisson; each failure takes one of three repair times. Synthetic."})


def models() -> None:
    """Lab 4.4: three sets of predicted fault-type probabilities, and one next-token distribution."""
    types = ["bearing", "seal", "electrical", "other"]
    truth = [0, 0, 1, 2, 0, 1, 3, 0]
    careful = [[0.70, 0.15, 0.10, 0.05], [0.60, 0.20, 0.10, 0.10], [0.20, 0.60, 0.10, 0.10], [0.10, 0.15, 0.65, 0.10],
               [0.55, 0.25, 0.10, 0.10], [0.25, 0.55, 0.10, 0.10], [0.30, 0.20, 0.10, 0.40], [0.65, 0.15, 0.10, 0.10]]
    hedged = [[0.25, 0.25, 0.25, 0.25]] * 8
    confident = [[0.97, 0.01, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01], [0.01, 0.97, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01],
                 [0.97, 0.01, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01], [0.97, 0.01, 0.01, 0.01]]
    write_json("fault_predictions.json", {"types": types, "truth": truth,
                                          "predictions": {"careful": careful, "hedged": hedged, "confident": confident}})
    write_json("next_token.json", {
        "context": "The bearing on pump P22 is",
        "tokens": ["worn", "hot", "noisy", "new", "fine", "blue"],
        "scores": [3.0, 2.2, 1.8, 0.5, 0.2, -2.0],
        "note": "Scores (logits) written by hand for the lab; no model produced them."})


NOTES = [  # fifteen topics, each written once in English and once in Arabic
    ("bearing", "High vibration on the high-pressure pump bearing; grease replaced and alignment checked.",
     "اهتزاز مرتفع في محمل مضخة الضغط العالي؛ تم تبديل الشحم وفحص المحاذاة."),
    ("seal", "Mechanical seal leaking on the intake pump; seal replaced.",
     "تسريب من مانع التسرب الميكانيكي في مضخة السحب؛ تم استبدال المانع."),
    ("membrane", "Reverse-osmosis membranes fouled; chemical cleaning carried out.",
     "انسداد أغشية التناضح العكسي؛ تم إجراء التنظيف الكيميائي."),
    ("filter", "Cartridge filters clogged; differential pressure high; filters changed.",
     "انسداد الفلاتر الخرطوشية وارتفاع فرق الضغط؛ تم تغيير الفلاتر."),
    ("motor", "Motor winding temperature too high; cooling fan cleaned.",
     "ارتفاع حرارة ملفات المحرك؛ تم تنظيف مروحة التبريد."),
    ("flowmeter", "Flow meter reading drifts against the second meter; recalibrated.",
     "قراءة عداد التدفق تنحرف عن العداد الثاني؛ تمت إعادة المعايرة."),
    ("pressure", "Pressure transmitter reads low against the reference gauge; transmitter replaced.",
     "مرسل الضغط يقرأ أقل من مقياس المرجع؛ تم استبدال المرسل."),
    ("dosing", "Antiscalant dosing pump stopped; air removed from the suction line.",
     "توقفت مضخة حقن مانع الترسبات؛ تمت إزالة الهواء من خط السحب."),
    ("valve", "Control valve stuck half open; actuator serviced.",
     "صمام التحكم عالق نصف مفتوح؛ تمت صيانة المشغل."),
    ("power", "Power supply tripped during the night; breaker reset and load checked.",
     "انقطعت التغذية الكهربائية ليلاً؛ تمت إعادة القاطع وفحص الحمل."),
    ("conductivity", "Product water conductivity rising; one pressure vessel isolated.",
     "ارتفاع موصلية المياه المنتجة؛ تم عزل أحد أوعية الضغط."),
    ("intake", "Seaweed blocking the intake screen; screen cleaned by divers.",
     "أعشاب بحرية تسد مصفاة المأخذ؛ نظف الغواصون المصفاة."),
    ("oil", "Oil level low in the gearbox; oil topped up and leak traced.",
     "انخفاض مستوى الزيت في علبة التروس؛ تمت إضافة الزيت وتتبع التسريب."),
    ("alarm", "Vibration alarm raised with no fault found; alarm threshold reviewed.",
     "صدر إنذار الاهتزاز دون وجود عطل؛ تمت مراجعة حد الإنذار."),
    ("energy", "Energy use per cubic metre higher than last month; energy recovery device inspected.",
     "استهلاك الطاقة لكل متر مكعب أعلى من الشهر الماضي؛ تم فحص جهاز استرجاع الطاقة."),
]
QUERIES = [  # each query has one topic that answers it
    ("en", "bearing", "Which notes are about a pump that shakes too much?"),
    ("en", "membrane", "membrane cleaning"),
    ("en", "flowmeter", "two meters that disagree about the flow"),
    ("ar", "seal", "تسريب ماء من المضخة"),
    ("ar", "power", "انقطاع الكهرباء"),
    ("ar", "conductivity", "ملوحة الماء المنتج مرتفعة"),
]


def notes() -> None:
    items = []
    for i, (topic, en, ar) in enumerate(NOTES):
        items.append({"id": f"N{2 * i + 1:02d}", "lang": "en", "topic": topic, "text": en})
        items.append({"id": f"N{2 * i + 2:02d}", "lang": "ar", "topic": topic, "text": ar})
    queries = [{"id": f"Q{i + 1}", "lang": lang, "topic": topic, "text": text} for i, (lang, topic, text) in enumerate(QUERIES)]
    write_json("notes.json", {"notes": items, "queries": queries,
                              "note": "Synthetic maintenance notes. Embeddings: notes_embeddings.npz, written by _tools/make_embeddings.py."})


def capstone() -> None:
    """The second plant of the capstone: its own seed and its own numbers."""
    rng = np.random.default_rng(2103)
    (DATA / "capstone").mkdir(parents=True, exist_ok=True)
    write_csv("capstone/pumps.csv", ["pump", "kind"] + CHANNELS, pump_table(rng, 10, 14, 12, worn="P07"))
    daily("capstone/daily.csv", 2104, 120, a=9.0, b=0.42, noise=1.5)
    write_json("capstone/alarm.json", {"detection_rate": 0.90, "false_alarm_rate": 0.06, "fault_rate": 0.02,
                                              "unit": "one pump on one day", "note": "Synthetic."})


def main() -> None:
    pumps()
    vibration_xy()
    hourly()
    daily("daily.csv", SEED + 3, 90, a=14.0, b=0.35, noise=1.2)
    alarms()
    distributions()
    models()
    notes()
    capstone()
    print("wrote", len(list(DATA.rglob("*.*"))), "files under", DATA.name + "/")


if __name__ == "__main__":
    main()

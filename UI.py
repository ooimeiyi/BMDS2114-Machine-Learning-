"""
Streamlit UI for BDRoadRisk accident severity prediction.

Run preprocessing.py and the model scripts first, then launch this app with:
    streamlit run UI.py

Sidebar : model selection (KNN / Random Forest / XGBoost / MLP) and a button to compare all modelsstr
Tab 1   : Prediction  - enter the 14 model input features and see the predicted severity
          and an animation (crash for Major, safe driving otherwise) of the selected vehicle type
Tab 2   : Model comparison - accuracy, precision, recall, F1 of the models (overall, per class, per stage)
Tab 3   : EDA - exploratory charts of the raw data (built from a random sample of the CSV)
Tab 4   : Major scenarios - auto-generated inputs the model predicts as Major
Tab 5   : Feature signal - which features move the Major prediction
"""
import calendar
import json
import math
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# Importing this module is also needed to load preprocessor.joblib (it holds the Preprocessor class).
from preprocessing import CSV_PATH, FEATURES, NOMINAL, ORDINAL, TARGET, TARGET_MAP, TARGET_NAMES

# ----------------------------------------------------------------------------
# File locations (edit if your files are somewhere else)
# ----------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
PRE_PATH = HERE / "data" / "processed" / "preprocessor.joblib"
MLP_DIR = HERE / "results" / "mlp"
MLP_STAGES = {
    "Baseline": MLP_DIR / "baseline",
    "Fine-tuned": MLP_DIR / "tuned",
}
MLP_TUNED_MODEL = MLP_STAGES["Fine-tuned"] / "final_model.joblib"
MLP_BASELINE_MODEL = MLP_STAGES["Baseline"] / "final_model.joblib"
MODELS = {
    "KNN (Baseline)": {
        "model": HERE / "results" / "knn" / "knn_baseline.joblib",
        "summary": HERE / "results" / "knn" / "knn_results_summary.csv",
        "per_class": HERE / "results" / "knn" / "knn_per_class.csv",
    },
    "Random Forest": {
        "model": HERE / "results" / "random_forest_full" / "rf_fine_tuned.joblib",
        "summary": HERE / "results" / "random_forest_full" / "rf_results_summary.csv",
        "per_class": HERE / "results" / "random_forest_full" / "rf_per_class.csv",
    },
    "XGBoost": {
        "model": HERE / "results" / "xgboost_final" / "xgb_fine_tuned.joblib",
        "threshold": HERE / "results" / "xgboost_final" / "xgb_major_threshold.json",
        "summary": HERE / "results" / "xgboost_final" / "xgb_results_summary.csv",
        "per_class": HERE / "results" / "xgboost_final" / "xgb_per_class.csv",
    },
     "MLP": {
        "model": HERE / "results" / "mlp" / "final_model.joblib",
        "summary": HERE / "results" / "mlp" / "results_summary.csv",
        "per_class": HERE / "results" / "mlp" / "per_class.csv",
    },
}
METRICS = ["Accuracy", "Precision", "Recall", "F1"]
SPEED_LIMITS = [30, 50, 80, 100, 120]
CLASS_COLORS = {"No_Accident": "#2e9e5b", "Minor": "#f0a30a", "Major": "#d64545"}

# Random scenarios (tabs 3 and 4) are drawn uniformly from these ranges / levels. Edit if needed.
SAMPLE_RANGES = {"latitude": (20.6, 26.6), "longitude": (88.0, 92.7),
                 "temperature_celsius": (10.0, 40.0), "visibility_km": (0.5, 20.0)}
CATEGORICAL_NUM = {"speed_limit_zone": SPEED_LIMITS, "month": list(range(1, 13))}
CAT_LEVELS = {**ORDINAL, **NOMINAL}
ALL_FEATURES = list(SAMPLE_RANGES) + list(CATEGORICAL_NUM) + list(CAT_LEVELS)
MAJOR = 2                       # class code of Major
N_SCENARIOS = 20_000            # random scenarios scored per model

EDA_PATH = HERE / "data" / "processed" / "eda_sample.csv"   # created once from the raw CSV
EDA_FRAC = 0.02                 # share of raw rows kept for the EDA charts (about 200k of 10M)
CLASS_ORDER = list(TARGET_NAMES.values())
CLASS_SCALE = alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()))
NAME_MAP = {k: TARGET_NAMES[v] for k, v in TARGET_MAP.items()}

st.set_page_config(page_title="BDRoadRisk", page_icon="🚦", layout="wide")


@st.cache_resource
def load_preprocessor():
    return joblib.load(PRE_PATH) if PRE_PATH.exists() else None


@st.cache_resource
def load_model(path):
    return joblib.load(path) if Path(path).exists() else None


# ----------------------------------------------------------------------------
# Sidebar: model selection
# ----------------------------------------------------------------------------
comparison_only = st.session_state.get("comparison_only", False)
st.sidebar.header("Model")
model_name = st.sidebar.radio("Choose a model", list(MODELS))
st.sidebar.caption("Select a model for prediction or comparison.")
if comparison_only:
    if st.sidebar.button("Back to model workspace", key="close_model_comparison"):
        st.session_state["comparison_only"] = False
        st.rerun()
else:
    if st.sidebar.button("Compare all models", type="primary", key="open_model_comparison"):
        st.session_state["comparison_only"] = True
        st.rerun()

pre = load_preprocessor()
model = load_model(str(MODELS[model_name]["model"]))
model_file = MODELS[model_name]["model"]
model_mtime = model_file.stat().st_mtime if model_file.exists() else 0.0

st.title("🚦 BDRoadRisk - Accident Severity")
if not comparison_only:
    tab_predict, tab_compare, tab_major, tab_signal = st.tabs(
        ["Prediction", "Model comparison", "Major scenarios", "Feature signal"])


# ----------------------------------------------------------------------------
# Tab 1: input features -> predicted severity
# ----------------------------------------------------------------------------
def pretty(name):
    return name.replace("_", " ").capitalize()


def pick(col, label, options):
    return col.selectbox(label, options, key=label)


# Charts are fixed: no zoom, pan or selection (plain Altair charts without .interactive()).
def probability_chart(df):
    base = alt.Chart(df).encode(
        x=alt.X("Class:N", sort=None, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None))
    bars = base.mark_bar().encode(color=alt.Color(
        "Class:N", legend=None,
        scale=alt.Scale(domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()))))
    labels = base.mark_text(dy=-8, fontSize=13).encode(text=alt.Text("Probability:Q", format=".1%"))
    return (bars + labels).properties(width=460, height=300)


def hbar(df, cat, val, color, fmt, width=460):
    """Fixed horizontal bar chart, longest bar first, value printed at the end of each bar."""
    base = alt.Chart(df).encode(
        y=alt.Y(f"{cat}:N", sort="-x", title=None),
        x=alt.X(f"{val}:Q", title=None, axis=alt.Axis(format=fmt),
                scale=alt.Scale(domainMin=0, domainMax=float(df[val].max()) * 1.25 or 1)))
    bars = base.mark_bar(color=color)
    labels = base.mark_text(align="left", dx=4).encode(text=alt.Text(f"{val}:Q", format=fmt))
    return (bars + labels).properties(width=width, height=24 * len(df) + 10)


def predict_major(model, pre, raw):
    """Class probabilities for raw feature rows. Returns (probabilities, class codes)."""
    X = pre.transform_raw(raw)
    names = getattr(model, "feature_names_in_", None)
    if names is not None:
        X = X[list(names)]
    return model.predict_proba(X), [int(c) for c in model.classes_]


def class_predictions(proba, classes, selected_model):
    """Apply XGBoost's saved Major cutoff while preserving argmax for other models."""
    pred = np.asarray(classes)[np.asarray(proba).argmax(axis=1)]
    threshold_path = MODELS.get(selected_model, {}).get("threshold")
    if threshold_path and threshold_path.exists():
        threshold = float(json.loads(threshold_path.read_text(encoding="utf-8"))["threshold"])
        class_array = np.asarray(classes)
        major_col = int(np.where(class_array == MAJOR)[0][0])
        below = np.asarray(proba)[:, major_col] < threshold
        other_cols = np.where(class_array != MAJOR)[0]
        pred[below] = class_array[other_cols[np.asarray(proba)[below][:, other_cols].argmax(axis=1)]]
    return pred


def random_scenarios(n, seed):
    rng = np.random.default_rng(seed)
    data = {c: rng.uniform(lo, hi, n) for c, (lo, hi) in SAMPLE_RANGES.items()}
    for c, levels in {**CATEGORICAL_NUM, **CAT_LEVELS}.items():
        data[c] = rng.choice(levels, n)
    return pd.DataFrame(data)


@st.cache_data(show_spinner="Scoring random scenarios...")
def score_random_scenarios(model_name, mtime, seed, n):
    """Random raw inputs + the model's Major probability and predicted class (cached)."""
    raw = random_scenarios(n, seed)
    proba, classes = predict_major(load_model(str(MODELS[model_name]["model"])), load_preprocessor(), raw)
    raw["Major probability"] = proba[:, classes.index(MAJOR)]
    raw["Predicted"] = [TARGET_NAMES[int(code)] for code in class_predictions(proba, classes, model_name)]
    return raw


def common_conditions(scen, group):
    """Per categorical feature: the level that is most common among the Major scenarios."""
    rows = []
    for c in list(CAT_LEVELS) + list(CATEGORICAL_NUM):
        g = group[c].astype(str).value_counts(normalize=True)
        a = scen[c].astype(str).value_counts(normalize=True)
        level = g.index[0]
        rows.append({"Feature": c, "Most common level": level, "Share in Major scenarios": g.iloc[0],
                     "Share in all scenarios": a[level], "Lift": g.iloc[0] / a[level]})
    return pd.DataFrame(rows).sort_values("Lift", ascending=False)


def level_effects(scen):
    """Average Major probability for every level of every feature (numbers are cut into 4 bins)."""
    rows = []
    for c in ALL_FEATURES:
        key = pd.cut(scen[c], bins=4).astype(str) if c in SAMPLE_RANGES else scen[c].astype(str)
        for level, value in scen.groupby(key)["Major probability"].mean().items():
            rows.append({"Feature": c, "Level": level, "Avg Major probability": value})
    return pd.DataFrame(rows)


def grouped_importance(model, pre):
    """The model's own importance, summed over the encoded columns of each original feature."""
    if not hasattr(model, "feature_importances_"):
        return None
    cols = list(getattr(model, "feature_names_in_", pre.columns_))
    out = {}
    for col, v in zip(cols, model.feature_importances_):
        base = next((k for k in NOMINAL if col.startswith(k + "_")), None)
        if base is None and col.endswith(("_sin", "_cos")):
            base = col.rsplit("_", 1)[0]
        out[base or col] = out.get(base or col, 0.0) + float(v)
    return pd.DataFrame({"Feature": list(out), "Importance": list(out.values())})


def sensitivity(model, pre, row):
    """Major probability when ONE feature of the current input is changed to each of its values."""
    variants = []
    for c in row:
        if c in SAMPLE_RANGES:
            values = [float(v) for v in np.round(np.linspace(*SAMPLE_RANGES[c], 7), 2)]
        else:
            values = {**CATEGORICAL_NUM, **CAT_LEVELS}[c]
        variants += [(c, v, {**row, c: v}) for v in values]
    proba, classes = predict_major(model, pre, pd.DataFrame([r for _, _, r in variants]))
    return pd.DataFrame({"Feature": [c for c, _, _ in variants], "Value": [str(v) for _, v, _ in variants],
                         "Major probability": proba[:, classes.index(MAJOR)]})


# ---- result animation (inline SVG + CSS, shown in an iframe) ------------------
VEHICLE_COLORS = {            # body colour, accent colour for the vehicle in the input
    "Car": ("#2f80ed", "#1b4f9c"), "Truck": ("#e67e22", "#a04f0b"),
    "Motorcycle": ("#c0392b", "#7b241c"), "Bus": ("#f1c40f", "#b7950b"),
    "Van": ("#16a085", "#0b5345"),
}
OTHER_COLORS = ("#c0392b", "#7b241c")   # colour of the second vehicle in a crash
GLASS = "#d6ecff"


def _wheel(cx, cy, r):
    return (f'<g transform="translate({cx},{cy})"><g class="wheel"><circle r="{r}" fill="#222"/>'
            f'<circle r="{r * 0.58:.1f}" fill="#cfd3d7"/>'
            f'<line x1="{-r * 0.5:.1f}" y1="0" x2="{r * 0.5:.1f}" y2="0" stroke="#7d8389" stroke-width="2"/>'
            f'<line x1="0" y1="{-r * 0.5:.1f}" x2="0" y2="{r * 0.5:.1f}" stroke="#7d8389" stroke-width="2"/>'
            f'<circle r="2.5" fill="#222"/></g></g>')


def vehicle_svg(kind, colors):
    """A vehicle of the given type facing right (viewBox 200 x 100, wheels touch y = 88)."""
    body, accent = colors
    lamp = (
        '<path class="headlight-beam" d="M{x} {y} l110 -15 v34 Z"/>'
        '<circle class="headlight-bulb" cx="{x}" cy="{y}" r="3.2" fill="#ffd54a"/>'
    )
    if kind == "Truck":
        parts = (f'<rect x="6" y="74" width="184" height="5" fill="#444"/>'
                 f'<rect x="6" y="14" width="112" height="60" rx="3" fill="#f4f4f4" stroke="#b8b8b8" stroke-width="1.5"/>'
                 f'<rect x="6" y="50" width="112" height="7" fill="{accent}"/>'
                 f'<path d="M122 76 V38 Q122 33 128 33 H158 L184 56 Q190 59 190 65 V76 Z" fill="{body}"/>'
                 f'<polygon points="130,39 156,39 174,56 130,56" fill="{GLASS}"/>'
                 + lamp.format(x=186, y=66)
                 + _wheel(32, 77, 11) + _wheel(80, 77, 11) + _wheel(158, 77, 11))
    elif kind == "Motorcycle":
        parts = (f'<line x1="46" y1="72" x2="92" y2="64" stroke="#444" stroke-width="5" stroke-linecap="round"/>'
                 f'<rect x="84" y="56" width="30" height="20" rx="3" fill="#555"/>'
                 f'<line x1="62" y1="76" x2="104" y2="76" stroke="#aaa" stroke-width="5" stroke-linecap="round"/>'
                 f'<line x1="134" y1="48" x2="156" y2="72" stroke="#888" stroke-width="5" stroke-linecap="round"/>'
                 f'<path d="M96 46 Q116 34 136 46 L138 58 H100 Z" fill="{body}"/>'
                 f'<path d="M60 50 Q80 42 98 48 L96 56 H60 Z" fill="#222"/>'
                 f'<line x1="130" y1="40" x2="144" y2="38" stroke="#333" stroke-width="5" stroke-linecap="round"/>'
                    + lamp.format(x=147, y=46) +
                 f'<line x1="84" y1="46" x2="104" y2="68" stroke="#2c3e50" stroke-width="7" stroke-linecap="round"/>'
                 f'<path d="M80 46 L88 22 Q94 17 100 22 L108 44 Z" fill="#2c3e50"/>'
                 f'<line x1="102" y1="28" x2="134" y2="40" stroke="#2c3e50" stroke-width="5" stroke-linecap="round"/>'
                 f'<circle cx="96" cy="12" r="9" fill="{accent}"/><rect x="96" y="10" width="9" height="5" rx="2" fill="{GLASS}"/>'
                 + _wheel(46, 72, 16) + _wheel(156, 72, 16))
    elif kind == "Bus":
        wins = "".join(f'<rect x="{x}" y="22" width="22" height="20" rx="2" fill="{GLASS}"/>' for x in (12, 38, 64, 90))
        parts = (f'<rect x="4" y="14" width="188" height="62" rx="8" fill="{body}"/>' + wins
                 + f'<rect x="118" y="22" width="22" height="54" rx="2" fill="#bfe0f5" stroke="{accent}" stroke-width="1.5"/>'
                 f'<line x1="129" y1="22" x2="129" y2="76" stroke="{accent}" stroke-width="1.5"/>'
                 f'<path d="M150 22 H180 Q187 22 187 30 V46 H150 Z" fill="{GLASS}"/>'
                 f'<rect x="4" y="54" width="188" height="6" fill="{accent}"/>'
                 + lamp.format(x=188, y=66) + _wheel(46, 77, 11) + _wheel(146, 77, 11))
    elif kind == "Van":
        parts = (f'<path d="M8 76 V30 Q8 24 14 24 H126 Q132 24 136 28 L168 50 H186 Q194 50 194 58 V76 Z" fill="{body}"/>'
                 f'<polygon points="132,32 138,32 160,48 132,48" fill="{GLASS}"/>'
                 f'<rect x="100" y="34" width="26" height="14" rx="2" fill="{GLASS}"/>'
                 f'<line x1="96" y1="26" x2="96" y2="74" stroke="{accent}" stroke-width="2"/>'
                 f'<rect x="8" y="56" width="186" height="5" fill="{accent}"/>'
                 f'<rect x="8" y="48" width="4" height="8" fill="#e74c3c"/>'
                 + lamp.format(x=190, y=60) + _wheel(46, 77, 11) + _wheel(150, 77, 11))
    else:   # Car
        parts = (f'<path d="M10 76 V56 Q10 52 16 51 L48 48 L64 28 H118 L146 49 L184 54 Q192 56 192 63 V76 Z" fill="{body}"/>'
                 f'<polygon points="58,46 68,32 88,32 88,46" fill="{GLASS}"/>'
                 f'<polygon points="94,32 116,32 138,46 94,46" fill="{GLASS}"/>'
                 f'<line x1="91" y1="32" x2="91" y2="74" stroke="{accent}" stroke-width="2"/>'
                 f'<rect x="10" y="58" width="5" height="7" fill="#e74c3c"/>'
                 + lamp.format(x=187, y=62) + _wheel(52, 76, 12) + _wheel(150, 76, 12))
    return f'<svg viewBox="0 0 200 100" width="170" height="85">{parts}</svg>'


def _boom_svg():
    def star(cx, cy, outer, inner, n=14):
        pts = []
        for i in range(2 * n):
            r, a = (outer if i % 2 == 0 else inner), math.pi * i / n
            pts.append(f"{cx + r * math.sin(a):.1f},{cy - r * math.cos(a):.1f}")
        return " ".join(pts)
    return ('<svg viewBox="0 0 190 190" width="190" height="190">'
            f'<polygon points="{star(95, 95, 92, 52)}" fill="#e74c3c"/>'
            f'<polygon points="{star(95, 95, 68, 40, 12)}" fill="#ffb300"/>'
            f'<polygon points="{star(95, 95, 44, 28, 10)}" fill="#fff59d"/>'
            '<text x="95" y="106" text-anchor="middle" font-family="Impact, Arial Black, sans-serif" font-size="34" '
            'font-weight="900" fill="#fff" stroke="#b71c1c" stroke-width="5" paint-order="stroke">BOOM!</text></svg>')


_STYLE = """
html,body{margin:0;background:transparent;font-family:system-ui,-apple-system,Segoe UI,sans-serif}
.scene{position:relative;width:640px;max-width:100%;height:230px;margin:0 auto;overflow:hidden;border-radius:14px;
  background:linear-gradient(#8ccbff,#e8f5ff 66%)}
.scene.night {
  background:
    radial-gradient(circle at 12% 17%, #fff 1px, transparent 2px),
    radial-gradient(circle at 26% 30%, #b9d6ff 1px, transparent 2px),
    radial-gradient(circle at 42% 11%, #fff 1px, transparent 2px),
    radial-gradient(circle at 58% 25%, #b9d6ff 1px, transparent 2px),
    radial-gradient(circle at 85% 15%, #fff 1px, transparent 2px),
    linear-gradient(#10182e, #314767 66%);
}
.night .road { background: #292e39; }

.scene.evening {
  background: linear-gradient(#514275, #d87987 38%, #ffc47d 66%);
}
.evening .road {background: #3d3745;}

.celestial {
  position: absolute;
  top: 6px;
  left: 70%;
  font-size: 34px;
  line-height: 1;
}
.stage{position:absolute;inset:0}
.road{position:absolute;left:0;right:0;bottom:0;height:84px;background:#4a4f57}
.road::before{content:"";position:absolute;left:0;right:0;top:0;height:4px;background:#2f3338}
.lane{position:absolute;left:0;right:0;bottom:36px;height:5px;
  background:repeating-linear-gradient(90deg,#f5f5f5 0 34px,transparent 34px 68px)}
.veh{position:absolute;bottom:74px;width:170px;height:85px}
.veh svg{display:block}
.flip svg{transform:scaleX(-1)}
.wheel{transform-box:fill-box;transform-origin:center;animation:spin .45s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.tag{position:absolute;left:10px;top:8px;font-size:13px;font-weight:600;color:#33475b;background:rgba(255,255,255,.75);
  padding:2px 10px;border-radius:12px;z-index:5}
.note{position:absolute;right:10px;top:8px;font-size:13px;font-weight:700;padding:2px 10px;border-radius:12px;z-index:5}

/* Weather overlays */
.weather-rain::after,
.weather-storm::after,
.weather-fog::after {
  content: "";
  position: absolute;
  inset: 0;
  pointer-events: none;
  z-index: 3;
}

.weather-rain::after,
.weather-storm::after {
  background: linear-gradient(
    115deg, transparent 44%, rgba(225, 240, 255, .52) 50%, transparent 56%
  ) 0 0 / 17px 29px;
  animation: rain-fall .55s linear infinite;
}

.weather-storm::after {
  background-color: rgba(19, 29, 51, .38);
  background-size: 11px 20px;
  animation-duration: .25s;
}

.weather-fog::after {
  background: linear-gradient(
    0deg, transparent 8%, rgba(234, 241, 246, .78) 48%, rgba(234, 241, 246, .28) 90%
  );
}

@keyframes rain-fall {
  to { background-position: -17px 29px; }
}

/* Dry uses the existing asphalt. Wet, icy and damaged have separate textures. */
.surface-wet .road { background: linear-gradient(#353d49, #60788a, #394552); }
.surface-icy .road { background: linear-gradient(#738a9b, #a9c7d8, #647e92); }
.surface-damaged .road {
  background: repeating-linear-gradient(
    156deg, #45434a 0 38px, #25242a 39px 41px, #555259 42px 72px
  );
}

/* Good uses the existing lane markings. Fair and poor show more wear. */
.quality-fair .lane { opacity: .68; }
.quality-poor .lane { opacity: .38; }
.quality-poor .road::after {
  content: "";
  position: absolute;
  inset: 12px 0 5px;
  background:
    radial-gradient(ellipse at 22% 65%, #25262a 0 15px, transparent 17px),
    radial-gradient(ellipse at 68% 28%, #25262a 0 11px, transparent 13px),
    radial-gradient(ellipse at 86% 73%, #25262a 0 18px, transparent 20px);
}

/* Lights move with the vehicle and flip with the oncoming vehicle. */
.veh > svg { overflow: visible; }
.headlight-beam { display: none; }
.headlights .headlight-beam {
  display: inline;
  fill: #fff3af;
  opacity: .30;
}
.headlights .headlight-bulb {fill: #fff8d2;filter: drop-shadow(0 0 4px #ffe36e);}
"""

_CRASH_CSS = """
.vehA{left:-180px;animation:vehA 5s linear infinite}
.vehB{left:650px;animation:vehB 5s linear infinite}
@keyframes vehA{0%{left:-180px;opacity:0;transform:rotate(0)}3%{opacity:1}38%{left:160px;transform:rotate(0)}
 41%{left:148px;transform:rotate(-4deg)}48%{left:96px;transform:rotate(-10deg)}55%{left:104px;transform:rotate(-7deg)}
 90%{left:104px;opacity:1;transform:rotate(-7deg)}100%{left:104px;opacity:0;transform:rotate(-7deg)}}
@keyframes vehB{0%{left:650px;opacity:0;transform:rotate(0)}3%{opacity:1}38%{left:310px;transform:rotate(0)}
 41%{left:322px;transform:rotate(4deg)}48%{left:374px;transform:rotate(10deg)}55%{left:366px;transform:rotate(7deg)}
 90%{left:366px;opacity:1;transform:rotate(7deg)}100%{left:366px;opacity:0;transform:rotate(7deg)}}
.boom{position:absolute;left:320px;top:100px;width:0;height:0;z-index:4}
.boom svg{position:absolute;left:-95px;top:-95px;opacity:0;animation:boom 5s linear infinite}
@keyframes boom{0%,38%{opacity:0;transform:scale(.1) rotate(0)}41%{opacity:1;transform:scale(1.25) rotate(8deg)}
 48%{opacity:1;transform:scale(1) rotate(-4deg)}75%{opacity:1;transform:scale(1.06) rotate(2deg)}
 88%{opacity:0;transform:scale(1.12)}100%{opacity:0}}
.flash{position:absolute;inset:0;background:#fff;opacity:0;z-index:6;animation:flash 5s linear infinite}
@keyframes flash{0%,38%{opacity:0}40%{opacity:.85}47%{opacity:0}100%{opacity:0}}
.stage{animation:shake 5s linear infinite}
@keyframes shake{0%,39%{transform:none}41%{transform:translate(-7px,3px)}43%{transform:translate(7px,-3px)}
 45%{transform:translate(-4px,2px)}47%{transform:translate(3px,-2px)}49%,100%{transform:none}}
.puff{position:absolute;top:118px;width:46px;height:46px;border-radius:50%;background:rgba(80,80,80,.6);opacity:0;
  z-index:3;animation:puff 5s linear infinite}
@keyframes puff{0%,40%{opacity:0;transform:translateY(0) scale(.3)}47%{opacity:.75}
 85%{opacity:0;transform:translateY(var(--dy)) scale(1.8)}100%{opacity:0}}
.note{color:#fff;background:#d64545}
"""

_SAFE_CSS = """
.lane{animation:lane .6s linear infinite}
@keyframes lane{to{background-position:-68px 0}}
.vehS {left: calc(50% - 85px);bottom: 32px;animation: bob .35s ease-in-out infinite alternate}
@keyframes bob{from{transform:translateY(0)}to{transform:translateY(-2px)}}
.deco{position:absolute;line-height:1;animation:deco linear infinite}
@keyframes deco{from{left:670px}to{left:-80px}}
.note{color:#fff;background:#2e9e5b}
"""


def animation_html(kind, major, conditions):
    """Render the selected road and weather with the predicted outcome."""
    kind = kind if kind in VEHICLE_COLORS else "Car"

    time_of_day = conditions["time_of_day"]
    weather = conditions["weather_condition"]
    surface = conditions["road_surface"]
    quality = conditions["road_quality"]
    light = conditions["light_condition"]

    night = time_of_day == "Night"
    evening = time_of_day == "Evening"
    headlights_on = (
        night or evening
        or light in {"Dusk_Dawn", "Dark_Lit", "Dark_Unlit"}
        or weather in {"Rain", "Fog", "Storm"}
    )

    scene_classes = [
        "scene",
        f"weather-{weather.lower()}",
        f"surface-{surface.lower()}",
        f"quality-{quality.lower()}",
    ]
    if headlights_on:
        scene_classes.append("headlights")

    sky = ""
    if night:
        scene_classes.append("night")
        if weather == "Clear":
            sky = '<div class="celestial" aria-hidden="true">🌙</div>'
    elif evening:
        scene_classes.append("evening")
        if weather == "Clear":
            sky = '<div class="celestial" aria-hidden="true">🌅</div>'
    elif weather == "Clear" and not major:
        sky = '<div class="celestial" aria-hidden="true">☀️</div>'

    scene_class = " ".join(scene_classes)
    mine = vehicle_svg(kind, VEHICLE_COLORS[kind])

    if major:
        other = vehicle_svg(kind, OTHER_COLORS)
        puffs = "".join(
            f'<div class="puff" style="left:{x}px;--dy:{dy}px"></div>'
            for x, dy in ((292, -70), (328, -92), (362, -60))
        )
        body = (
            '<div class="flash"></div><div class="stage">'
            '<div class="road"><div class="lane"></div></div>'
            f'<div class="veh vehA">{mine}</div>'
            f'<div class="veh vehB flip">{other}</div>{puffs}'
            f'<div class="boom">{_boom_svg()}</div></div>'
            f'<div class="tag">{kind}</div><div class="note">Major accident</div>'
        )
        css = _STYLE + _CRASH_CSS
    else:
        decorations = [
            ("🌳", 84, 54, 5, 0),
            ("🌳", 84, 44, 5, 2.4),
            ("🪧", 84, 30, 5, 4),
        ]
        if not night:
            sky = '<div class="celestial" aria-hidden="true">☀️</div>'
            decorations.extend([
                ("☁️", 140, 46, 17, 3),
                ("☁️", 168, 38, 23, 11),
                ("☁️", 118, 34, 29, 20),
            ])

        scenery = "".join(
            f'<div class="deco" style="bottom:{b}px;font-size:{s}px;'
            f'animation-duration:{d}s;animation-delay:-{delay}s">{emoji}</div>'
            for emoji, b, s, d, delay in decorations
        )
        body = (
            f'<div class="stage">{scenery}'
            '<div class="road"><div class="lane"></div></div>'
            f'<div class="veh vehS">{mine}</div></div>'
            f'<div class="tag">{kind}</div><div class="note">Safe journey ✔</div>'
        )
        css = _STYLE + _SAFE_CSS

    return f"<style>{css}</style><div class='{scene_class}'>{sky}{body}</div>"


# ---- EDA helpers (all charts are fixed: no zoom or pan) ----------------------
def build_eda_sample():
    """One pass over the raw CSV: keep a random EDA_FRAC of the rows (features + severity)."""
    parts = []
    reader = pd.read_csv(CSV_PATH, usecols=FEATURES + [TARGET], chunksize=500_000,
                         keep_default_na=False, na_values=[""])
    for i, chunk in enumerate(reader):
        chunk[TARGET] = chunk[TARGET].str.strip().str.lower().map(NAME_MAP)
        parts.append(chunk.dropna(subset=[TARGET]).sample(frac=EDA_FRAC, random_state=42 + i))
    EDA_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(parts, ignore_index=True).to_csv(EDA_PATH, index=False)


@st.cache_data
def load_eda(mtime):
    df = pd.read_csv(EDA_PATH, keep_default_na=False, na_values=[""])
    df["Major"] = (df[TARGET] == "Major").astype(int)
    return df


def level_series(df, c):
    """Values of a categorical column as text (speed limit and month as whole numbers)."""
    if c in CATEGORICAL_NUM:
        return pd.to_numeric(df[c], errors="coerce").round().astype("Int64").astype(str)
    return df[c].astype(str)


def level_order(c):
    return [str(v) for v in CATEGORICAL_NUM[c]] if c in CATEGORICAL_NUM else list(CAT_LEVELS[c])


def class_balance_chart(df):
    counts = df[TARGET].value_counts().reindex(CLASS_ORDER).fillna(0).astype(int)
    frame = pd.DataFrame({"Class": counts.index, "Rows": counts.values})
    frame["Label"] = [f"{n:,} ({n / counts.sum():.1%})" for n in counts.values]
    base = alt.Chart(frame).encode(x=alt.X("Class:N", sort=CLASS_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
                                   y=alt.Y("Rows:Q", title="Rows"))
    bars = base.mark_bar().encode(color=alt.Color("Class:N", scale=CLASS_SCALE, legend=None))
    labels = base.mark_text(dy=-8).encode(text="Label:N")
    return (bars + labels).properties(width=460, height=300)


def numeric_charts(df, c, bins=25):
    """Row counts and severity mix per value range of a numeric feature."""
    cut = pd.cut(df[c], bins=bins)
    g = df.groupby([cut, df[TARGET]], observed=False).size().rename("Count").reset_index()
    g.columns = ["bin", "Class", "Count"]
    g["start"], g["end"] = g["bin"].apply(lambda b: b.left), g["bin"].apply(lambda b: b.right)
    base = alt.Chart(g[["start", "end", "Class", "Count"]]).encode(
        x=alt.X("start:Q", title=c), x2="end:Q",
        color=alt.Color("Class:N", scale=CLASS_SCALE, legend=alt.Legend(title=None)))
    counts = base.mark_bar().encode(y=alt.Y("Count:Q", title="Rows")).properties(
        width=400, height=260, title="Rows per value range")
    share = base.mark_bar().encode(y=alt.Y("Count:Q", stack="normalize", axis=alt.Axis(format="%"),
                                           title="Share of rows")).properties(
        width=400, height=260, title="Severity mix per value range")
    return counts, share


def category_charts(df, c):
    """Row counts and severity mix per level of a categorical feature."""
    g = df.groupby([level_series(df, c), df[TARGET]]).size().rename("Count").reset_index()
    g.columns = ["Level", "Class", "Count"]
    base = alt.Chart(g).encode(
        x=alt.X("Level:N", sort=level_order(c), title=c, axis=alt.Axis(labelAngle=-30)),
        color=alt.Color("Class:N", scale=CLASS_SCALE, legend=alt.Legend(title=None)))
    counts = base.mark_bar().encode(y=alt.Y("Count:Q", title="Rows")).properties(
        width=400, height=260, title="Rows per level")
    share = base.mark_bar().encode(y=alt.Y("Count:Q", stack="normalize", axis=alt.Axis(format="%"),
                                           title="Share of rows")).properties(
        width=400, height=260, title="Severity mix per level")
    return counts, share


def major_rate_table(df, min_rows=200):
    """Actual share of Major rows for every feature level (numbers cut into 5 ranges)."""
    rows = []
    for c in ALL_FEATURES:
        key = pd.cut(df[c], bins=5).astype(str) if c in SAMPLE_RANGES else level_series(df, c)
        g = df.groupby(key)["Major"].agg(["mean", "size"])
        rows += [{"Condition": f"{c} = {lvl}", "Major rate": r["mean"], "Rows": int(r["size"])}
                 for lvl, r in g.iterrows() if r["size"] >= min_rows]
    return pd.DataFrame(rows)


def correlation_heatmap(df):
    cols = list(SAMPLE_RANGES) + list(CATEGORICAL_NUM) + ["Major"]
    corr = df[cols].apply(pd.to_numeric, errors="coerce").corr()
    long = corr.reset_index(names="A").melt(id_vars="A", var_name="B", value_name="Correlation")
    base = alt.Chart(long).encode(x=alt.X("B:N", sort=cols, title=None, axis=alt.Axis(labelAngle=-30)),
                                  y=alt.Y("A:N", sort=cols, title=None))
    rect = base.mark_rect().encode(color=alt.Color(
        "Correlation:Q", legend=None, scale=alt.Scale(domain=[-1, 0, 1], range=["#3b6ea5", "#f4f4f4", "#d64545"])))
    text = base.mark_text(fontSize=11).encode(text=alt.Text("Correlation:Q", format=".2f"))
    return (rect + text).properties(width=460, height=380)


# ---- model comparison helpers ------------------------------------------------
def read_model_summary(name):
    if name != "MLP":
        path = MODELS[name]["summary"]
        return pd.read_csv(path) if path.is_file() else pd.DataFrame()

    frames = []
    for stage, folder in MLP_STAGES.items():
        path = folder / "results_summary.csv"
        if path.is_file():
            frame = pd.read_csv(path).drop(columns=["Version"], errors="ignore")
            frames.append(frame.assign(Model=stage))

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def read_model_per_class(name):
    if name != "MLP":
        path = MODELS[name]["per_class"]
        return pd.read_csv(path, index_col=[0, 1]) if path.is_file() else pd.DataFrame()

    frames = {}
    for stage, folder in MLP_STAGES.items():
        path = folder / "per_class.csv"
        if path.is_file():
            frames[stage] = pd.read_csv(path, index_col="Class").rename(
                columns={"precision": "Precision", "recall": "Recall", "f1-score": "F1"}
            )

    return pd.concat(frames, names=["Stage", "Class"]) if frames else pd.DataFrame()

def stage_chart(summary, metric):
    frame = summary[["Model", metric]].rename(columns={"Model": "Stage", metric: "Value"})
    order = frame["Stage"].tolist()
    base = alt.Chart(frame).encode(
        x=alt.X("Stage:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title=None))
    bars = base.mark_bar().encode(color=alt.Color("Stage:N", title="Training stage"))
    labels = base.mark_text(dy=-8, fontSize=11).encode(text=alt.Text("Value:Q", format=".3f"))
    return (bars + labels).properties(width=560, height=320)

def per_class_stage_chart(frame, metric):
    frame.index.names = ["Stage", "Class"]
    long = frame.reset_index()[["Stage", "Class", metric]]
    base = alt.Chart(long).encode(
        x=alt.X("Class:N", sort=CLASS_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Stage:N", y=alt.Y(f"{metric}:Q", scale=alt.Scale(domain=[0, 1]), title=None))
    bars = base.mark_bar().encode(color=alt.Color("Stage:N", title="Training stage"))
    labels = base.mark_text(dy=-8, fontSize=10).encode(text=alt.Text(f"{metric}:Q", format=".3f"))
    return (bars + labels).properties(width=560, height=340)


def final_per_class(frame):
    stages = list(dict.fromkeys(frame.index.get_level_values(0)))
    final_stage = "Fine-tuned" if "Fine-tuned" in stages else "Baseline" if "Baseline" in stages else stages[-1]
    return frame.xs(final_stage, level=0)


def final_models_chart(table):
    long = table[METRICS].reset_index(names="Model").melt(
        id_vars="Model", var_name="Metric", value_name="Value")
    base = alt.Chart(long).encode(
        x=alt.X("Metric:N", sort=METRICS, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Model:N", y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title=None))
    bars = base.mark_bar().encode(color=alt.Color("Model:N", title=None))
    labels = base.mark_text(dy=-8, fontSize=10).encode(text=alt.Text("Value:Q", format=".3f"))
    return (bars + labels).properties(width=560, height=340)


def final_per_class_chart(per_class, metric):
    long = pd.concat([
        frame[[metric]].reset_index(names="Class").rename(columns={metric: "Value"}).assign(Model=name)
        for name, frame in per_class.items()
    ])
    base = alt.Chart(long).encode(
        x=alt.X("Class:N", sort=CLASS_ORDER, title=None, axis=alt.Axis(labelAngle=0)),
        xOffset="Model:N", y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1]), title=None))
    bars = base.mark_bar().encode(color=alt.Color("Model:N", title=None))
    labels = base.mark_text(dy=-8, fontSize=10).encode(text=alt.Text("Value:Q", format=".3f"))
    return (bars + labels).properties(width=560, height=340)


def render_model_comparison():
    st.subheader(f"{model_name}: baseline vs tuning")
    st.caption("Prediction uses the fine-tuned XGBoost model; this comparison shows both baseline and fine-tuned scores. "
               "Precision, recall and F1 are macro averages."
               if model_name == "XGBoost" else
               "Only this model's training stages are shown. Precision, recall and F1 are macro averages.")
    summary = read_model_summary(model_name)
    if summary.empty:
        st.info(f"No saved results for {model_name} yet. Train it to create its result files.")
        return
    
    if model_name == "KNN (Baseline)":
        st.caption(f"{model_name} has a baseline result only; it has no tuning stages.")
    if model_name == "KNN (Baseline)":
        st.caption("KNN scores use a stratified sample of the held-out test split because exact neighbor search is costly.")
    stage_cols = [c for c in ["Model"] + METRICS + ["F1 weighted", "ROC AUC", "CV F1"]
                  if c in summary.columns]
    st.dataframe(summary[stage_cols].round(4), width="stretch", hide_index=True)
    metric = st.radio("Metric to inspect", ["F1", "Precision", "Recall", "Accuracy"],
                      horizontal=True, key="cmp_metric")
    st.markdown(f"### {metric} by training stage - {model_name}")
    st.altair_chart(stage_chart(summary, metric))
    if metric == "Accuracy":
        st.info("Accuracy is an overall metric; select F1, precision, or recall for class-level results.")
    else:
        per_class = read_model_per_class(model_name)
        if not per_class.empty:
            st.markdown(f"### {metric} by class and training stage")
            st.altair_chart(per_class_stage_chart(per_class, metric))


def render_all_models_comparison():
    st.subheader("Final results: all models")
    st.caption("Random Forest and XGBoost use their fine-tuned results; KNN uses its baseline result. "
               "KNN is evaluated on a stratified test sample. Precision, recall and F1 are macro averages.")
    summaries = {
        name: summary
        for name in MODELS
        if not (summary := read_model_summary(name)).empty
    }

    final_rows, per_class = {}, {}
    for name, summary in summaries.items():
        chosen = summary[summary["Model"] == "Fine-tuned"]
        if chosen.empty:
            chosen = summary[summary["Model"] == "Baseline"]
        if chosen.empty:
            chosen = summary.tail(1)
        final_rows[name] = chosen.iloc[-1]
        class_metrics = read_model_per_class(name)
        if not class_metrics.empty:
            per_class[name] = final_per_class(class_metrics)

    results = pd.DataFrame(final_rows).T
    metric_cols = [column for column in METRICS + ["F1 weighted", "ROC AUC"]
                   if column in results.columns]
    results = results[metric_cols].astype(float)
    st.dataframe(results.style.format({column: "{:.4f}" for column in metric_cols})
                 .highlight_max(axis=0, subset=metric_cols), width="stretch")
    st.altair_chart(final_models_chart(results))

    metric = st.radio("Per-class metric", ["F1", "Precision", "Recall", "Accuracy"],
                      horizontal=True, key="all_model_metric")
    if metric != "Accuracy" and per_class:
        st.markdown(f"### Final {metric} by severity class")
        st.altair_chart(final_per_class_chart(per_class, metric))
    elif metric == "Accuracy":
        st.info("Accuracy is an overall metric; choose F1, precision, or recall for class-level results.")


def render_eda():
    st.subheader("Exploratory data analysis")
    if not EDA_PATH.exists():
        st.info(f"The EDA charts use a random {EDA_FRAC:.0%} sample of `{CSV_PATH.name}`. "
                "Building it reads the whole CSV once (a few minutes) and is saved for next time.")
        if not CSV_PATH.exists():
            st.error(f"Raw data not found: `{CSV_PATH}`.")
        elif st.button("Build EDA sample"):
            with st.spinner("Reading the CSV in chunks..."):
                build_eda_sample()
            st.rerun()
        return

    eda = load_eda(EDA_PATH.stat().st_mtime)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Rows in the sample", f"{len(eda):,}")
    m2.metric("Features", len(ALL_FEATURES))
    m3.metric("Major share", f"{eda['Major'].mean():.1%}")
    m4.metric("Missing cells", f"{int(eda[ALL_FEATURES].isna().sum().sum()):,}")
    st.caption(f"Based on a random {EDA_FRAC:.0%} sample of the raw data. "
               f"Only the {len(ALL_FEATURES)} features used by the models are shown.")

    st.markdown("**Class balance** - the target is imbalanced, so accuracy alone is misleading")
    st.altair_chart(class_balance_chart(eda))

    st.markdown("**Numeric features**")
    feat = st.selectbox("Feature", list(SAMPLE_RANGES), key="eda_num")
    c1, c2 = st.columns(2)
    chart_counts, chart_share = numeric_charts(eda, feat)
    c1.altair_chart(chart_counts)
    c2.altair_chart(chart_share)

    st.markdown("**Categorical features**")
    feat = st.selectbox("Feature", list(CAT_LEVELS) + list(CATEGORICAL_NUM), key="eda_cat")
    c1, c2 = st.columns(2)
    chart_counts, chart_share = category_charts(eda, feat)
    c1.altair_chart(chart_counts)
    c2.altair_chart(chart_share)

    st.markdown("**Actual Major rate** - conditions where Major is most common in the data "
                f"(overall rate {eda['Major'].mean():.1%}; groups under 200 rows are left out)")
    rates = major_rate_table(eda).nlargest(12, "Major rate")
    st.altair_chart(hbar(rates, "Condition", "Major rate", "#d64545", ".1%", width=560))

    st.markdown("**Correlation** between the numeric features and Major (1 = Major, 0 = not Major)")
    st.altair_chart(correlation_heatmap(eda))

    with st.expander("Numeric summary statistics"):
        st.dataframe(eda[list(SAMPLE_RANGES) + list(CATEGORICAL_NUM)].describe().T.round(3), width="stretch")


if comparison_only:
    compare_tab, eda_tab = st.tabs(["Compare results", "Show EDA"])
    with compare_tab:
        render_all_models_comparison()
    with eda_tab:
        render_eda()
    st.stop()


with tab_predict:
    st.subheader(f"Input features  (model: {model_name})")
    c1, c2, c3 = st.columns(3)

    c1.markdown("**Location and time**")
    row = {
        "latitude": c1.number_input("Latitude", -90.0, 90.0, 23.78, step=0.0001, format="%.5f"),
        "longitude": c1.number_input("Longitude", -180.0, 180.0, 90.40, step=0.0001, format="%.5f"),
        "month": c1.selectbox("Month", list(range(1, 13)), index=5,
                              format_func=lambda m: calendar.month_name[m]),
        "time_of_day": pick(c1, "Time of day", NOMINAL["time_of_day"]),
    }

    c2.markdown("**Road**")
    row.update({
        "speed_limit_zone": c2.selectbox("Speed limit zone (km/h)", SPEED_LIMITS, index=1),
        "road_class": pick(c2, "Road class", NOMINAL["road_class"]),
        "road_quality": pick(c2, "Road quality", ORDINAL["road_quality"]),
        "road_surface": pick(c2, "Road surface", NOMINAL["road_surface"]),
        "junction_type": pick(c2, "Junction type", NOMINAL["junction_type"]),
    })

    c3.markdown("**Conditions and vehicle**")
    row.update({
        "weather_condition": pick(c3, "Weather condition", NOMINAL["weather_condition"]),
        "light_condition": pick(c3, "Light condition", NOMINAL["light_condition"]),
        "visibility_km": c3.number_input("Visibility (km)", 0.0, 100.0, 5.0, step=0.5),
        "temperature_celsius": c3.number_input("Temperature (°C)", -20.0, 60.0, 28.0, step=0.5),
        "vehicle_type": pick(c3, "Vehicle type", NOMINAL["vehicle_type"]),
    })
    
    st.divider()
    st.subheader("Prediction")

    if pre is None:
        st.error(f"Preprocessor not found: `{PRE_PATH}`. Run preprocessing.py first.")
    elif model is None:
        train_command = {"KNN (Baseline)": "python KNN.py",
                         "XGBoost": "python XGB.py",
                         "Random Forest": "python RandomForest.py",
                         "MLP": "python MLP.py"}[model_name]
        st.warning(f"{model_name} model not found: `{MODELS[model_name]['model']}`. "
                   f"Run `{train_command}` after preprocessing.py, or pick another model in the sidebar.")
    else:
        if st.button("Predict", type="primary"):
            X = pre.transform_raw(pd.DataFrame([row]))
            names = getattr(model, "feature_names_in_", None)
            if names is not None:
                X = X[list(names)]
            st.session_state["result"] = {
                "model": model_name, "row": dict(row), "X": X,
                "proba": model.predict_proba(X)[0], "classes": [int(c) for c in model.classes_]}

        res = st.session_state.get("result")
        if res is None:
            st.info("Set the inputs above, then press **Predict**.")
        else:
            if res["model"] != model_name or res["row"] != row:
                st.caption(f"⚠️ This result was made with {res['model']} and the inputs "
                           "from the last click. Press Predict again to update it.")
            proba, classes = res["proba"], res["classes"]
            label = TARGET_NAMES[int(class_predictions(np.asarray([proba]), classes, model_name)[0])]

            show = {"No_Accident": st.success, "Minor": st.warning, "Major": st.error}[label]
            show(f"Predicted severity: **{label}**  (confidence {proba.max():.1%})")

            cols = st.columns(len(classes))
            for col, c, p in zip(cols, classes, proba):
                col.metric(TARGET_NAMES[c], f"{p:.1%}")
            st.altair_chart(probability_chart(pd.DataFrame({
                "Class": [TARGET_NAMES[c] for c in classes], "Probability": proba})))
            # Animation: two vehicles crash for Major, one vehicle drives safely otherwise.
            # The vehicle type follows the input that was used for this prediction.
            components.html(animation_html(res["row"]["vehicle_type"], label == "Major", res["row"]), height=250)
            with st.expander("Encoded model input"):
                st.dataframe(res["X"])


# ----------------------------------------------------------------------------
# Tab 2: model comparison
# ----------------------------------------------------------------------------
with tab_compare:
    render_model_comparison()


# ----------------------------------------------------------------------------
# Tab 3: auto-generated scenarios that the model predicts as Major
# ----------------------------------------------------------------------------
with tab_major:
    st.subheader(f"Scenarios predicted as Major  (model: {model_name})")
    if pre is None or model is None:
        st.warning("Preprocessor or model not found - see the Prediction tab for the expected files.")
    else:
        if st.button("Generate a new random batch"):
            st.session_state["seed"] = st.session_state.get("seed", 0) + 1
        seed = st.session_state.get("seed", 0)
        scen = score_random_scenarios(model_name, model_mtime, seed, N_SCENARIOS)
        major = scen[scen["Predicted"] == "Major"]

        m1, m2, m3 = st.columns(3)
        m1.metric("Random scenarios tested", f"{len(scen):,}")
        m2.metric("Predicted as Major", f"{len(major):,}  ({len(major) / len(scen):.1%})")
        m3.metric("Highest Major probability", f"{scen['Major probability'].max():.1%}")
        st.caption("Scenarios are drawn uniformly at random over the feature values, so they do not follow "
                   "the real data distribution. Use them to see what the model considers risky.")

        if len(major) >= 30:
            group, note = major, "scenarios predicted as Major"
        else:
            group = scen.nlargest(max(30, int(0.05 * len(scen))), "Major probability")
            note = (f"only {len(major)} scenarios reached a Major prediction, so the {len(group)} scenarios "
                    "with the highest Major probability are used instead")
        st.markdown(f"**Sample inputs** - the 15 most likely Major scenarios ({note})")
        cols = ["Major probability", "Predicted"] + ALL_FEATURES
        top = group.sort_values("Major probability", ascending=False).head(15)[cols]
        st.dataframe(top.round({"latitude": 4, "longitude": 4, "temperature_celsius": 1,
                                "visibility_km": 1, "Major probability": 3}),
                     width="stretch", hide_index=True)

        st.markdown("**What these scenarios have in common** (lift = how much more often the level appears "
                    "than in all scenarios; 1.0x means no difference)")
        cc = common_conditions(scen, group)
        st.dataframe(cc.style.format({"Share in Major scenarios": "{:.1%}", "Share in all scenarios": "{:.1%}",
                                      "Lift": "{:.2f}x"}), width="stretch", hide_index=True)


# ----------------------------------------------------------------------------
# Tab 4: which features move the Major prediction
# ----------------------------------------------------------------------------
with tab_signal:
    st.subheader(f"Which features drive the Major prediction?  (model: {model_name})")
    if pre is None or model is None:
        st.warning("Preprocessor or model not found - see the Prediction tab for the expected files.")
    else:
        scen = score_random_scenarios(model_name, model_mtime, st.session_state.get("seed", 0), N_SCENARIOS)
        eff = level_effects(scen)
        st.caption(f"Based on {len(scen):,} random scenarios; the average Major probability is "
                   f"{scen['Major probability'].mean():.1%}.")

        left, right = st.columns(2)
        swing = (eff.groupby("Feature")["Avg Major probability"].agg(lambda x: x.max() - x.min())
                 .reset_index(name="Effect"))
        left.markdown("**Effect on Major probability**  \n(gap between the riskiest and the safest value)")
        left.altair_chart(hbar(swing, "Feature", "Effect", "#d64545", ".1%"))
        imp = grouped_importance(model, pre)
        right.markdown("**Model feature importance**  \n(all classes, built into the model)")
        if imp is not None:
            right.altair_chart(hbar(imp, "Feature", "Importance", "#3b6ea5", ".1%"))
        else:
            right.info("This model does not provide feature importances.")

        st.markdown("**Riskiest conditions** (average Major probability when the value is present)")
        top = eff.assign(Condition=eff["Feature"] + " = " + eff["Level"]).nlargest(12, "Avg Major probability")
        st.altair_chart(hbar(top, "Condition", "Avg Major probability", "#d64545", ".1%", width=560))

        st.divider()
        st.markdown("**Your current input** (from the Prediction tab): change one feature at a time")
        proba, classes = predict_major(model, pre, pd.DataFrame([row]))
        st.metric("Major probability of the current input", f"{proba[0, classes.index(MAJOR)]:.1%}")
        sens = sensitivity(model, pre, row)
        rows = []
        for c, g in sens.groupby("Feature", sort=False):
            hi, lo = g.loc[g["Major probability"].idxmax()], g.loc[g["Major probability"].idxmin()]
            rows.append({"Feature": c, "Current value": str(row[c]),
                         "Riskiest value": hi["Value"], "Major prob. at riskiest": hi["Major probability"],
                         "Safest value": lo["Value"], "Major prob. at safest": lo["Major probability"],
                         "Swing": hi["Major probability"] - lo["Major probability"]})
        summ = pd.DataFrame(rows).sort_values("Swing", ascending=False)
        st.altair_chart(hbar(summ, "Feature", "Swing", "#d64545", ".1%", width=560))
        st.dataframe(summ.style.format({"Major prob. at riskiest": "{:.1%}", "Major prob. at safest": "{:.1%}",
                                        "Swing": "{:.1%}"}), width="stretch", hide_index=True)


# ----------------------------------------------------------------------------

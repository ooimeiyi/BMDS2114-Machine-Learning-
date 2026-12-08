"""
BDRoadRisk - Accident Severity Prediction

Run:
    streamlit run UI.py

Models:
    KNN / Logistic Regression / XGBoost with RF ensemble / MLP / SVM

Pages:
    Prediction / Model Comparison / Major Scenarios / Feature Signal / Dataset Overview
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
from sklearn.pipeline import Pipeline
from preprocessing import ( CSV_PATH, FEATURES, NOMINAL, NUMERIC, ORDINAL, TARGET, TARGET_MAP, TARGET_NAMES )


# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

HERE = Path(__file__).resolve().parent
PRE_PATH = HERE / "data" / "processed" / "preprocessor.joblib"

MLP_DIR = HERE / "results" / "mlp"

MLP_STAGES = { "Baseline": MLP_DIR / "baseline", "Fine-tuned": MLP_DIR / "tuned", }

MODELS = { "KNN (Baseline)": { "model": HERE / "results" / "knn" / "knn_baseline.joblib", "summary": HERE / "results" / "knn" / "knn_results_summary.csv", "importance": HERE / "results" / "knn" / "knn_feature_importance.csv"},  "Logistic Regression": { "model": HERE / "results" / "logistic_regression" / "logistic_regression_model.joblib", "summary": HERE / "results" / "logistic_regression" / "lr_results_summary.csv", "importance": HERE / "results" / "logistic_regression" / "feature_importance.csv", },  "XGBoost": { "model": HERE / "results" / "xgboost_final" / "xgb_rf_ensemble.joblib", "summary": HERE / "results" / "xgboost_final" / "xgb_results_summary.csv", },  "MLP": { "model": HERE / "results" / "mlp" / "tuned" / "final_model.joblib", "summary": HERE / "results" / "mlp" / "results_summary.csv", "importance": HERE / "results" / "mlp" / "tuned" / "feature_importance.csv", },
    "SVM": {
        "model": HERE / "results" / "svm" / "svm_fine_tuned.joblib",
        "summary": HERE / "results" / "svm" / "svm_results_summary.csv",
    },
}

METRICS = ["Accuracy", "Precision", "Recall", "F1"]

SPEED_LIMITS = [30, 50, 80, 100, 120]

CLASS_COLORS = { "No_Accident": "#2e9e5b", "Minor": "#f0a30a", "Major": "#d64545", }

CLASS_ORDER = list(TARGET_NAMES.values())

CLASS_SCALE = alt.Scale( domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()) )

NAME_MAP = { key: TARGET_NAMES[value] for key, value in TARGET_MAP.items() }

MAJOR = 2
N_SCENARIOS = 20_000

SAMPLE_RANGES = { "latitude": (20.6, 26.6), "longitude": (88.0, 92.7), "temperature_celsius": (10.0, 40.0), "visibility_km": (0.5, 20.0), }

CATEGORICAL_NUM = { "speed_limit_zone": SPEED_LIMITS, "month": list(range(1, 13)), }

CAT_LEVELS = {**ORDINAL, **NOMINAL}

ALL_FEATURES = ( list(SAMPLE_RANGES) + list(CATEGORICAL_NUM) + list(CAT_LEVELS) )

EDA_PATH = HERE / "data" / "processed" / "eda_sample.csv"
EDA_FRAC = 0.02

st.set_page_config( page_title="BDRoadRisk", page_icon="🚦", layout="wide" )


# ============================================================
# 2. LOAD MODELS
# ============================================================

@st.cache_resource
def load_preprocessor():
    if PRE_PATH.exists():
        return joblib.load(PRE_PATH)
    return None


class SoftVotingModel:
    """UI adapter for the model bundle written by XGB.py."""

    def __init__(self, bundle):
        self.xgb_model = bundle["xgb_model"]
        self.random_forest_model = bundle["random_forest_model"]
        self.random_forest_weight = float(bundle["random_forest_weight"])
        self.classes_ = np.asarray(self.xgb_model.classes_)
        self.feature_names_in_ = np.asarray(self.xgb_model.feature_names_in_)

    @property
    def feature_importances_(self):
        return ( (1.0 - self.random_forest_weight) * np.asarray(self.xgb_model.feature_importances_) + self.random_forest_weight * np.asarray(self.random_forest_model.feature_importances_) )

    def predict_proba(self, X):
        xgb_prob = self.xgb_model.predict_proba(X)
        rf_raw = self.random_forest_model.predict_proba(X)
        rf_prob = np.zeros_like(xgb_prob)
        for source_idx, class_label in enumerate(self.random_forest_model.classes_):
            target_idx = int(np.where(self.classes_ == class_label)[0][0])
            rf_prob[:, target_idx] = rf_raw[:, source_idx]
        return ( (1.0 - self.random_forest_weight) * xgb_prob + self.random_forest_weight * rf_prob )

    def predict(self, X):
        probabilities = self.predict_proba(X)
        return self.classes_[probabilities.argmax(axis=1)]


class SVMModel:
    """UI adapter for the pipeline written by SVM.py (Nystroem + linear SVM).

    The SVM produces decision scores, not probabilities, so probabilities are a
    softmax of the scores. They rank the classes correctly but are not calibrated.
    """

    def __init__(self, pipeline, feature_names=None):
        self.pipeline = pipeline
        self.classes_ = np.asarray(pipeline.classes_)
        if feature_names:
            self.feature_names_in_ = np.asarray(feature_names)

    def _scores(self, X):
        return self.pipeline.decision_function(np.asarray(X, dtype=np.float32))

    def predict_proba(self, X):
        scores = self._scores(X)
        exp = np.exp(scores - scores.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)

    def predict(self, X):
        return self.classes_[self._scores(X).argmax(axis=1)]


@st.cache_resource
def load_model(path):
    if Path(path).exists():
        loaded = joblib.load(path)
        if isinstance(loaded, dict) and "random_forest_model" in loaded:
            return SoftVotingModel(loaded)
        if isinstance(loaded, Pipeline) and "nystroem" in loaded.named_steps:
            names_file = Path(path).parent / "svm_feature_names.json"
            names = json.loads(names_file.read_text()) if names_file.exists() else None
            return SVMModel(loaded, names)
        return loaded
    return None


pre = load_preprocessor()

# ============================================================
# 3. SIDEBAR
# ============================================================

comparison_only = st.session_state.get("comparison_only", False)

st.sidebar.header("Model")

model_name = st.sidebar.radio( "Choose a model", list(MODELS.keys()) )

st.sidebar.caption( "Select a model for prediction or comparison." )

if model_name == "SVM":
    st.sidebar.caption( "Approximate RBF-SVM. Probabilities are a softmax of SVM scores, not calibrated." )

if comparison_only:

    if st.sidebar.button( "Back to model workspace", key="close_model_comparison" ):
        st.session_state["comparison_only"] = False
        st.rerun()

else:

    if st.sidebar.button( "Compare all models", type="primary", key="open_model_comparison" ):
        st.session_state["comparison_only"] = True
        st.rerun()


model_file = MODELS[model_name]["model"]
model = load_model(str(model_file))

model_mtime = ( model_file.stat().st_mtime if model_file.exists() else 0.0 )

st.title("🚦 BDRoadRisk - Accident Severity")


# ============================================================
# 4. GENERAL FUNCTIONS
# ============================================================

def pretty(name):
    return name.replace("_", " ").capitalize()


def pick(col, label, options):
    return col.selectbox(label, options, key=label)


def predict_major(model, pre, raw):
    """Predict class probabilities from raw input."""

    X = pre.transform_raw(raw)

    feature_names = getattr( model, "feature_names_in_", None )

    if feature_names is not None:
        X = X[list(feature_names)]

    probabilities = model.predict_proba(X)

    classes = [ int(c) for c in model.classes_ ]

    return probabilities, classes


def class_predictions(proba, classes, selected_model):
    """Choose the class with the largest predicted probability."""
    proba = np.asarray(proba)
    class_array = np.asarray(classes)
    return class_array[proba.argmax(axis=1)]


def random_scenarios(n, seed):

    rng = np.random.default_rng(seed)

    data = { col: rng.uniform(low, high, n) for col, (low, high) in SAMPLE_RANGES.items() }

    for col, levels in { **CATEGORICAL_NUM, **CAT_LEVELS }.items():

        data[col] = rng.choice(levels, n)

    return pd.DataFrame(data)


@st.cache_data(show_spinner="Scoring random scenarios...")
def score_random_scenarios(model_name, mtime, seed, n):

    raw = random_scenarios(n, seed)

    selected_model = load_model( str(MODELS[model_name]["model"]) )

    selected_pre = load_preprocessor()

    proba, classes = predict_major( selected_model, selected_pre, raw )

    raw["Major probability"] = proba[ :, classes.index(MAJOR) ]

    predictions = class_predictions( proba, classes, model_name )

    raw["Predicted"] = [ TARGET_NAMES[int(code)] for code in predictions ]

    return raw

def level_effects(scen):

    rows = []

    for col in ALL_FEATURES:

        if col in SAMPLE_RANGES:
            key = pd.cut(scen[col], bins=4).astype(str)
        else:
            key = scen[col].astype(str)

        grouped = scen.groupby( key, observed=False )["Major probability"].mean()

        for level, value in grouped.items():

            rows.append({ "Feature": col, "Level": level, "Avg Major probability": value, })

    return pd.DataFrame(rows)


# ============================================================
# 5. CHART FUNCTIONS
# ============================================================

def probability_chart(df):

    base = alt.Chart(df).encode( x=alt.X( "Class:N", sort=None, title=None, axis=alt.Axis(labelAngle=0) ), y=alt.Y( "Probability:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%"), title=None ) )

    bars = base.mark_bar().encode( color=alt.Color( "Class:N", legend=None, scale=alt.Scale( domain=list(CLASS_COLORS), range=list(CLASS_COLORS.values()) ) ) )

    labels = base.mark_text( dy=-8, fontSize=13 ).encode( text=alt.Text( "Probability:Q", format=".1%" ) )

    return (bars + labels).properties( width=460, height=300 )


def hbar(df, cat, val, color, fmt, width=460):

    base = alt.Chart(df).encode( y=alt.Y( f"{cat}:N", sort="-x", title=None ), x=alt.X( f"{val}:Q", title=None, axis=alt.Axis(format=fmt), scale=alt.Scale( domainMin=0, domainMax=max(float(df[val].max()) * 1.25, 1e-9) ) ) )

    bars = base.mark_bar(color=color)

    labels = base.mark_text( align="left", dx=4 ).encode( text=alt.Text( f"{val}:Q", format=fmt ) )

    return (bars + labels).properties( width=width, height=24 * len(df) + 10 )


# ============================================================
# 6. FEATURE IMPORTANCE
# ============================================================

def grouped_importance(model, pre, selected_model):
    """
    Return feature importance for each model.

    Tree models:
        feature_importances_

    Logistic Regression:
        feature_importance.csv
    """

    if selected_model == "KNN (Baseline)":
        path = MODELS[selected_model].get("importance")
        if path and path.exists():
            df = pd.read_csv(path)
            if {"Feature", "Importance"}.issubset(df.columns):
                df["Importance"] = pd.to_numeric(df["Importance"], errors="coerce")
                return df[["Feature", "Importance"]].dropna()
        return None

    if selected_model == "MLP":
        path = MODELS[selected_model].get("importance")
        if path and path.exists():
            df = pd.read_csv(path)
            feature_col = next(
                (column for column in ["Feature", "feature", "Unnamed: 0"] if column in df.columns),
                None,
            )
            value_col = next(
                (column for column in ["Macro F1 drop", "Importance", "importance"] if column in df.columns),
                None,
            )
            if feature_col and value_col:
                df = df[[feature_col, value_col]].rename(
                    columns={feature_col: "Feature", value_col: "Importance"}
                )
                df["Importance"] = pd.to_numeric(df["Importance"], errors="coerce")
                return df.dropna().sort_values("Importance", ascending=False)
        return None

    # Logistic Regression uses its saved feature importance file.
    if selected_model == "Logistic Regression":

        path = MODELS[selected_model].get("importance")

        if path and path.exists():

            df = pd.read_csv(path)

            # Support common column names.
            feature_col = next( ( c for c in ["Feature", "feature", "Feature Name"] if c in df.columns ), None )

            value_col = next( ( c for c in [ "Importance", "importance", "Mean Absolute Coefficient", "Coefficient Importance" ] if c in df.columns ), None )

            if feature_col and value_col:

                df = df[[feature_col, value_col]].copy()

                df.columns = ["Feature", "Importance"]

                df["Importance"] = pd.to_numeric( df["Importance"], errors="coerce" )

                df = df.dropna()

                # Group one-hot encoded columns by original feature.
                grouped = {}

                for _, item in df.iterrows():

                    col = str(item["Feature"])

                    base = next( ( name for name in NOMINAL if col.startswith(name + "_") ), col )

                    grouped[base] = ( grouped.get(base, 0) + abs(float(item["Importance"])) )

                return pd.DataFrame({ "Feature": list(grouped.keys()), "Importance": list(grouped.values()) })

        return None

    # Tree-based models.
    if not hasattr(model, "feature_importances_"):
        return None

    feature_names = getattr( model, "feature_names_in_", None )

    if feature_names is None:

        feature_names = getattr( pre, "columns_", None )

    if feature_names is None:
        return None

    grouped = {}

    for col, value in zip( feature_names, model.feature_importances_ ):

        col = str(col)

        base = next( ( name for name in NOMINAL if col.startswith(name + "_") ), None )

        if base is None and col.endswith(("_sin", "_cos")):
            base = col.rsplit("_", 1)[0]

        feature = base or col

        grouped[feature] = ( grouped.get(feature, 0) + float(value) )

    return pd.DataFrame({ "Feature": list(grouped.keys()), "Importance": list(grouped.values()) })


def sensitivity(model, pre, row):

    variants = []

    for col in row:

        if col in SAMPLE_RANGES:

            values = np.round( np.linspace(*SAMPLE_RANGES[col], 7), 2 )

        else:

            values = { **CATEGORICAL_NUM, **CAT_LEVELS }[col]

        for value in values:

            variants.append(( col, value, {**row, col: value} ))

    raw = pd.DataFrame([ item[2] for item in variants ])

    proba, classes = predict_major( model, pre, raw )

    return pd.DataFrame({ "Feature": [item[0] for item in variants], "Value": [str(item[1]) for item in variants], "Major probability": proba[ :, classes.index(MAJOR) ] })


# ============================================================
# 7. VEHICLE ANIMATION
# ============================================================

VEHICLE_COLORS = { "Car": ("#2f80ed", "#1b4f9c"), "Truck": ("#e67e22", "#a04f0b"), "Motorcycle": ("#c0392b", "#7b241c"), "Bus": ("#f1c40f", "#b7950b"), "Van": ("#16a085", "#0b5345"), }

OTHER_COLORS = ("#c0392b", "#7b241c")
GLASS = "#d6ecff"


def _wheel(cx, cy, r):

    return ( f'<g transform="translate({cx},{cy})">' f'<g class="wheel">' f'<circle r="{r}" fill="#222"/>' f'<circle r="{r * 0.58:.1f}" fill="#cfd3d7"/>' f'<circle r="2.5" fill="#222"/>' f'</g></g>' )


def vehicle_svg(kind, colors):

    body, accent = colors

    lamp = ( '<path class="headlight-beam" d="M{x} {y} l110 -15 v34 Z"/>' '<circle class="headlight-bulb" cx="{x}" cy="{y}" r="3.2" fill="#ffd54a"/>' )

    if kind == "Truck":

        parts = ( f'<rect x="6" y="14" width="112" height="60" fill="#f4f4f4"/>' f'<rect x="6" y="50" width="112" height="7" fill="{accent}"/>' f'<path d="M122 76 V38 H158 L190 65 V76 Z" fill="{body}"/>' f'<polygon points="130,39 156,39 174,56 130,56" fill="{GLASS}"/>' + lamp.format(x=186, y=66) + _wheel(32, 77, 11) + _wheel(80, 77, 11) + _wheel(158, 77, 11) )

    elif kind == "Motorcycle":

        parts = ( f'<line x1="46" y1="72" x2="92" y2="64" stroke="#444" stroke-width="5"/>' f'<rect x="84" y="56" width="30" height="20" rx="3" fill="#555"/>' f'<path d="M96 46 Q116 34 136 46 L138 58 H100 Z" fill="{body}"/>' f'<line x1="130" y1="40" x2="144" y2="38" stroke="#333" stroke-width="5"/>' + lamp.format(x=147, y=46) + f'<circle cx="96" cy="12" r="9" fill="{accent}"/>' + _wheel(46, 72, 16) + _wheel(156, 72, 16) )

    elif kind == "Bus":

        windows = "".join( f'<rect x="{x}" y="22" width="22" height="20" fill="{GLASS}"/>' for x in (12, 38, 64, 90) )

        parts = ( f'<rect x="4" y="14" width="188" height="62" rx="8" fill="{body}"/>' + windows + f'<rect x="4" y="54" width="188" height="6" fill="{accent}"/>' + lamp.format(x=188, y=66) + _wheel(46, 77, 11) + _wheel(146, 77, 11) )

    elif kind == "Van":

        parts = ( f'<path d="M8 76 V30 H126 L168 50 H194 V76 Z" fill="{body}"/>' f'<polygon points="132,32 138,32 160,48 132,48" fill="{GLASS}"/>' f'<rect x="100" y="34" width="26" height="14" fill="{GLASS}"/>' f'<rect x="8" y="56" width="186" height="5" fill="{accent}"/>' + lamp.format(x=190, y=60) + _wheel(46, 77, 11) + _wheel(150, 77, 11) )

    else:

        parts = ( f'<path d="M10 76 V56 L48 48 L64 28 H118 L146 49 L184 54 Q192 56 192 63 V76 Z" fill="{body}"/>' f'<polygon points="58,46 68,32 88,32 88,46" fill="{GLASS}"/>' f'<polygon points="94,32 116,32 138,46 94,46" fill="{GLASS}"/>' f'<line x1="91" y1="32" x2="91" y2="74" stroke="{accent}" stroke-width="2"/>' + lamp.format(x=187, y=62) + _wheel(52, 76, 12) + _wheel(150, 76, 12) )

    return ( f'<svg viewBox="0 0 200 100" width="170" height="85">' f'{parts}</svg>' )


def _boom_svg():
    def star(cx, cy, outer, inner, n=14):
        pts = []
        for i in range(2 * n):
            r, a = (outer if i % 2 == 0 else inner), math.pi * i / n
            pts.append(f"{cx + r * math.sin(a):.1f},{cy - r * math.cos(a):.1f}")
        return " ".join(pts)
    return ('<svg viewBox="0 0 190 190" width="190" height="190">' f'<polygon points="{star(95, 95, 92, 52)}" fill="#e74c3c"/>' f'<polygon points="{star(95, 95, 68, 40, 12)}" fill="#ffb300"/>' f'<polygon points="{star(95, 95, 44, 28, 10)}" fill="#fff59d"/>' '<text x="95" y="106" text-anchor="middle" font-family="Impact, Arial Black, sans-serif" font-size="34" ' 'font-weight="900" fill="#fff" stroke="#b71c1c" stroke-width="5" paint-order="stroke">BOOM!</text></svg>')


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
    headlights_on = ( night or evening or light in {"Dusk_Dawn", "Dark_Lit", "Dark_Unlit"} or weather in {"Rain", "Fog", "Storm"} )

    scene_classes = [ "scene", f"weather-{weather.lower()}", f"surface-{surface.lower()}", f"quality-{quality.lower()}", ]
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
        puffs = "".join( f'<div class="puff" style="left:{x}px;--dy:{dy}px"></div>' for x, dy in ((292, -70), (328, -92), (362, -60)) )
        body = ( '<div class="flash"></div><div class="stage">' '<div class="road"><div class="lane"></div></div>' f'<div class="veh vehA">{mine}</div>' f'<div class="veh vehB flip">{other}</div>{puffs}' f'<div class="boom">{_boom_svg()}</div></div>' f'<div class="tag">{kind}</div><div class="note">Major accident</div>' )
        css = _STYLE + _CRASH_CSS
    else:
        decorations = [ ("🌳", 84, 54, 5, 0), ("🌳", 84, 44, 5, 2.4), ("🪧", 84, 30, 5, 4), ]
        if not night:
            sky = '<div class="celestial" aria-hidden="true">☀️</div>'
            decorations.extend([ ("☁️", 140, 46, 17, 3), ("☁️", 168, 38, 23, 11), ("☁️", 118, 34, 29, 20), ])

        scenery = "".join( f'<div class="deco" style="bottom:{b}px;font-size:{s}px;' f'animation-duration:{d}s;animation-delay:-{delay}s">{emoji}</div>' for emoji, b, s, d, delay in decorations )
        body = ( f'<div class="stage">{scenery}' '<div class="road"><div class="lane"></div></div>' f'<div class="veh vehS">{mine}</div></div>' f'<div class="tag">{kind}</div><div class="note">Safe journey ✔</div>' )
        css = _STYLE + _SAFE_CSS

    return f"<style>{css}</style><div class='{scene_class}'>{sky}{body}</div>"

# ============================================================
# 8. EDA FUNCTIONS
# ============================================================

def build_eda_sample():

    parts = []

    reader = pd.read_csv( CSV_PATH, usecols=FEATURES + [TARGET], chunksize=500_000, keep_default_na=False, na_values=[""] )

    for i, chunk in enumerate(reader):

        chunk[TARGET] = ( chunk[TARGET] .str.strip() .str.lower() .map(NAME_MAP) )

        sample = chunk.dropna( subset=[TARGET] ).sample( frac=EDA_FRAC, random_state=42 + i )

        parts.append(sample)

    EDA_PATH.parent.mkdir( parents=True, exist_ok=True )

    pd.concat( parts, ignore_index=True ).to_csv(EDA_PATH, index=False)


@st.cache_data
def load_eda(mtime):

    df = pd.read_csv( EDA_PATH, keep_default_na=False, na_values=[""] )

    df["Major"] = ( df[TARGET] == "Major" ).astype(int)

    return df


def level_series(df, col):

    if col in CATEGORICAL_NUM:

        return ( pd.to_numeric(df[col], errors="coerce") .round() .astype("Int64") .astype(str) )

    return df[col].astype(str)


def level_order(col):

    if col in CATEGORICAL_NUM:
        return [str(v) for v in CATEGORICAL_NUM[col]]

    return list(CAT_LEVELS[col])


def class_balance_chart(df):

    counts = ( df[TARGET] .value_counts() .reindex(CLASS_ORDER) .fillna(0) .astype(int) )

    frame = pd.DataFrame({ "Class": counts.index, "Rows": counts.values })

    frame["Label"] = [ f"{n:,} ({n / counts.sum():.1%})" for n in counts.values ]

    base = alt.Chart(frame).encode( x=alt.X( "Class:N", sort=CLASS_ORDER, title=None, axis=alt.Axis(labelAngle=0) ), y=alt.Y("Rows:Q", title="Rows") )

    bars = base.mark_bar().encode( color=alt.Color( "Class:N", scale=CLASS_SCALE, legend=None ) )

    labels = base.mark_text( dy=-8 ).encode( text="Label:N" )

    return (bars + labels).properties( width=460, height=300 )


def numeric_charts(df, col, bins=25):

    cut = pd.cut(df[col], bins=bins)

    grouped = ( df.groupby([cut, df[TARGET]], observed=False) .size() .rename("Count") .reset_index() )

    grouped.columns = ["bin", "Class", "Count"]

    grouped["start"] = grouped["bin"].apply( lambda value: value.left )

    grouped["end"] = grouped["bin"].apply( lambda value: value.right )

    base = alt.Chart( grouped[["start", "end", "Class", "Count"]] ).encode( x=alt.X(f"start:Q", title=col), x2="end:Q", color=alt.Color( "Class:N", scale=CLASS_SCALE, legend=alt.Legend(title=None) ) )

    counts = base.mark_bar().encode( y=alt.Y("Count:Q", title="Rows") ).properties( width=400, height=260, title="Rows per value range" )

    shares = base.mark_bar().encode( y=alt.Y( "Count:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of rows" ) ).properties( width=400, height=260, title="Severity mix per value range" )

    return counts, shares


def category_charts(df, col):

    grouped = ( df.groupby( [level_series(df, col), df[TARGET]] ) .size() .rename("Count") .reset_index() )

    grouped.columns = ["Level", "Class", "Count"]

    base = alt.Chart(grouped).encode( x=alt.X( "Level:N", sort=level_order(col), title=col, axis=alt.Axis(labelAngle=-30) ), color=alt.Color( "Class:N", scale=CLASS_SCALE, legend=alt.Legend(title=None) ) )

    counts = base.mark_bar().encode( y=alt.Y("Count:Q", title="Rows") ).properties( width=400, height=260, title="Rows per level" )

    shares = base.mark_bar().encode( y=alt.Y( "Count:Q", stack="normalize", axis=alt.Axis(format="%"), title="Share of rows" ) ).properties( width=400, height=260, title="Severity mix per level" )

    return counts, shares


def major_rate_table(df, min_rows=200):

    rows = []

    for col in ALL_FEATURES:

        if col in SAMPLE_RANGES:
            key = pd.cut(df[col], bins=5).astype(str)
        else:
            key = level_series(df, col)

        grouped = df.groupby(key)["Major"].agg( ["mean", "size"] )

        for level, result in grouped.iterrows():

            if result["size"] >= min_rows:

                rows.append({ "Condition": f"{col} = {level}", "Major rate": result["mean"], "Rows": int(result["size"]) })

    return pd.DataFrame(rows)


# ============================================================
# 9. MODEL COMPARISON
# ============================================================

def read_model_summary(name):

    if name != "MLP":
        path = MODELS[name]["summary"]
        if path.is_file():
            df = pd.read_csv(path)
        else:
            return pd.DataFrame()
    else:
        frames = []

        for stage, folder in MLP_STAGES.items():
            path = folder / "results_summary.csv"

            if path.is_file():
                frame = pd.read_csv(path)
                frame = frame.drop(columns=["Version"], errors="ignore")
                frames.append(frame.assign(Model=stage))

        if not frames:
            return pd.DataFrame()

        df = pd.concat(frames, ignore_index=True)

    # Keep only the four required metrics.
    if "Macro F1" in df.columns:
        df["F1"] = df["Macro F1"]

    return df


def all_stage_metrics_chart(summary, metrics):
    """Compare Accuracy, Precision, Recall and F1."""

    frame = summary[["Model"] + metrics].copy()

    frame = frame.melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score"
    )

    frame["Score"] = pd.to_numeric(frame["Score"], errors="coerce")
    frame = frame.dropna(subset=["Score"])

    base = alt.Chart(frame).encode(
        x=alt.X("Metric:N", sort=metrics, title=None),
        xOffset="Model:N",
        y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
        color=alt.Color("Model:N", title="Training stage")
    )

    bars = base.mark_bar()

    labels = base.mark_text(dy=-8, fontSize=10).encode(
        text=alt.Text("Score:Q", format=".3f")
    )

    return (bars + labels).properties(width=650, height=360)
    
def save_mlp_roc(model_path, output_path):
    from matplotlib.figure import Figure
    from sklearn.metrics import auc, roc_curve

    test_dir = PRE_PATH.parent
    y_test = pd.read_parquet(
        test_dir / "y_test.parquet", columns=[TARGET]
    )[TARGET]

    fitted_mlp = joblib.load(model_path)
    feature_names = getattr(fitted_mlp, "feature_names_in_", None)
    X_test = pd.read_parquet(
        test_dir / "X_test.parquet",
        columns=list(feature_names) if feature_names is not None else None,
    )
    probabilities = fitted_mlp.predict_proba(X_test)

    fig = Figure(figsize=(7, 5), layout="tight")
    ax = fig.subplots()

    for column, class_id in enumerate(fitted_mlp.classes_):
        fpr, tpr, _ = roc_curve(
            y_test == class_id,
            probabilities[:, column],
        )
        class_name = TARGET_NAMES[int(class_id)]
        ax.plot(fpr, tpr, label=f"{class_name} (AUC={auc(fpr, tpr):.3f})")

    ax.plot([0, 1], [0, 1], "k--", label="Random guess")
    ax.set(
        title="MLP (Fine-tuned) - ROC Curve",
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
    )
    ax.grid(alpha=0.2)
    ax.legend(loc="lower right")
    fig.savefig(output_path, dpi=150)
    
def render_saved_charts(name):
    """Display the confusion matrix and ROC curve for supported models."""

    folder = MODELS[name]["model"].parent

    if not folder.exists():
        st.info("No chart folder found.")
        return

    chart_names = {
        "Logistic Regression": ["confusion_matrix.png", "roc_curve.png"],
        "XGBoost": ["xgb_confusion_rf_xgb_ensemble.png", "roc_curve.png"],
        "KNN (Baseline)": ["confusion_matrix.png", "roc_curve.png"],
        "MLP": ["confusion.png", "roc_curve.png"]
    }
    
    roc_path = folder / "roc_curve.png"
    if name == "MLP" and not roc_path.is_file() and st.button(
            "Generate MLP ROC curve", key="generate_mlp_roc"
        ):
            required = [
                MODELS[name]["model"],
                PRE_PATH.parent / "X_test.parquet",
                PRE_PATH.parent / "y_test.parquet",
            ]
            missing = [path.name for path in required if not path.is_file()]
            if missing:
                st.warning("Missing files: " + ", ".join(missing))
            else:
                with st.spinner("Scoring the held-out test set..."):
                    save_mlp_roc(MODELS[name]["model"], roc_path)
                    
    charts = [folder / chart for chart in chart_names.get(name, [])]
    charts = [chart for chart in charts if chart.exists()]

    if not charts:
        st.info("No saved charts available for this model yet.")
        return

    st.markdown("### Model visualizations")

    for i in range(0, len(charts), 2):
        cols = st.columns(2)

        for col, chart_path in zip(cols, charts[i:i + 2]):
            with col:
                captions = {
                    "confusion_matrix.png": "Confusion Matrix",
                    "xgb_confusion_rf_xgb_ensemble.png": "Confusion Matrix",
                    "roc_curve.png": "ROC Curve",
                }
                st.image(
                    str(chart_path),
                    caption=captions.get(
                        chart_path.name, chart_path.stem.replace("_", " ").title()
                    ),
                    use_container_width=True
                )


def render_svm_details():
    """Show the SVM confusion matrices and per-class results saved by SVM.py."""

    folder = MODELS["SVM"]["model"].parent

    st.caption(
        "Approximate RBF-SVM (Nystroem + linear SVM). Probabilities shown in this app "
        "are a softmax of the SVM scores, so treat them as scores, not calibrated probabilities."
    )

    conf_path = folder / "svm_confusion.csv"

    if conf_path.exists():
        st.markdown("### Confusion matrices")

        conf = pd.read_csv(conf_path, index_col=[0, 1])

        for col, stage in zip(st.columns(2), conf.index.get_level_values(0).unique()):
            sub = conf.loc[stage]

            long = sub.reset_index(names="Actual").melt(
                id_vars="Actual", var_name="Predicted", value_name="Rows"
            )
            long["Share"] = long["Rows"] / long.groupby("Actual")["Rows"].transform("sum")

            base = alt.Chart(long).encode(
                x=alt.X("Predicted:N", sort=list(sub.columns), axis=alt.Axis(labelAngle=0)),
                y=alt.Y("Actual:N", sort=list(sub.index))
            )

            rect = base.mark_rect().encode(
                color=alt.Color(
                    "Share:Q", legend=None,
                    scale=alt.Scale(scheme="blues", domain=[0, 1])
                )
            )

            text = base.mark_text().encode(text=alt.Text("Rows:Q", format=",d"))

            col.markdown(f"**{stage}**")
            col.altair_chart((rect + text).properties(width=300, height=250))

    per_class_path = folder / "svm_per_class.csv"

    if per_class_path.exists():
        st.markdown("### Per-class results")
        st.dataframe(
            pd.read_csv(per_class_path).round(4),
            width="stretch",
            hide_index=True
        )


def final_models_chart(table):
    metrics = [col for col in METRICS if col in table.columns]

    long = table[metrics].reset_index(names="Model").melt(
        id_vars="Model",
        var_name="Metric",
        value_name="Score"
    )

    chart = alt.Chart(long).mark_bar().encode(
        x=alt.X("Metric:N", title=None),
        y=alt.Y(
            "Score:Q",
            title=None,
            axis=alt.Axis(format=".3f"),
            scale=alt.Scale(domain=[0, 1])
        ),
        color=alt.Color("Model:N", title="Model"),
        xOffset="Model:N",
        tooltip=[
            alt.Tooltip("Model:N", title="Model"),
            alt.Tooltip("Metric:N", title="Metric"),
            alt.Tooltip("Score:Q", title="Score", format=".3f")
        ]
    )

    return chart.properties(
        height=350
    )

# ============================================================
# 10. COMPARISON PAGES
# ============================================================

def render_model_comparison():

    st.subheader(f"{model_name}")

    summary = read_model_summary(model_name)

    if summary.empty:
        st.info(f"No saved results for {model_name} yet. Train the model first.")
        return

    # Only show four metrics.
    metrics = ["Accuracy", "Precision", "Recall", "F1"]

    # Support models that save Macro F1 instead of F1.
    if "F1" not in summary.columns and "Macro F1" in summary.columns:
        summary["F1"] = summary["Macro F1"]

    available = [col for col in metrics if col in summary.columns]

    if "Model" not in summary.columns or not available:
        st.info("Required comparison metrics are not available.")
        return

    display_summary = summary[["Model"] + available].copy()

    st.markdown("### Results")

    st.dataframe(
        display_summary.round(4),
        width="stretch",
        hide_index=True
    )

    st.markdown("### Performance comparison")

    st.altair_chart(
        all_stage_metrics_chart(summary, available),
        use_container_width=True
    )

    if model_name in {"Logistic Regression", "XGBoost", "KNN (Baseline)", "MLP"}:
        st.divider()
        render_saved_charts(model_name)

    if model_name == "SVM":
        st.divider()
        render_svm_details()

def render_all_models_comparison():

    summaries = {}

    for name in MODELS:
        summary = read_model_summary(name)

        if not summary.empty:
            summaries[name] = summary

    if not summaries:
        st.warning("No model results found. Train the models first.")
        return

    final_rows = {}

    for name, summary in summaries.items():

        if "Model" in summary.columns:

            preferred_stages = [
                "RF + XGBoost ensemble",
                "XGBoost fine-tuned",
                "Fine-tuned",
                "Fine tuned",
                "Final Model",
                "Baseline"
            ]

            chosen = pd.DataFrame()

            for stage in preferred_stages:
                chosen = summary[summary["Model"] == stage]

                if not chosen.empty:
                    break

            if chosen.empty:
                chosen = summary.tail(1)

        else:
            chosen = summary.tail(1)

        final_rows[name] = chosen.iloc[-1]

    results = pd.DataFrame(final_rows).T

    # Only four metrics.
    metric_cols = ["Accuracy", "Precision", "Recall", "F1"]

    # Support older result files.
    if "F1" not in results.columns and "Macro F1" in results.columns:
        results["F1"] = results["Macro F1"]

    available = [col for col in metric_cols if col in results.columns]

    results = results[available].astype(float)

    st.markdown("### Final model results")

    st.dataframe(
        results.style.format("{:.4f}").highlight_max(
            axis=0,
            subset=available
        ),
        width="stretch"
    )

    if available:
        st.markdown("### Model performance comparison")

        chart_data = results[available].copy()
        chart_data["Model"] = chart_data.index

        long = chart_data.melt(
            id_vars="Model",
            var_name="Metric",
            value_name="Value"
        )

        chart = alt.Chart(long).encode(
            x=alt.X("Metric:N", sort=available, title=None),
            xOffset="Model:N",
            y=alt.Y("Value:Q", scale=alt.Scale(domain=[0, 1])),
            color="Model:N"
        )

        st.altair_chart(chart.mark_bar(), use_container_width=True)
            # Identify the best model based on Macro F1-score.
        # Identify the best model based on Macro Recall.
    if "Recall" in results.columns:
        best_model = results["Recall"].idxmax()
        best_recall = results.loc[best_model, "Recall"]

        st.markdown("### Best Model")
        st.markdown(
            f"Based on Macro Recall, "
            f"**{best_model}** is the best-performing model "
            f"with a score of **{best_recall:.4f}**, "
            f"showing the strongest ability to identify "
            f"the three accident severity classes."
        )

# ============================================================
# 11. EDA PAGE
# ============================================================

def feature_inventory():

    rows = []
    for feature in FEATURES:
        if feature == "month":
            feature_type = "Cyclic numeric"
            details = "Months 1–12; encoded as sine and cosine"
        elif feature == "speed_limit_zone":
            feature_type = "Discrete numeric"
            details = ", ".join(map(str, SPEED_LIMITS))
        elif feature in NUMERIC:
            feature_type = "Continuous numeric"
            details = "Missing values imputed; standardized"
        elif feature in ORDINAL:
            feature_type = "Ordinal category"
            details = " < ".join(ORDINAL[feature])
        else:
            feature_type = "Categorical"
            details = ", ".join(NOMINAL[feature])

        rows.append({"Feature": pretty(feature), "Type": feature_type, "Values / handling": details})

    return pd.DataFrame(rows)


def render_dataset_overview():

    st.subheader("Dataset Overview")
    st.write(
        "The model uses road, weather, time, and location information to predict accident severity. "
        f"The target is `{TARGET}`."
    )

    overview = st.columns(3)
    overview[0].metric("Input features", len(FEATURES))
    overview[1].metric("Severity classes", len(TARGET_NAMES))
    overview[2].metric("Raw dataset", CSV_PATH.name if CSV_PATH.exists() else "Not found")

    st.markdown("### All model input features")
    st.dataframe(feature_inventory(), width="stretch", hide_index=True)

    st.markdown("### Prediction target")
    target_rows = [
        {"Class": name.replace("_", " ").title(), "Encoded label": code}
        for name, code in TARGET_MAP.items()
    ]
    st.dataframe(pd.DataFrame(target_rows), width="stretch", hide_index=True)

def render_eda():

    st.subheader( "Exploratory Data Analysis" )

    if not EDA_PATH.exists():

        st.info( f"EDA uses a random {EDA_FRAC:.0%} sample of " f"`{CSV_PATH.name}`. Building the sample reads " "the CSV once and saves it for future use." )

        if not CSV_PATH.exists():

            st.error( f"Raw data not found: {CSV_PATH}" )

        elif st.button("Build EDA sample"):

            with st.spinner( "Reading the CSV in chunks..." ):

                build_eda_sample()

            st.rerun()

        return

    eda = load_eda( EDA_PATH.stat().st_mtime )

    m1, m2, m3, m4 = st.columns(4)

    m1.metric( "Rows in sample", f"{len(eda):,}" )

    m2.metric( "Features", len(ALL_FEATURES) )

    m3.metric( "Major share", f"{eda['Major'].mean():.1%}" )

    m4.metric( "Missing cells", f"{int(eda[ALL_FEATURES].isna().sum().sum()):,}" )

    st.caption( f"Based on a random {EDA_FRAC:.0%} sample " f"of the raw data." )

    st.markdown("### Class balance")

    st.altair_chart( class_balance_chart(eda) )

    st.markdown("### Numeric features")

    feat = st.selectbox( "Select numeric feature", list(SAMPLE_RANGES), key="eda_num" )

    c1, c2 = st.columns(2)

    chart_counts, chart_share = numeric_charts( eda, feat )

    c1.altair_chart(chart_counts)
    c2.altair_chart(chart_share)

    st.markdown("### Categorical features")

    feat = st.selectbox( "Select categorical feature", list(CAT_LEVELS) + list(CATEGORICAL_NUM), key="eda_cat" )

    c1, c2 = st.columns(2)

    chart_counts, chart_share = category_charts( eda, feat )

    c1.altair_chart(chart_counts)
    c2.altair_chart(chart_share)

    st.markdown("### Actual Major accident rate")

    rates = major_rate_table( eda ).nlargest( 12, "Major rate" )

    if not rates.empty:

        st.altair_chart( hbar( rates, "Condition", "Major rate", "#d64545", ".1%", width=560 ) )

    st.markdown("### Correlation heatmap")

    correlation_features = {
        "latitude": "Latitude",
        "longitude": "Longitude",
        "temperature_celsius": "Temperature",
        "visibility_km": "Visibility",
        "speed_limit_zone": "Speed limit",
        "month": "Month",
    }
    feature_order = list(correlation_features.values())

    correlation = (eda[list(correlation_features)].rename(columns=correlation_features).corr(method="pearson"))

    heatmap_data = (correlation.rename_axis("row_feature").reset_index().melt(id_vars="row_feature",var_name="column_feature",value_name="pearson_r"))

    base = alt.Chart(heatmap_data).encode(
        x=alt.X("column_feature:N", sort=feature_order, title=None),
        y=alt.Y("row_feature:N", sort=feature_order, title=None),
        tooltip=[
            alt.Tooltip("row_feature:N", title="Feature 1"),
            alt.Tooltip("column_feature:N", title="Feature 2"),
            alt.Tooltip("pearson_r:Q", title="Pearson r", format=".3f")
        ]
    )

    cells = base.mark_rect(stroke="white").encode(color=alt.Color("pearson_r:Q",title="Pearson r",scale=alt.Scale(domain=[-1, 1], scheme="redblue", reverse=True)))
    labels = base.mark_text(fontSize=12).encode(text=alt.Text("pearson_r:Q", format=".3f"),color=alt.condition("abs(datum.pearson_r) > 0.65",alt.value("white"),alt.value("#172033")))

    st.altair_chart((cells + labels).properties(height=340))
    st.caption(
        f"Pearson correlation between numerical predictors "
        f"in the {len(eda):,}-record EDA sample."
    )

    with st.expander("Numeric summary statistics"):

        st.dataframe( eda[ list(SAMPLE_RANGES) + list(CATEGORICAL_NUM) ].describe().T.round(3), width="stretch" )


# ============================================================
# 12. MAIN PAGE LAYOUT
# ============================================================

if comparison_only:

    compare_tab, eda_tab, overview_tab = st.tabs([ "Compare Results", "Show EDA", "Dataset Overview" ])

    with compare_tab:
        render_all_models_comparison()

    with eda_tab:
        render_eda()

    with overview_tab:
        render_dataset_overview()

    st.stop()


tab_labels = [ "Prediction", "Model Comparison", "Major Scenarios", "Feature Signal" ]
tabs = st.tabs(tab_labels)
tab_predict, tab_compare, tab_major, tab_signal = tabs


# ============================================================
# TAB 1: PREDICTION
# ============================================================

with tab_predict:

    st.subheader( f"Input Features ({model_name})" )

    c1, c2, c3 = st.columns(3)

    c1.markdown("**Location and Time**")

    row = { "latitude": c1.number_input( "Latitude", -90.0, 90.0, 23.78, step=0.0001, format="%.5f" ),  "longitude": c1.number_input( "Longitude", -180.0, 180.0, 90.40, step=0.0001, format="%.5f" ),  "month": c1.selectbox( "Month", list(range(1, 13)), index=5, format_func=lambda m: calendar.month_name[m] ),  "time_of_day": pick( c1, "Time of day", NOMINAL["time_of_day"] ), }

    c2.markdown("**Road Conditions**")

    row.update({  "speed_limit_zone": c2.selectbox( "Speed limit zone (km/h)", SPEED_LIMITS, index=1 ),  "road_class": pick( c2, "Road class", NOMINAL["road_class"] ),  "road_quality": pick( c2, "Road quality", ORDINAL["road_quality"] ),  "road_surface": pick( c2, "Road surface", NOMINAL["road_surface"] ),  "junction_type": pick( c2, "Junction type", NOMINAL["junction_type"] ), })

    c3.markdown("**Weather and Vehicle**")

    row.update({  "weather_condition": pick( c3, "Weather condition", NOMINAL["weather_condition"] ),  "light_condition": pick( c3, "Light condition", NOMINAL["light_condition"] ),  "visibility_km": c3.number_input( "Visibility (km)", 0.0, 100.0, 5.0, step=0.5 ),  "temperature_celsius": c3.number_input( "Temperature (°C)", -20.0, 60.0, 28.0, step=0.5 ),  "vehicle_type": pick( c3, "Vehicle type", NOMINAL["vehicle_type"] ), })

    st.divider()

    st.subheader("Prediction")

    if pre is None:

        st.error( f"Preprocessor not found: {PRE_PATH}. " "Run preprocessing.py first." )

    elif model is None:

        train_commands = { "KNN (Baseline)": "python KNN.py", "Logistic Regression": "python LR.py", "XGBoost": "python XGB.py", "MLP": "python MLP.py", "SVM": "python SVM.py", }

        st.warning( f"{model_name} model not found: {model_file}. " f"Run {train_commands[model_name]} after preprocessing.py." )

    else:

        if st.button( "Predict", type="primary" ):

            X = pre.transform_raw( pd.DataFrame([row]) )

            feature_names = getattr( model, "feature_names_in_", None )

            if feature_names is not None:
                X = X[list(feature_names)]

            st.session_state["result"] = {  "model": model_name, "row": dict(row), "X": X,  "proba": model.predict_proba(X)[0],  "classes": [ int(c) for c in model.classes_ ], }

        result = st.session_state.get("result")

        if result is None:

            st.info( "Set the input features and click Predict." )

        else:

            if ( result["model"] != model_name or result["row"] != row ):

                st.caption( f"Previous prediction used {result['model']} " "or different inputs. Click Predict again to update." )

            proba = result["proba"]
            classes = result["classes"]

            prediction = class_predictions( np.asarray([proba]), classes, model_name )[0]

            label = TARGET_NAMES[int(prediction)]

            show_result = { "No_Accident": st.success, "Minor": st.warning, "Major": st.error, }
            pred_idx = classes.index(int(prediction))

            show_result[label]( f"Predicted severity: {label} " f"(confidence: {proba[pred_idx]:.1%})" )

            cols = st.columns(len(classes))

            for col, class_code, probability in zip( cols, classes, proba ):

                col.metric( TARGET_NAMES[class_code], f"{probability:.1%}" )

            probability_df = pd.DataFrame({  "Class": [ TARGET_NAMES[c] for c in classes ],  "Probability": proba, })

            st.altair_chart( probability_chart(probability_df) )

            # Keep the vehicle animation.
            components.html( animation_html( result["row"]["vehicle_type"], label == "Major", result["row"] ), height=250 )

            with st.expander("Encoded model input"):

                st.dataframe( result["X"] )


# ============================================================
# TAB 2: MODEL COMPARISON
# ============================================================

with tab_compare:

    render_model_comparison()


# ============================================================
# TAB 3: MAJOR SCENARIOS
# ============================================================

with tab_major:

    st.subheader( f"Scenarios predicted as Major ({model_name})" )

    if pre is None or model is None:

        st.warning( "Preprocessor or model not found. " "Check the Prediction tab." )

    else:

        if st.button("Generate a new random batch"):

            st.session_state["seed"] = ( st.session_state.get("seed", 0) + 1 )

        seed = st.session_state.get( "seed", 0 )

        scen = score_random_scenarios( model_name, model_mtime, seed, N_SCENARIOS )

        major = scen[ scen["Predicted"] == "Major" ]

        m1, m2, m3 = st.columns(3)

        m1.metric( "Random scenarios tested", f"{len(scen):,}" )

        m2.metric( "Predicted as Major", f"{len(major):,} ({len(major) / len(scen):.1%})" )

        m3.metric( "Highest Major probability", f"{scen['Major probability'].max():.1%}" )

        st.caption( "Scenarios are randomly generated over the feature " "ranges. They do not represent the real data distribution." )

        if len(major) >= 30:

            group = major
            note = "Scenarios predicted as Major"

        else:

            group = scen.nlargest( max(30, int(0.05 * len(scen))), "Major probability" )

            note = ( f"Only {len(major)} scenarios were predicted as Major. " "Showing the highest-risk scenarios instead." )

        st.markdown( f"### Sample inputs - {note}" )

        cols = [ "Major probability", "Predicted" ] + ALL_FEATURES

        top = group.sort_values( "Major probability", ascending=False ).head(15)[cols]

        st.dataframe( top.round({ "latitude": 4, "longitude": 4, "temperature_celsius": 1, "visibility_km": 1, "Major probability": 3, }), width="stretch", hide_index=True )

# ============================================================
# TAB 4: FEATURE SIGNAL
# ============================================================

with tab_signal:

    st.subheader( f"Features affecting Major prediction ({model_name})" )

    if pre is None or model is None:

        st.warning( "Preprocessor or model not found. " "Check the Prediction tab." )

    else:

        scen = score_random_scenarios( model_name, model_mtime, st.session_state.get("seed", 0), N_SCENARIOS )

        eff = level_effects(scen)

        st.caption( f"Based on {len(scen):,} random scenarios. " f"Average Major probability: " f"{scen['Major probability'].mean():.1%}." )

        left, right = st.columns(2)

        swing = ( eff.groupby("Feature")["Avg Major probability"] .agg(lambda values: values.max() - values.min()) .reset_index(name="Effect") )

        left.markdown( "**Effect on Major probability**" )

        left.altair_chart( hbar( swing, "Feature", "Effect", "#d64545", ".1%" ) )

        importance = grouped_importance( model, pre, model_name )

        if model_name == "Logistic Regression":

            right.markdown( "**Logistic Regression feature importance**" )

            st.caption( "Based on the absolute coefficient importance " "saved by the Logistic Regression training script." )

        elif model_name == "KNN (Baseline)":

            right.markdown( "**KNN permutation feature importance**" )

            st.caption(
                "Importance is the macro-F1 decrease after shuffling one feature "
                "group on a stratified sample. Run `python KNN.py` to generate it."
            )

        elif model_name == "MLP":

            right.markdown("**Model feature importance**")
            st.caption(
                "Permutation importance from the tuned MLP: the Macro F1-score drop "
                "after shuffling each feature group on a held-out sample."
            )

        else:

            right.markdown( "**Model feature importance**" )

        if importance is not None and not importance.empty:

            right.altair_chart( hbar( importance, "Feature", "Importance", "#3b6ea5", ".1%" ) )

        else:

            right.info( "Feature importance is not available for this model." )

        st.markdown( "### Riskiest conditions" )

        top = eff.assign( Condition=( eff["Feature"] + " = " + eff["Level"] ) ).nlargest( 12, "Avg Major probability" )

        st.altair_chart( hbar( top, "Condition", "Avg Major probability", "#d64545", ".1%", width=560 ) )

        st.divider()

        st.markdown( "### Your current input" )

        st.caption( "Change one feature at a time to observe " "how the Major probability changes." )

        current_row = row

        proba, classes = predict_major( model, pre, pd.DataFrame([current_row]) )

        st.metric( "Major probability", f"{proba[0, classes.index(MAJOR)]:.1%}" )

        sens = sensitivity( model, pre, current_row )

        rows = []

        for col, group in sens.groupby( "Feature", sort=False ):

            highest = group.loc[ group["Major probability"].idxmax() ]

            lowest = group.loc[ group["Major probability"].idxmin() ]

            rows.append({  "Feature": col,  "Current value": str( current_row[col] ),  "Riskiest value": highest["Value"],  "Major prob. at riskiest": ( highest["Major probability"] ),  "Safest value": lowest["Value"],  "Major prob. at safest": ( lowest["Major probability"] ),  "Swing": ( highest["Major probability"] - lowest["Major probability"] ), })

        summary = pd.DataFrame( rows ).sort_values( "Swing", ascending=False )

        st.altair_chart( hbar( summary, "Feature", "Swing", "#d64545", ".1%", width=560 ) )

        st.dataframe( summary.style.format({"Major prob. at riskiest": "{:.1%}", "Major prob. at safest": "{:.1%}", "Swing": "{:.1%}"}), width="stretch", hide_index=True )

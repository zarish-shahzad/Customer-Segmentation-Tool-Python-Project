"""
================================================================================
 Customer Segmentation Tool (v3) — Tkinter + Scikit-learn Edition
================================================================================
Marketers treat all customers the same. This desktop app clusters customers
into actionable marketing segments using K-Means (plus DBSCAN and
Agglomerative Clustering), wrapped in a full multi-page glass-themed GUI.

Everything (clustering engine, database, theme system, custom "glass" widgets,
and every page) lives in this one file for easy distribution.

Run with:
    pip install scikit-learn matplotlib pandas numpy fpdf2
    python3 customer_segmentation_v3.py

    (Tkinter ships with most Python installs. On Debian/Ubuntu, if it's
    missing: sudo apt-get install python3-tk)

--------------------------------------------------------------------------------
WHAT'S NEW IN v3 (5 major new features beyond the standard segmentation flow)
--------------------------------------------------------------------------------
 1. Algorithm Lab       — run K-Means, DBSCAN, and Agglomerative Clustering
                           side-by-side on the same data and compare their
                           silhouette scores before choosing a winner.
 2. CLV & ROI Simulator — estimate Customer Lifetime Value per segment from
                           your own assumptions (order value, frequency,
                           retention years, margin) and see suggested
                           marketing budget allocation.
 3. Anomaly Detection   — Isolation Forest flags unusual customers inside
                           each segment that may need manual review.
 4. Campaign Studio     — auto-drafts a marketing email (subject + body)
                           tailored to each segment's tier, fully editable
                           and exportable to text files.
 5. Feature Insights    — correlation heatmap + ANOVA feature-importance
                           ranking showing which features actually drive
                           the segmentation.

Plus the full standard suite: Dashboard, New Segmentation, animated 3D Cluster
View, Segment Profiles with PDF export, Predict Segment, Compare Runs, a
searchable/exportable Data Explorer, Run History (SQLite), Statistics, and
About.

--------------------------------------------------------------------------------
NOTE ON NAVIGATION (v3.3)
--------------------------------------------------------------------------------
Navigation is a horizontal, website-style tab bar docked to the top of the
window instead of a sidebar menu. Tabs are grouped into two rows so every
page stays a single click away, with the active tab highlighted using the
theme's accent color.

--------------------------------------------------------------------------------
NOTE ON THEME SYSTEM (v3.2)
--------------------------------------------------------------------------------
The theme palette was redesigned around a small set of deliberately composed
themes (rather than many near-duplicate hue variants). Each theme pairs a
neutral, low-noise background with exactly one warm and one cool accent so
charts, buttons, and status colors (success/warning/danger) stay readable and
harmonious together instead of competing for attention.

--------------------------------------------------------------------------------
NOTE ON ICONS (v3.1)
--------------------------------------------------------------------------------
Earlier builds used full-color pictographic emoji (the astral-plane Unicode
block starting at U+1F300, e.g. the trophy/flask/crystal-ball glyphs). Those
require a *color* emoji font. Tkinter's Canvas/Label text renderer does not
do color-font substitution, so on many systems those glyphs silently fall
back to a generic "missing glyph" box. All tab/page icons were switched
to plain monochrome Unicode symbols (the "Dingbats"/"Miscellaneous Symbols"
blocks below U+2800), which are part of ordinary text fonts and render
reliably everywhere Tkinter runs.
================================================================================
"""

import os
import io
import json
import sqlite3
import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import List, Dict, Optional, Any, Tuple

import numpy as np
import pandas as pd

import tkinter as tk
from tkinter import ttk, filedialog, messagebox

import matplotlib
matplotlib.use("TkAgg")
matplotlib.rcParams["font.family"] = "serif"
matplotlib.rcParams["font.serif"] = ["Times New Roman", "Times", "DejaVu Serif"]
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401 (registers 3D projection)

from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from sklearn.ensemble import IsolationForest
from sklearn.feature_selection import f_classif

try:
    from fpdf import FPDF
    HAS_FPDF = True
except Exception:
    HAS_FPDF = False


# ============================================================================
# 1. CLUSTERING ENGINE  (pure logic, no GUI dependencies)
# ============================================================================

SEGMENT_TIERS = [
    ("VIP / Top Tier", "Reward loyalty with premium perks, early access, and personal outreach. "
                        "This is your highest-ROI segment - protect it."),
    ("High Value", "Upsell and cross-sell aggressively; these customers have strong spending power."),
    ("Core / Average", "Standard campaigns work well here. A/B test offers to find who can be upgraded."),
    ("Growth Potential", "Nurture with education and incentives - room to grow their engagement."),
    ("At Risk / Low Value", "Re-engagement or win-back campaigns; consider deprioritizing ad spend."),
]

ALGORITHMS = ["K-Means", "DBSCAN", "Agglomerative"]


def synthetic_mall_dataset(n=200, seed=42) -> pd.DataFrame:
    """Generate a realistic Mall_Customers-style dataset (same schema)."""
    rng = np.random.default_rng(seed)
    centers = [(25, 80), (25, 20), (55, 50), (85, 15), (85, 85)]
    income, spending = [], []
    for _ in range(n):
        cx, cy = centers[rng.integers(0, len(centers))]
        income.append(np.clip(rng.normal(cx, 8), 10, 140))
        spending.append(np.clip(rng.normal(cy, 10), 1, 100))
    return pd.DataFrame({
        "CustomerID": np.arange(1, n + 1),
        "Gender": rng.choice(["Male", "Female"], size=n),
        "Age": rng.integers(18, 70, size=n),
        "Annual Income (k$)": np.round(income, 1),
        "Spending Score (1-100)": np.round(spending, 0).astype(int),
    })


def numeric_columns(df: pd.DataFrame) -> List[str]:
    cols = df.select_dtypes(include=[np.number]).columns.tolist()
    return [c for c in cols if c.lower() not in ("customerid", "id")]


@dataclass
class ClusterResult:
    df: pd.DataFrame
    features: List[str]
    k: int
    silhouette: float
    centers_original: np.ndarray
    segment_names: Dict[int, str]
    dataset_name: str
    algorithm: str = "K-Means"
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    # Kept only in-memory for the live session (not persisted to SQLite) so
    # Predict Segment / Anomaly Detection can score/re-use the live model.
    scaler: Optional[Any] = None
    model: Optional[Any] = None


def _name_segments(labels: np.ndarray, X_scaled: np.ndarray, k_effective: int) -> Dict[int, str]:
    """Rank clusters by mean standardized value ('overall value score') and
    assign human-readable, actionable tier names. Noise points (-1, from
    DBSCAN) always get an explicit 'Unclassified / Noise' label."""
    uniq = sorted(set(int(l) for l in labels))
    real_clusters = [c for c in uniq if c != -1]

    cluster_value = []
    for cid in real_clusters:
        mask = labels == cid
        cluster_value.append(X_scaled[mask].mean())
    order = [real_clusters[i] for i in np.argsort(cluster_value)[::-1]] if real_clusters else []

    names: Dict[int, str] = {}
    n_tiers = len(SEGMENT_TIERS)
    k_named = max(len(real_clusters), 1)
    for rank, cid in enumerate(order):
        tier_idx = min(int(rank * n_tiers / k_named), n_tiers - 1)
        base_name = SEGMENT_TIERS[tier_idx][0]
        names[cid] = base_name if k_named <= n_tiers else f"{base_name} (Cluster {cid})"
    if -1 in uniq:
        names[-1] = "Unclassified / Noise"
    return names


def run_clustering(df: pd.DataFrame, features: List[str], k: int, dataset_name: str,
                    algorithm: str = "K-Means", dbscan_eps: float = 0.8,
                    dbscan_min_samples: int = 5, linkage: str = "ward") -> ClusterResult:
    """Run the selected clustering algorithm. K-Means and Agglomerative both
    honor `k`; DBSCAN discovers its own number of clusters from eps/min_samples
    (k is ignored for DBSCAN but kept in the result for display purposes)."""
    X = df[features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = None
    if algorithm == "K-Means":
        model = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = model.fit_predict(X_scaled)
    elif algorithm == "DBSCAN":
        model = DBSCAN(eps=dbscan_eps, min_samples=dbscan_min_samples)
        labels = model.fit_predict(X_scaled)
    elif algorithm == "Agglomerative":
        model = AgglomerativeClustering(n_clusters=k, linkage=linkage)
        labels = model.fit_predict(X_scaled)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    labels = np.asarray(labels)
    real_labels = labels[labels != -1]
    k_effective = len(set(real_labels.tolist())) if len(real_labels) else 0

    try:
        if k_effective >= 2 and len(set(labels.tolist())) < len(labels):
            sil = float(silhouette_score(X_scaled, labels))
        else:
            sil = 0.0
    except Exception:
        sil = 0.0

    names = _name_segments(labels, X_scaled, k_effective)

    # Cluster centers in original feature space (for DBSCAN/Agglomerative,
    # which don't natively expose centers, compute them from the data).
    uniq_clusters = sorted(set(int(l) for l in labels))
    centers_original = np.array([
        df.loc[labels == cid, features].values.mean(axis=0) if (labels == cid).any()
        else np.zeros(len(features))
        for cid in uniq_clusters
    ])

    result_df = df.copy()
    result_df["Cluster"] = labels
    result_df["Segment"] = result_df["Cluster"].map(names)

    # K-Means is the only algorithm with a directly reusable .predict(); for
    # the others we keep the scaler so Predict Segment can fall back to
    # nearest-center scoring.
    live_model = model if algorithm == "K-Means" else None

    return ClusterResult(
        df=result_df, features=features, k=(k_effective if algorithm != "K-Means" else k),
        silhouette=sil, centers_original=centers_original, segment_names=names,
        dataset_name=dataset_name, algorithm=algorithm, scaler=scaler, model=live_model,
    )


def elbow_data(df: pd.DataFrame, features: List[str], k_max=10):
    X = df[features].values
    X_scaled = StandardScaler().fit_transform(X)
    ks, inertias = [], []
    for k in range(1, k_max + 1):
        km = KMeans(n_clusters=k, random_state=42, n_init=10).fit(X_scaled)
        ks.append(k)
        inertias.append(km.inertia_)
    return ks, inertias


def strategy_for(segment_name: str) -> str:
    for name, strat in SEGMENT_TIERS:
        if name == segment_name or segment_name.startswith(name):
            return strat
    if "Noise" in segment_name or "Unclassified" in segment_name:
        return "These customers didn't fit any dense group - review manually before targeting."
    return "Analyze further before deciding on strategy."


def predict_segment(result: ClusterResult, values: List[float]):
    """Score a brand-new, never-before-seen customer against the last
    trained model. Returns (cluster_id, segment_name, distances_dict)."""
    x = np.array(values).reshape(1, -1)
    if result.scaler is not None and result.model is not None and hasattr(result.model, "predict"):
        x_scaled = result.scaler.transform(x)
        cluster_id = int(result.model.predict(x_scaled)[0])
        dists = np.linalg.norm(result.model.cluster_centers_ - x_scaled, axis=1)
        dist_map = {result.segment_names.get(i, f"Cluster {i}"): float(d)
                    for i, d in enumerate(dists)}
    else:
        # Fallback: nearest center in original feature space (works for any
        # algorithm, including reloaded history runs with no live model).
        dists = np.linalg.norm(result.centers_original - x, axis=1)
        uniq_clusters = sorted(set(int(c) for c in result.df["Cluster"].unique()))
        cluster_id = uniq_clusters[int(np.argmin(dists))]
        dist_map = {result.segment_names.get(cid, f"Cluster {cid}"): float(d)
                    for cid, d in zip(uniq_clusters, dists)}
    segment = result.segment_names.get(cluster_id, f"Cluster {cluster_id}")
    return cluster_id, segment, dist_map


def detect_anomalies(result: ClusterResult, contamination: float = 0.05) -> pd.DataFrame:
    """Run Isolation Forest over the clustered feature space and return the
    rows flagged as outliers, with an anomaly score column attached."""
    X = result.df[result.features].values
    scaler = result.scaler if result.scaler is not None else StandardScaler().fit(X)
    X_scaled = scaler.transform(X)

    iso = IsolationForest(contamination=contamination, random_state=42, n_estimators=200)
    flags = iso.fit_predict(X_scaled)          # -1 = anomaly, 1 = normal
    scores = iso.decision_function(X_scaled)    # lower = more anomalous

    out = result.df.copy()
    out["AnomalyScore"] = scores
    out = out[flags == -1].sort_values("AnomalyScore")
    return out


def feature_insights(result: ClusterResult) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (correlation_matrix, importance_df) where importance_df ranks
    every clustering feature by its ANOVA F-value against the cluster label
    (higher F = the feature separates the segments more strongly)."""
    df = result.df
    corr = df[result.features].corr()

    valid = df["Cluster"] != -1
    X = df.loc[valid, result.features].values
    y = df.loc[valid, "Cluster"].values
    try:
        f_vals, p_vals = f_classif(X, y)
    except Exception:
        f_vals, p_vals = np.zeros(len(result.features)), np.ones(len(result.features))

    importance = pd.DataFrame({
        "Feature": result.features,
        "F-Score": np.nan_to_num(f_vals, nan=0.0),
        "p-value": np.nan_to_num(p_vals, nan=1.0),
    }).sort_values("F-Score", ascending=False).reset_index(drop=True)
    return corr, importance


def estimate_clv(result: ClusterResult, spend_feature: str, avg_order_value: float,
                  purchase_frequency_per_year: float, retention_years: float,
                  margin_pct: float) -> pd.DataFrame:
    """Very transparent, assumption-driven CLV model:

        segment_weight  = segment's mean(spend_feature) / overall mean(spend_feature)
        annual_revenue  = avg_order_value * purchase_frequency_per_year * segment_weight
        CLV             = annual_revenue * retention_years * (margin_pct / 100)

    This keeps the math auditable for a marketer (no black box), while still
    differentiating segments using whatever "spending-like" feature the user
    picks from their own dataset.
    """
    df = result.df
    overall_mean = df[spend_feature].mean() or 1.0
    rows = []
    for seg, sub in df.groupby("Segment"):
        weight = (sub[spend_feature].mean() / overall_mean) if overall_mean else 1.0
        annual_revenue = avg_order_value * purchase_frequency_per_year * weight
        clv = annual_revenue * retention_years * (margin_pct / 100.0)
        rows.append({
            "Segment": seg, "Customers": len(sub), "Weight": weight,
            "Est. Annual Revenue/Customer": annual_revenue,
            "Est. CLV/Customer": clv,
            "Est. Segment Total CLV": clv * len(sub),
        })
    out = pd.DataFrame(rows).sort_values("Est. CLV/Customer", ascending=False).reset_index(drop=True)
    total = out["Est. Segment Total CLV"].sum() or 1.0
    out["Suggested Budget Share %"] = (out["Est. Segment Total CLV"] / total * 100).round(1)
    return out


CAMPAIGN_TEMPLATES = {
    "VIP / Top Tier": {
        "subject": "You're one of our most valued customers, {name}",
        "body": ("Hi {name},\n\nAs one of our top-tier customers, we wanted to give you early access "
                 "to our newest collection before anyone else. Enjoy complimentary priority support "
                 "and a personal thank-you gift on your next order.\n\nWe appreciate you.\n\n"
                 "— The Team"),
    },
    "High Value": {
        "subject": "A little something extra for you, {name}",
        "body": ("Hi {name},\n\nBased on what you've loved so far, we've put together a curated "
                 "bundle we think you'll enjoy. Use code UPGRADE15 for 15% off your next order.\n\n"
                 "— The Team"),
    },
    "Core / Average": {
        "subject": "New arrivals you might like, {name}",
        "body": ("Hi {name},\n\nWe've just launched a few things we think match your taste. "
                 "Take a look and let us know what you think - your feedback genuinely shapes "
                 "what we build next.\n\n— The Team"),
    },
    "Growth Potential": {
        "subject": "Here's how to get the most out of your account, {name}",
        "body": ("Hi {name},\n\nA lot of customers don't realize everything that's included with "
                 "their account. Here's a quick 3-step guide to help you get more value - plus a "
                 "small welcome incentive to try something new.\n\n— The Team"),
    },
    "At Risk / Low Value": {
        "subject": "We miss you, {name} - here's 20% back",
        "body": ("Hi {name},\n\nIt's been a while! We'd love to have you back. Here's 20% off your "
                 "next order, no strings attached. Tell us what didn't work last time and we'll "
                 "make it right.\n\n— The Team"),
    },
    "Unclassified / Noise": {
        "subject": "We'd love to learn more about you, {name}",
        "body": ("Hi {name},\n\nYour shopping pattern is a little unique compared to everyone else - "
                 "which usually means there's an opportunity we're missing. Reply and tell us what "
                 "you're looking for and we'll tailor something just for you.\n\n— The Team"),
    },
}


def generate_campaign_copy(segment_name: str, customer_name: str = "there") -> Dict[str, str]:
    tmpl = None
    for key, val in CAMPAIGN_TEMPLATES.items():
        if segment_name == key or segment_name.startswith(key):
            tmpl = val
            break
    if tmpl is None:
        tmpl = {"subject": "A message for you, {name}",
                "body": "Hi {name},\n\nThanks for being a customer!\n\n— The Team"}
    return {"subject": tmpl["subject"].format(name=customer_name),
            "body": tmpl["body"].format(name=customer_name)}


# ============================================================================
# 2. DATABASE  (SQLite persistence for run history, anomalies & campaigns)
# ============================================================================

DB_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "segmentation_history_v3.db")


class Database:
    def __init__(self, path: str = DB_PATH):
        self.path = path
        self._init_db()

    def _connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self):
        conn = self._connect()
        conn.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                dataset_name TEXT,
                algorithm TEXT,
                n_customers INTEGER,
                k INTEGER,
                features_json TEXT,
                silhouette REAL,
                segment_summary_json TEXT,
                data_json TEXT
            )
        """)
        conn.commit()
        conn.close()

    def insert_run(self, result: ClusterResult) -> int:
        summary = []
        for seg, sub in result.df.groupby("Segment"):
            row = {"segment": seg, "count": int(len(sub))}
            for f in result.features:
                row[f"avg_{f}"] = float(sub[f].mean())
            summary.append(row)

        conn = self._connect()
        cur = conn.execute("""
            INSERT INTO runs
                (timestamp, dataset_name, algorithm, n_customers, k, features_json,
                 silhouette, segment_summary_json, data_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            result.timestamp, result.dataset_name, result.algorithm, len(result.df), result.k,
            json.dumps(result.features), result.silhouette,
            json.dumps(summary), result.df.to_json(orient="records"),
        ))
        conn.commit()
        new_id = cur.lastrowid
        conn.close()
        return new_id

    def fetch_all(self) -> List[Dict]:
        conn = self._connect()
        rows = conn.execute("SELECT * FROM runs ORDER BY id DESC").fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def fetch_one(self, run_id: int) -> Optional[Dict]:
        conn = self._connect()
        row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def delete_run(self, run_id: int):
        conn = self._connect()
        conn.execute("DELETE FROM runs WHERE id = ?", (run_id,))
        conn.commit()
        self._renumber_ids(conn)
        conn.close()

    def _renumber_ids(self, conn):
        """Keep displayed run IDs gap-free after a deletion. Safe to run
        repeatedly: ascending-order reassignment guarantees each target slot
        is free by the time it's assigned."""
        rows = conn.execute("SELECT id FROM runs ORDER BY id ASC").fetchall()
        for new_id, row in enumerate(rows, start=1):
            old_id = row["id"]
            if old_id != new_id:
                conn.execute("UPDATE runs SET id = ? WHERE id = ?", (new_id, old_id))
        conn.commit()
        conn.execute("UPDATE sqlite_sequence SET seq = ? WHERE name = 'runs'", (len(rows),))
        conn.commit()

    def clear_all(self):
        conn = self._connect()
        conn.execute("DELETE FROM runs")
        conn.execute("UPDATE sqlite_sequence SET seq = 0 WHERE name = 'runs'")
        conn.commit()
        conn.close()


# ============================================================================
# 3. THEME SYSTEM
# ============================================================================
#
# Redesigned around a small set of deliberately composed themes rather than
# many near-duplicate hue variants. Each theme has:
#   - one calm neutral background (a very short top->bottom gradient, not a
#     rainbow), so content stays the focus
#   - exactly one warm accent + one cool accent that are checked to sit at a
#     similar perceived brightness, so buttons/links don't fight each other
#   - success/warning/danger colors tuned to read clearly against `card`
#     without turning into a traffic light
#   - a dedicated `chart_palette` (5-6 colors) used for cluster charts, so
#     scatter/bar/pie colors are curated per-theme instead of one hardcoded
#     rainbow list reused everywhere
#
THEMES = {
    "Slate Aurora (Light)": {
        "bg_top": "#EEF1F6", "bg_bottom": "#E1E6EF",
        "sidebar_top": "#E7EBF3", "sidebar_bottom": "#D9E0EC",
        "card": "#FFFFFF", "card_border": "#DCE2EE",
        "glass_tint": "#FFFFFF",
        "text": "#1F2937", "muted": "#6B7280",
        "accent": "#3E63DD", "accent2": "#B5484D",
        "success": "#1F8A57", "warning": "#B7791F", "danger": "#C4392B",
        "nav_active": "#FFFFFF",
        "shadow": "#C7D0E0",
        "chart_palette": ["#3E63DD", "#B5484D", "#1F8A57", "#B7791F", "#7C5CBF", "#2E9AA8"],
    },
    "Warm Parchment (Light)": {
        "bg_top": "#FBF7F0", "bg_bottom": "#F1E7D6",
        "sidebar_top": "#F6EEE0", "sidebar_bottom": "#EBDEC7",
        "card": "#FFFDF9", "card_border": "#E7D8BF",
        "glass_tint": "#FFFFFF",
        "text": "#3A2E22", "muted": "#8A7A65",
        "accent": "#B5651D", "accent2": "#3F6B5C",
        "success": "#3F7D4E", "warning": "#B5651D", "danger": "#A6403A",
        "nav_active": "#FFFFFF",
        "shadow": "#DCC7A3",
        "chart_palette": ["#B5651D", "#3F6B5C", "#7C5CBF", "#A6403A", "#2E7D9A", "#8A8A3D"],
    },
    "Midnight Indigo (Dark)": {
        "bg_top": "#161A2C", "bg_bottom": "#0F1220",
        "sidebar_top": "#1A1E33", "sidebar_bottom": "#121527",
        "card": "#20253F", "card_border": "#323A5C",
        "glass_tint": "#323A5C",
        "text": "#EEF0FB", "muted": "#9AA1C4",
        "accent": "#6E8BFF", "accent2": "#E08A6B",
        "success": "#4FC382", "warning": "#E0A94F", "danger": "#F0716F",
        "nav_active": "#323A5C",
        "shadow": "#0A0C17",
        "chart_palette": ["#6E8BFF", "#E08A6B", "#4FC382", "#E0A94F", "#B98BF0", "#4FB8D6"],
    },
    "Graphite Sage (Dark)": {
        "bg_top": "#1B1D1C", "bg_bottom": "#121413",
        "sidebar_top": "#1F2220", "sidebar_bottom": "#161816",
        "card": "#262A28", "card_border": "#3A403C",
        "glass_tint": "#3A403C",
        "text": "#F1F3F0", "muted": "#A6ACA6",
        "accent": "#7FB08A", "accent2": "#D7A464",
        "success": "#63C08A", "warning": "#D7A464", "danger": "#E27C7C",
        "nav_active": "#3A403C",
        "shadow": "#0A0B0A",
        "chart_palette": ["#7FB08A", "#D7A464", "#6FA7D6", "#C77FA8", "#E27C7C", "#A6AC6A"],
    },
    "Synthwave Nebula (Dark)": {
        "bg_top": "#1B1030", "bg_bottom": "#120A24",
        "sidebar_top": "#1F1338", "sidebar_bottom": "#150C29",
        "card": "#251A42", "card_border": "#3D2B63",
        "glass_tint": "#3D2B63",
        "text": "#F4EEFF", "muted": "#B39FD6",
        "accent": "#B15CFF", "accent2": "#FF63B0",
        "success": "#3FD8C4", "warning": "#FFB454", "danger": "#FF5F87",
        "nav_active": "#3D2B63",
        "shadow": "#0A0616",
        "chart_palette": ["#B15CFF", "#FF63B0", "#3FD8C4", "#7C8CFF", "#FF9AD5", "#5CE0FF"],
    },
    "Crimson Noir (Light)": {
        "bg_top": "#F7F7F7", "bg_bottom": "#EAEAEA",
        "sidebar_top": "#EDEDED", "sidebar_bottom": "#DEDEDE",
        "card": "#FFFFFF", "card_border": "#D8D8D8",
        "glass_tint": "#FFFFFF",
        "text": "#161616", "muted": "#6E6E6E",
        "accent": "#D0202B", "accent2": "#1A1A1A",
        "success": "#2E7D46", "warning": "#B8860B", "danger": "#D0202B",
        "nav_active": "#FFFFFF",
        "shadow": "#CACACA",
        "chart_palette": ["#D0202B", "#1A1A1A", "#8A8A8A", "#7A0E15", "#4A4A4A", "#B0111C"],
    },
    "Citrus Navy (Light)": {
        "bg_top": "#F8F9FB", "bg_bottom": "#EEF1F6",
        "sidebar_top": "#EEF0F5", "sidebar_bottom": "#E2E6EF",
        "card": "#FFFFFF", "card_border": "#E3E7EF",
        "glass_tint": "#FFFFFF",
        "text": "#1B2340", "muted": "#7A8199",
        "accent": "#FF7A45", "accent2": "#1B2340",
        "success": "#2E9B5D", "warning": "#E0A83D", "danger": "#E1503F",
        "nav_active": "#1B2340",
        "shadow": "#D7DCE6",
        "chart_palette": ["#FF7A45", "#1B2340", "#2E9B5D", "#4F86C6", "#E0A83D", "#E1503F"],
    },
}

DEFAULT_THEME_NAME = "Slate Aurora (Light)"

# Fallback palette for any code path that references a chart palette before
# a theme is fully wired in (kept for safety; normal runtime always uses
# theme["chart_palette"]).
_FALLBACK_CHART_PALETTE = ["#3E63DD", "#B5484D", "#1F8A57", "#B7791F", "#7C5CBF", "#2E9AA8"]


def chart_colors(theme: dict) -> List[str]:
    return theme.get("chart_palette", _FALLBACK_CHART_PALETTE)


# FONT_FAMILY / FONT_FAMILY_HEADING are resolved once a Tk root exists (see
# init_fonts(), called first thing in MainWindow.__init__) by checking which
# of a preferred, more "designed" font stack is actually installed on this
# machine, and falling back gracefully. This keeps the UI legible everywhere
# while still looking noticeably more polished than the Tk default on
# systems that do have nicer fonts available.
FONT_FAMILY = "Segoe UI"
FONT_FAMILY_HEADING = "Segoe UI Semibold"

_BODY_FONT_STACK = ["Segoe UI", "Helvetica Neue", "Helvetica", "Liberation Sans", "DejaVu Sans", "Arial"]
_HEADING_FONT_STACK = ["Segoe UI Semibold", "Segoe UI", "Helvetica Neue", "Helvetica",
                       "Liberation Sans", "DejaVu Sans", "Arial"]


def _first_available_font(preferred, fallback):
    try:
        import tkinter.font as tkfont
        available = set(tkfont.families())
    except Exception:
        return fallback
    for name in preferred:
        if name in available:
            return name
    return fallback


def init_fonts():
    """Call once a Tk root has been created. Picks the best-looking
    available font family for body text and for headings."""
    global FONT_FAMILY, FONT_FAMILY_HEADING
    FONT_FAMILY = _first_available_font(_BODY_FONT_STACK, "Segoe UI")
    FONT_FAMILY_HEADING = _first_available_font(_HEADING_FONT_STACK, FONT_FAMILY)


def font(size=11, weight="normal", heading=False):
    fam = FONT_FAMILY_HEADING if heading else FONT_FAMILY
    return (fam, size, weight)


# ============================================================================
# 4. CUSTOM "GLASS" WIDGETS  (Canvas-based rounded cards / buttons / gradients)
# ============================================================================

def round_rect_points(x1, y1, x2, y2, r):
    """Point list for a smooth rounded rectangle (used with create_polygon)."""
    r = min(r, (x2 - x1) / 2, (y2 - y1) / 2)
    return [
        x1 + r, y1, x2 - r, y1, x2, y1, x2, y1 + r,
        x2, y2 - r, x2, y2, x2 - r, y2, x1 + r, y2,
        x1, y2, x1, y2 - r, x1, y1 + r, x1, y1,
    ]


class GradientBackground(tk.Canvas):
    """A full-window vertical gradient background, redrawn on resize."""
    def __init__(self, parent, top_color, bottom_color, **kwargs):
        super().__init__(parent, highlightthickness=0, bd=0, **kwargs)
        self.top_color = top_color
        self.bottom_color = bottom_color
        self.bind("<Configure>", self._redraw)

    def set_colors(self, top_color, bottom_color):
        self.top_color = top_color
        self.bottom_color = bottom_color
        self._redraw()

    def _hex_to_rgb(self, h):
        h = h.lstrip("#")
        return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))

    def _redraw(self, event=None):
        self.delete("grad")
        w = self.winfo_width()
        h = self.winfo_height()
        if w < 2 or h < 2:
            return
        r1, g1, b1 = self._hex_to_rgb(self.top_color)
        r2, g2, b2 = self._hex_to_rgb(self.bottom_color)
        steps = max(h // 3, 1)
        for i in range(steps):
            t = i / max(steps - 1, 1)
            r = int(r1 + (r2 - r1) * t)
            g = int(g1 + (g2 - g1) * t)
            b = int(b1 + (b2 - b1) * t)
            color = f"#{r:02x}{g:02x}{b:02x}"
            y0 = int(h * i / steps)
            y1 = int(h * (i + 1) / steps) + 1
            self.create_rectangle(0, y0, w, y1, fill=color, outline=color, tags="grad")
        self.tag_lower("grad")


class GlassCard(tk.Frame):
    """A rounded 'glass' card: a Canvas draws a soft shadow + rounded panel,
    and a real tk.Frame (for normal child widgets) is embedded on top via
    create_window. Call .body for the frame to pack/grid children into."""
    def __init__(self, parent, theme, radius=14, padding=16, **kwargs):
        super().__init__(parent, bg=parent.cget("bg") if isinstance(parent, (tk.Frame, tk.Canvas)) else None,
                          highlightthickness=0, bd=0, **kwargs)
        self.theme = theme
        self.radius = radius
        self.padding = padding

        self.canvas = tk.Canvas(self, highlightthickness=0, bd=0, bg=self.cget("bg"))
        self.canvas.pack(fill="both", expand=True)

        self.body = tk.Frame(self.canvas, bg=theme["card"])
        self._win = self.canvas.create_window(padding, padding, anchor="nw", window=self.body)
        self._drawn_h = max(self.body.winfo_reqheight() + padding * 2, 10)

        # IMPORTANT: the canvas's <Configure> handler only ever redraws the
        # panel shape at the canvas's *current* width/height - it never
        # recomputes height from the body here. If it did, setting
        # canvas height (which changes the canvas's own reqsize) could
        # re-fire <Configure> with a different width (e.g. due to a
        # wrapped Label reflowing), which recomputes a different height,
        # which re-fires Configure again - an infinite two-state loop.
        # Height changes only ever happen through an explicit relayout()
        # call (see _on_body_resize -> scheduled via after_idle, debounced).
        self.canvas.bind("<Configure>", lambda e: self._draw_panel(e.width, self._drawn_h))
        self.body.bind("<Configure>", self._on_body_resize)
        self._relayout_pending = False

    def set_theme(self, theme):
        self.theme = theme
        self.body.configure(bg=theme["card"])
        self.relayout()

    def _on_body_resize(self, event=None):
        if self._relayout_pending:
            return
        self._relayout_pending = True
        self.after_idle(self.relayout)

    def relayout(self):
        self._relayout_pending = False
        if not self.winfo_exists():
            return
        h = max(self.body.winfo_reqheight() + self.padding * 2, 10)
        if h != self._drawn_h and int(float(self.canvas.cget("height") or 0)) != int(h):
            self._drawn_h = h
            self.canvas.configure(height=h)
        self._draw_panel(self.canvas.winfo_width(), h)

    def _draw_panel(self, w, h):
        if w < 4 or h < 4:
            return
        self.canvas.delete("panel")
        shadow_pts = round_rect_points(4, 6, w - 2, h - 1, self.radius)
        self.canvas.create_polygon(shadow_pts, smooth=True, fill=self.theme["shadow"],
                                    outline="", tags="panel")
        pts = round_rect_points(2, 2, w - 4, h - 5, self.radius)
        self.canvas.create_polygon(pts, smooth=True, fill=self.theme["card"],
                                    outline=self.theme["card_border"], width=1, tags="panel")
        self.canvas.tag_lower("panel")
        self.canvas.coords(self._win, self.padding, self.padding)
        self.canvas.itemconfig(self._win, width=max(w - self.padding * 2, 10))


# ---- Monochrome vector icon set (used instead of color emoji everywhere) --
def draw_glyph_icon(canvas, shape, cx, cy, r, color):
    """Draws a small monochrome vector icon centered at (cx, cy) with
    'radius' r, on any tk.Canvas, using only lines/polygons/ovals - never
    relies on a color-emoji font, so it always renders the same everywhere."""
    if shape == "star":
        pts = []
        for i in range(10):
            ang = -np.pi / 2 + i * np.pi / 5
            rad = r if i % 2 == 0 else r * 0.42
            pts += [cx + rad * np.cos(ang), cy + rad * np.sin(ang)]
        canvas.create_polygon(pts, fill=color, outline="")
    elif shape == "flask":
        canvas.create_polygon(cx - r * 0.22, cy - r, cx + r * 0.22, cy - r,
                               cx + r * 0.22, cy - r * 0.15, cx + r, cy + r,
                               cx - r, cy + r, cx - r * 0.22, cy - r * 0.15,
                               fill=color, outline="", smooth=False)
        canvas.create_rectangle(cx - r * 0.3, cy - r - r * 0.25, cx + r * 0.3, cy - r,
                                 fill=color, outline="")
    elif shape == "diamond":
        canvas.create_polygon(cx, cy - r, cx + r, cy, cx, cy + r, cx - r, cy, fill=color, outline="")
    elif shape == "cards":
        canvas.create_rectangle(cx - r, cy - r * 0.7, cx + r * 0.5, cy + r * 0.15,
                                 fill=color, outline="")
        canvas.create_rectangle(cx - r * 0.5, cy - r * 0.15, cx + r, cy + r * 0.7,
                                 fill="", outline=color, width=2)
    elif shape == "spark":
        canvas.create_polygon(cx, cy - r, cx + r * 0.28, cy - r * 0.28, cx + r, cy,
                               cx + r * 0.28, cy + r * 0.28, cx, cy + r, cx - r * 0.28, cy + r * 0.28,
                               cx - r, cy, cx - r * 0.28, cy - r * 0.28, fill=color, outline="")
    elif shape == "gear":
        canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=max(2, int(r * 0.32)))
        canvas.create_oval(cx - r * 0.32, cy - r * 0.32, cx + r * 0.32, cy + r * 0.32, fill=color, outline="")
        for i in range(6):
            ang = i * np.pi / 3
            x1, y1 = cx + r * 0.85 * np.cos(ang), cy + r * 0.85 * np.sin(ang)
            x2, y2 = cx + r * 1.25 * np.cos(ang), cy + r * 1.25 * np.sin(ang)
            canvas.create_line(x1, y1, x2, y2, fill=color, width=max(2, int(r * 0.3)))
    elif shape == "dollar":
        canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=max(2, int(r * 0.22)))
        canvas.create_text(cx, cy, text="$", fill=color, font=("Segoe UI", int(r * 1.1), "bold"))
    elif shape == "warning":
        canvas.create_polygon(cx, cy - r, cx + r, cy + r * 0.8, cx - r, cy + r * 0.8, fill=color, outline="")
        canvas.create_rectangle(cx - r * 0.09, cy - r * 0.35, cx + r * 0.09, cy + r * 0.15,
                                 fill="white", outline="")
        canvas.create_oval(cx - r * 0.09, cy + r * 0.32, cx + r * 0.09, cy + r * 0.5, fill="white", outline="")
    elif shape == "mail":
        canvas.create_rectangle(cx - r, cy - r * 0.7, cx + r, cy + r * 0.7, fill=color, outline="")
        canvas.create_polygon(cx - r, cy - r * 0.7, cx, cy + r * 0.1, cx + r, cy - r * 0.7,
                               fill="", outline=canvas.cget("bg"), width=max(2, int(r * 0.25)))
    elif shape == "brain":
        canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=max(2, int(r * 0.28)))
        canvas.create_line(cx, cy - r * 0.6, cx, cy + r * 0.6, fill=color, width=max(2, int(r * 0.18)))
        canvas.create_arc(cx - r * 0.6, cy - r * 0.6, cx, cy, start=0, extent=180, style="arc",
                           outline=color, width=max(1, int(r * 0.14)))
        canvas.create_arc(cx, cy - r * 0.6, cx + r * 0.6, cy, start=180, extent=180, style="arc",
                           outline=color, width=max(1, int(r * 0.14)))
    elif shape == "scale":
        canvas.create_line(cx, cy - r, cx, cy + r * 0.7, fill=color, width=max(2, int(r * 0.18)))
        canvas.create_line(cx - r, cy - r * 0.55, cx + r, cy - r * 0.55, fill=color, width=max(2, int(r * 0.16)))
        canvas.create_oval(cx - r - 2, cy + r * 0.55, cx - r + r * 0.7, cy + r * 0.55 + r * 0.7,
                            outline=color, width=max(1, int(r * 0.14)))
        canvas.create_oval(cx + r - r * 0.7, cy + r * 0.55, cx + r + 2, cy + r * 0.55 + r * 0.7,
                            outline=color, width=max(1, int(r * 0.14)))
    elif shape == "search":
        canvas.create_oval(cx - r * 0.7, cy - r, cx + r * 0.5, cy + r * 0.2, outline=color,
                            width=max(2, int(r * 0.22)))
        canvas.create_line(cx + r * 0.2, cy + r * 0.1, cx + r, cy + r, fill=color, width=max(2, int(r * 0.24)))
    elif shape == "hourglass":
        canvas.create_polygon(cx - r, cy - r, cx + r, cy - r, cx, cy, fill=color, outline="")
        canvas.create_polygon(cx - r, cy + r, cx + r, cy + r, cx, cy, fill=color, outline="")
    elif shape == "chart":
        bw = r * 0.5
        canvas.create_rectangle(cx - r, cy + r * 0.2, cx - r + bw, cy + r, fill=color, outline="")
        canvas.create_rectangle(cx - bw * 0.5, cy - r * 0.3, cx - bw * 0.5 + bw, cy + r, fill=color, outline="")
        canvas.create_rectangle(cx + r - bw, cy - r, cx + r, cy + r, fill=color, outline="")
    elif shape == "info":
        canvas.create_oval(cx - r, cy - r, cx + r, cy + r, outline=color, width=max(2, int(r * 0.22)))
        canvas.create_text(cx, cy, text="i", fill=color, font=("Georgia", int(r * 1.3), "bold"))
    elif shape == "trophy":
        canvas.create_rectangle(cx - r * 0.5, cy + r * 0.35, cx + r * 0.5, cy + r * 0.65, fill=color, outline="")
        canvas.create_rectangle(cx - r * 0.75, cy + r * 0.65, cx + r * 0.75, cy + r * 0.85, fill=color, outline="")
        canvas.create_polygon(cx - r * 0.55, cy - r, cx + r * 0.55, cy - r, cx + r * 0.4, cy + r * 0.35,
                               cx - r * 0.4, cy + r * 0.35, fill=color, outline="")
        canvas.create_arc(cx - r * 1.05, cy - r * 0.85, cx - r * 0.4, cy - r * 0.1, start=90, extent=200,
                           style="arc", outline=color, width=max(1, int(r * 0.16)))
        canvas.create_arc(cx + r * 0.4, cy - r * 0.85, cx + r * 1.05, cy - r * 0.1, start=-90, extent=200,
                           style="arc", outline=color, width=max(1, int(r * 0.16)))
    else:  # generic rounded square fallback
        canvas.create_rectangle(cx - r, cy - r, cx + r, cy + r, fill=color, outline="")


class PillButton(tk.Canvas):
    """A rounded pill-shaped button drawn on canvas (used for primary /
    secondary / nav / danger actions - gives the soft glass-app look that
    plain tk.Button can't achieve). Optionally draws a monochrome vector
    icon (see draw_glyph_icon) to the left of the label instead of relying
    on color-emoji glyphs, which don't render reliably in Tkinter."""
    def __init__(self, parent, text, command=None, theme=None, kind="primary",
                 width=180, height=38, font_size=11, icon=None, **kwargs):
        bg = parent.cget("bg") if isinstance(parent, (tk.Frame, tk.Canvas)) else "#FFFFFF"
        super().__init__(parent, width=width, height=height, highlightthickness=0,
                          bd=0, bg=bg, cursor="hand2", **kwargs)
        self.command = command
        self.theme = theme
        self.kind = kind
        self.text = text
        self.font_size = font_size
        self.icon = icon
        self._enabled = True
        self.bind("<Button-1>", self._on_click)
        self.bind("<Enter>", lambda e: self._redraw(hover=True))
        self.bind("<Leave>", lambda e: self._redraw(hover=False))
        self.bind("<Configure>", lambda e: self._redraw())
        self._redraw()

    def _colors(self):
        t = self.theme
        if self.kind == "primary":
            return t["accent"], "#FFFFFF"
        if self.kind == "secondary":
            return t["accent2"], "#FFFFFF"
        if self.kind == "danger":
            return t["danger"], "#FFFFFF"
        if self.kind == "success":
            return t["success"], "#FFFFFF"
        if self.kind == "nav":
            return t["accent"], "#FFFFFF"
        if self.kind == "nav_inactive":
            return "", t["text"]
        return t["accent"], "#FFFFFF"

    def set_text(self, text):
        self.text = text
        self._redraw()

    def set_enabled(self, enabled: bool):
        self._enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._redraw()

    def _redraw(self, hover=False):
        self.delete("all")
        w = int(self.cget("width"))
        h = int(self.cget("height"))
        fill, fg = self._colors()
        if not self._enabled:
            fill, fg = self.theme["muted"], "#FFFFFF"
        if fill:
            pts = round_rect_points(1, 1, w - 1, h - 1, h / 2 if self.kind != "nav_inactive" else 10)
            shade = fill
            if hover and self._enabled:
                shade = self._lighten(fill, 0.12)
            self.create_polygon(pts, smooth=True, fill=shade, outline="")
        elif hover:
            pts = round_rect_points(1, 1, w - 1, h - 1, 10)
            self.create_polygon(pts, smooth=True, fill=self.theme["card_border"], outline="")

        text_x = w / 2
        if self.icon:
            icon_cx = 22
            draw_glyph_icon(self, self.icon, icon_cx, h / 2, h * 0.22, fg)
            self.create_text(icon_cx + h * 0.32 + 8, h / 2, text=self.text, fill=fg, anchor="w",
                              font=font(self.font_size, "bold", heading=True))
        else:
            self.create_text(text_x, h / 2, text=self.text, fill=fg,
                              font=font(self.font_size, "bold", heading=True))

    def _lighten(self, hexcolor, amt):
        hexcolor = hexcolor.lstrip("#")
        r, g, b = (int(hexcolor[i:i + 2], 16) for i in (0, 2, 4))
        r = min(255, int(r + (255 - r) * amt))
        g = min(255, int(g + (255 - g) * amt))
        b = min(255, int(b + (255 - b) * amt))
        return f"#{r:02x}{g:02x}{b:02x}"

    def _on_click(self, event=None):
        if self._enabled and self.command:
            self.command()


class CircleButton(tk.Canvas):
    """A floating circular accent button (mirrors the blue circular icon in
    the reference mockup) - used for the main 'Run' action."""
    def __init__(self, parent, symbol, command=None, theme=None, diameter=52, **kwargs):
        bg = parent.cget("bg") if isinstance(parent, (tk.Frame, tk.Canvas)) else "#FFFFFF"
        super().__init__(parent, width=diameter, height=diameter, highlightthickness=0,
                          bd=0, bg=bg, cursor="hand2", **kwargs)
        self.command = command
        self.theme = theme
        self.symbol = symbol
        self.diameter = diameter
        self.bind("<Button-1>", lambda e: self.command() if self.command else None)
        self.bind("<Enter>", lambda e: self._redraw(True))
        self.bind("<Leave>", lambda e: self._redraw(False))
        self._redraw()

    def _redraw(self, hover=False):
        self.delete("all")
        d = self.diameter
        color = self.theme["accent2"] if hover else self.theme["accent"]
        self.create_oval(2, 2, d - 2, d - 2, fill=color, outline="")
        self.create_polygon(d * 0.4, d * 0.3, d * 0.4, d * 0.7, d * 0.68, d * 0.5,
                             fill="#FFFFFF", outline="")


class SectionHeading(tk.Label):
    def __init__(self, parent, text, theme):
        super().__init__(parent, text=text.upper(), bg=parent.cget("bg"), fg=theme["accent"],
                          font=font(11, "bold", heading=True), anchor="w")


class StatCard(GlassCard):
    def __init__(self, parent, theme, label, value, icon=None):
        super().__init__(parent, theme, radius=16, padding=14)
        top = tk.Frame(self.body, bg=theme["card"])
        top.pack(fill="x", anchor="w")
        if icon:
            c = tk.Canvas(top, width=26, height=26, bg=theme["card"], highlightthickness=0)
            c.pack(side="left", padx=(0, 8))
            draw_glyph_icon(c, icon, 13, 13, 10, theme["accent"])
        self.value_lbl = tk.Label(top, text=value, bg=theme["card"], fg=theme["accent"],
                                   font=font(24, "bold", heading=True), anchor="w")
        self.value_lbl.pack(side="left", fill="x", anchor="w")
        self.label_lbl = tk.Label(self.body, text=label, bg=theme["card"], fg=theme["muted"],
                                   font=font(10, "bold"), anchor="w")
        self.label_lbl.pack(fill="x", anchor="w")

    def set_value(self, value):
        self.value_lbl.configure(text=value)

    def set_theme(self, theme):
        super().set_theme(theme)
        self.value_lbl.configure(bg=theme["card"], fg=theme["accent"])
        self.label_lbl.configure(bg=theme["card"], fg=theme["muted"])


class ScrollableFrame(tk.Frame):
    """A vertically scrollable container. Use .body as the parent for
    children; mouse-wheel scrolling is bound automatically."""
    def __init__(self, parent, bg):
        super().__init__(parent, bg=bg)
        self.canvas = tk.Canvas(self, bg=bg, highlightthickness=0, bd=0)
        self.vbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=self.vbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        self.vbar.pack(side="right", fill="y")

        self.body = tk.Frame(self.canvas, bg=bg)
        self._win = self.canvas.create_window(0, 0, anchor="nw", window=self.body)
        self.body.bind("<Configure>", lambda e: self.canvas.configure(scrollregion=self.canvas.bbox("all")))
        self.canvas.bind("<Configure>", lambda e: self.canvas.itemconfig(self._win, width=e.width))
        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel, add="+")
        self.canvas.bind_all("<Button-4>", lambda e: self.canvas.yview_scroll(-2, "units"), add="+")
        self.canvas.bind_all("<Button-5>", lambda e: self.canvas.yview_scroll(2, "units"), add="+")

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def set_bg(self, bg):
        self.configure(bg=bg)
        self.canvas.configure(bg=bg)
        self.body.configure(bg=bg)


class MplPanel(tk.Frame):
    """Embeds a matplotlib Figure inside a themed Frame."""
    def __init__(self, parent, theme, figsize=(6, 4.2), projection=None):
        super().__init__(parent, bg=theme["card"])
        self.theme = theme
        self.fig = Figure(figsize=figsize, dpi=100, facecolor=theme["card"])
        self.ax = self.fig.add_subplot(111, projection=projection) if projection else self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, master=self)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self._style_ax()

    def _style_ax(self):
        tc = self.theme["text"]
        self.ax.set_facecolor(self.theme["card"])
        self.ax.tick_params(colors=tc, labelsize=8)
        for spine in self.ax.spines.values():
            spine.set_color(tc)
        self.ax.xaxis.label.set_color(tc)
        self.ax.yaxis.label.set_color(tc)
        self.ax.title.set_color(tc)

    def clear(self, projection=None):
        self.fig.clear()
        self.ax = self.fig.add_subplot(111, projection=projection) if projection else self.fig.add_subplot(111)
        self._style_ax()

    def recolor(self, theme):
        self.theme = theme
        self.configure(bg=theme["card"])
        self.fig.set_facecolor(theme["card"])
        self.ax.set_facecolor(theme["card"])
        self._style_ax()

    def draw(self):
        self.canvas.draw()


# ============================================================================
# 5. APP STATE  (shared across pages)
# ============================================================================

class AppState:
    def __init__(self, db: Database):
        self.db = db
        self.df: pd.DataFrame = synthetic_mall_dataset()
        self.dataset_name = "Synthetic Demo Data"
        self.last_result: Optional[ClusterResult] = None
        self.last_anomalies: Optional[pd.DataFrame] = None


# ============================================================================
# 6. PAGES
# ============================================================================

class BasePage(tk.Frame):
    """Every page gets a scrollable, padded canvas area (self.scroll.body)
    to lay its content into, plus a title/subtitle helper. ICON_SHAPE names
    one of the shapes in draw_glyph_icon(); the title bar draws it as a
    small vector badge instead of relying on a color-emoji character."""
    ICON_SHAPE = "diamond"
    TITLE = "Page"
    SUBTITLE = ""

    def __init__(self, parent, state: AppState, theme: dict):
        super().__init__(parent)
        self.state = state
        self.theme = theme
        self.configure(bg=theme["bg_top"])

        self.scroll = ScrollableFrame(self, bg=theme["bg_top"])
        self.scroll.pack(fill="both", expand=True)
        outer = self.scroll.body
        outer.configure(padx=0)

        header = tk.Frame(outer, bg=theme["bg_top"])
        header.pack(fill="x", padx=28, pady=(22, 6))
        title_row = tk.Frame(header, bg=theme["bg_top"])
        title_row.pack(fill="x", anchor="w")
        self.icon_canvas = tk.Canvas(title_row, width=34, height=34, bg=theme["bg_top"], highlightthickness=0)
        self.icon_canvas.pack(side="left", padx=(0, 10))
        draw_glyph_icon(self.icon_canvas, self.ICON_SHAPE, 17, 17, 14, theme["accent"])
        self.title_lbl = tk.Label(title_row, text=self.TITLE, bg=theme["bg_top"],
                                   fg=theme["text"], font=font(22, "bold", heading=True), anchor="w")
        self.title_lbl.pack(side="left")
        self.subtitle_lbl = tk.Label(header, text=self.SUBTITLE, bg=theme["bg_top"],
                                      fg=theme["muted"], font=font(11), anchor="w", justify="left",
                                      wraplength=1000)
        self.subtitle_lbl.pack(fill="x", anchor="w", pady=(4, 0))

        self.content = tk.Frame(outer, bg=theme["bg_top"])
        self.content.pack(fill="both", expand=True, padx=28, pady=(6, 24))

    def apply_theme(self, theme):
        self.theme = theme
        self.configure(bg=theme["bg_top"])
        self.scroll.set_bg(theme["bg_top"])
        for w in (self, self.title_lbl.master, self.title_lbl, self.subtitle_lbl, self.content):
            try:
                w.configure(bg=theme["bg_top"])
            except tk.TclError:
                pass
        self.icon_canvas.configure(bg=theme["bg_top"])
        self.icon_canvas.delete("all")
        draw_glyph_icon(self.icon_canvas, self.ICON_SHAPE, 17, 17, 14, theme["accent"])
        self.title_lbl.configure(fg=theme["text"])
        self.subtitle_lbl.configure(fg=theme["muted"])
        self.rebuild()

    def rebuild(self):
        """Pages override this to redraw theme-dependent content."""
        pass

    def refresh(self):
        """Pages override this to reload from state (called on navigation
        and after any run/theme change)."""
        pass


# ---------------------------------------------------------------- Dashboard
class DashboardPage(BasePage):
    ICON_SHAPE = "trophy"
    TITLE = "Dashboard"
    SUBTITLE = "Marketers treat all customers the same. Stop guessing - see your real segments."

    def __init__(self, parent, state, theme, goto_new):
        self.goto_new = goto_new
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme

        stats_row = tk.Frame(self.content, bg=t["bg_top"])
        stats_row.pack(fill="x", pady=(0, 12))
        self.card_customers = StatCard(stats_row, t, "CUSTOMERS LOADED", "0", icon="cards")
        self.card_k = StatCard(stats_row, t, "SEGMENTS (K)", "-", icon="diamond")
        self.card_sil = StatCard(stats_row, t, "SILHOUETTE SCORE", "-", icon="chart")
        self.card_runs = StatCard(stats_row, t, "SAVED RUNS", "0", icon="hourglass")
        for i, c in enumerate((self.card_customers, self.card_k, self.card_sil, self.card_runs)):
            stats_row.columnconfigure(i, weight=1)
            c.grid(row=0, column=i, sticky="nsew", padx=(0 if i == 0 else 8, 0))

        cta = GlassCard(self.content, t, padding=16)
        cta.pack(fill="x", pady=(0, 14))
        cta_row = tk.Frame(cta.body, bg=t["card"])
        cta_row.pack(fill="x")
        cta_text = tk.Frame(cta_row, bg=t["card"])
        cta_text.pack(side="left", fill="both", expand=True)
        tk.Label(cta_text, text="Ready to segment your customers?", bg=t["card"], fg=t["text"],
                 font=font(13, "bold"), anchor="w").pack(fill="x", anchor="w")
        tk.Label(cta_text, text="Load a CSV, pick your features, and run clustering in under a minute.",
                 bg=t["card"], fg=t["muted"], font=font(10), anchor="w").pack(fill="x", anchor="w")
        PillButton(cta_row, "Run New Segmentation", command=self.goto_new, theme=t,
                   kind="primary", width=220, height=40).pack(side="right")

        SectionHeading(self.content, "Recent Runs", t).pack(fill="x", pady=(4, 4))
        table_card = GlassCard(self.content, t, padding=10)
        table_card.pack(fill="both", expand=True)
        cols = ["ID", "Timestamp", "Dataset", "Algo", "K", "Customers", "Silhouette"]
        self.recent_table = ttk.Treeview(table_card.body, columns=cols, show="headings", height=8)
        for c in cols:
            self.recent_table.heading(c, text=c)
            self.recent_table.column(c, width=110, anchor="center")
        self.recent_table.pack(fill="both", expand=True)

    def refresh(self):
        df = self.state.df
        self.card_customers.set_value(str(len(df)) if df is not None else "0")
        result = self.state.last_result
        self.card_k.set_value(str(result.k) if result else "-")
        self.card_sil.set_value(f"{result.silhouette:.3f}" if result else "-")
        runs = self.state.db.fetch_all()
        self.card_runs.set_value(str(len(runs)))

        for row in self.recent_table.get_children():
            self.recent_table.delete(row)
        for run in runs[:8]:
            self.recent_table.insert("", "end", values=(
                run["id"], run["timestamp"], run["dataset_name"], run.get("algorithm", "K-Means"),
                run["k"], run["n_customers"], f"{run['silhouette']:.3f}"))

    def rebuild(self):
        self._build()
        self.refresh()


# ----------------------------------------------------------- New Segmentation
class NewSegmentationPage(BasePage):
    ICON_SHAPE = "flask"
    TITLE = "New Segmentation"
    SUBTITLE = "Load your customer data, choose features and an algorithm, then run clustering."

    def __init__(self, parent, state, theme, on_run_complete):
        self.on_run_complete = on_run_complete
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        body = tk.Frame(self.content, bg=t["bg_top"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        left = tk.Frame(body, bg=t["bg_top"])
        left.grid(row=0, column=0, sticky="n", padx=(0, 14))

        # 1. Dataset
        data_card = GlassCard(left, t, padding=14)
        data_card.pack(fill="x", pady=(0, 10))
        SectionHeading(data_card.body, "1. Dataset", t).pack(fill="x", anchor="w")
        self.status_label = tk.Label(data_card.body, text="Using synthetic demo data (200 customers)",
                                      bg=t["card"], fg=t["muted"], font=font(10), wraplength=280, justify="left")
        self.status_label.pack(fill="x", anchor="w", pady=(4, 8))
        PillButton(data_card.body, "Load CSV", command=self._on_load_csv, theme=t, kind="secondary",
                   width=260, height=34).pack(pady=(0, 6))
        PillButton(data_card.body, "Regenerate Demo Data", command=self._on_demo_data, theme=t,
                   kind="secondary", width=260, height=34).pack()

        # 2. Features
        feat_card = GlassCard(left, t, padding=14)
        feat_card.pack(fill="x", pady=(0, 10))
        SectionHeading(feat_card.body, "2. Features (3rd optional -> 3D)", t).pack(fill="x", anchor="w")
        self.feat_x = ttk.Combobox(feat_card.body, state="readonly", width=22)
        self.feat_y = ttk.Combobox(feat_card.body, state="readonly", width=22)
        self.feat_z = ttk.Combobox(feat_card.body, state="readonly", width=22)
        for lbl, combo in (("X AXIS", self.feat_x), ("Y AXIS", self.feat_y),
                           ("Z AXIS (optional -> 3D)", self.feat_z)):
            row = tk.Frame(feat_card.body, bg=t["card"])
            row.pack(fill="x", pady=(8, 0))
            tk.Label(row, text=lbl, bg=t["card"], fg=t["muted"], font=font(8, "bold"),
                     anchor="w").pack(fill="x", anchor="w")
            combo.pack(fill="x", pady=(3, 0))

        # 3. Algorithm
        algo_card = GlassCard(left, t, padding=14)
        algo_card.pack(fill="x", pady=(0, 10))
        SectionHeading(algo_card.body, "3. Algorithm", t).pack(fill="x", anchor="w")
        self.algo_combo = ttk.Combobox(algo_card.body, state="readonly", values=ALGORITHMS, width=24)
        self.algo_combo.current(0)
        self.algo_combo.pack(fill="x", pady=(4, 8))
        self.algo_combo.bind("<<ComboboxSelected>>", lambda e: self._update_algo_params())

        self.params_frame = tk.Frame(algo_card.body, bg=t["card"])
        self.params_frame.pack(fill="x")
        self._update_algo_params()

        # 4. K
        k_card = GlassCard(left, t, padding=14)
        k_card.pack(fill="x", pady=(0, 10))
        SectionHeading(k_card.body, "4. Number of Segments (K)", t).pack(fill="x", anchor="w")
        krow = tk.Frame(k_card.body, bg=t["card"])
        krow.pack(fill="x", pady=(4, 8))
        tk.Label(krow, text="K =", bg=t["card"], fg=t["text"], font=font(10)).pack(side="left")
        self.k_spin = tk.Spinbox(krow, from_=2, to=10, width=6)
        self.k_spin.delete(0, "end")
        self.k_spin.insert(0, "5")
        self.k_spin.pack(side="left", padx=6)
        PillButton(k_card.body, "Show Elbow Method", command=self._show_elbow, theme=t,
                   kind="secondary", width=260, height=34).pack()

        run_row = tk.Frame(left, bg=t["bg_top"])
        run_row.pack(fill="x", pady=(4, 0))
        PillButton(run_row, "Run Clustering", command=self._run_clustering, theme=t,
                   kind="primary", width=210, height=44).pack(side="left")
        CircleButton(run_row, "run", command=self._run_clustering, theme=t, diameter=44).pack(side="left", padx=10)

        # ---- right: chart ----
        right_card = GlassCard(body, t, padding=10)
        right_card.grid(row=0, column=1, sticky="nsew")
        self.chart = MplPanel(right_card.body, t, figsize=(6.5, 5))
        self.chart.pack(fill="both", expand=True)

        self._refresh_feature_dropdowns()
        self._show_placeholder()

    def _update_algo_params(self):
        for w in self.params_frame.winfo_children():
            w.destroy()
        t = self.theme
        algo = self.algo_combo.get()
        self.dbscan_eps = tk.StringVar(value="0.8")
        self.dbscan_min = tk.StringVar(value="5")
        self.linkage_var = tk.StringVar(value="ward")
        if algo == "DBSCAN":
            row1 = tk.Frame(self.params_frame, bg=t["card"]); row1.pack(fill="x", pady=2)
            tk.Label(row1, text="eps:", bg=t["card"], fg=t["text"], font=font(9), width=10,
                     anchor="w").pack(side="left")
            tk.Entry(row1, textvariable=self.dbscan_eps, width=8).pack(side="left")
            row2 = tk.Frame(self.params_frame, bg=t["card"]); row2.pack(fill="x", pady=2)
            tk.Label(row2, text="min_samples:", bg=t["card"], fg=t["text"], font=font(9), width=10,
                     anchor="w").pack(side="left")
            tk.Entry(row2, textvariable=self.dbscan_min, width=8).pack(side="left")
            tk.Label(self.params_frame, text="(K is ignored for DBSCAN)", bg=t["card"], fg=t["muted"],
                     font=font(8)).pack(anchor="w", pady=(2, 0))
        elif algo == "Agglomerative":
            row1 = tk.Frame(self.params_frame, bg=t["card"]); row1.pack(fill="x", pady=2)
            tk.Label(row1, text="linkage:", bg=t["card"], fg=t["text"], font=font(9), width=10,
                     anchor="w").pack(side="left")
            ttk.Combobox(row1, textvariable=self.linkage_var, state="readonly",
                         values=["ward", "complete", "average", "single"], width=10).pack(side="left")

    def _show_placeholder(self):
        self.chart.clear()
        self.chart.ax.set_title("Load data & click 'Run Clustering'")
        self.chart.draw()

    def _refresh_feature_dropdowns(self):
        cols = numeric_columns(self.state.df)
        self.feat_x["values"] = cols
        self.feat_y["values"] = cols
        self.feat_z["values"] = ["None (2D)"] + cols

        def pick(combo, keyword, fallback_idx, options):
            for i, opt in enumerate(options):
                if keyword.lower() in str(opt).lower():
                    combo.current(i)
                    return
            if options:
                combo.current(min(fallback_idx, len(options) - 1))

        pick(self.feat_x, "income", 0, cols)
        pick(self.feat_y, "spending", min(1, len(cols) - 1), cols)
        pick(self.feat_z, "age", 0, ["None (2D)"] + cols)

    def _on_load_csv(self):
        path = filedialog.askopenfilename(title="Select Customer CSV", filetypes=[("CSV Files", "*.csv")])
        if not path:
            return
        try:
            df = pd.read_csv(path)
        except Exception as e:
            messagebox.showerror("Error", f"Could not read CSV:\n{e}")
            return
        if len(numeric_columns(df)) < 2:
            messagebox.showwarning("Not enough features",
                                    "This file needs at least 2 numeric columns to cluster on.")
            return
        self.state.df = df
        self.state.dataset_name = os.path.basename(path)
        self.status_label.configure(text=f"Loaded {len(df)} rows from:\n{os.path.basename(path)}")
        self._refresh_feature_dropdowns()
        self._show_placeholder()

    def _on_demo_data(self):
        self.state.df = synthetic_mall_dataset(seed=int(np.random.randint(0, 9999)))
        self.state.dataset_name = "Synthetic Demo Data"
        self.status_label.configure(text=f"Using synthetic demo data ({len(self.state.df)} customers)")
        self._refresh_feature_dropdowns()
        self._show_placeholder()

    def _selected_features(self) -> List[str]:
        fx, fy = self.feat_x.get(), self.feat_y.get()
        fz = self.feat_z.get()
        feats = [f for f in (fx, fy) if f]
        if fz and fz != "None (2D)":
            feats.append(fz)
        return feats

    def _show_elbow(self):
        feats = self._selected_features()
        if len(feats) < 2:
            messagebox.showinfo("Pick features", "Choose at least X and Y features first.")
            return
        ks, inertias = elbow_data(self.state.df, feats)
        self.chart.clear()
        self.chart.ax.plot(ks, inertias, marker="o", color=self.theme["accent2"], linewidth=2)
        self.chart.ax.set_xlabel("Number of Clusters (K)")
        self.chart.ax.set_ylabel("Inertia")
        self.chart.ax.set_title("Elbow Method - look for the 'bend'")
        self.chart.draw()

    def _run_clustering(self):
        feats = self._selected_features()
        if len(feats) < 2 or len(set(feats)) < len(feats):
            messagebox.showwarning("Pick distinct features", "Please choose distinct X/Y (and optional Z) features.")
            return
        try:
            k = int(self.k_spin.get())
        except ValueError:
            k = 5
        algo = self.algo_combo.get()
        try:
            result = run_clustering(
                self.state.df, feats, k, self.state.dataset_name, algorithm=algo,
                dbscan_eps=float(self.dbscan_eps.get() or 0.8),
                dbscan_min_samples=int(self.dbscan_min.get() or 5),
                linkage=self.linkage_var.get() or "ward",
            )
        except Exception as e:
            messagebox.showerror("Clustering failed", str(e))
            return

        self.state.last_result = result
        self.state.last_anomalies = None
        self.state.db.insert_run(result)

        self.chart.clear()
        ax = self.chart.ax
        cmap = chart_colors(self.theme)
        for cid in sorted(result.df["Cluster"].unique()):
            sub = result.df[result.df["Cluster"] == cid]
            ax.scatter(sub[feats[0]], sub[feats[1]], s=32, alpha=0.85,
                       color=cmap[int(cid) % len(cmap)], label=f"{sub['Segment'].iloc[0]}")
        ax.set_xlabel(feats[0])
        ax.set_ylabel(feats[1])
        ax.set_title(f"{algo} clustered! Silhouette = {result.silhouette:.3f}")
        ax.legend(loc="best", fontsize=7, facecolor=self.theme["card"], labelcolor=self.theme["text"])
        self.chart.draw()

        self.on_run_complete()
        messagebox.showinfo("Done", f"Clustering complete!\n\n{len(result.df)} customers grouped into "
                                     f"{result.k} segments using {algo}.\nSilhouette score: {result.silhouette:.3f}\n\n"
                                     f"Check '3D Cluster View' and 'Segment Profiles'.")

    def rebuild(self):
        self._build()


# ------------------------------------------------------------- 3D Cluster View
class Cluster3DPage(BasePage):
    ICON_SHAPE = "diamond"
    TITLE = "3D Cluster View"
    SUBTITLE = "An animated, rotating view of your customer segments in feature space."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._rotating = False
        self._azim = 30
        self._after_id = None
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        controls = tk.Frame(self.content, bg=t["bg_top"])
        controls.pack(fill="x", pady=(0, 8))
        self.rotate_btn = PillButton(controls, "Start Auto-Rotate", command=self._toggle_rotation,
                                      theme=t, kind="secondary", width=200, height=36)
        self.rotate_btn.pack(side="left")

        card = GlassCard(self.content, t, padding=10)
        card.pack(fill="both", expand=True, pady=(0, 8))
        self.panel = MplPanel(card.body, t, figsize=(7, 5.6), projection="3d")
        self.panel.pack(fill="both", expand=True)

        self.hint = tk.Label(self.content, text="Run a segmentation on 'New Segmentation' to see it here.",
                              bg=t["bg_top"], fg=t["muted"], font=font(10))
        self.hint.pack(fill="x", anchor="w")

    def _toggle_rotation(self):
        self._rotating = not self._rotating
        self.rotate_btn.set_text("Stop Auto-Rotate" if self._rotating else "Start Auto-Rotate")
        if self._rotating:
            self._rotate_step()
        elif self._after_id:
            self.after_cancel(self._after_id)
            self._after_id = None

    def _rotate_step(self):
        if not self._rotating:
            return
        self._azim = (self._azim + 1.5) % 360
        self.panel.ax.view_init(elev=20, azim=self._azim)
        self.panel.draw()
        self._after_id = self.after(45, self._rotate_step)

    def refresh(self):
        result = self.state.last_result
        self.panel.recolor(self.theme)
        self.panel.clear(projection="3d")
        if result is None:
            self.panel.ax.set_title("No run yet")
            self.panel.draw()
            self.hint.configure(text="Run a segmentation on 'New Segmentation' to see it here.")
            return

        feats = result.features
        df = result.df.copy()
        if len(feats) >= 3:
            fx, fy, fz = feats[0], feats[1], feats[2]
        else:
            fx, fy = feats[0], feats[1]
            df["_z_flat"] = 0
            fz = "_z_flat"

        cmap = chart_colors(self.theme)
        for cid in sorted(df["Cluster"].unique()):
            sub = df[df["Cluster"] == cid]
            self.panel.ax.scatter(sub[fx], sub[fy], sub[fz], s=28, alpha=0.85,
                                   color=cmap[int(cid) % len(cmap)],
                                   label=f"{sub['Segment'].iloc[0]} (n={len(sub)})")
        self.panel.ax.set_xlabel(fx, fontsize=8)
        self.panel.ax.set_ylabel(fy, fontsize=8)
        self.panel.ax.set_zlabel(fz if fz != "_z_flat" else "", fontsize=8)
        self.panel.ax.set_title(f"{result.algorithm} - K={result.k} (Silhouette {result.silhouette:.3f})",
                                 fontsize=10)
        self.panel.ax.legend(loc="upper left", fontsize=7, facecolor=self.theme["card"],
                              labelcolor=self.theme["text"], framealpha=0.4)
        self.panel.ax.view_init(elev=20, azim=self._azim)
        self.panel.draw()
        self.hint.configure(text=f"Showing: {result.dataset_name}  |  Algorithm: {result.algorithm}  |  "
                                  f"K={result.k}  |  Features: {', '.join(result.features)}")

    def rebuild(self):
        self._build()
        self.refresh()


# --------------------------------------------------------------- Segment Profiles
class SegmentProfilesPage(BasePage):
    ICON_SHAPE = "cards"
    TITLE = "Segment Profiles"
    SUBTITLE = "Who's in each segment, and what to actually do about it."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        top = tk.Frame(self.content, bg=t["bg_top"])
        top.pack(fill="x", pady=(0, 8))
        PillButton(top, "Export PDF Report", command=self._export_pdf, theme=t, kind="primary",
                   width=200, height=36).pack(side="right")
        self.profiles_container = tk.Frame(self.content, bg=t["bg_top"])
        self.profiles_container.pack(fill="both", expand=True)

    def refresh(self):
        for w in self.profiles_container.winfo_children():
            w.destroy()
        t = self.theme
        result = self.state.last_result
        if result is None:
            tk.Label(self.profiles_container, text="Run a segmentation first to see profiles here.",
                     bg=t["bg_top"], fg=t["muted"], font=font(11)).pack(anchor="w", pady=10)
            return

        df = result.df
        total = len(df)
        for seg, sub in df.groupby("Segment"):
            card = GlassCard(self.profiles_container, t, padding=14)
            card.pack(fill="x", pady=6)
            header_row = tk.Frame(card.body, bg=t["card"])
            header_row.pack(fill="x", anchor="w")
            icon_c = tk.Canvas(header_row, width=22, height=22, bg=t["card"], highlightthickness=0)
            icon_c.pack(side="left", padx=(0, 6))
            draw_glyph_icon(icon_c, "diamond", 11, 11, 9, t["accent"])
            tk.Label(header_row, text=f"{seg}  -  {len(sub)} customers ({len(sub)/total:.1%})",
                     bg=t["card"], fg=t["text"], font=font(13, "bold"), anchor="w").pack(side="left")
            stats_line = "   ".join(f"Avg {f}: {sub[f].mean():.1f}" for f in result.features)
            tk.Label(card.body, text=stats_line, bg=t["card"], fg=t["muted"], font=font(9),
                     anchor="w").pack(fill="x", anchor="w", pady=(2, 4))
            strat = tk.Label(card.body, text=f"Strategy: {strategy_for(seg)}", bg=t["card"], fg=t["text"],
                              font=font(10), anchor="w", justify="left", wraplength=900)
            strat.pack(fill="x", anchor="w")

    def rebuild(self):
        self._build()
        self.refresh()

    def _export_pdf(self):
        result = self.state.last_result
        if result is None:
            messagebox.showinfo("No results yet", "Run a segmentation first.")
            return

        default_ext = ".pdf" if HAS_FPDF else ".txt"
        filetypes = [("PDF Files", "*.pdf")] if HAS_FPDF else [("Text Files", "*.txt")]
        path = filedialog.asksaveasfilename(title="Save Report", defaultextension=default_ext,
                                             filetypes=filetypes,
                                             initialfile=f"segmentation_report{default_ext}")
        if not path:
            return

        df = result.df
        total = len(df)
        lines = [
            "CUSTOMER SEGMENTATION REPORT", "",
            f"Dataset: {result.dataset_name}", f"Algorithm: {result.algorithm}",
            f"Generated: {result.timestamp}", f"Customers: {total}", f"Segments (K): {result.k}",
            f"Features: {', '.join(result.features)}", f"Silhouette Score: {result.silhouette:.3f}", "",
            "-" * 60,
        ]
        for seg, sub in df.groupby("Segment"):
            stats = "   ".join(f"Avg {f}: {sub[f].mean():.1f}" for f in result.features)
            lines += [f"{seg} - {len(sub)} customers ({len(sub)/total:.1%})", stats,
                      f"Strategy: {strategy_for(seg)}", "-" * 60]

        try:
            if HAS_FPDF:
                pdf = FPDF()
                pdf.add_page()
                pdf.set_font("Helvetica", size=11)
                for line in lines:
                    safe = line.encode("latin-1", "replace").decode("latin-1")
                    pdf.multi_cell(0, 6, safe)
                pdf.output(path)
            else:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines))
            messagebox.showinfo("Exported", f"Report saved to:\n{path}")
        except Exception as e:
            messagebox.showerror("Export failed", str(e))


# ------------------------------------------------------- Predict Segment
class PredictSegmentPage(BasePage):
    ICON_SHAPE = "spark"
    TITLE = "Predict Segment"
    SUBTITLE = "Type in a new customer's details and see which segment they'd fall into right now."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._spins: Dict[str, tk.Spinbox] = {}
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        body = tk.Frame(self.content, bg=t["bg_top"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        self.form_card = GlassCard(body, t, padding=16)
        self.form_card.grid(row=0, column=0, sticky="n", padx=(0, 14))
        SectionHeading(self.form_card.body, "New Customer", t).pack(fill="x", anchor="w", pady=(0, 6))
        self.inner_form = tk.Frame(self.form_card.body, bg=t["card"])
        self.inner_form.pack(fill="x")
        self.predict_btn = PillButton(self.form_card.body, "Predict Segment", command=self._on_predict,
                                       theme=t, kind="primary", width=260, height=38)
        self.predict_btn.pack(pady=(10, 0))

        self.result_card = GlassCard(body, t, padding=18)
        self.result_card.grid(row=0, column=1, sticky="nsew")
        self.result_container = tk.Frame(self.result_card.body, bg=t["card"])
        self.result_container.pack(fill="both", expand=True)
        tk.Label(self.result_container, text="Enter customer details and click Predict.",
                 bg=t["card"], fg=t["muted"], font=font(10)).pack(anchor="w")

    def refresh(self):
        for w in self.inner_form.winfo_children():
            w.destroy()
        self._spins = {}
        t = self.theme
        result = self.state.last_result
        if result is None:
            self.predict_btn.set_enabled(False)
            tk.Label(self.inner_form, text="Run a segmentation first - this page scores new\n"
                                            "customers against your most recent model.",
                     bg=t["card"], fg=t["muted"], font=font(9), justify="left").pack(anchor="w")
            return
        self.predict_btn.set_enabled(True)
        df = result.df
        for feat in result.features:
            row = tk.Frame(self.inner_form, bg=t["card"])
            row.pack(fill="x", pady=3)
            tk.Label(row, text=f"{feat}:", bg=t["card"], fg=t["text"], font=font(9), width=20,
                     anchor="w").pack(side="left")
            spin = tk.Spinbox(row, from_=float(df[feat].min()) - 50, to=float(df[feat].max()) + 50,
                               increment=0.5, width=10)
            spin.delete(0, "end")
            spin.insert(0, f"{df[feat].mean():.1f}")
            spin.pack(side="left")
            self._spins[feat] = spin

    def _on_predict(self):
        result = self.state.last_result
        if result is None:
            return
        try:
            values = [float(self._spins[f].get()) for f in result.features]
        except ValueError:
            messagebox.showwarning("Invalid input", "Please enter numeric values.")
            return
        cluster_id, segment, dist_map = predict_segment(result, values)

        for w in self.result_container.winfo_children():
            w.destroy()
        t = self.theme
        tk.Label(self.result_container, text=f"Predicted Segment: {segment}", bg=t["card"], fg=t["accent"],
                 font=font(15, "bold"), wraplength=500, justify="left").pack(anchor="w")
        tk.Label(self.result_container, text=f"Recommended action: {strategy_for(segment)}",
                 bg=t["card"], fg=t["text"], font=font(10), wraplength=500, justify="left").pack(
            anchor="w", pady=(6, 10))
        SectionHeading(self.result_container, "Distance to every segment (lower = closer fit)", t).pack(
            anchor="w", pady=(0, 4))
        for seg_name, dist in sorted(dist_map.items(), key=lambda kv: kv[1]):
            mark = "*" if seg_name == segment else "-"
            tk.Label(self.result_container, text=f"{mark} {seg_name}: {dist:.3f}", bg=t["card"], fg=t["text"],
                     font=font(9)).pack(anchor="w")

    def rebuild(self):
        self._build()
        self.refresh()


# ------------------------------------------------------------ Compare Runs
class CompareRunsPage(BasePage):
    ICON_SHAPE = "scale"
    TITLE = "Compare Runs"
    SUBTITLE = "Put two saved segmentation runs side-by-side to see what changed."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._runs_by_label: Dict[str, int] = {}
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        picker = GlassCard(self.content, t, padding=14)
        picker.pack(fill="x", pady=(0, 10))
        row = tk.Frame(picker.body, bg=t["card"])
        row.pack(fill="x")
        tk.Label(row, text="Run A:", bg=t["card"], fg=t["text"], font=font(10)).pack(side="left")
        self.combo_a = ttk.Combobox(row, state="readonly", width=36)
        self.combo_a.pack(side="left", padx=(4, 14))
        tk.Label(row, text="Run B:", bg=t["card"], fg=t["text"], font=font(10)).pack(side="left")
        self.combo_b = ttk.Combobox(row, state="readonly", width=36)
        self.combo_b.pack(side="left", padx=(4, 14))
        PillButton(row, "Compare", command=self._on_compare, theme=t, kind="primary",
                   width=140, height=32).pack(side="left")

        body = tk.Frame(self.content, bg=t["bg_top"])
        body.pack(fill="x", pady=(0, 10))
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)
        self.card_a = GlassCard(body, t, padding=14)
        self.card_a.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.card_b = GlassCard(body, t, padding=14)
        self.card_b.grid(row=0, column=1, sticky="nsew", padx=(6, 0))

        chart_card = GlassCard(self.content, t, padding=10)
        chart_card.pack(fill="both", expand=True)
        self.chart = MplPanel(chart_card.body, t, figsize=(7, 4))
        self.chart.pack(fill="both", expand=True)

    def refresh(self):
        runs = self.state.db.fetch_all()
        self._runs_by_label = {f"#{r['id']} - {r['timestamp']} - {r['dataset_name']} (K={r['k']})": r["id"]
                                for r in runs}
        labels = list(self._runs_by_label.keys())
        self.combo_a["values"] = labels
        self.combo_b["values"] = labels
        if len(labels) >= 1:
            self.combo_a.current(0)
        if len(labels) >= 2:
            self.combo_b.current(1)

    def _fill_card(self, card: GlassCard, run: Optional[Dict]):
        for w in card.body.winfo_children():
            w.destroy()
        t = self.theme
        if run is None:
            tk.Label(card.body, text="Select a run above.", bg=t["card"], fg=t["muted"],
                     font=font(10)).pack(anchor="w")
            return
        tk.Label(card.body, text=f"Run #{run['id']}", bg=t["card"], fg=t["text"], font=font(13, "bold"),
                 anchor="w").pack(fill="x", anchor="w")
        lines = [f"Dataset: {run['dataset_name']}", f"Algorithm: {run.get('algorithm', 'K-Means')}",
                 f"Timestamp: {run['timestamp']}", f"Customers: {run['n_customers']}",
                 f"Segments (K): {run['k']}", f"Silhouette score: {run['silhouette']:.3f}",
                 f"Features: {', '.join(json.loads(run['features_json']))}"]
        for line in lines:
            tk.Label(card.body, text=line, bg=t["card"], fg=t["text"], font=font(9),
                     anchor="w").pack(fill="x", anchor="w")
        SectionHeading(card.body, "Segment breakdown", t).pack(fill="x", anchor="w", pady=(8, 2))
        for seg in json.loads(run["segment_summary_json"]):
            tk.Label(card.body, text=f"- {seg['segment']}: {seg['count']} customers", bg=t["card"],
                     fg=t["text"], font=font(9), anchor="w").pack(fill="x", anchor="w")

    def _on_compare(self):
        id_a = self._runs_by_label.get(self.combo_a.get())
        id_b = self._runs_by_label.get(self.combo_b.get())
        run_a = self.state.db.fetch_one(id_a) if id_a else None
        run_b = self.state.db.fetch_one(id_b) if id_b else None
        self._fill_card(self.card_a, run_a)
        self._fill_card(self.card_b, run_b)

        self.chart.recolor(self.theme)
        self.chart.clear()
        if run_a and run_b:
            sa = {s["segment"]: s["count"] for s in json.loads(run_a["segment_summary_json"])}
            sb = {s["segment"]: s["count"] for s in json.loads(run_b["segment_summary_json"])}
            labels = sorted(set(sa) | set(sb))
            va = [sa.get(l, 0) for l in labels]
            vb = [sb.get(l, 0) for l in labels]
            x = np.arange(len(labels))
            width = 0.35
            self.chart.ax.bar(x - width / 2, va, width, label=f"Run #{run_a['id']}", color=self.theme["accent"])
            self.chart.ax.bar(x + width / 2, vb, width, label=f"Run #{run_b['id']}", color=self.theme["accent2"])
            self.chart.ax.set_xticks(x)
            self.chart.ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=7)
            self.chart.ax.set_ylabel("Customers")
            self.chart.ax.set_title("Segment Size Comparison")
            self.chart.ax.legend(fontsize=8, facecolor=self.theme["card"], labelcolor=self.theme["text"])
            self.chart.fig.tight_layout()
        else:
            self.chart.ax.set_title("Pick two runs and click Compare")
        self.chart.draw()

    def rebuild(self):
        self._build()
        self.refresh()


# ------------------------------------------------------------ Data Explorer
class DataExplorerPage(BasePage):
    ICON_SHAPE = "search"
    TITLE = "Data Explorer"
    SUBTITLE = "Search and filter every clustered customer, then export the results."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._filtered_df: Optional[pd.DataFrame] = None
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        controls = tk.Frame(self.content, bg=t["bg_top"])
        controls.pack(fill="x", pady=(0, 6))
        self.search_var = tk.StringVar()
        self.search_var.trace_add("write", lambda *a: self._apply_filters())
        search_entry = tk.Entry(controls, textvariable=self.search_var, width=34)
        search_entry.pack(side="left", padx=(0, 8))
        search_entry.insert(0, "")
        self.segment_filter = ttk.Combobox(controls, state="readonly", width=24)
        self.segment_filter.pack(side="left", padx=(0, 8))
        self.segment_filter.bind("<<ComboboxSelected>>", lambda e: self._apply_filters())
        PillButton(controls, "Export CSV", command=self._export_csv, theme=t, kind="secondary",
                   width=120, height=32).pack(side="left", padx=(0, 6))
        PillButton(controls, "Export Excel", command=self._export_excel, theme=t, kind="secondary",
                   width=120, height=32).pack(side="left")

        self.count_label = tk.Label(self.content, text="", bg=t["bg_top"], fg=t["muted"], font=font(9))
        self.count_label.pack(fill="x", anchor="w", pady=(0, 4))

        table_card = GlassCard(self.content, t, padding=8)
        table_card.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table_card.body, show="headings", height=16)
        vsb = ttk.Scrollbar(table_card.body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    def refresh(self):
        result = self.state.last_result
        self.segment_filter["values"] = ["All Segments"] + (
            sorted(result.df["Segment"].unique().tolist()) if result is not None else [])
        self.segment_filter.set("All Segments")
        self._apply_filters()

    def _apply_filters(self):
        result = self.state.last_result
        if result is None:
            self.tree.delete(*self.tree.get_children())
            self.tree["columns"] = []
            self.count_label.configure(text="Run a segmentation first to explore customer-level data here.")
            self._filtered_df = None
            return

        df = result.df.copy()
        seg = self.segment_filter.get()
        if seg and seg != "All Segments":
            df = df[df["Segment"] == seg]
        query = self.search_var.get().strip().lower()
        if query:
            mask = df.astype(str).apply(lambda col: col.str.lower().str.contains(query, na=False)).any(axis=1)
            df = df[mask]

        self._filtered_df = df
        self.count_label.configure(text=f"Showing {len(df)} of {len(result.df)} customers")

        cols = list(df.columns)
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = cols
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=100, anchor="center")
        for _, row in df.head(500).iterrows():
            self.tree.insert("", "end", values=[str(row[c]) for c in cols])

    def _export_csv(self):
        if self._filtered_df is None or self._filtered_df.empty:
            messagebox.showinfo("Nothing to export", "Run a segmentation and adjust filters first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="customer_segments.csv",
                                             filetypes=[("CSV Files", "*.csv")])
        if not path:
            return
        self._filtered_df.to_csv(path, index=False)
        messagebox.showinfo("Exported", f"CSV saved to:\n{path}")

    def _export_excel(self):
        if self._filtered_df is None or self._filtered_df.empty:
            messagebox.showinfo("Nothing to export", "Run a segmentation and adjust filters first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".xlsx", initialfile="customer_segments.xlsx",
                                             filetypes=[("Excel Files", "*.xlsx")])
        if not path:
            return
        try:
            self._filtered_df.to_excel(path, index=False)
        except Exception as e:
            messagebox.showerror("Error", f"Could not export Excel file:\n{e}\n\n"
                                           f"Make sure 'openpyxl' is installed.")
            return
        messagebox.showinfo("Exported", f"Excel file saved to:\n{path}")

    def rebuild(self):
        self._build()
        self.refresh()


# ------------------------------------------------------------------- History
class HistoryPage(BasePage):
    ICON_SHAPE = "hourglass"
    TITLE = "Run History"
    SUBTITLE = "Every segmentation you've run, saved automatically."

    def __init__(self, parent, state, theme, on_load_run):
        self.on_load_run = on_load_run
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        btn_row = tk.Frame(self.content, bg=t["bg_top"])
        btn_row.pack(fill="x", pady=(0, 8))
        PillButton(btn_row, "Load Selected Run", command=self._load_selected, theme=t, kind="secondary",
                   width=180, height=34).pack(side="left", padx=(0, 8))
        PillButton(btn_row, "Delete Selected", command=self._delete_selected, theme=t, kind="danger",
                   width=160, height=34).pack(side="left")

        table_card = GlassCard(self.content, t, padding=8)
        table_card.pack(fill="both", expand=True)
        cols = ["ID", "Timestamp", "Dataset", "Algo", "K", "Customers", "Features", "Silhouette"]
        self.table = ttk.Treeview(table_card.body, columns=cols, show="headings", height=16)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=110, anchor="center")
        self.table.pack(fill="both", expand=True)

    def refresh(self):
        runs = self.state.db.fetch_all()
        self.table.delete(*self.table.get_children())
        for run in runs:
            feats = ", ".join(json.loads(run["features_json"]))
            self.table.insert("", "end", values=(
                run["id"], run["timestamp"], run["dataset_name"], run.get("algorithm", "K-Means"),
                run["k"], run["n_customers"], feats, f"{run['silhouette']:.3f}"))

    def _selected_run_id(self) -> Optional[int]:
        sel = self.table.selection()
        if not sel:
            return None
        return int(self.table.item(sel[0], "values")[0])

    def _load_selected(self):
        run_id = self._selected_run_id()
        if run_id is None:
            messagebox.showinfo("No selection", "Please select a run first.")
            return
        run = self.state.db.fetch_one(run_id)
        if not run:
            return
        df = pd.read_json(io.StringIO(run["data_json"]), orient="records")
        features = json.loads(run["features_json"])
        centers = df.groupby("Cluster")[features].mean().values
        result = ClusterResult(
            df=df, features=features, k=run["k"], silhouette=run["silhouette"],
            centers_original=centers,
            segment_names={row.Cluster: row.Segment for row in
                           df[["Cluster", "Segment"]].drop_duplicates().itertuples()},
            dataset_name=run["dataset_name"], algorithm=run.get("algorithm", "K-Means"),
            timestamp=run["timestamp"], scaler=None, model=None,
        )
        self.state.last_result = result
        self.state.df = df
        self.state.last_anomalies = None
        self.on_load_run()
        messagebox.showinfo("Loaded", f"Run #{run_id} loaded. Check other pages for details.")

    def _delete_selected(self):
        run_id = self._selected_run_id()
        if run_id is None:
            messagebox.showinfo("No selection", "Please select a run first.")
            return
        self.state.db.delete_run(run_id)
        self.refresh()

    def rebuild(self):
        self._build()
        self.refresh()


# ----------------------------------------------------------------- Statistics
class StatisticsPage(BasePage):
    ICON_SHAPE = "chart"
    TITLE = "Statistics"
    SUBTITLE = "Segment size distribution and feature comparisons for the latest run."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        row = tk.Frame(self.content, bg=t["bg_top"])
        row.pack(fill="both", expand=True)
        row.columnconfigure(0, weight=1)
        row.columnconfigure(1, weight=1)
        pie_card = GlassCard(row, t, padding=8)
        pie_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.pie_panel = MplPanel(pie_card.body, t, figsize=(4.5, 4.2))
        self.pie_panel.pack(fill="both", expand=True)

        bar_card = GlassCard(row, t, padding=8)
        bar_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.bar_panel = MplPanel(bar_card.body, t, figsize=(4.5, 4.2))
        self.bar_panel.pack(fill="both", expand=True)

    def refresh(self):
        result = self.state.last_result
        self.pie_panel.recolor(self.theme)
        self.bar_panel.recolor(self.theme)
        self.pie_panel.clear()
        self.bar_panel.clear()

        if result is None:
            self.pie_panel.ax.set_title("No run yet")
            self.bar_panel.ax.set_title("No run yet")
            self.pie_panel.draw()
            self.bar_panel.draw()
            return

        df = result.df
        counts = df["Segment"].value_counts()
        cmap = chart_colors(self.theme)
        colors = [cmap[i % len(cmap)] for i in range(len(counts))]
        self.pie_panel.ax.pie(counts.values, labels=counts.index, autopct="%1.0f%%", colors=colors,
                               textprops={"fontsize": 7, "color": self.theme["text"]})
        self.pie_panel.ax.set_title("Segment Size Distribution")
        self.pie_panel.draw()

        feat = result.features[0]
        means = df.groupby("Segment")[feat].mean().sort_values(ascending=False)
        self.bar_panel.ax.bar(range(len(means)), means.values, color=colors[:len(means)])
        self.bar_panel.ax.set_xticks(range(len(means)))
        self.bar_panel.ax.set_xticklabels(means.index, rotation=30, ha="right", fontsize=7)
        self.bar_panel.ax.set_ylabel(f"Avg {feat}")
        self.bar_panel.ax.set_title(f"Avg {feat} by Segment")
        self.bar_panel.fig.tight_layout()
        self.bar_panel.draw()

    def rebuild(self):
        self._build()
        self.refresh()


# --------------------------------------------------------------------- About
class AboutPage(BasePage):
    ICON_SHAPE = "info"
    TITLE = "About"
    SUBTITLE = ""

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        card = GlassCard(self.content, t, padding=18)
        card.pack(fill="both", expand=True)
        SectionHeading(card.body, "Customer Segmentation Tool (v3) - Tkinter Edition", t).pack(
            fill="x", anchor="w", pady=(0, 6))
        desc = ("Marketers treat all customers the same. This tool clusters customers into actionable "
                "segments so marketing teams can target each group differently - built on Tkinter, "
                "with a clean website-style tabbed interface.")
        tk.Label(card.body, text=desc, bg=t["card"], fg=t["text"], font=font(10), wraplength=800,
                 justify="left").pack(fill="x", anchor="w", pady=(0, 10))

        SectionHeading(card.body, "Built With", t).pack(fill="x", anchor="w")
        tk.Label(card.body, text="Python 3  |  Tkinter  |  Scikit-learn  |  Matplotlib  |  SQLite  |  fpdf2",
                 bg=t["card"], fg=t["text"], font=font(9)).pack(fill="x", anchor="w", pady=(0, 10))

        SectionHeading(card.body, "New in v3 (5 major features)", t).pack(fill="x", anchor="w")
        whatsnew = ("- Algorithm Lab - compare K-Means, DBSCAN & Agglomerative side-by-side\n"
                    "- CLV & ROI Simulator - assumption-driven lifetime value + budget allocation\n"
                    "- Anomaly Detection - Isolation Forest flags unusual customers per segment\n"
                    "- Campaign Studio - auto-drafted, editable marketing emails per segment\n"
                    "- Feature Insights - correlation heatmap + ANOVA feature-importance ranking")
        tk.Label(card.body, text=whatsnew, bg=t["card"], fg=t["text"], font=font(9), justify="left",
                 anchor="w").pack(fill="x", anchor="w", pady=(0, 10))

        SectionHeading(card.body, "Version", t).pack(fill="x", anchor="w")
        tk.Label(card.body, text="v3.3 - Tkinter Advanced Edition (Tabbed Navigation)",
                 bg=t["card"], fg=t["muted"], font=font(9)).pack(fill="x", anchor="w")

    def rebuild(self):
        self._build()


# ================================= NEW FEATURE PAGES (v3) =================================

# ------------------------------------------------------------- 1. Algorithm Lab
class AlgorithmLabPage(BasePage):
    ICON_SHAPE = "gear"
    TITLE = "Algorithm Lab"
    SUBTITLE = "Run K-Means, DBSCAN, and Agglomerative Clustering on the same data and compare them."

    def __init__(self, parent, state, theme, on_pick_winner):
        self.on_pick_winner = on_pick_winner
        self._last_results: Dict[str, ClusterResult] = {}
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        top = GlassCard(self.content, t, padding=14)
        top.pack(fill="x", pady=(0, 10))
        row = tk.Frame(top.body, bg=t["card"])
        row.pack(fill="x")
        tk.Label(row, text="Target K (K-Means / Agglomerative):", bg=t["card"], fg=t["text"],
                 font=font(9)).pack(side="left")
        self.k_spin = tk.Spinbox(row, from_=2, to=10, width=5)
        self.k_spin.delete(0, "end"); self.k_spin.insert(0, "5")
        self.k_spin.pack(side="left", padx=(4, 16))
        PillButton(row, "Run All 3 Algorithms", command=self._run_all, theme=t, kind="primary",
                   width=200, height=34).pack(side="left")
        self.note = tk.Label(top.body, text="Uses the features currently selected on 'New Segmentation'.",
                              bg=t["card"], fg=t["muted"], font=font(8))
        self.note.pack(anchor="w", pady=(6, 0))

        body = tk.Frame(self.content, bg=t["bg_top"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        self.summary_frame = tk.Frame(body, bg=t["bg_top"])
        self.summary_frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))

        chart_card = GlassCard(body, t, padding=8)
        chart_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.chart = MplPanel(chart_card.body, t, figsize=(5, 4))
        self.chart.pack(fill="both", expand=True)
        self._render_summary()

    def _render_summary(self):
        for w in self.summary_frame.winfo_children():
            w.destroy()
        t = self.theme
        if not self._last_results:
            tk.Label(self.summary_frame, text="Click 'Run All 3 Algorithms' to compare.", bg=t["bg_top"],
                     fg=t["muted"], font=font(10)).pack(anchor="w", pady=10)
            return
        for algo, res in self._last_results.items():
            card = GlassCard(self.summary_frame, t, padding=12)
            card.pack(fill="x", pady=5)
            header = tk.Frame(card.body, bg=t["card"])
            header.pack(fill="x")
            tk.Label(header, text=algo, bg=t["card"], fg=t["text"], font=font(12, "bold"),
                     anchor="w").pack(side="left")
            PillButton(header, "Use This", command=lambda a=algo: self._pick(a), theme=t,
                       kind="secondary", width=90, height=28).pack(side="right")
            tk.Label(card.body, text=f"Segments found: {res.k}   |   Silhouette: {res.silhouette:.3f}",
                     bg=t["card"], fg=t["muted"], font=font(9)).pack(anchor="w", pady=(4, 0))

    def _run_all(self):
        state = self.state
        df = state.df
        feats = numeric_columns(df)[:3] if state.last_result is None else state.last_result.features
        if len(feats) < 2:
            messagebox.showwarning("Not enough features", "Need at least 2 numeric features.")
            return
        try:
            k = int(self.k_spin.get())
        except ValueError:
            k = 5

        self._last_results = {}
        for algo in ALGORITHMS:
            try:
                res = run_clustering(df, feats, k, state.dataset_name, algorithm=algo)
                self._last_results[algo] = res
            except Exception as e:
                messagebox.showwarning(f"{algo} failed", str(e))

        self._render_summary()
        self.chart.recolor(self.theme)
        self.chart.clear()
        if self._last_results:
            names = list(self._last_results.keys())
            scores = [self._last_results[n].silhouette for n in names]
            cmap = chart_colors(self.theme)
            colors = [cmap[i % len(cmap)] for i in range(len(names))]
            self.chart.ax.bar(names, scores, color=colors)
            self.chart.ax.set_ylabel("Silhouette Score")
            self.chart.ax.set_title(f"Algorithm Comparison (features: {', '.join(feats)})")
            self.chart.fig.tight_layout()
        self.chart.draw()

    def _pick(self, algo):
        res = self._last_results.get(algo)
        if res is None:
            return
        self.state.last_result = res
        self.state.last_anomalies = None
        self.state.db.insert_run(res)
        self.on_pick_winner()
        messagebox.showinfo("Applied", f"{algo} is now the active result. Saved to history.")

    def refresh(self):
        pass

    def rebuild(self):
        self._build()


# ------------------------------------------------------------- 2. CLV & ROI Simulator
class CLVPage(BasePage):
    ICON_SHAPE = "dollar"
    TITLE = "CLV & ROI Simulator"
    SUBTITLE = "Estimate Customer Lifetime Value per segment from your own assumptions - fully auditable math."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        body = tk.Frame(self.content, bg=t["bg_top"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(1, weight=1)

        form_card = GlassCard(body, t, padding=14)
        form_card.grid(row=0, column=0, sticky="n", padx=(0, 12))
        SectionHeading(form_card.body, "Assumptions", t).pack(fill="x", anchor="w", pady=(0, 6))

        self.spend_feat = ttk.Combobox(form_card.body, state="readonly", width=24)
        self.aov_var = tk.StringVar(value="80")
        self.freq_var = tk.StringVar(value="6")
        self.years_var = tk.StringVar(value="3")
        self.margin_var = tk.StringVar(value="35")

        def field(label, var):
            row = tk.Frame(form_card.body, bg=t["card"])
            row.pack(fill="x", pady=3)
            tk.Label(row, text=label, bg=t["card"], fg=t["text"], font=font(9), width=26,
                     anchor="w").pack(side="left")
            tk.Entry(row, textvariable=var, width=10).pack(side="left")

        row0 = tk.Frame(form_card.body, bg=t["card"])
        row0.pack(fill="x", pady=3)
        tk.Label(row0, text="Spending indicator feature:", bg=t["card"], fg=t["text"], font=font(9),
                 width=26, anchor="w").pack(side="left")
        self.spend_feat.pack(side="left")

        field("Avg order value ($):", self.aov_var)
        field("Purchase frequency (per yr):", self.freq_var)
        field("Retention (years):", self.years_var)
        field("Gross margin (%):", self.margin_var)

        PillButton(form_card.body, "Calculate CLV", command=self._calculate, theme=t, kind="primary",
                   width=260, height=38).pack(pady=(10, 0))

        right = tk.Frame(body, bg=t["bg_top"])
        right.grid(row=0, column=1, sticky="nsew")
        table_card = GlassCard(right, t, padding=8)
        table_card.pack(fill="x", pady=(0, 8))
        cols = ["Segment", "Customers", "Avg Annual Rev/Cust", "Est CLV/Cust", "Total Segment CLV", "Budget Share %"]
        self.table = ttk.Treeview(table_card.body, columns=cols, show="headings", height=7)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=115, anchor="center")
        self.table.pack(fill="both", expand=True)

        chart_card = GlassCard(right, t, padding=8)
        chart_card.pack(fill="both", expand=True)
        self.chart = MplPanel(chart_card.body, t, figsize=(6, 3.6))
        self.chart.pack(fill="both", expand=True)

    def refresh(self):
        result = self.state.last_result
        cols = result.features if result else numeric_columns(self.state.df)
        self.spend_feat["values"] = cols
        if cols:
            self.spend_feat.current(0)
        self.table.delete(*self.table.get_children())
        self.chart.recolor(self.theme)
        self.chart.clear()
        if result is None:
            self.chart.ax.set_title("Run a segmentation first")
        self.chart.draw()

    def _calculate(self):
        result = self.state.last_result
        if result is None:
            messagebox.showinfo("No run yet", "Run a segmentation first.")
            return
        feat = self.spend_feat.get()
        if not feat:
            messagebox.showwarning("Pick a feature", "Choose a spending-indicator feature.")
            return
        try:
            aov = float(self.aov_var.get())
            freq = float(self.freq_var.get())
            years = float(self.years_var.get())
            margin = float(self.margin_var.get())
        except ValueError:
            messagebox.showwarning("Invalid input", "All assumption fields must be numeric.")
            return

        out = estimate_clv(result, feat, aov, freq, years, margin)
        self.table.delete(*self.table.get_children())
        for _, row in out.iterrows():
            self.table.insert("", "end", values=(
                row["Segment"], row["Customers"], f"${row['Est. Annual Revenue/Customer']:.2f}",
                f"${row['Est. CLV/Customer']:.2f}", f"${row['Est. Segment Total CLV']:.2f}",
                f"{row['Suggested Budget Share %']:.1f}%"))

        self.chart.recolor(self.theme)
        self.chart.clear()
        cmap = chart_colors(self.theme)
        self.chart.ax.bar(out["Segment"], out["Est. CLV/Customer"], color=cmap[:len(out)])
        self.chart.ax.set_ylabel("Est. CLV / Customer ($)")
        self.chart.ax.set_xticklabels(out["Segment"], rotation=25, ha="right", fontsize=7)
        self.chart.ax.set_title("Estimated CLV by Segment")
        self.chart.fig.tight_layout()
        self.chart.draw()

    def rebuild(self):
        self._build()
        self.refresh()


# ------------------------------------------------------------- 3. Anomaly Detection
class AnomalyPage(BasePage):
    ICON_SHAPE = "warning"
    TITLE = "Anomaly Detection"
    SUBTITLE = "Isolation Forest flags customers who don't fit their segment's usual pattern."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        controls = GlassCard(self.content, t, padding=12)
        controls.pack(fill="x", pady=(0, 10))
        row = tk.Frame(controls.body, bg=t["card"])
        row.pack(fill="x")
        tk.Label(row, text="Expected anomaly rate:", bg=t["card"], fg=t["text"], font=font(9)).pack(side="left")
        self.contam_var = tk.StringVar(value="0.05")
        tk.Entry(row, textvariable=self.contam_var, width=6).pack(side="left", padx=(4, 16))
        PillButton(row, "Detect Anomalies", command=self._detect, theme=t, kind="primary",
                   width=180, height=34).pack(side="left")
        PillButton(row, "Export CSV", command=self._export, theme=t, kind="secondary",
                   width=120, height=34).pack(side="left", padx=(8, 0))

        self.count_label = tk.Label(self.content, text="", bg=t["bg_top"], fg=t["muted"], font=font(9))
        self.count_label.pack(fill="x", anchor="w", pady=(0, 4))

        table_card = GlassCard(self.content, t, padding=8)
        table_card.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(table_card.body, show="headings", height=16)
        vsb = ttk.Scrollbar(table_card.body, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=vsb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        vsb.pack(side="right", fill="y")

    def refresh(self):
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = []
        if self.state.last_result is None:
            self.count_label.configure(text="Run a segmentation first to detect anomalies.")
        else:
            self.count_label.configure(text="Click 'Detect Anomalies' to scan the current run.")

    def _detect(self):
        result = self.state.last_result
        if result is None:
            messagebox.showinfo("No run yet", "Run a segmentation first.")
            return
        try:
            contamination = float(self.contam_var.get())
            contamination = min(max(contamination, 0.01), 0.5)
        except ValueError:
            contamination = 0.05

        out = detect_anomalies(result, contamination=contamination)
        self.state.last_anomalies = out
        self.count_label.configure(text=f"Found {len(out)} anomalies out of {len(result.df)} customers "
                                         f"({len(out)/max(len(result.df),1):.1%}).")

        cols = list(out.columns)
        self.tree.delete(*self.tree.get_children())
        self.tree["columns"] = cols
        for c in cols:
            self.tree.heading(c, text=c)
            self.tree.column(c, width=100, anchor="center")
        for _, row in out.iterrows():
            vals = [f"{row[c]:.3f}" if c == "AnomalyScore" else str(row[c]) for c in cols]
            self.tree.insert("", "end", values=vals)

    def _export(self):
        if self.state.last_anomalies is None or self.state.last_anomalies.empty:
            messagebox.showinfo("Nothing to export", "Run anomaly detection first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".csv", initialfile="anomalies.csv",
                                             filetypes=[("CSV Files", "*.csv")])
        if not path:
            return
        self.state.last_anomalies.to_csv(path, index=False)
        messagebox.showinfo("Exported", f"CSV saved to:\n{path}")

    def rebuild(self):
        self._build()
        self.refresh()


# ------------------------------------------------------------- 4. Campaign Studio
class CampaignStudioPage(BasePage):
    ICON_SHAPE = "mail"
    TITLE = "Campaign Studio"
    SUBTITLE = "Auto-draft a marketing email for any segment, then edit and export it."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        controls = GlassCard(self.content, t, padding=12)
        controls.pack(fill="x", pady=(0, 10))
        row = tk.Frame(controls.body, bg=t["card"])
        row.pack(fill="x")
        tk.Label(row, text="Segment:", bg=t["card"], fg=t["text"], font=font(9)).pack(side="left")
        self.segment_combo = ttk.Combobox(row, state="readonly", width=28)
        self.segment_combo.pack(side="left", padx=(4, 16))
        tk.Label(row, text="Greeting name/token:", bg=t["card"], fg=t["text"], font=font(9)).pack(side="left")
        self.name_var = tk.StringVar(value="there")
        tk.Entry(row, textvariable=self.name_var, width=14).pack(side="left", padx=(4, 16))
        PillButton(row, "Generate Draft", command=self._generate, theme=t, kind="primary",
                   width=160, height=34).pack(side="left")
        PillButton(row, "Export .txt", command=self._export, theme=t, kind="secondary",
                   width=120, height=34).pack(side="left", padx=(8, 0))

        editor_card = GlassCard(self.content, t, padding=14)
        editor_card.pack(fill="both", expand=True)
        tk.Label(editor_card.body, text="Subject:", bg=t["card"], fg=t["text"], font=font(9, "bold"),
                 anchor="w").pack(fill="x", anchor="w")
        self.subject_entry = tk.Entry(editor_card.body, font=font(10))
        self.subject_entry.pack(fill="x", pady=(2, 10))
        tk.Label(editor_card.body, text="Body:", bg=t["card"], fg=t["text"], font=font(9, "bold"),
                 anchor="w").pack(fill="x", anchor="w")
        self.body_text = tk.Text(editor_card.body, height=16, font=font(10), wrap="word")
        self.body_text.pack(fill="both", expand=True, pady=(2, 0))

    def refresh(self):
        result = self.state.last_result
        segs = sorted(result.df["Segment"].unique().tolist()) if result is not None else []
        self.segment_combo["values"] = segs
        if segs:
            self.segment_combo.current(0)

    def _generate(self):
        seg = self.segment_combo.get()
        if not seg:
            messagebox.showinfo("No segment", "Run a segmentation first, then pick a segment.")
            return
        copy = generate_campaign_copy(seg, self.name_var.get() or "there")
        self.subject_entry.delete(0, "end")
        self.subject_entry.insert(0, copy["subject"])
        self.body_text.delete("1.0", "end")
        self.body_text.insert("1.0", copy["body"])

    def _export(self):
        subject = self.subject_entry.get().strip()
        body = self.body_text.get("1.0", "end").strip()
        if not subject and not body:
            messagebox.showinfo("Nothing to export", "Generate a draft first.")
            return
        path = filedialog.asksaveasfilename(defaultextension=".txt", initialfile="campaign_draft.txt",
                                             filetypes=[("Text Files", "*.txt")])
        if not path:
            return
        with open(path, "w", encoding="utf-8") as f:
            f.write(f"Subject: {subject}\n\n{body}\n")
        messagebox.showinfo("Exported", f"Draft saved to:\n{path}")

    def rebuild(self):
        self._build()
        self.refresh()


# ------------------------------------------------------------- 5. Feature Insights
class FeatureInsightsPage(BasePage):
    ICON_SHAPE = "brain"
    TITLE = "Feature Insights"
    SUBTITLE = "Correlation heatmap + ANOVA feature-importance ranking for the current run."

    def __init__(self, parent, state, theme):
        super().__init__(parent, state, theme)
        self._build()

    def _build(self):
        for w in self.content.winfo_children():
            w.destroy()
        t = self.theme
        body = tk.Frame(self.content, bg=t["bg_top"])
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=1)

        heat_card = GlassCard(body, t, padding=8)
        heat_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.heat_panel = MplPanel(heat_card.body, t, figsize=(4.6, 4.2))
        self.heat_panel.pack(fill="both", expand=True)

        right = tk.Frame(body, bg=t["bg_top"])
        right.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        table_card = GlassCard(right, t, padding=8)
        table_card.pack(fill="x", pady=(0, 8))
        cols = ["Feature", "F-Score", "p-value"]
        self.table = ttk.Treeview(table_card.body, columns=cols, show="headings", height=6)
        for c in cols:
            self.table.heading(c, text=c)
            self.table.column(c, width=110, anchor="center")
        self.table.pack(fill="both", expand=True)

        bar_card = GlassCard(right, t, padding=8)
        bar_card.pack(fill="both", expand=True)
        self.bar_panel = MplPanel(bar_card.body, t, figsize=(4.6, 3.4))
        self.bar_panel.pack(fill="both", expand=True)

    def refresh(self):
        result = self.state.last_result
        self.heat_panel.recolor(self.theme)
        self.bar_panel.recolor(self.theme)
        self.heat_panel.clear()
        self.bar_panel.clear()
        self.table.delete(*self.table.get_children())

        if result is None:
            self.heat_panel.ax.set_title("No run yet")
            self.bar_panel.ax.set_title("No run yet")
            self.heat_panel.draw()
            self.bar_panel.draw()
            return

        corr, importance = feature_insights(result)

        im = self.heat_panel.ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
        self.heat_panel.ax.set_xticks(range(len(corr.columns)))
        self.heat_panel.ax.set_yticks(range(len(corr.columns)))
        self.heat_panel.ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=7)
        self.heat_panel.ax.set_yticklabels(corr.columns, fontsize=7)
        for i in range(len(corr.columns)):
            for j in range(len(corr.columns)):
                self.heat_panel.ax.text(j, i, f"{corr.values[i, j]:.2f}", ha="center", va="center",
                                         fontsize=7, color="black")
        self.heat_panel.ax.set_title("Feature Correlation")
        self.heat_panel.fig.tight_layout()
        self.heat_panel.draw()

        for _, row in importance.iterrows():
            self.table.insert("", "end", values=(row["Feature"], f"{row['F-Score']:.2f}", f"{row['p-value']:.4f}"))

        self.bar_panel.ax.barh(importance["Feature"], importance["F-Score"], color=self.theme["accent"])
        self.bar_panel.ax.set_xlabel("ANOVA F-Score (higher = separates segments better)")
        self.bar_panel.ax.set_title("Feature Importance")
        self.bar_panel.fig.tight_layout()
        self.bar_panel.draw()

    def rebuild(self):
        self._build()
        self.refresh()


# ============================================================================
# 7. MAIN WINDOW  (website-style top tab bar, no sidebar menu)
# ============================================================================

NAV_ITEMS = [
    ("dashboard", "Dashboard", "trophy"),
    ("new_segmentation", "New Segmentation", "flask"),
    ("cluster3d", "3D Cluster View", "diamond"),
    ("profiles", "Segment Profiles", "cards"),
    ("predict", "Predict Segment", "spark"),
    ("algolab", "Algorithm Lab", "gear"),
    ("clv", "CLV & ROI Simulator", "dollar"),
    ("anomaly", "Anomaly Detection", "warning"),
    ("campaign", "Campaign Studio", "mail"),
    ("insights", "Feature Insights", "brain"),
    ("compare", "Compare Runs", "scale"),
    ("explorer", "Data Explorer", "search"),
    ("history", "History", "hourglass"),
    ("statistics", "Statistics", "chart"),
    ("about", "About", "info"),
]


class MainWindow(tk.Tk):
    def __init__(self):
        super().__init__()
        init_fonts()
        self.title("Customer Segmentation Studio")
        self.geometry("1400x880")
        self.minsize(1150, 720)

        self.db = Database()
        self.state_ = AppState(self.db)
        self.theme_name = DEFAULT_THEME_NAME
        self.theme = THEMES[self.theme_name]

        self._style = ttk.Style(self)
        try:
            self._style.theme_use("clam")
        except tk.TclError:
            pass

        # ---- root layout: gradient background canvas holding header + content
        self.bg = GradientBackground(self, self.theme["bg_top"], self.theme["bg_bottom"])
        self.bg.pack(fill="both", expand=True)

        self.root_frame = tk.Frame(self.bg, bg=self.theme["bg_top"])
        self.bg.create_window(0, 0, anchor="nw", window=self.root_frame, tags="rootwin")
        self.bg.bind("<Configure>", self._on_bg_resize, add="+")

        self.root_frame.rowconfigure(0, weight=0)
        self.root_frame.rowconfigure(1, weight=1)
        self.root_frame.columnconfigure(0, weight=1)

        # ---- header: website-style top bar with brand + tab strip (no sidebar) ----
        self.header = tk.Frame(self.root_frame, bg=self.theme["sidebar_top"])
        self.header.grid(row=0, column=0, sticky="new")

        brand_row = tk.Frame(self.header, bg=self.theme["sidebar_top"])
        brand_row.pack(fill="x", padx=20, pady=(14, 8))
        self.brand_icon = tk.Canvas(brand_row, width=26, height=26, bg=self.theme["sidebar_top"],
                                     highlightthickness=0)
        self.brand_icon.pack(side="left", padx=(0, 8))
        draw_glyph_icon(self.brand_icon, "diamond", 13, 13, 11, self.theme["accent"])
        tk.Label(brand_row, text="Segmentation Studio", bg=self.theme["sidebar_top"], fg=self.theme["text"],
                 font=font(18, "bold", heading=True), anchor="w").pack(side="left")

        theme_box = tk.Frame(brand_row, bg=self.theme["sidebar_top"])
        theme_box.pack(side="right")
        tk.Label(theme_box, text="Theme:", bg=self.theme["sidebar_top"], fg=self.theme["muted"],
                 font=font(9, "bold"), anchor="e").pack(side="left", padx=(0, 6))
        self.theme_combo = ttk.Combobox(theme_box, state="readonly", values=list(THEMES.keys()), width=22)
        self.theme_combo.set(self.theme_name)
        self.theme_combo.pack(side="left")
        self.theme_combo.bind("<<ComboboxSelected>>", lambda e: self.apply_theme(self.theme_combo.get()))

        # Tabs are laid out as a wrapping, website-style horizontal nav strip
        # (two rows) instead of a vertical sidebar menu.
        self.tab_rows_frame = tk.Frame(self.header, bg=self.theme["sidebar_top"])
        self.tab_rows_frame.pack(fill="x", padx=14, pady=(0, 12))
        self.tab_row1 = tk.Frame(self.tab_rows_frame, bg=self.theme["sidebar_top"])
        self.tab_row1.pack(fill="x", anchor="w")
        self.tab_row2 = tk.Frame(self.tab_rows_frame, bg=self.theme["sidebar_top"])
        self.tab_row2.pack(fill="x", anchor="w", pady=(4, 0))

        self.nav_buttons: Dict[str, PillButton] = {}
        half = (len(NAV_ITEMS) + 1) // 2
        for idx, (key, label, shape) in enumerate(NAV_ITEMS):
            row_target = self.tab_row1 if idx < half else self.tab_row2
            btn = PillButton(row_target, label, command=lambda k=key: self.navigate(k),
                              theme=self.theme, kind="nav_inactive", width=150, height=34, font_size=9,
                              icon=shape)
            btn.pack(side="left", padx=(0, 6))
            self.nav_buttons[key] = btn

        # thin accent divider under the header, like a website nav underline
        self.header_divider = tk.Frame(self.root_frame, bg=self.theme["accent"], height=2)
        self.header_divider.grid(row=0, column=0, sticky="sew")

        # ---- page container ----
        self.page_container = tk.Frame(self.root_frame, bg=self.theme["bg_top"])
        self.page_container.grid(row=1, column=0, sticky="nsew")
        self.page_container.rowconfigure(0, weight=1)
        self.page_container.columnconfigure(0, weight=1)

        self.pages: Dict[str, BasePage] = {}
        self._build_pages()

        self.current_key = None
        self.navigate("dashboard")

    def _on_bg_resize(self, event):
        self.bg.itemconfig("rootwin", width=event.width, height=event.height)

    def _build_pages(self):
        t = self.theme
        s = self.state_
        self.pages["dashboard"] = DashboardPage(self.page_container, s, t, lambda: self.navigate("new_segmentation"))
        self.pages["new_segmentation"] = NewSegmentationPage(self.page_container, s, t, self.on_run_complete)
        self.pages["cluster3d"] = Cluster3DPage(self.page_container, s, t)
        self.pages["profiles"] = SegmentProfilesPage(self.page_container, s, t)
        self.pages["predict"] = PredictSegmentPage(self.page_container, s, t)
        self.pages["algolab"] = AlgorithmLabPage(self.page_container, s, t, self.on_run_complete)
        self.pages["clv"] = CLVPage(self.page_container, s, t)
        self.pages["anomaly"] = AnomalyPage(self.page_container, s, t)
        self.pages["campaign"] = CampaignStudioPage(self.page_container, s, t)
        self.pages["insights"] = FeatureInsightsPage(self.page_container, s, t)
        self.pages["compare"] = CompareRunsPage(self.page_container, s, t)
        self.pages["explorer"] = DataExplorerPage(self.page_container, s, t)
        self.pages["history"] = HistoryPage(self.page_container, s, t, self.on_run_complete)
        self.pages["statistics"] = StatisticsPage(self.page_container, s, t)
        self.pages["about"] = AboutPage(self.page_container, s, t)
        for page in self.pages.values():
            page.grid(row=0, column=0, sticky="nsew")

    def navigate(self, key):
        self.current_key = key
        self.pages[key].tkraise()
        for k, btn in self.nav_buttons.items():
            btn.kind = "nav" if k == key else "nav_inactive"
            btn._redraw()
        page = self.pages[key]
        if hasattr(page, "refresh"):
            page.refresh()

    def on_run_complete(self):
        for page in self.pages.values():
            if hasattr(page, "refresh"):
                page.refresh()

    def apply_theme(self, theme_name):
        self.theme_name = theme_name
        self.theme = THEMES[theme_name]
        t = self.theme

        self.bg.set_colors(t["bg_top"], t["bg_bottom"])
        self.root_frame.configure(bg=t["bg_top"])
        self.header.configure(bg=t["sidebar_top"])
        for w in self.header.winfo_children():
            self._retheme_widget(w, t["sidebar_top"], t)
        self.brand_icon.configure(bg=t["sidebar_top"])
        self.brand_icon.delete("all")
        draw_glyph_icon(self.brand_icon, "diamond", 13, 13, 11, t["accent"])
        self.header_divider.configure(bg=t["accent"])
        self.page_container.configure(bg=t["bg_top"])

        for key, btn in self.nav_buttons.items():
            btn.theme = t
            btn.configure(bg=t["sidebar_top"])
            btn.kind = "nav" if key == self.current_key else "nav_inactive"
            btn._redraw()

        for page in self.pages.values():
            page.apply_theme(t)

        self.on_run_complete()

    def _retheme_widget(self, widget, bg, theme):
        try:
            widget.configure(bg=bg)
        except tk.TclError:
            pass
        for child in widget.winfo_children():
            self._retheme_widget(child, bg, theme)


def main():
    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
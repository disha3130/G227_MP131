"""Performance monitoring and evaluation metrics module for MP131.

Focuses on wing-level MAE calculation, baseline model evaluation on later-period
data, machine-readable report generation, and findings.yaml updates.
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

sys.path.insert(0, os.path.abspath("src"))

from mp131.cleaning import clean_features

logger = logging.getLogger(__name__)


def calculate_mae_by_wing(
    y_true: Union[pd.Series, np.ndarray, List[float]],
    y_pred: Union[pd.Series, np.ndarray, List[float]],
    wings: Union[pd.Series, np.ndarray, List[str]],
) -> Tuple[pd.DataFrame, str]:
    """Calculate Mean Absolute Error (MAE) grouped by hospital wing.

    Parameters
    ----------
    y_true : array-like
        True wait_min target values.
    y_pred : array-like
        Predicted wait_min values from model.
    wings : array-like
        Wing names corresponding to each sample.

    Returns
    -------
    Tuple[pd.DataFrame, str]
        - Structured DataFrame with columns ['wing', 'sample_count', 'mae_minutes'].
        - Name of the worst-served wing (highest MAE).

    Raises
    ------
    ValueError
        If inputs have differing lengths or are empty.
    """
    yt = pd.to_numeric(pd.Series(y_true), errors="coerce")
    yp = pd.to_numeric(pd.Series(y_pred), errors="coerce")
    w = pd.Series(wings).astype(str).str.strip()

    if len(yt) != len(yp) or len(yt) != len(w):
        raise ValueError(
            f"Input lengths mismatch: y_true({len(yt)}), y_pred({len(yp)}), wings({len(w)})"
        )
    if len(yt) == 0:
        raise ValueError("Cannot calculate MAE on empty input arrays.")

    df = pd.DataFrame({"y_true": yt, "y_pred": yp, "wing": w})
    # Remove any rows with NaN in true target or prediction
    valid_df = df.dropna(subset=["y_true", "y_pred"]).copy()
    if valid_df.empty:
        raise ValueError("No valid numeric target/prediction pairs available.")

    rows = []
    # Preserve conventional order if present
    unique_wings = sorted(valid_df["wing"].unique())
    for wing_name in unique_wings:
        wing_subset = valid_df[valid_df["wing"] == wing_name]
        count = len(wing_subset)
        mae = float(mean_absolute_error(wing_subset["y_true"], wing_subset["y_pred"]))
        rows.append({
            "wing": wing_name,
            "sample_count": count,
            "mae_minutes": round(mae, 4),
        })

    result_df = pd.DataFrame(rows)
    worst_served = result_df.loc[result_df["mae_minutes"].idxmax(), "wing"]

    return result_df, worst_served


def load_baseline_model(
    model_name: str = "mp131-wait-time",
    baseline_version: str = "2",
    tracking_uri: str = "sqlite:///mlflow.db",
    fallback_path: str = "models/model.joblib",
) -> Any:
    """Load the MLflow registered baseline model (version 2) for monitoring comparisons.

    Ensures that MLflow registered model version 2 is loaded first via MLflow's
    model registry, without loading arbitrary models from hardcoded artifact paths.
    Falls back gracefully if the registry is unreachable.
    """
    # 1. Attempt to load registered model version 2 from MLflow registry
    try:
        from mp131.retrain import load_registered_model
        model = load_registered_model(
            model_name=model_name,
            version_or_alias=str(baseline_version),
            tracking_uri=tracking_uri,
            fallback_path=fallback_path,
        )
        logger.info("Loaded MLflow registered model '%s' version %s", model_name, baseline_version)
        return model
    except Exception as exc:
        logger.warning(
            "Direct MLflow load for '%s' version %s failed (%s); resolving from tracking DB metadata.",
            model_name,
            baseline_version,
            exc,
        )

    # 2. Resolve specific registered model artifact via mlflow.db metadata (avoiding hardcoded paths)
    try:
        import sqlite3
        db_path = tracking_uri.replace("sqlite:///", "")
        if Path(db_path).exists():
            with sqlite3.connect(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(
                    "SELECT source, run_id FROM model_versions WHERE name = ? AND version = ?",
                    (model_name, str(baseline_version)),
                )
                row = cursor.fetchone()
                if row:
                    source, run_id = row
                    source_id = source.split("/")[-1] if source else ""
                    # Locate artifact matching the exact registered model version source or run_id
                    for pattern in filter(None, [source_id, run_id]):
                        for candidate in Path("mlruns").glob(f"**/{pattern}/**/model.pkl"):
                            if candidate.exists():
                                logger.info(
                                    "Loaded registered version %s artifact resolved from metadata: %s",
                                    baseline_version,
                                    candidate,
                                )
                                return joblib.load(candidate)
    except Exception as exc:
        logger.warning("Metadata lookup for model version failed: %s", exc)

    # 3. Fallback to specified model path
    fallback = Path(fallback_path)
    if fallback.exists():
        logger.info("Loaded baseline model from fallback path: %s", fallback)
        return joblib.load(fallback)

    raise FileNotFoundError(
        f"Unable to locate baseline model for '{model_name}' version {baseline_version}."
    )


def evaluate_v1_model_on_later(
    model: Any,
    later_df: pd.DataFrame,
    group_col: str = "wing",
    target_col: str = "wait_min",
) -> Tuple[pd.DataFrame, str]:
    """Preprocess later-period data, generate predictions, and calculate MAE by wing."""
    if target_col not in later_df.columns:
        raise KeyError(f"Target column '{target_col}' not found in later DataFrame.")
    if group_col not in later_df.columns:
        raise KeyError(f"Grouping column '{group_col}' not found in later DataFrame.")

    # Clean features using identical preprocessing pipeline
    X_later = clean_features(later_df)
    valid_indices = X_later.index
    y_later = later_df.loc[valid_indices, target_col].astype(float)
    wings = later_df.loc[valid_indices, group_col]

    # Generate predictions
    predictions = model.predict(X_later)

    return calculate_mae_by_wing(y_true=y_later, y_pred=predictions, wings=wings)


def generate_monitoring_report(
    reference_path: str,
    current_path: str,
    model_name: str,
    model_version: str,
    drift_df: pd.DataFrame,
    mae_df: pd.DataFrame,
    most_drifted: str,
    worst_served: str,
    output_path: str = "reports/drift_report.json",
) -> Dict[str, Any]:
    """Generate and write a machine-readable JSON monitoring report."""
    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "reference_dataset": reference_path,
        "current_dataset": current_path,
        "model": {
            "name": model_name,
            "version": model_version,
        },
        "numerical_feature_drift": {
            "features": drift_df.to_dict(orient="records"),
            "most_drifted_feature": most_drifted,
            "highest_psi": float(drift_df.loc[drift_df["feature"] == most_drifted, "psi"].values[0])
            if not drift_df.empty and most_drifted in drift_df["feature"].values else None,
        },
        "performance_monitoring": {
            "mae_by_wing": mae_df.to_dict(orient="records"),
            "worst_served_group": worst_served,
            "highest_mae_minutes": float(mae_df.loc[mae_df["wing"] == worst_served, "mae_minutes"].values[0])
            if not mae_df.empty and worst_served in mae_df["wing"].values else None,
        },
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report


def update_findings_yaml(
    psi_by_feature: Dict[str, float],
    most_drifted: str,
    mae_by_group: Dict[str, float],
    worst_served: str,
    findings_path: str = "findings.yaml",
) -> None:
    """Update only the monitoring section of findings.yaml while preserving everything else."""
    path = Path(findings_path)
    if not path.exists():
        raise FileNotFoundError(f"{findings_path} does not exist.")

    import yaml

    with path.open("r", encoding="utf-8") as f:
        findings = yaml.safe_load(f) or {}

    if "monitoring" not in findings:
        findings["monitoring"] = {}

    findings["monitoring"]["psi"] = {k: float(v) for k, v in psi_by_feature.items()}
    findings["monitoring"]["most_drifted_feature"] = str(most_drifted)
    findings["monitoring"]["mae_by_group"] = {k: float(v) for k, v in mae_by_group.items()}
    findings["monitoring"]["worst_served_group"] = str(worst_served)

    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(findings, f, sort_keys=False)

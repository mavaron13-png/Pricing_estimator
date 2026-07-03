from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metrocuadrado_pipeline.config import TrainingConfig

SAMPLE_LISTINGS_HTML = """
<html><body><script>
window.__NEXT_DATA__ = {"props":{"pageProps":{"initialResults": {"total": 2, "results": [
  {"title": "Bodega Zona Industrial", "midinmueble": "MID-001", "mvalorventa": 500000000, "marea": 100, "mareac": 90, "categoria": "Bodega"},
  {"title": "Bodega Malformada", "midinmueble": "MID-002", "mvalorventa": "no-es-un-numero", "marea": 80, "mareac": 0, "categoria": "Bodega"}
]}}}};
</script></body></html>
"""


@pytest.fixture()
def sample_listings_html() -> str:
    return SAMPLE_LISTINGS_HTML


@pytest.fixture()
def fast_training_config(tmp_path) -> TrainingConfig:
    """A TrainingConfig tuned for fast tests: tiny search budget, low row minimum,
    artifact dirs under pytest's tmp_path so tests never touch real model output."""
    return TrainingConfig(
        random_state=0,
        test_size=0.3,
        cv_folds=2,
        bayes_n_iter=3,
        min_training_rows=8,
        model_artifact_dir=str(tmp_path / "production"),
        diagnostic_artifact_dir=str(tmp_path / "diagnostic_leakage"),
    )


def make_synthetic_dataframe(n: int = 40, seed: int = 0) -> pd.DataFrame:
    """Synthetic bodega listings with a real (noisy) relationship between area,
    category, and precio_m2, so training produces a meaningful (non-degenerate) model."""
    rng = np.random.default_rng(seed)
    categorias = rng.choice(["Bodega", "Local", "Lote"], size=n)
    category_base_price = {"Bodega": 4_000_000.0, "Local": 5_500_000.0, "Lote": 3_000_000.0}

    mareac = rng.uniform(30, 400, size=n)
    marea = mareac + rng.uniform(0, 20, size=n)

    base_price = np.array([category_base_price[c] for c in categorias])
    noise = rng.normal(0, 150_000, size=n)
    precio_m2_true = np.clip(base_price + noise, 500_000, None)

    mvalorventa = precio_m2_true * mareac
    precio_m2 = mvalorventa / mareac

    return pd.DataFrame(
        {
            "midinmueble": [f"MID-{i:04d}" for i in range(n)],
            "mareac": mareac,
            "marea": marea,
            "categoria": categorias,
            "mvalorventa": mvalorventa,
            "precio_m2": precio_m2,
        }
    )

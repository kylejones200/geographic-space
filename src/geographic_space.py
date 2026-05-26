"""Raster TDS interpolation from NPWGD PA locations (DuckDB)."""

from __future__ import annotations

import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.interpolate import griddata
from usgs_npwgd.duckdb_io import require_db
from usgs_npwgd.reporting import export_metrics
from usgs_npwgd.runner import npwgd_fetch
from usgs_npwgd.spatial_analytics import run_variogram_exports
from usgs_npwgd.project_config import load_config

logger = logging.getLogger(__name__)


def interpolate_tds(pts: pd.DataFrame, size: int) -> np.ndarray:
    lon = pts["LONGITUDE"].to_numpy()
    lat = pts["LATITUDE"].to_numpy()
    tds = pts["TDS"].to_numpy()
    gx = np.linspace(lon.min(), lon.max(), size)
    gy = np.linspace(lat.min(), lat.max(), size)
    grid_x, grid_y = np.meshgrid(gx, gy)
    grid = griddata((lon, lat), tds, (grid_x, grid_y), method="linear")
    return np.nan_to_num(grid, nan=np.nanmean(tds))


def high_tds_mask(grid: np.ndarray, percentile: float) -> np.ndarray:
    return grid > np.percentile(grid, percentile)


def plot_rasters(tds_grid: np.ndarray, mask: np.ndarray, out_path: Path) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    im = axes[0].imshow(tds_grid, origin="lower", cmap="YlOrRd")
    axes[0].set_title("Interpolated TDS (mg/L)")
    plt.colorbar(im, ax=axes[0], fraction=0.046)
    axes[1].imshow(mask, origin="lower", cmap="gray_r")
    axes[1].set_title("High-TDS zone")
    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def main() -> None:
    cfg = load_config(Path(__file__))
    cfg.configure_logging()
    require_db()

    size = int(cfg.param("grid_size", 60))
    pct = float(cfg.param("high_tds_percentile", 75))

    pts = npwgd_fetch(cfg)
    tds_grid = interpolate_tds(pts, size)
    mask = high_tds_mask(tds_grid, pct)
    np.save(cfg.data_dir / "tds_raster.npy", tds_grid)
    np.save(cfg.data_dir / "high_tds_mask.npy", mask.astype(np.uint8))

    logger.info("=== %s ===", cfg.run.get("title", "Geographic Space"))
    logger.info("Samples: %d | raster: %s", len(pts), tds_grid.shape)
    logger.info("TDS on grid: %.0f – %.0f mg/L", tds_grid.min(), tds_grid.max())
    logger.info("High-TDS cells: %d / %d", int(mask.sum()), mask.size)
    row_corrs = [
        float(np.corrcoef(tds_grid[i], tds_grid[i + 1])[0, 1])
        for i in range(tds_grid.shape[0] - 1)
        if not np.isnan(tds_grid[i]).all()
    ]
    mean_lag1 = float(np.mean(row_corrs)) if row_corrs else float("nan")
    if row_corrs:
        logger.info("Spatial autocorrelation (lag-1 row): mean r=%.3f", mean_lag1)

    export_metrics(
        {
            "n_samples": len(pts),
            "tds_min": float(tds_grid.min()),
            "tds_max": float(tds_grid.max()),
            "high_tds_cells": int(mask.sum()),
            "lag1_row_corr": mean_lag1,
        },
        cfg.output_path("raster_analytics") if "raster_analytics" in cfg.outputs else cfg.data_dir / "raster_analytics.csv",
    )
    run_variogram_exports(pts, cfg, label="PA TDS")

    plot_rasters(tds_grid, mask, cfg.output_path("raster_model"))
    logger.info("Map saved to %s", cfg.output_path("raster_model"))


if __name__ == "__main__":
    main()

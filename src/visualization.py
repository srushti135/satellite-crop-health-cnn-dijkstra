"""Interactive Plotly and Matplotlib visualization helpers for the dashboard."""

from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.healthy_zone import (
    ZONE_BLOCKED,
    ZONE_HEALTHY,
    ZONE_MODERATE,
    ZONE_NUMERIC_CODE,
    ZONE_STRESSED,
)


def plot_probability_distribution(prob_dist: Dict[str, float]) -> go.Figure:
    """Create a horizontal bar chart of CNN class probabilities."""
    classes = list(prob_dist.keys())[::-1]
    scores = [prob_dist[c] * 100.0 for c in classes]

    fig = go.Figure(
        go.Bar(
            x=scores,
            y=classes,
            orientation="h",
            marker=dict(
                color=scores,
                colorscale="Greens",
                cmin=0,
                cmax=100,
            ),
            text=[f"{s:.2f}%" for s in scores],
            textposition="outside",
        )
    )
    fig.update_layout(
        title="EuroSAT Land-Use Class Probability Distribution",
        xaxis_title="Confidence (%)",
        yaxis_title="Land-Use Class",
        xaxis=dict(range=[0, 112]),
        height=420,
        margin=dict(l=20, r=30, t=50, b=40),
    )
    return fig


def plot_training_curves(history: Dict[str, Any]) -> go.Figure:
    """Plot CNN training vs validation accuracy and loss curves."""
    acc = history.get("accuracy", [])
    val_acc = history.get("val_accuracy", [])
    loss = history.get("loss", [])
    val_loss = history.get("val_loss", [])
    epochs = list(range(1, max(len(acc), len(loss)) + 1))

    fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("Model Accuracy", "Model Loss"),
    )

    if acc:
        fig.add_trace(
            go.Scatter(x=epochs, y=acc, mode="lines+markers", name="Train Accuracy", line=dict(color="#2E8B57")),
            row=1,
            col=1,
        )
    if val_acc:
        fig.add_trace(
            go.Scatter(x=epochs, y=val_acc, mode="lines+markers", name="Val Accuracy", line=dict(color="#1E5631", dash="dash")),
            row=1,
            col=1,
        )
    if loss:
        fig.add_trace(
            go.Scatter(x=epochs, y=loss, mode="lines+markers", name="Train Loss", line=dict(color="#D9534F")),
            row=1,
            col=2,
        )
    if val_loss:
        fig.add_trace(
            go.Scatter(x=epochs, y=val_loss, mode="lines+markers", name="Val Loss", line=dict(color="#F0AD4E", dash="dash")),
            row=1,
            col=2,
        )

    fig.update_xaxes(title_text="Epoch", row=1, col=1)
    fig.update_xaxes(title_text="Epoch", row=1, col=2)
    fig.update_yaxes(title_text="Accuracy", row=1, col=1)
    fig.update_yaxes(title_text="Loss", row=1, col=2)
    fig.update_layout(height=400, margin=dict(l=20, r=20, t=50, b=40))
    return fig


def plot_confusion_matrix(cm: List[List[int]], class_names: List[str]) -> go.Figure:
    """Create an annotated confusion matrix heatmap."""
    z = np.asarray(cm, dtype=int)
    fig = px.imshow(
        z,
        x=class_names,
        y=class_names,
        color_continuous_scale="Greens",
        text_auto=True,
        labels=dict(x="Predicted Class", y="True Class", color="Count"),
        title="Independent Test-Set Confusion Matrix",
    )
    fig.update_layout(height=540, margin=dict(l=30, r=30, t=50, b=40))
    return fig


def plot_ndvi_heatmap(ndvi: np.ndarray, title: str = "NDVI Vegetation Index Map") -> go.Figure:
    """Render a 2D NDVI raster using a standard Red-Yellow-Green diverging scale."""
    fig = go.Figure(
        data=go.Heatmap(
            z=ndvi,
            colorscale="RdYlGn",
            zmin=-1.0,
            zmax=1.0,
            colorbar=dict(title="NDVI"),
            hovertemplate="Row: %{y}<br>Col: %{x}<br>NDVI: %{z:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        title=title,
        xaxis_title="Column (X)",
        yaxis_title="Row (Y)",
        yaxis=dict(autorange="reversed", scaleanchor="x", scaleratio=1),
        height=460,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def plot_ndvi_histogram(ndvi: np.ndarray) -> go.Figure:
    """Plot distribution histogram of valid NDVI pixel values."""
    valid_vals = ndvi[np.isfinite(ndvi)].ravel()
    fig = px.histogram(
        x=valid_vals,
        nbins=40,
        labels={"x": "NDVI Value", "y": "Pixel Count"},
        title="Distribution of Valid NDVI Values",
        color_discrete_sequence=["#2E8B57"],
    )
    fig.update_layout(
        xaxis_range=[-1.0, 1.0],
        height=380,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def plot_vegetation_signal_breakdown(counts: Dict[str, int]) -> go.Figure:
    """Bar chart summarizing vegetation signal class pixel counts."""
    labels = list(counts.keys())
    values = [counts[k] for k in labels]
    color_map = {
        "Invalid / No-Data": "#7F8C8D",
        "Low Vegetation Signal": "#D9534F",
        "Moderate Vegetation Signal": "#F4C430",
        "High Vegetation Signal": "#2E8B57",
    }
    colors = [color_map.get(lbl, "#3498DB") for lbl in labels]

    fig = go.Figure(
        go.Bar(
            x=labels,
            y=values,
            marker_color=colors,
            text=values,
            textposition="outside",
        )
    )
    fig.update_layout(
        title="Pixel Count by Vegetation Signal Indicator",
        xaxis_title="Signal Category",
        yaxis_title="Pixel Count",
        height=380,
        margin=dict(l=20, r=20, t=50, b=40),
    )
    return fig


def plot_zone_and_route_grid(
    zone_matrix: List[List[str]],
    ndvi_grid: Optional[np.ndarray] = None,
    dijkstra_result: Optional[Dict[str, Any]] = None,
    start_cell: Optional[Tuple[int, int]] = None,
    title: str = "Field Zone Classification & Nearest Healthy-Zone Route",
) -> go.Figure:
    """Visualize the segmented field grid and optionally overlay Dijkstra's route.

    Color legend:
        - Green: Candidate Healthy Zone
        - Yellow: Moderate Vegetation Zone
        - Red: Stressed / Low Vegetation Zone
        - Grey: Blocked / Unavailable Cell
        - Blue Star / Marker: Starting Affected Cell
        - Cyan Diamond: Selected Nearest Healthy Destination
        - Deep Navy Line: Shortest Path Computed by Dijkstra
    """
    rows = len(zone_matrix)
    cols = len(zone_matrix[0]) if rows > 0 else 0

    z_codes = np.zeros((rows, cols), dtype=int)
    hover_text: List[List[str]] = []

    for r in range(rows):
        row_hover: List[str] = []
        for c in range(cols):
            label = zone_matrix[r][c]
            z_codes[r, c] = ZONE_NUMERIC_CODE.get(label, 0)
            ndvi_str = ""
            if ndvi_grid is not None and r < ndvi_grid.shape[0] and c < ndvi_grid.shape[1]:
                val = ndvi_grid[r, c]
                if np.isfinite(val):
                    ndvi_str = f"<br>Mean NDVI: {val:.3f}"
            row_hover.append(f"Cell ({r}, {c})<br>Zone: {label}{ndvi_str}")
        hover_text.append(row_hover)

    # Discrete colorscale mapped over values 0..3
    discrete_colorscale = [
        [0.00, "#7F8C8D"], [0.25, "#7F8C8D"],  # 0: BLOCKED (Grey)
        [0.25, "#D9534F"], [0.50, "#D9534F"],  # 1: STRESSED (Red)
        [0.50, "#F4C430"], [0.75, "#F4C430"],  # 2: MODERATE (Yellow)
        [0.75, "#2E8B57"], [1.00, "#2E8B57"],  # 3: HEALTHY (Green)
    ]

    fig = go.Figure()
    fig.add_trace(
        go.Heatmap(
            z=z_codes,
            text=hover_text,
            hoverinfo="text",
            colorscale=discrete_colorscale,
            zmin=0,
            zmax=3,
            showscale=False,
            xgap=2,
            ygap=2,
        )
    )

    # Legend helper entries (dummy invisible markers so users see clear color legend)
    legend_items = [
        ("Healthy Zone (Candidate)", "#2E8B57", "square"),
        ("Moderate Vegetation", "#F4C430", "square"),
        ("Stressed Zone", "#D9534F", "square"),
        ("Blocked / Unavailable", "#7F8C8D", "square"),
    ]
    for name, color, symbol in legend_items:
        fig.add_trace(
            go.Scatter(
                x=[None],
                y=[None],
                mode="markers",
                marker=dict(size=12, color=color, symbol=symbol),
                name=name,
            )
        )

    # Candidate healthy cell borders/markers
    healthy_r, healthy_c = [], []
    for r in range(rows):
        for c in range(cols):
            if zone_matrix[r][c] == ZONE_HEALTHY:
                healthy_r.append(r)
                healthy_c.append(c)

    if healthy_r:
        fig.add_trace(
            go.Scatter(
                x=healthy_c,
                y=healthy_r,
                mode="markers",
                marker=dict(size=9, color="#FFFFFF", symbol="circle-open", line=dict(width=2, color="#0B3D20")),
                name="Candidate Healthy Targets",
                hoverinfo="skip",
            )
        )

    # Route overlay from Dijkstra
    if dijkstra_result is not None and dijkstra_result.get("found"):
        path = dijkstra_result.get("path", [])
        if path:
            path_r = [p[0] for p in path]
            path_c = [p[1] for p in path]
            fig.add_trace(
                go.Scatter(
                    x=path_c,
                    y=path_r,
                    mode="lines+markers",
                    line=dict(color="#0D47A1", width=4),
                    marker=dict(size=7, color="#0D47A1"),
                    name="Dijkstra Shortest Path",
                )
            )

        dest = dijkstra_result.get("destination")
        if dest is not None:
            fig.add_trace(
                go.Scatter(
                    x=[dest[1]],
                    y=[dest[0]],
                    mode="markers",
                    marker=dict(size=16, color="#00E5FF", symbol="diamond", line=dict(width=2, color="#00363A")),
                    name=f"Nearest Healthy Dest {dest}",
                )
            )

    active_start = (
        dijkstra_result.get("start") if dijkstra_result is not None else start_cell
    )
    if active_start is not None:
        fig.add_trace(
            go.Scatter(
                x=[active_start[1]],
                y=[active_start[0]],
                mode="markers",
                marker=dict(size=16, color="#1565C0", symbol="star", line=dict(width=1.5, color="#FFFFFF")),
                name=f"Start Location {active_start}",
            )
        )

    fig.update_layout(
        title=title,
        xaxis=dict(title="Grid Column", tickmode="linear", dtick=1),
        yaxis=dict(
            title="Grid Row",
            tickmode="linear",
            dtick=1,
            autorange="reversed",
            scaleanchor="x",
            scaleratio=1,
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.28, xanchor="center", x=0.5),
        height=560,
        margin=dict(l=20, r=20, t=50, b=90),
    )
    return fig


def plot_zone_grid_matplotlib(
    zone_matrix: List[List[str]],
    dijkstra_result: Optional[Dict[str, Any]] = None,
) -> plt.Figure:
    """Create a static Matplotlib figure of the zone grid & route (used in PDF reports)."""
    rows = len(zone_matrix)
    cols = len(zone_matrix[0]) if rows > 0 else 0
    rgb_grid = np.zeros((rows, cols, 3), dtype=np.float32)

    palette = {
        ZONE_HEALTHY: (0.18, 0.55, 0.34),
        ZONE_MODERATE: (0.96, 0.77, 0.19),
        ZONE_STRESSED: (0.85, 0.33, 0.31),
        ZONE_BLOCKED: (0.50, 0.55, 0.55),
    }

    for r in range(rows):
        for c in range(cols):
            rgb_grid[r, c] = palette.get(zone_matrix[r][c], (0.5, 0.5, 0.5))

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.imshow(rgb_grid, origin="upper")
    ax.set_xticks(range(cols))
    ax.set_yticks(range(rows))
    ax.set_xlabel("Grid Column")
    ax.set_ylabel("Grid Row")
    ax.set_title("Field Zone Grid & Dijkstra Shortest Route")

    if dijkstra_result and dijkstra_result.get("found"):
        path = dijkstra_result.get("path", [])
        if path:
            pr = [p[0] for p in path]
            pc = [p[1] for p in path]
            ax.plot(pc, pr, color="#0D47A1", linewidth=2.5, marker="o", markersize=4, label="Route")
        start = dijkstra_result.get("start")
        dest = dijkstra_result.get("destination")
        if start:
            ax.scatter([start[1]], [start[0]], c="#1565C0", marker="*", s=180, zorder=5, label="Start")
        if dest:
            ax.scatter([dest[1]], [dest[0]], c="#00E5FF", marker="D", s=100, zorder=5, label="Nearest Healthy")
        ax.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    return fig


def plot_history_summary_charts(records: List[Dict[str, Any]]) -> Tuple[go.Figure, go.Figure]:
    """Generate Home Dashboard summary charts from SQLite analysis history."""
    df = pd.DataFrame(records)
    if df.empty:
        empty_fig = go.Figure()
        empty_fig.update_layout(title="No analysis history yet", height=320)
        return empty_fig, empty_fig

    # Chart 1: Predicted land-use distribution
    classified = df[df["predicted_class"].notna()]
    if classified.empty:
        class_fig = go.Figure()
        class_fig.update_layout(title="No CNN Classifications Recorded Yet", height=340)
    else:
        counts = classified["predicted_class"].value_counts().reset_index()
        counts.columns = ["Land-Use Class", "Count"]
        class_fig = px.bar(
            counts,
            x="Land-Use Class",
            y="Count",
            title="Classified Satellite Images by Land-Use Class",
            color_discrete_sequence=["#2E8B57"],
        )
        class_fig.update_layout(height=340, margin=dict(l=20, r=20, t=50, b=40))

    # Chart 2: Healthy vs Stressed zones across analyses
    zone_df = df[(df["healthy_zones_count"] > 0) | (df["stressed_zones_count"] > 0)].head(10)
    if zone_df.empty:
        zone_fig = go.Figure()
        zone_fig.update_layout(title="No Field Zone Analyses Recorded Yet", height=340)
    else:
        zone_fig = go.Figure()
        labels = [f"#{r['id']} {str(r['filename'])[:14]}" for _, r in zone_df.iterrows()]
        zone_fig.add_trace(
            go.Bar(name="Healthy Zones", x=labels, y=zone_df["healthy_zones_count"], marker_color="#2E8B57")
        )
        zone_fig.add_trace(
            go.Bar(name="Moderate Zones", x=labels, y=zone_df["moderate_zones_count"], marker_color="#F4C430")
        )
        zone_fig.add_trace(
            go.Bar(name="Stressed Zones", x=labels, y=zone_df["stressed_zones_count"], marker_color="#D9534F")
        )
        zone_fig.update_layout(
            barmode="group",
            title="Recent Zone Detection Counts",
            height=340,
            margin=dict(l=20, r=20, t=50, b=40),
        )

    return class_fig, zone_fig

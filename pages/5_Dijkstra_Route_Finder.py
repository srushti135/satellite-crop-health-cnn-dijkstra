"""Page 5: Manual Dijkstra Shortest-Path Finder & Route Visualization."""

import copy

import streamlit as st

from config import DEFAULT_ZONE_PENALTIES
from database import update_analysis_record
from src.dijkstra import find_nearest_healthy_zone
from src.healthy_zone import ZONE_BLOCKED, create_demonstration_zone_grid
from src.ui_helpers import render_page_header
from src.visualization import plot_zone_and_route_grid


def render() -> None:
    render_page_header(
        title="🧭 Dijkstra Nearest Healthy-Zone Route Finder",
        subtitle=(
            "Manual heap-based priority queue implementation of Dijkstra's shortest-path "
            "algorithm over a weighted agricultural field graph."
        ),
    )

    st.info(
        "**Prototype Disclaimer:** This is a grid-based route-planning prototype. "
        "It models shortest cost across grid cells and does NOT represent physical GPS "
        "navigation or real obstacle surveys without geo-referenced terrain data."
    )

    zone_res = st.session_state.get("zone_grid_result")
    if zone_res is None:
        st.warning(
            "No field zone grid is currently loaded. You can detect zones from real "
            "NDVI on **Healthy-Zone Detection**, or initialize a demonstration grid below."
        )
        if st.button("Load Demonstration Field Grid", type="primary"):
            st.session_state["zone_grid_result"] = create_demonstration_zone_grid()
            st.session_state["dijkstra_result"] = None
            st.rerun()
        return

    if zone_res.get("is_demonstration"):
        st.caption("Active Grid Source: **Synthetic Demonstration Grid**")
    else:
        st.caption("Active Grid Source: **Computed Multispectral NDVI Grid**")

    rows = zone_res["rows"]
    cols = zone_res["cols"]
    stressed_cells = zone_res.get("stressed_cells", [])

    st.markdown("### Route Configuration")
    c1, c2, c3 = st.columns(3)

    default_start = stressed_cells[0] if stressed_cells else (0, 0)
    with c1:
        if stressed_cells:
            quick_idx = st.selectbox(
                "Quick-Pick a Stressed Cell (Optional)",
                options=list(range(len(stressed_cells))),
                format_func=lambda i: f"Stressed Cell {stressed_cells[i]}",
            )
            preset_r, preset_c = stressed_cells[quick_idx]
        else:
            preset_r, preset_c = default_start

        start_row = st.number_input("Start Row", min_value=0, max_value=rows - 1, value=int(preset_r))
        start_col = st.number_input("Start Column", min_value=0, max_value=cols - 1, value=int(preset_c))

    with c2:
        allow_diagonal = st.checkbox("Allow Diagonal Movement (cost = √2)", value=True)
        cost_mode = st.radio(
            "Edge Cost Mode",
            options=["Weighted by Zone Stress", "Uniform Geometric Distance"],
            help="Weighted mode assigns higher traversal cost through stressed/moderate cells.",
        )

    with c3:
        extra_blocked_str = st.text_input(
            "Extra Blocked Cells (optional, e.g. 2,3; 2,4)",
            value="",
            help="Test obstacle avoidance or unreachable scenarios by adding row,col pairs separated by semicolons.",
        )

    # Apply any temporary extra blocked cells on a working copy
    working_matrix = copy.deepcopy(zone_res["zone_matrix"])
    if extra_blocked_str.strip():
        for token in extra_blocked_str.split(";"):
            token = token.strip()
            if not token:
                continue
            try:
                br_str, bc_str = token.split(",")
                br, bc = int(br_str.strip()), int(bc_str.strip())
                if 0 <= br < rows and 0 <= bc < cols:
                    working_matrix[br][bc] = ZONE_BLOCKED
            except ValueError:
                st.warning(f"Ignored invalid coordinate '{token}'. Use 'row,col' format.")

    penalties = (
        DEFAULT_ZONE_PENALTIES
        if cost_mode == "Weighted by Zone Stress"
        else {"HEALTHY": 1.0, "MODERATE": 1.0, "STRESSED": 1.0}
    )
    start_coord = (int(start_row), int(start_col))

    if st.button("Find Nearest Healthy Zone (Run Dijkstra)", type="primary", use_container_width=True):
        result = find_nearest_healthy_zone(
            zone_matrix=working_matrix,
            start=start_coord,
            allow_diagonal=allow_diagonal,
            zone_penalties=penalties,
        )
        st.session_state["dijkstra_result"] = result
        st.session_state["dijkstra_working_matrix"] = working_matrix

        aid = st.session_state.get("active_analysis_id")
        if aid is not None:
            update_analysis_record(
                aid,
                {
                    "start_cell": str(result["start"]),
                    "end_cell": str(result["destination"]) if result["destination"] else None,
                    "route_cost": result["total_cost"],
                    "cells_traversed": result["cells_traversed"],
                    "status": "Route Planned" if result["found"] else "Route Unreachable",
                },
            )

    dijk_res = st.session_state.get("dijkstra_result")
    display_matrix = st.session_state.get("dijkstra_working_matrix") or working_matrix

    if dijk_res is not None:
        if dijk_res["found"]:
            st.success(dijk_res["message"])
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Start Location", str(dijk_res["start"]))
            m2.metric("Nearest Healthy Destination", str(dijk_res["destination"]))
            m3.metric("Total Route Cost", f"{dijk_res['total_cost']:.2f}")
            m4.metric("Cells Traversed", dijk_res["cells_traversed"])

            fig = plot_zone_and_route_grid(
                zone_matrix=display_matrix,
                ndvi_grid=zone_res.get("ndvi_grid"),
                dijkstra_result=dijk_res,
                title="Dijkstra Shortest Route to Nearest Reachable Healthy Zone",
            )
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("View Shortest Path Coordinates & Algorithm Stats"):
                st.write(f"**Path ({dijk_res['steps_taken']} steps):** {dijk_res['path']}")
                st.write(f"**Nodes Finalized by Priority Queue:** {dijk_res['visited_count']}")
                st.write(
                    f"**Total Candidate Healthy Targets Considered:** {len(dijk_res['candidate_healthy_zones'])}"
                )
        else:
            st.error(f"[{dijk_res['status']}] {dijk_res['message']}")
            fig = plot_zone_and_route_grid(
                zone_matrix=display_matrix,
                ndvi_grid=zone_res.get("ndvi_grid"),
                start_cell=start_coord,
                title=f"Route Planning Status: {dijk_res['status']}",
            )
            st.plotly_chart(fig, use_container_width=True)
    else:
        fig = plot_zone_and_route_grid(
            zone_matrix=working_matrix,
            ndvi_grid=zone_res.get("ndvi_grid"),
            start_cell=start_coord,
            title="Preview Grid (Click 'Find Nearest Healthy Zone' to compute route)",
        )
        st.plotly_chart(fig, use_container_width=True)


render()

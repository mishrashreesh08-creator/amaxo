import math
import requests
import pandas as pd
import plotly.graph_objects as go
import folium
import streamlit as st
from streamlit_folium import st_folium

# Change only this one URL when you deploy the backend to Render later
API_BASE = "http://localhost:4000"

st.set_page_config(
    page_title="Team Rocket | AI Road Health Mapping",
    page_icon="🛣️",
    layout="wide",
)

st.title("🛣️ AI-Enabled Smart Pothole Detection & Road Health Mapping")
st.caption("Team Rocket • RNS Institute of Technology, Bengaluru")


def fetch_detections():
    res = requests.get(f"{API_BASE}/api/detections", timeout=10)
    res.raise_for_status()
    return res.json().get("detections", [])


def fetch_road_summary():
    res = requests.get(f"{API_BASE}/api/road-health-summary", timeout=10)
    res.raise_for_status()
    return res.json().get("roads", [])


# Sidebar Controls
with st.sidebar:
    st.header("Controls & Filters")
    if st.button("🔄 Refresh Live Data", use_container_width=True):
        st.rerun()

    severity_filter = st.multiselect(
        "Filter Severity",
        options=["HIGH", "MEDIUM", "LOW"],
        default=["HIGH", "MEDIUM", "LOW"],
    )
    status_filter = st.multiselect(
        "Filter Repair Status",
        options=["OPEN", "IN_PROGRESS", "FIXED"],
        default=["OPEN", "IN_PROGRESS", "FIXED"],
    )
    st.markdown("---")
    st.caption(f"Connected API: `{API_BASE}`")

# Load live data from Node.js + TypeScript Backend
try:
    detections = fetch_detections()
    road_summary = fetch_road_summary()
except Exception as e:
    st.error(f"Could not connect to backend at {API_BASE}. Make sure `npx tsx src/server.ts` is running.\n\nError: {e}")
    st.stop()

df = pd.DataFrame(detections)
if df.empty:
    st.info("No pothole detections logged yet. Run `detect_and_stream.py --demo` to populate data.")
    st.stop()

filtered_df = df[
    df["severity"].isin(severity_filter) & df["status"].isin(status_filter)
].copy()

# Top KPI Strip
open_count = int((df["status"] != "FIXED").sum())
high_count = int(((df["severity"] == "HIGH") & (df["status"] != "FIXED")).sum())
avg_pci = (
    round(sum(r["pci_score"] for r in road_summary) / len(road_summary), 1)
    if road_summary
    else 100.0
)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Logged Anomalies", len(df))
k2.metric("Active High-Severity", high_count)
k3.metric("Open / In-Progress Repairs", open_count)
k4.metric("Avg Road Health (PCI)", f"{avg_pci} / 100")

# 4 Core Modules from Synopsis
tab_map, tab_routing, tab_pci, tab_authority = st.tabs(
    [
        "🗺️ Live Road Health Map",
        "🚗 Vehicle-Specific Routing",
        "📈 Predictive Lifespan Tracker",
        "🏛️ Authority Portal",
    ]
)

# --- TAB 1: LIVE ROAD HEALTH MAP ---
with tab_map:
    st.subheader("Bengaluru Live Road Health Map")
    center_lat = float(filtered_df["lat"].mean()) if not filtered_df.empty else 12.904
    center_lng = float(filtered_df["lng"].mean()) if not filtered_df.empty else 77.520

    m = folium.Map(location=[center_lat, center_lng], zoom_start=15, tiles="OpenStreetMap")

    color_map = {"HIGH": "red", "MEDIUM": "orange", "LOW": "green"}

    for _, row in filtered_df.iterrows():
        pin_color = "blue" if row["status"] == "FIXED" else color_map.get(row["severity"], "gray")
        img_html = (
            f'<img src="{row["image_url"]}" width="220" style="border-radius:6px;margin-top:6px;" />'
            if pd.notna(row.get("image_url")) and row.get("image_url")
            else "<i>No snapshot attached</i>"
        )
        popup_html = f"""
        <div style="font-family:sans-serif;font-size:12px;width:235px;">
            <b>ID #{row['id']} — {row['road_name']}</b><br/>
            <b>Severity:</b> {row['severity']} | <b>Status:</b> {row['status']}<br/>
            <b>YOLO Conf:</b> {row.get('confidence', 'N/A')} | <b>MPU-6050:</b> {row.get('accel_z', 'N/A')}g<br/>
            <b>GPS:</b> {row['lat']:.5f}, {row['lng']:.5f}<br/>
            {img_html}
        </div>
        """
        folium.Marker(
            location=[row["lat"], row["lng"]],
            popup=folium.Popup(popup_html, max_width=260),
            tooltip=f"#{row['id']} | {row['severity']} ({row['road_name']})",
            icon=folium.Icon(color=pin_color, icon="exclamation-sign"),
        ).add_to(m)

    if not filtered_df.empty:
        m.fit_bounds(
            [[filtered_df["lat"].min(), filtered_df["lng"].min()],
             [filtered_df["lat"].max(), filtered_df["lng"].max()]],
            padding=(30, 30),
        )

    st_folium(m, width=None, height=520, returned_objects=[])
    st.caption("Pin colors: Red = HIGH severity • Orange = MEDIUM • Green = LOW • Blue = FIXED")

# --- TAB 2: VEHICLE-SPECIFIC ROUTING ---
with tab_routing:
    st.subheader("Ground-Clearance Aware Commuter Advisor")
    vehicle = st.selectbox(
        "Select Your Vehicle Type",
        [
            "Hatchback / Low-Clearance Sedan (~165 mm)",
            "Compact Crossover / CUV (~185 mm)",
            "SUV / High-Clearance Vehicle (~210 mm+)",
        ],
    )

    if not road_summary:
        st.info("No active road segments to evaluate.")
    else:
        for road in road_summary:
            pci = road["pci_score"]
            high = road["high"]

            if "Hatchback" in vehicle:
                if high >= 1 or pci < 65:
                    verdict, color = "⛔ REROUTE RECOMMENDED (Underbody Scrape Risk)", "error"
                elif pci < 80:
                    verdict, color = "⚠️ PROCEED WITH CAUTION (Slow Speed)", "warning"
                else:
                    verdict, color = "✅ SAFE FOR LOW-CLEARANCE VEHICLES", "success"
            elif "Crossover" in vehicle:
                if high >= 2 or pci < 50:
                    verdict, color = "⛔ REROUTE RECOMMENDED", "error"
                elif high >= 1 or pci < 70:
                    verdict, color = "⚠️ MODERATE DEFORMITIES — DRIVE CAREFULLY", "warning"
                else:
                    verdict, color = "✅ SAFE ROUTE", "success"
            else:
                if pci < 30:
                    verdict, color = "⚠️ SEVERE DEGRADATION — EXPECT ROUGH RIDE", "warning"
                else:
                    verdict, color = "✅ PASSABLE FOR HIGH-CLEARANCE SUV", "success"

            with st.container(border=True):
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.markdown(f"**{road['road_name']}**")
                    st.caption(
                        f"PCI: {pci}/100 ({road['condition']}) • High: {high} • Medium: {road['medium']} • Low: {road['low']}"
                    )
                with c2:
                    getattr(st, color)(verdict)

# --- TAB 3: PREDICTIVE LIFESPAN TRACKER ---
with tab_pci:
    st.subheader("Predictive Road Degradation & Rebuild Timeline")
    if not road_summary:
        st.info("No active road segments to model.")
    else:
        road_names = [r["road_name"] for r in road_summary]
        selected_road_name = st.selectbox("Select Road Segment", road_names)
        road_obj = next(r for r in road_summary if r["road_name"] == selected_road_name)

        current_pci = road_obj["pci_score"]
        # Monthly decay rate scales with active high/medium deformity density
        decay_rate = 0.015 + (road_obj["high"] * 0.012) + (road_obj["medium"] * 0.005)

        months = list(range(0, 37))
        projected_pci = [round(current_pci * math.exp(-decay_rate * m), 1) for m in months]

        # Find first month where PCI drops below 40 (Critical Rebuild Threshold)
        rebuild_month = next((m for m, p in zip(months, projected_pci) if p <= 40), None)

        m1, m2, m3 = st.columns(3)
        m1.metric("Current PCI Score", f"{current_pci} / 100")
        m2.metric("Road Condition", road_obj["condition"])
        m3.metric(
            "Est. Time to Rebuild (PCI ≤ 40)",
            "Immediate" if current_pci <= 40 else (f"{rebuild_month} months" if rebuild_month else "36+ months"),
        )

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=months,
                y=projected_pci,
                mode="lines+markers",
                name="Projected PCI",
                line=dict(color="#3186ff", width=3),
            )
        )
        fig.add_hline(
            y=40,
            line_dash="dash",
            line_color="#de2d29",
            annotation_text="Critical Rebuild Threshold (PCI = 40)",
        )
        fig.update_layout(
            xaxis_title="Months from Today",
            yaxis_title="Pavement Condition Index (PCI)",
            yaxis=dict(range=[0, 105]),
            height=400,
            margin=dict(l=20, r=20, t=30, b=20),
        )
        st.plotly_chart(fig, use_container_width=True)

# --- TAB 4: AUTHORITY PORTAL ---
with tab_authority:
    st.subheader("Civic Authority Repair Queue & Progress Tracker")

    severity_rank = {"HIGH": 1, "MEDIUM": 2, "LOW": 3}
    priority_df = df.copy()
    priority_df["rank"] = priority_df["severity"].map(severity_rank).fillna(4)
    priority_df = priority_df.sort_values(by=["rank", "accel_z"], ascending=[True, False])

    display_cols = ["id", "road_name", "severity", "status", "accel_z", "confidence", "lat", "lng"]
    st.dataframe(priority_df[display_cols], use_container_width=True, hide_index=True)

    st.markdown("#### Update Repair Progress")
    u1, u2, u3 = st.columns([1, 1, 1])
    with u1:
        target_id = st.selectbox("Detection ID", priority_df["id"].tolist())
    with u2:
        new_status = st.selectbox("New Status", ["OPEN", "IN_PROGRESS", "FIXED"])
    with u3:
        st.write("")
        st.write("")
        if st.button("Update Status", type="primary", use_container_width=True):
            patch_res = requests.patch(
                f"{API_BASE}/api/detections/{target_id}",
                json={"status": new_status},
                timeout=10,
            )
            if patch_res.status_code == 200:
                st.success(f"Updated Detection #{target_id} to {new_status}!")
                st.rerun()
            else:
                st.error(f"Update failed: {patch_res.text}")

    csv_data = priority_df[display_cols].to_csv(index=False).encode("utf-8")
    st.download_button(
        label="📥 Download Priority Repair Report (CSV)",
        data=csv_data,
        file_name="bengaluru_road_health_report.csv",
        mime="text/csv",
    )
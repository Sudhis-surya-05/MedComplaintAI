
import streamlit as st
import pandas as pd
import plotly.express as px

st.set_page_config(
    page_title="MedComplaint AI",
    page_icon="🏥",
    layout="wide"
)

# ---------- CATEGORY ENGINE ----------

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# Synthetic training examples for prototype only
training_texts = [
    "display screen not working",
    "screen flickering",
    "display blank",
    "monitor screen failure",
    "LCD not responding",
    "screen has lines",
    "display is dim",

    "flow rate inconsistent",
    "fluid flow is incorrect",
    "pump flow too high",
    "flow rate too low",
    "delivery rate fluctuation",
    "inaccurate fluid delivery",
    "flow sensor problem",

    "battery drains quickly",
    "battery not charging",
    "power failure",
    "device loses power",
    "battery life is short",
    "charging issue",
    "device power problem",

    "alarm not functioning",
    "warning sound missing",
    "buzzer not working",
    "alarm does not activate",
    "notification alert failure",
    "alarm volume too low",
    "safety alarm failure",

    "device overheating",
    "temperature is too high",
    "excessive heat during operation",
    "device becomes hot",
    "temperature sensor issue",
    "thermal problem",

    "device stopped during operation",
    "device shuts down unexpectedly",
    "system suddenly stopped",
    "unexpected device shutdown",
    "machine stopped working",
    "device restarts unexpectedly"
]

training_labels = (
    ["Display Issue"] * 7 +
    ["Flow Rate Issue"] * 7 +
    ["Battery / Power"] * 7 +
    ["Alarm Issue"] * 7 +
    ["Temperature Issue"] * 6 +
    ["Device Shutdown"] * 6
)

# Build and train the model
ml_model = Pipeline([
    ("tfidf", TfidfVectorizer(ngram_range=(1, 2))),
    ("classifier", LogisticRegression(max_iter=1000))
])

ml_model.fit(training_texts, training_labels)

def classify_complaint(text):
    prediction = ml_model.predict([str(text)])[0]
    probabilities = ml_model.predict_proba([str(text)])[0]
    confidence = max(probabilities)

    return prediction, confidence



# ---------- HEADER ----------
st.title("🏥 MedComplaint AI")
st.caption("Medical Device Complaint Analytics & Intelligence Platform")

# ---------- DATA LOADING ----------
uploaded_file = st.sidebar.file_uploader(
    "Upload complaint CSV",
    type=["csv"]
)

if uploaded_file:
    df = pd.read_csv(uploaded_file)
else:
    df = pd.read_csv("complaints.csv")

# Normalize data
df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
df["Complaint"] = df["Complaint"].fillna("").astype(str)
ml_results = df["Complaint"].apply(classify_complaint)

df["Category"] = [result[0] for result in ml_results]
df["AI Confidence"] = [result[1] for result in ml_results]

# ---------- SIDEBAR FILTERS ----------
st.sidebar.header("Complaint Filters")

products = ["All"] + sorted(df["Product"].dropna().unique().tolist())
severities = ["All"] + sorted(df["Severity"].dropna().unique().tolist())
statuses = ["All"] + sorted(df["Status"].dropna().unique().tolist())

selected_product = st.sidebar.selectbox("Product", products)
selected_severity = st.sidebar.selectbox("Severity", severities)
selected_status = st.sidebar.selectbox("Status", statuses)

filtered = df.copy()

if selected_product != "All":
    filtered = filtered[filtered["Product"] == selected_product]

if selected_severity != "All":
    filtered = filtered[filtered["Severity"] == selected_severity]

if selected_status != "All":
    filtered = filtered[filtered["Status"] == selected_status]

# ---------- KPI METRICS ----------
total = len(filtered)
open_count = len(filtered[filtered["Status"] == "Open"])
high_count = len(filtered[filtered["Severity"] == "High"])
closed_count = len(filtered[filtered["Status"] == "Closed"])

c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Complaints", total)
c2.metric("Open Complaints", open_count)
c3.metric("High Severity", high_count)
c4.metric("Closed Complaints", closed_count)

st.divider()

# ---------- TABS ----------
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Overview",
    "📋 Complaint Explorer",
    "🤖 Complaint Intelligence",
    "🛠️ CAPA Management"
])

# ---------- OVERVIEW TAB ----------
with tab1:

    st.subheader("Complaint Analytics")

    left, right = st.columns(2)

    with left:
        product_data = filtered["Product"].value_counts().reset_index()
        product_data.columns = ["Product", "Count"]

        fig = px.bar(
            product_data,
            x="Product",
            y="Count",
            color="Product",
            title="Complaints by Product"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right:
        severity_data = filtered["Severity"].value_counts().reset_index()
        severity_data.columns = ["Severity", "Count"]

        fig = px.pie(
            severity_data,
            names="Severity",
            values="Count",
            hole=0.45,
            title="Severity Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    left2, right2 = st.columns(2)

    with left2:
        dept_data = filtered["Department"].value_counts().reset_index()
        dept_data.columns = ["Department", "Count"]

        fig = px.bar(
            dept_data,
            x="Department",
            y="Count",
            color="Department",
            title="Complaints by Department"
        )
        st.plotly_chart(fig, use_container_width=True)

    with right2:
        category_data = filtered["Category"].value_counts().reset_index()
        category_data.columns = ["Category", "Count"]

        fig = px.bar(
            category_data,
            x="Count",
            y="Category",
            orientation="h",
            color="Category",
            title="Complaint Categories"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Complaint Trend")

    trend_data = filtered.dropna(subset=["Date"]).copy()

    if not trend_data.empty:
        trend_data["Month"] = trend_data["Date"].dt.to_period("M").astype(str)
        monthly = trend_data.groupby("Month").size().reset_index(name="Count")

        fig = px.line(
            monthly,
            x="Month",
            y="Count",
            markers=True,
            title="Monthly Complaint Trend"
        )
        st.plotly_chart(fig, use_container_width=True)

# ---------- COMPLAINT EXPLORER ----------
with tab2:

    st.subheader("Complaint Records")

    display_columns = [
        "Complaint_ID",
        "Date",
        "Product",
        "Department",
        "Complaint",
        "Category",
        "AI Confidence",
        "Severity",
        "Status"
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.caption("AI Confidence is a model score, not a verified probability of correctness.")

    st.download_button(
        label="Download Filtered Complaints",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="filtered_complaints.csv",
        mime="text/csv"
    )

# ---------- INTELLIGENCE TAB ----------
with tab3:

    st.subheader("Complaint Intelligence")

    st.info(
        "This version uses keyword-based classification. "
        "AI/ML model development will be added in the next phase."
    )

    # Category summary
    st.markdown("### Issue Summary")

    category_summary = (
        filtered.groupby("Category")
        .agg(
            Complaint_Count=("Complaint_ID", "count"),
            High_Severity=("Severity", lambda x: (x == "High").sum())
        )
        .reset_index()
        .sort_values("Complaint_Count", ascending=False)
    )

    st.dataframe(category_summary, use_container_width=True)

    # Repeat issue detection
    st.markdown("### 🔁 Repeated Issues")

    repeats = (
        filtered.groupby(["Product", "Category"])
        .size()
        .reset_index(name="Occurrences")
        .sort_values("Occurrences", ascending=False)
    )

    repeats = repeats[repeats["Occurrences"] > 1]

    if not repeats.empty:
        st.warning("Repeated complaint categories detected.")

        st.dataframe(repeats, use_container_width=True)
    else:
        st.success("No repeated categories found in the current filtered records.")

    # Rule-based recommendations
    st.markdown("### 💡 Investigation Suggestions")

    for _, row in repeats.iterrows():

        product = row["Product"]
        category = row["Category"]
        count = row["Occurrences"]

        st.markdown(f"**{product} — {category} ({count} occurrences)**")

        if category == "Display Issue":
            st.write(
                "Suggested checks: display connections, power supply, "
                "component quality, assembly process and environmental conditions."
            )

        elif category == "Flow Rate Issue":
            st.write(
                "Suggested checks: flow sensor calibration, tubing, "
                "pump mechanism, control parameters and verification testing."
            )

        elif category == "Battery / Power":
            st.write(
                "Suggested checks: battery quality, charging circuit, "
                "power consumption, battery aging and charging process."
            )

        elif category == "Alarm Issue":
            st.write(
                "Suggested checks: alarm settings, speaker/buzzer, "
                "sensor input, firmware and alarm verification tests."
            )

        elif category == "Temperature Issue":
            st.write(
                "Suggested checks: thermal components, ventilation, "
                "sensor accuracy, electrical loading and operating conditions."
            )

        elif category == "Device Shutdown":
            st.write(
                "Suggested checks: power interruption, firmware logs, "
                "electrical connections, component failures and system stability."
            )

        else:
            st.write(
                "Review complaint details, inspect affected components, "
                "compare similar incidents and document investigation findings."
            )

        st.divider()

        st.caption(
            "MedComplaint AI | Portfolio Prototype | AI suggestions require human review."
        )

    st.markdown("---")
    st.header("🔬 Root Cause Intelligence")

    root_cause_map = {
        "Display Issue": [
            "Loose or damaged display connection",
            "Display component defect",
            "Power supply instability",
            "Assembly or soldering issue"
        ],
        "Flow Rate Issue": [
            "Flow sensor calibration issue",
            "Pump mechanism malfunction",
            "Tubing obstruction or leakage",
            "Incorrect control parameters"
        ],
        "Battery / Power": [
            "Battery degradation",
            "Charging circuit failure",
            "Excessive power consumption",
            "Poor battery connection"
        ],
        "Alarm Issue": [
            "Alarm hardware failure",
            "Incorrect alarm configuration",
            "Firmware issue",
            "Sensor signal failure"
        ],
        "Temperature Issue": [
            "Thermal management issue",
            "Component overheating",
            "Temperature sensor malfunction",
            "Ventilation obstruction"
        ],
        "Device Shutdown": [
            "Power interruption",
            "Electrical connection failure",
            "Firmware instability",
            "Component failure"
        ],
        "Other": [
            "Review complaint details",
            "Inspect the affected device",
            "Check similar complaints",
            "Review manufacturing and service history"
        ]
    }

    for _, complaint_row in filtered.iterrows():
        with st.expander(
            f"{complaint_row['Complaint_ID']} | "
            f"{complaint_row['Product']} | "
            f"{complaint_row['Category']}"
        ):
            st.write("**Complaint:**", complaint_row["Complaint"])
            st.write("**Severity:**", complaint_row["Severity"])

            st.write("### Possible investigation directions")

            suggestions = root_cause_map.get(
                complaint_row["Category"], root_cause_map["Other"]
            )

            for suggestion in suggestions:
                st.write(f"• {suggestion}")

            st.warning(
                "These are investigation hypotheses only. "
                "They are not confirmed root causes."
            )


# =============== CAPA MANAGEMENT ===============

    with tab4:

        st.header("🛠️ Corrective & Preventive Action Management")

        capa_file = "capa.csv"

        try:
            capa_df = pd.read_csv(capa_file)
        except FileNotFoundError:
            capa_df = pd.DataFrame(columns=[
                "CAPA_ID",
                "Complaint_ID",
                "Product",
                "Issue",
                "Root_Cause_Hypothesis",
                "Action",
                "Owner",
                "Due_Date",
                "Status",
                "Effectiveness"
            ])

        st.subheader("Create New CAPA")

        with st.form("capa_creation_form"):

            complaint_options = df["Complaint_ID"].tolist()

            selected_complaint = st.selectbox(
                "Related Complaint",
                complaint_options
            )

            selected_row = df[
                df["Complaint_ID"] == selected_complaint
            ].iloc[0]

            product = selected_row["Product"]
            issue = selected_row["Complaint"]
            category = selected_row["Category"]

            st.write("**Product:**", product)
            st.write("**Issue Category:**", category)

            root_cause = st.text_area(
                "Root Cause Hypothesis / Investigation Finding"
            )

            action = st.text_area(
                "Corrective or Preventive Action"
            )

            owner = st.text_input("Action Owner")

            due_date = st.date_input("Target Due Date")

            status = st.selectbox(
                "CAPA Status",
                ["Open", "In Progress", "Completed", "Effectiveness Review"]
            )

            effectiveness = st.selectbox(
                "Effectiveness",
                ["Not Evaluated", "Effective", "Ineffective"]
            )

            submit_capa = st.form_submit_button("Save CAPA")

            if submit_capa:

                new_id = f"CAPA-{len(capa_df) + 1:03d}"

                new_capa = pd.DataFrame([{
                    "CAPA_ID": new_id,
                    "Complaint_ID": selected_complaint,
                    "Product": product,
                    "Issue": issue,
                    "Root_Cause_Hypothesis": root_cause,
                    "Action": action,
                    "Owner": owner,
                    "Due_Date": str(due_date),
                    "Status": status,
                    "Effectiveness": effectiveness
                }])

                capa_df = pd.concat(
                    [capa_df, new_capa],
                    ignore_index=True
                )

                capa_df.to_csv(capa_file, index=False)

                st.success(f"{new_id} saved successfully!")
                st.rerun()

        st.divider()

        st.subheader("CAPA Summary")

        if not capa_df.empty:

            capa_total = len(capa_df)
            capa_open = len(capa_df[capa_df["Status"] == "Open"])
            capa_progress = len(capa_df[capa_df["Status"] == "In Progress"])
            capa_completed = len(capa_df[capa_df["Status"] == "Completed"])

            m1, m2, m3, m4 = st.columns(4

    )

            m1.metric("Total CAPAs", capa_total)
            m2.metric("Open", capa_open)
            m3.metric("In Progress", capa_progress)
            m4.metric("Completed", capa_completed)

            st.subheader("CAPA Records")

            st.dataframe(
                capa_df,
                use_container_width=True,
                hide_index=True
            )

            st.download_button(
                "Download CAPA Report",
                capa_df.to_csv(index=False),
                file_name="CAPA_Report.csv",
                mime="text/csv"
            )

        else:
            st.info("No CAPA records created yet.")
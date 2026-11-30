import os
from datetime import date, timedelta

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Quality Control & Process Improvement Analytics", page_icon="🧪", layout="wide")

# -----------------------------
# Synthetic data generation
# -----------------------------
@st.cache_data(show_spinner=False)
def generate_data(n_rows=2000, seed=42, days=180):
    rng = np.random.default_rng(seed)
    end_date = pd.Timestamp.today().normalize()
    dates = pd.to_datetime(rng.integers(0, days, n_rows), unit="D", origin=end_date - pd.Timedelta(days=days-1))
    products = np.array(["Product A", "Product B", "Product C", "Product D"])
    machines = np.array(["M-01", "M-02", "M-03", "M-04", "M-05"])
    shifts = np.array(["Morning", "Evening", "Night"])
    operators = np.array([f"OP-{i:02d}" for i in range(1, 13)])
    batches = np.array([f"RM-{i:03d}" for i in range(1, 31)])

    product = rng.choice(products, n_rows, p=[.30, .26, .24, .20])
    machine = rng.choice(machines, n_rows, p=[.22, .22, .20, .18, .18])
    shift = rng.choice(shifts, n_rows, p=[.38, .34, .28])
    operator = rng.choice(operators, n_rows)
    batch = rng.choice(batches, n_rows)

    temperature = rng.normal(72, 5.5, n_rows)
    pressure = rng.normal(5.2, .55, n_rows)
    processing_time = rng.normal(8.5, 1.1, n_rows).clip(3.5, 16)
    production_qty = rng.integers(80, 401, n_rows)

    # A synthetic process with intentionally embedded patterns for teaching.
    p = np.full(n_rows, .025)
    p += np.where(machine == "M-03", .045, 0)
    p += np.where(shift == "Night", .018, 0)
    p += np.where(product == "Product D", .025, 0)
    p += np.where((temperature < 62) | (temperature > 82), .035, 0)
    p += np.where(pressure < 4.3, .025, 0)
    p += np.where(np.isin(batch, ["RM-004", "RM-017", "RM-026"]), .035, 0)
    p += np.where(np.isin(operator, ["OP-04", "OP-11"]), .012, 0)
    p = np.clip(p, .005, .30)
    defective = rng.binomial(production_qty, p)
    rework = rng.binomial(defective, .62)
    scrap = defective - rework
    complaints = rng.binomial(np.maximum(defective, 1), .035) + rng.binomial(1, .012, n_rows)

    defect_types = ["Dimensional Error", "Surface Defect", "Assembly Failure", "Material Defect", "Electrical Defect", "Other"]
    defect_probs = np.array([.25, .22, .18, .16, .12, .07])
    defect_type = rng.choice(defect_types, n_rows, p=defect_probs)
    defect_type = np.where(defective == 0, "No Defect", defect_type)

    df = pd.DataFrame({
        "Date": dates, "Product ID": [f"LOT-{i+1:05d}" for i in range(n_rows)],
        "Product": product, "Machine": machine, "Shift": shift, "Operator": operator,
        "Production Quantity": production_qty, "Defective Quantity": defective,
        "Defect Type": defect_type, "Temperature": temperature.round(2),
        "Pressure": pressure.round(3), "Processing Time": processing_time.round(2),
        "Raw Material Batch": batch, "Rework Quantity": rework,
        "Scrap Quantity": scrap, "Customer Complaints": complaints,
    })
    return df.sort_values("Date").reset_index(drop=True)



def enrich(df):
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    numeric_cols = ["Production Quantity", "Defective Quantity", "Rework Quantity", "Scrap Quantity", "Customer Complaints"]
    for col in numeric_cols:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).clip(lower=0)
    df["Defective Quantity"] = np.minimum(df["Defective Quantity"], df["Production Quantity"])
    df["Rework Quantity"] = np.minimum(df["Rework Quantity"], df["Defective Quantity"])
    df["Scrap Quantity"] = np.minimum(df["Scrap Quantity"], df["Defective Quantity"])
    df["Good Quantity"] = (df["Production Quantity"] - df["Defective Quantity"]).clip(lower=0)
    df["Defect Rate"] = np.where(df["Production Quantity"] > 0, df["Defective Quantity"] / df["Production Quantity"], 0)
    df["Yield"] = np.where(df["Production Quantity"] > 0, df["Good Quantity"] / df["Production Quantity"], 0)
    df["Scrap Rate"] = np.where(df["Production Quantity"] > 0, df["Scrap Quantity"] / df["Production Quantity"], 0)
    df["Rework Rate"] = np.where(df["Production Quantity"] > 0, df["Rework Quantity"] / df["Production Quantity"], 0)
    df["Defects per 1000"] = df["Defect Rate"] * 1000
    return df


def safe_rate(numerator, denominator):
    return float(numerator / denominator) if denominator else 0.0



def grouped_quality(df, category):
    out = df.groupby(category, dropna=False).agg(
        Production=("Production Quantity", "sum"), Defects=("Defective Quantity", "sum"),
        Scrap=("Scrap Quantity", "sum"), Rework=("Rework Quantity", "sum"),
        Complaints=("Customer Complaints", "sum"),
    ).reset_index()
    out["Defect Rate (%)"] = np.where(out["Production"] > 0, 100 * out["Defects"] / out["Production"], 0)
    out["Yield (%)"] = np.where(out["Production"] > 0, 100 * (out["Production"] - out["Defects"]) / out["Production"], 0)
    return out.sort_values("Defect Rate (%)", ascending=False)



def pareto_table(df, category):
    p = df.groupby(category)["Defective Quantity"].sum().sort_values(ascending=False).reset_index()
    p = p[p["Defective Quantity"] > 0]
    if not p.empty:
        p["Share (%)"] = 100 * p["Defective Quantity"] / p["Defective Quantity"].sum()
        p["Cumulative (%)"] = p["Share (%)"].cumsum()
    return p



def p_chart_data(df, frequency):
    # Variable-size subgroup p-chart; binomial approximation limits.
    work = df.copy()
    if frequency == "Daily":
        work["Subgroup"] = work["Date"].dt.floor("D")
    elif frequency == "Weekly":
        work["Subgroup"] = work["Date"].dt.to_period("W").dt.start_time
    else:
        work["Subgroup"] = work["Date"].dt.to_period("M").dt.start_time
    agg = work.groupby("Subgroup").agg(n=("Production Quantity", "sum"), d=("Defective Quantity", "sum")).reset_index().sort_values("Subgroup")
    agg = agg[agg["n"] > 0]
    if agg.empty:
        return agg, 0, 0, 0
    pbar = agg["d"].sum() / agg["n"].sum()
    sigma = np.sqrt(pbar * (1 - pbar) / agg["n"])
    agg["p"] = agg["d"] / agg["n"]
    agg["UCL"] = np.clip(pbar + 3 * sigma, 0, 1)
    agg["LCL"] = np.clip(pbar - 3 * sigma, 0, 1)
    return agg, pbar, float(agg["UCL"].max()), float(agg["LCL"].min())


def find_patterns(df):
    observations = []
    overall = safe_rate(df["Defective Quantity"].sum(), df["Production Quantity"].sum())
    for col in ["Machine", "Product", "Shift", "Operator", "Raw Material Batch"]:
        g = grouped_quality(df, col)
        if not g.empty:
            row = g.iloc[0]
            if row["Defect Rate (%)"] / 100 > overall * 1.35 and row["Production"] >= 200:
                observations.append(f"{col} **{row[col]}** has a defect rate of {row['Defect Rate (%)']:.2f}% versus overall {overall*100:.2f}% (at least 35% higher relative to baseline). Investigate before concluding causation.")
    if len(df) > 1:
        for metric, label in [("Temperature", "temperature"), ("Pressure", "pressure"), ("Processing Time", "processing time")]:
            if metric in df:
                corr = df[metric].corr(df["Defect Rate"])
                if pd.notna(corr) and abs(corr) >= .18:
                    direction = "positive" if corr > 0 else "negative"
                    observations.append(f"A {direction} association was observed between {label} and defect rate (correlation {corr:.2f}). This is exploratory and does not establish causality.")
    if not observations:
        observations.append("No high-risk segment crossed the simple screening threshold in the current filtered data. Explore smaller segments, trends and process variables; absence of a flag is not proof of process stability.")
    return observations



def make_genai_prompt(df, filters, patterns, pareto):
    total_prod = int(df["Production Quantity"].sum())
    total_def = int(df["Defective Quantity"].sum())
    defect_rate = safe_rate(total_def, total_prod) * 100
    n = len(df)
    pareto_text = pareto.head(10).to_string(index=False) if not pareto.empty else "No defect-type data available."
    prompt_intro = f"""You are a manufacturing quality improvement advisor. Analyze the following synthetic quality dataset summary. Clearly distinguish observed evidence from hypotheses. Do not claim statistical causality. Provide: (1) executive summary, (2) prioritized likely root-cause hypotheses, (3) corrective actions, (4) preventive actions, (5) validation plan with measurable KPIs, (6) a 30-60-90 day action plan, and (7) cautions/limitations. Keep recommendations practical for a plant manager.\n\nDataset rows: {n}\nFilters applied: {filters}\nProduction: {total_prod}\nDefective units: {total_def}\nDefect rate: {defect_rate:.2f}%\n\nPattern-screening findings:\n"""
    return prompt_intro + "\n- ".join(patterns) + "\n\nDefect Pareto summary:\n" + pareto_text


def ask_genai(prompt, model, api_key):
    try:
        from openai import OpenAI
        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model=model,
            temperature=0.35,
            messages=[
                {"role": "system", "content": "You are a rigorous quality engineering and continuous improvement advisor. Be evidence-aware, practical, and concise."},
                {"role": "user", "content": prompt},
            ],
        )
        return response.choices[0].message.content
    except Exception as exc:
        return f"GenAI request failed: {exc}. Check your API key, model name, network access and provider quota."



# -----------------------------
# Sidebar controls
# -----------------------------
st.title("🧪 Quality Control & Process Improvement Analytics")
st.markdown("### Manufacturing quality | Defect diagnosis | Statistical process control | Continuous improvement")
st.markdown("Use the dashboard to monitor quality outcomes, prioritize defect drivers, investigate process variation, and develop corrective and preventive action plans.")

with st.sidebar:
    st.header("⚙️ Analysis settings")
    data_source = st.radio("Dataset", ["Generate synthetic data", "Upload CSV"], horizontal=False)
    if data_source == "Generate synthetic data":
        rows = st.slider("Synthetic observations", 1000, 3000, 2000, 250)
        seed = st.number_input("Random seed", 0, 999999, 42)
        history_days = st.slider("Synthetic history (days)", 60, 365, 180, 30)
        base = generate_data(rows, seed, history_days)
    else:
        uploaded = st.file_uploader("Upload production quality CSV", type=["csv"])
        if uploaded is not None:
            try:
                base = pd.read_csv(uploaded)
            except Exception as e:
                st.error(f"Could not read CSV: {e}")
                st.stop()
        else:
            st.info("Upload a CSV to begin analysis.")
            st.stop()
    st.caption("Uploaded data must include Date, Product, Machine, Shift, Operator, Production Quantity and Defective Quantity. Other columns are optional for applicable analyses.")


required = ["Date", "Product", "Machine", "Shift", "Operator", "Production Quantity", "Defective Quantity"]
missing = [c for c in required if c not in base.columns]
if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.markdown("Required fields: " + ", ".join(required))
    st.stop()

# Add defaults for optional columns so the dashboard can operate with simpler uploaded datasets.
optional_defaults = {"Defect Type": "Unknown", "Temperature": np.nan, "Pressure": np.nan, "Processing Time": np.nan, "Raw Material Batch": "Unknown", "Rework Quantity": 0, "Scrap Quantity": 0, "Customer Complaints": 0, "Product ID": "Unknown"}
for col, default in optional_defaults.items():
    if col not in base.columns:
        base[col] = default
base = enrich(base)
base = base.dropna(subset=["Date"])
if base.empty:
    st.error("No usable rows remain after date validation.")
    st.stop()

with st.sidebar:
    st.subheader("📅 Period and segment filters")
    min_date, max_date = base["Date"].min().date(), base["Date"].max().date()
    selected_dates = st.date_input("Manufacturing date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(selected_dates, (tuple, list)) and len(selected_dates) == 2:
        start_date, end_date = selected_dates
    else:
        start_date = end_date = selected_dates
    products_filter = st.multiselect("Product", sorted(base["Product"].dropna().unique()), default=list(sorted(base["Product"].dropna().unique())))
    machines_filter = st.multiselect("Machine", sorted(base["Machine"].dropna().unique()), default=list(sorted(base["Machine"].dropna().unique())))
    shifts_filter = st.multiselect("Shift", sorted(base["Shift"].dropna().unique()), default=list(sorted(base["Shift"].dropna().unique())))
    operators_filter = st.multiselect("Operator", sorted(base["Operator"].dropna().unique()), default=list(sorted(base["Operator"].dropna().unique())))

filtered = base[(base["Date"].dt.date >= start_date) & (base["Date"].dt.date <= end_date)]
for col, values in [("Product", products_filter), ("Machine", machines_filter), ("Shift", shifts_filter), ("Operator", operators_filter)]:
    filtered = filtered[filtered[col].isin(values)]
if filtered.empty:
    st.warning("No records match the selected filters. Widen the date range or segment selections.")
    st.stop()


# -----------------------------
# KPIs
# -----------------------------
production = int(filtered["Production Quantity"].sum())
defects = int(filtered["Defective Quantity"].sum())
scrap = int(filtered["Scrap Quantity"].sum())
rework = int(filtered["Rework Quantity"].sum())
complaints = int(filtered["Customer Complaints"].sum())
defect_rate = safe_rate(defects, production)
yield_rate = 1 - defect_rate
scrap_rate = safe_rate(scrap, production)
rework_rate = safe_rate(rework, production)

st.subheader("📌 Quality KPI Overview")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Production", f"{production:,}")
k2.metric("Defective units", f"{defects:,}")
k3.metric("Defect rate", f"{defect_rate:.2%}")
k4.metric("Yield", f"{yield_rate:.2%}")
k5.metric("Scrap rate", f"{scrap_rate:.2%}")
k6.metric("Rework rate", f"{rework_rate:.2%}")
st.caption(f"Complaints: {complaints:,} | Defects per 1,000 units: {safe_rate(defects, production)*1000:,.1f} | Rows in view: {len(filtered):,}")

# Tabs keep the dashboard organized while retaining rich analysis.
tabs = st.tabs(["Executive Summary", "Quality Breakdown", "Pareto", "Control Chart", "Process Factors", "AI Quality Advisor", "Data & Downloads"])

with tabs[0]:
    st.markdown("#### Quality trend over time")
    trend = filtered.copy()
    trend["Month"] = trend["Date"].dt.to_period("M").dt.to_timestamp()
    monthly = trend.groupby("Month").agg(Production=("Production Quantity", "sum"), Defects=("Defective Quantity", "sum"), Scrap=("Scrap Quantity", "sum"), Rework=("Rework Quantity", "sum"), Complaints=("Customer Complaints", "sum")).reset_index()
    monthly["Defect Rate (%)"] = 100 * monthly["Defects"] / monthly["Production"].replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(12, 4.5))
    ax.plot(monthly["Month"], monthly["Defect Rate (%)"], marker="o", label="Defect rate")
    ax.set_ylabel("Defect rate (%)")
    ax.set_xlabel("Month")
    ax.grid(alpha=.25)
    ax.set_title("Monthly Defect Rate")
    ax.legend()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.dataframe(monthly.round(2), use_container_width=True, hide_index=True)
    st.markdown("#### Screening flags")
    findings = find_patterns(filtered)
    for item in findings:
        st.markdown(f"- {item}")
    st.info("These flags are screening signals for investigation—not proof of causation or a substitute for a formal quality-engineering study.")

with tabs[1]:
    st.markdown("#### Defect rate and yield by operational segment")
    segment_cols = ["Machine", "Product", "Shift", "Operator", "Defect Type"]
    selected_segment = st.selectbox("Choose a breakdown", segment_cols)
    segment_summary = grouped_quality(filtered, selected_segment)
    st.dataframe(segment_summary.round(3), use_container_width=True, hide_index=True)
    fig, ax = plt.subplots(figsize=(10, 5))
    display_df = segment_summary.sort_values("Defect Rate (%)", ascending=True)
    ax.barh(display_df[selected_segment].astype(str), display_df["Defect Rate (%)"])
    ax.set_xlabel("Defect rate (%)")
    ax.set_title(f"Defect Rate by {selected_segment}")
    ax.grid(axis="x", alpha=.25)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown("#### Scrap, rework and complaints by segment")
    other = filtered.groupby(selected_segment).agg(Scrap=("Scrap Quantity", "sum"), Rework=("Rework Quantity", "sum"), Complaints=("Customer Complaints", "sum")).reset_index()
    st.dataframe(other, use_container_width=True, hide_index=True)

with tabs[2]:
    st.markdown("#### Pareto analysis")
    pareto_category = st.selectbox("Pareto category", ["Defect Type", "Machine", "Product", "Shift", "Operator", "Raw Material Batch"])
    pareto = pareto_table(filtered, pareto_category)
    if pareto.empty:
        st.warning("No defects are present in the selected segment.")
    else:
        fig, ax = plt.subplots(figsize=(11, 5.5))
        ax.bar(pareto[pareto_category].astype(str), pareto["Defective Quantity"])
        ax.set_ylabel("Defective units")
        ax.set_title(f"Pareto of Defects by {pareto_category}")
        ax.tick_params(axis="x", rotation=35)
        ax2 = ax.twinx()
        ax2.plot(pareto[pareto_category].astype(str), pareto["Cumulative (%)"], marker="o")
        ax2.set_ylabel("Cumulative contribution (%)")
        ax2.set_ylim(0, 110)
        ax2.axhline(80, linestyle="--", linewidth=1)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.dataframe(pareto.round(2), use_container_width=True, hide_index=True)
        top = pareto.iloc[0]
        st.success(f"Largest contributor in this view: {top[pareto_category]} — {int(top['Defective Quantity']):,} defects ({top['Share (%)']:.1f}% of defects in this category breakdown).")

with tabs[3]:
    st.markdown("#### p-chart: defective proportion by subgroup")
    frequency = st.radio("Subgroup frequency", ["Daily", "Weekly", "Monthly"], horizontal=True, index=1)
    chart, pbar, _, _ = p_chart_data(filtered, frequency)
    if chart.empty:
        st.warning("Insufficient data to calculate a p-chart.")
    else:
        fig, ax = plt.subplots(figsize=(12, 5.5))
        x = np.arange(len(chart))
        ax.plot(x, chart["p"] * 100, marker="o", label="Observed subgroup defect proportion")
        ax.plot(x, chart["UCL"] * 100, linestyle="--", label="Upper control limit (3σ)")
        ax.plot(x, chart["LCL"] * 100, linestyle="--", label="Lower control limit (3σ)")
        ax.axhline(pbar * 100, linestyle="-.", label="Center line")
        out = (chart["p"] > chart["UCL"]) | (chart["p"] < chart["LCL"])
        if out.any():
            ax.scatter(x[out], chart.loc[out, "p"] * 100, s=90, marker="x", label="Outside limits")
        ax.set_xticks(x)
        ax.set_xticklabels(chart["Subgroup"].dt.strftime("%Y-%m-%d"), rotation=45, ha="right")
        ax.set_ylabel("Defective proportion (%)")
        ax.set_title(f"{frequency} p-chart — defect proportion")
        ax.grid(alpha=.2)
        ax.legend(loc="best")
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        st.write(f"Center line: **{pbar:.2%}** | Subgroups outside 3-sigma limits: **{int(out.sum())}**")
        st.dataframe(chart.assign(DefectRate=chart["p"]*100, UCL_percent=chart["UCL"]*100, LCL_percent=chart["LCL"]*100).round(3), use_container_width=True, hide_index=True)
        st.warning("Control limits are statistical signals based on the selected data. Review subgroup definitions, independence assumptions, and special-cause rules before operational use. This implementation flags points beyond 3-sigma limits; it does not implement every Western Electric/Nelson rule.")

with tabs[4]:
    st.markdown("#### Process-factor exploration")
    numeric_candidates = [c for c in ["Temperature", "Pressure", "Processing Time"] if c in filtered.columns and filtered[c].notna().any()]
    if numeric_candidates:
        factor = st.selectbox("Numeric process factor", numeric_candidates)
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.scatter(filtered[factor], filtered["Defect Rate"] * 100, alpha=.35)
        ax.set_xlabel(factor)
        ax.set_ylabel("Observation defect rate (%)")
        ax.set_title(f"{factor} vs Defect Rate")
        ax.grid(alpha=.2)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)
        corr = filtered[factor].corr(filtered["Defect Rate"])
        st.metric("Pearson correlation with defect rate", f"{corr:.3f}" if pd.notna(corr) else "Not available")
    st.markdown("#### Defect-rate heatmap: machine × shift")
    heat = filtered.pivot_table(index="Machine", columns="Shift", values="Defective Quantity", aggfunc="sum", fill_value=0)
    denom = filtered.pivot_table(index="Machine", columns="Shift", values="Production Quantity", aggfunc="sum", fill_value=0)
    heat_pct = np.divide(heat, denom, out=np.zeros_like(heat, dtype=float), where=denom != 0) * 100
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(heat_pct, aspect="auto")
    ax.set_xticks(range(len(heat_pct.columns)), heat_pct.columns)
    ax.set_yticks(range(len(heat_pct.index)), heat_pct.index)
    ax.set_title("Defect rate (%) by Machine and Shift")
    for i in range(heat_pct.shape[0]):
        for j in range(heat_pct.shape[1]):
            ax.text(j, i, f"{heat_pct.iloc[i, j]:.1f}%", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Defect rate (%)")
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.markdown("#### Data-driven screening findings")
    for item in find_patterns(filtered):
        st.markdown(f"- {item}")

with tabs[5]:
    st.markdown("#### GenAI-assisted quality diagnosis and action planning")
    st.write("The AI advisor uses the current filtered dataset summary and screening findings to propose hypotheses and improvement actions. It does not receive the full row-level dataset by default.")
    secret_key = os.getenv("OPENAI_API_KEY", "")
    try:
        secret_key = secret_key or st.secrets.get("OPENAI_API_KEY", "")
    except Exception:
        pass
    api_key = st.text_input("OpenAI API key (or set OPENAI_API_KEY in Streamlit Secrets)", type="password", value=secret_key)
    model = st.text_input("Model", value="gpt-4o-mini")
    patterns = find_patterns(filtered)
    pareto_ai = pareto_table(filtered, "Defect Type")
    filters_desc = f"Date {start_date} to {end_date}; Products={products_filter}; Machines={machines_filter}; Shifts={shifts_filter}; Operators={operators_filter}"
    prompt = make_genai_prompt(filtered, filters_desc, patterns, pareto_ai)
    with st.expander("Preview data summary sent to the AI"):
        st.code(prompt, language="text")
    if st.button("✨ Generate quality improvement report", type="primary", disabled=not api_key):
        with st.spinner("Analyzing quality patterns and preparing recommendations..."):
            report = ask_genai(prompt, model, api_key)
        st.session_state["quality_ai_report"] = report
    if not api_key:
        st.info("Add an OpenAI API key to enable the AI report. The rest of the analytics work without an API key.")
    if st.session_state.get("quality_ai_report"):
        st.markdown(st.session_state["quality_ai_report"])
        st.download_button("Download AI report as Markdown", st.session_state["quality_ai_report"], file_name="quality_improvement_report.md", mime="text/markdown")
    st.markdown("##### Suggested investigation structure (available without AI)")
    st.markdown("1. **Containment:** inspect affected lots and consider temporary inspection or segregation based on risk.\n2. **Verification:** confirm the signal using production denominators and consistent defect definitions.\n3. **Root cause:** investigate machine condition, settings, materials, operator training, shift handover and environmental conditions.\n4. **Corrective action:** address the verified cause and document ownership.\n5. **Preventive action:** update maintenance, standard work, controls and training.\n6. **Effectiveness:** monitor defect rate, scrap, rework and complaints over a defined period.")

with tabs[6]:
    st.markdown("#### Filtered production-quality dataset")
    st.dataframe(filtered, use_container_width=True, hide_index=True)
    st.download_button("Download filtered dataset CSV", filtered.to_csv(index=False), "quality_filtered_data.csv", "text/csv")
    summary = pd.DataFrame({"Metric": ["Production", "Defective units", "Defect rate", "Yield", "Scrap", "Scrap rate", "Rework", "Rework rate", "Customer complaints", "Rows"], "Value": [production, defects, f"{defect_rate:.4%}", f"{yield_rate:.4%}", scrap, f"{scrap_rate:.4%}", rework, f"{rework_rate:.4%}", complaints, len(filtered)]})
    st.markdown("#### KPI summary export")
    st.dataframe(summary, use_container_width=True, hide_index=True)
    st.download_button("Download KPI summary CSV", summary.to_csv(index=False), "quality_kpi_summary.csv", "text/csv")
    st.markdown("#### Dataset schema")
    st.markdown("**Required upload columns:** Date, Product, Machine, Shift, Operator, Production Quantity, Defective Quantity. Optional columns are handled with defaults: Product ID, Defect Type, Temperature, Pressure, Processing Time, Raw Material Batch, Rework Quantity, Scrap Quantity, Customer Complaints.")


st.divider()
st.caption("Quality Control & Process Improvement Analytics | Synthetic data or user-uploaded CSV | Exploratory analytics and statistical process monitoring")

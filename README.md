# Quality Control & Process Improvement Analytics

A Streamlit teaching application for manufacturing quality analytics, statistical process monitoring, exploratory root-cause investigation, and GenAI-assisted corrective/preventive action planning.

## Features

- Synthetic production data generator (1,000–3,000 records configurable; default 2,000) with reproducible random seed and configurable history length.
- Optional CSV upload and validation of required columns.
- KPI overview: production volume, defective units, defect rate, yield, scrap rate, rework rate, complaints, and defects per 1,000 units.
- Date and segment filters for product, machine, shift, and operator.
- Quality trends by month.
- Defect breakdowns by machine, product, shift, operator, and defect category.
- Pareto analysis of defects across defect type, machine, product, shift, operator, or material batch.
- p-chart for proportion defective, with subgroup-size-adjusted three-sigma limits.
- Exploratory process-factor plots and machine-by-shift heatmap.
- Rule-based pattern screening to surface elevated defect segments and process-factor associations.
- Optional OpenAI-powered report: executive summary, root-cause hypotheses, corrective actions, preventive actions, validation measures, and 30/60/90-day plan.
- CSV downloads for filtered production records, KPI summary, and generated AI report (Markdown).

## Run locally

1. Install Python 3.10+ (recommended).
2. Create/activate a virtual environment.
3. Install packages:

   ```bash
   pip install -r requirements.txt
   ```

4. Launch:

   ```bash
   streamlit run app.py
   ```

## Deploy to Streamlit Community Cloud

1. Create a GitHub repository and add `app.py`, `requirements.txt`, and `README.md` to its root.
2. In Streamlit Community Cloud, create an app from the repository.
3. Select `app.py` as the main file.
4. Deploy. Streamlit Cloud will install dependencies from `requirements.txt`.
5. If enabling the AI advisor, add your API key under **App settings → Secrets**:


   ```toml
   OPENAI_API_KEY = "your-api-key"
   ```

6. Reboot the app after changing Secrets or dependencies if needed.

**Security:** Never commit a real API key to GitHub or put it in the source code. Use Streamlit Secrets. The application also accepts a key entered into the AI Advisor tab for the current session.


## GenAI advisor

The AI Advisor is optional. All other dashboard analytics work without an API key. The report uses an OpenAI chat-completions request and the model field provided in the interface (default `gpt-4o-mini`). It sends an aggregate summary, pattern-screening text, and a defect-type Pareto table rather than sending all raw rows.


## Uploaded CSV requirements

### Required columns

| Column | Description | Example |
|---|---|---|
| `Date` | Manufacturing date | `2026-01-15` |
| `Product` | Product category | `Product A` |
| `Machine` | Machine identifier | `M-01` |
| `Shift` | Shift name | `Morning` |
| `Operator` | Operator identifier | `OP-03` |
| `Production Quantity` | Units produced for the observation | `250` |
| `Defective Quantity` | Defective units in that production observation | `8` |

### Optional columns

| Column | Description |
|---|---|
| `Product ID` | Production record/lot identifier |
| `Defect Type` | Defect category; use one category per record for the included Pareto view |
| `Temperature` | Process temperature numeric measurement |
| `Pressure` | Process pressure numeric measurement |
| `Processing Time` | Processing duration numeric measurement |
| `Raw Material Batch` | Material batch identifier |
| `Rework Quantity` | Reworked units within the observation |
| `Scrap Quantity` | Scrapped units within the observation |
| `Customer Complaints` | Complaint count associated with the observation |


CSV date values should be parseable by pandas. Quantities should be numeric and non-negative. Keep defective, rework, and scrap counts logically consistent with production. The app fills missing optional fields with defaults, but analyses using absent process measurements will be limited.


## Definitions and interpretation

- **Defect rate** = total defective units / total produced units.
- **Yield (in this app)** = (production − defective units) / production. This is a unit-based yield proxy; it is not necessarily first-pass yield if the dataset tracks inspection/rework stages differently.
- **Scrap rate** = scrap units / produced units.
- **Rework rate** = rework units / produced units.
- **Defects per 1,000 units** = defect rate × 1,000.
- **Pareto** aggregates defective quantities by the selected category and calculates category share and cumulative contribution.
- **p-chart** tracks the subgroup defective proportion. Its three-sigma limits vary with subgroup production size. The app marks points beyond limits; it does not implement all supplementary run rules.
- **Pattern screening** is exploratory. Segment rate comparisons and correlations may be confounded by mix, subgroup size, seasonality, or other variables. They are not proof of causality.

## Synthetic-data scenario design

The generator intentionally embeds modest quality-risk patterns in selected machines, shifts, products, process temperatures, pressure conditions, material batches, and operators. This makes the app suitable for classroom exploration and gives students opportunities to compare filters, charts, and AI-generated hypotheses. The synthetic associations are designed for demonstration and must not be interpreted as real-world process findings.


## Suggested classroom activity

1. Start with the default dataset and review the KPI cards.
2. Identify the trend periods where defect rate appears to increase.
3. Use Pareto analysis to find the largest defect contributors.
4. Compare machine, product, shift, and operator defect rates.
5. Review the p-chart and distinguish process stability from target performance.
6. Explore temperature, pressure, and processing time associations.
7. Generate the AI quality report and critique its hypotheses and actions.
8. Propose a CAPA plan, including owners, verification measures, and follow-up dates.
9. Change the random seed or dataset size and observe how the conclusions change.

## Limitations and responsible use

This application is a teaching and exploratory analytics tool—not a validated quality-management system, a replacement for statistical expertise, or an automated root-cause engine. Generated data may not represent actual manufacturing distributions. Control limits and simple screening thresholds are not a substitute for process knowledge, measurement-system analysis, appropriate subgroup design, and formal investigation. Validate recommendations against production records and engineering evidence before acting.

## License

Use, adapt, and extend this teaching application as appropriate for your course or organization. If distributing a modified version, document your changes and retain any relevant third-party package notices.

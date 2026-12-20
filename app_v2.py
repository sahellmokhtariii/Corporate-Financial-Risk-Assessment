"""Financial cash-flow forecasting dashboard.

Run from the notebook's project folder:
    python -m streamlit run app_v2.py
The existing artifacts/financial_risk_model.joblib and
data/processed/ml_dataset.csv are required. No training or threshold tuning
occurs in this dashboard.
"""
from pathlib import Path
from html import escape
import math

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
    confusion_matrix, precision_score, recall_score, f1_score, roc_auc_score)

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "artifacts/financial_risk_model.joblib"
DATA_PATH = BASE / "data/processed/ml_dataset.csv"
RESULTS_PATH = BASE / "artifacts/test_results.csv"
TARGET = "target_negative_cfo"

# Company names from the collected financial_reports metadata, matched by CIK.
COMPANY_NAMES = {2178: 'ADAMS RESOURCES & ENERGY, INC.', 11544: 'BERKLEY W R CORP', 15847: 'BUTLER NATIONAL CORP', 29002: 'DIODES INC /DEL/', 29534: 'DOLLAR GENERAL CORP', 29989: 'OMNICOM GROUP INC.', 33002: 'ENNIS, INC.', 33213: 'EQT Corp', 45012: 'HALLIBURTON CO', 65770: 'MICROVISION, INC.', 94344: 'STEWART INFORMATION SERVICES CORP', 95552: 'SUPERIOR INDUSTRIES INTERNATIONAL INC', 95574: 'SUPERIOR GROUP OF COMPANIES, INC.', 97476: 'TEXAS INSTRUMENTS INC', 310764: 'STRYKER CORP', 350737: 'OCEAN BIO CHEM INC', 350894: 'SEI INVESTMENTS CO', 706129: 'HORIZON BANCORP INC /IN/', 707388: 'STAR EQUITY HOLDINGS, INC.', 719733: 'KEY TRONIC CORP', 732417: 'HILLS BANCORPORATION', 736012: 'INTRUSION INC', 763563: 'CHEMUNG FINANCIAL CORP', 764764: 'CATERPILLAR FINANCIAL SERVICES CORP', 768408: 'CYANOTECH CORP', 793524: 'RESEARCH FRONTIERS INC', 810332: 'MESA AIR GROUP INC', 815556: 'FASTENAL CO', 832428: 'E.W. SCRIPPS Co', 834365: 'BIOLIFE SOLUTIONS INC', 866787: 'AUTOZONE INC', 880266: 'AGCO CORP /DE', 883569: 'Fossil Group, Inc.', 889348: 'CPI AEROSTRUCTURES INC', 890821: 'Enveric Biosciences, Inc.', 891293: 'CTI BIOPHARMA CORP', 894315: 'SITE Centers Corp.', 899460: 'MANNKIND CORP', 910073: 'NEW YORK COMMUNITY BANCORP, INC.', 914139: 'PARKERVISION INC', 919012: 'AMERICAN EAGLE OUTFITTERS INC', 922864: 'APARTMENT INVESTMENT & MANAGEMENT CO', 932781: 'FIRST COMMUNITY CORP /SC/', 933036: 'UPBOUND GROUP, INC.', 1017491: 'SEELOS THERAPEUTICS, INC.', 1017655: 'PAID INC', 1031029: 'Startek, Inc.', 1037646: 'METTLER TOLEDO INTERNATIONAL INC/', 1037868: 'AMETEK INC/', 1042046: 'AMERICAN FINANCIAL GROUP INC', 1053706: 'CRA INTERNATIONAL, INC.', 1062822: 'LEXICON PHARMACEUTICALS, INC.', 1081834: 'Kuber Resources Corp', 1084554: 'LIGHTBRIDGE Corp', 1085243: 'VirTra, Inc', 1104506: 'INSMED Inc', 1110803: 'ILLUMINA, INC.', 1121702: 'YIELD10 BIOSCIENCE, INC.', 1127475: 'Digital Brand Media & Marketing Group, Inc.', 1128361: 'HOPE BANCORP INC', 1136294: 'Williams Industrial Services Group Inc.', 1158114: 'APPLIED OPTOELECTRONICS, INC.', 1163302: 'UNITED STATES STEEL CORP', 1175680: 'CytoDyn Inc.', 1185348: 'PRA GROUP INC', 1210677: 'FIRST ADVANTAGE CORP', 1213037: 'Cardiff Oncology, Inc.', 1227025: 'NEOPHOTONICS CORP', 1227500: 'EQUITY BANCSHARES INC', 1262976: 'CIMPRESS plc', 1272830: 'VONAGE HOLDINGS CORP', 1284450: 'China Carbon Graphite Group, Inc.', 1289460: 'Texas Roadhouse, Inc.', 1300699: 'Athenex, Inc.', 1315257: 'Koppers Holdings Inc.', 1340122: 'Calumet Specialty Products Partners, L.P.', 1347242: 'LIPELLA PHARMACEUTICALS INC.', 1362004: 'ICF International, Inc.', 1372184: 'New You, Inc.', 1374881: 'Kingfish Holding Corp', 1376339: 'MIMEDX GROUP, INC.', 1377789: 'AVIAT NETWORKS, INC.', 1388430: 'CAI International, Inc.', 1391135: 'LFTD PARTNERS INC.', 1399249: 'Pzena Investment Management, Inc.', 1401395: 'Neptune Wellness Solutions Inc.', 1401521: 'AMERICAN COASTAL INSURANCE Corp', 1403431: 'Heritage-Crystal Clean, Inc.', 1407583: 'Bunker Hill Mining Corp.', 1412100: 'Maiden Holdings, Ltd.', 1419242: 'ATLANTIC POWER CORP', 1421517: 'Energy Recovery, Inc.', 1424657: 'Cuentas Inc.', 1426506: 'SMG Industries Inc.', 1435049: 'CHINOOK THERAPEUTICS, INC.', 1439264: 'Marvion Inc.', 1443089: 'WEARABLE HEALTH SOLUTIONS, INC.', 1443863: 'BioCorRx Inc.', 1448431: 'OptimizeRx Corp', 1451448: 'ESPORTS ENTERTAINMENT GROUP, INC.', 1451505: 'Transocean Ltd.', 1456189: 'Leatt Corp', 1463258: 'Renewable Energy Group, Inc.', 1467913: '808 RENEWABLE ENERGY CORP', 1471727: 'Better Choice Co Inc.', 1487918: 'OFS Capital Corp', 1490892: 'CoreSite Realty Corp', 1494904: 'Global Indemnity Group, LLC', 1498291: 'Daniels Corporate Advisory Company, Inc.', 1501570: 'Veritex Holdings, Inc.', 1501989: 'CytomX Therapeutics, Inc.', 1503274: 'Quanterix Corp', 1506251: 'Citius Pharmaceuticals, Inc.', 1507385: 'VEREIT, Inc.', 1508655: 'Sixth Street Specialty Lending, Inc.', 1509957: 'Can B Corp', 1512499: 'LINDBLAD EXPEDITIONS HOLDINGS, INC.', 1526113: 'Global Net Lease, Inc.', 1537917: 'TYME TECHNOLOGIES, INC.', 1539894: 'Atlas Financial Holdings, Inc.', 1541401: 'Empire State Realty Trust, Inc.', 1543652: 'Free Flow, Inc.', 1549346: 'Shutterstock, Inc.', 1552189: 'PANACEA LIFE SCIENCES HOLDINGS, INC.', 1555279: '908 Devices Inc.', 1568100: 'PagerDuty, Inc.', 1571949: 'Intercontinental Exchange, Inc.', 1580156: 'Houghton Mifflin Harcourt Co', 1590955: 'Paycom Software, Inc.', 1598014: 'IHS Markit Ltd.', 1603207: 'Notable Labs, Ltd.', 1603793: 'Norris Industries, Inc.', 1605810: 'Porter Holding International, Inc.', 1613780: 'DBV Technologies S.A.', 1621221: 'ARTELO BIOSCIENCES, INC.', 1621832: 'Aqua Metals, Inc.', 1623360: 'Mirage Energy Corp', 1631569: 'Community Healthcare Trust Inc', 1639825: 'PELOTON INTERACTIVE, INC.', 1645469: 'Monopar Therapeutics', 1647513: 'Noble Midstream Partners LP', 1648365: 'TINGO, INC.', 1651407: 'Checkpoint Therapeutics, Inc.', 1659352: 'Codiak BioSciences, Inc.', 1661039: 'TPT GLOBAL TECH, INC.', 1670196: 'Universal Gaming Corp', 1672572: 'Landbay Inc', 1672688: 'Absci Corp', 1680139: 'HealthLynked Corp', 1681682: 'ENDRA Life Sciences Inc.', 1682149: 'WISA TECHNOLOGIES, INC.', 1683252: 'TOKEN COMMUNITIES LTD.', 1689731: 'Southern States Bancshares, Inc.', 1693690: 'Veroni Brands Corp.', 1704720: 'Cannae Holdings, Inc.', 1707502: 'Solid Biosciences Inc.', 1708599: 'AgeX Therapeutics, Inc.', 1716697: 'First Choice Bancorp', 1718405: 'HYCROFT MINING HOLDING CORP', 1721484: 'Longeveron Inc.', 1723187: 'Leader Hill Corp', 1735438: 'MeiraGTx Holdings plc', 1735707: 'Garrett Motion Inc.', 1736035: 'Blackstone Secured Lending Fund', 1746466: 'Equillium, Inc.', 1758057: 'Luminar Technologies, Inc./DE', 1768267: 'Cerence Inc.', 1769267: 'First Seacoast Bancorp', 1773427: 'SpringWorks Therapeutics, Inc.', 1774675: 'Skillsoft Corp.', 1787412: 'WB Burgers Asia, Inc.', 1794783: 'SelectQuote, Inc.', 1795139: 'Green Thumb Industries Inc.', 1801169: 'Opendoor Technologies Inc.', 1802768: 'Royalty Pharma plc', 1814329: 'Astra Space, Inc.', 1816017: 'Spire Global, Inc.', 1816581: 'Ouster, Inc.', 1819253: 'biote Corp.', 1819615: 'Clever Leaves Holdings Inc.', 1823584: 'ALLIANCE ENTERTAINMENT HOLDING CORP', 1823857: 'Viveon Health Acquisition Corp.', 1828377: 'Fortitude Gold Corp', 1840502: 'Taboola.com Ltd.', 1844417: 'Estrella Immunopharma, Inc.', 1847355: 'Target Global Acquisition I Corp.', 1847590: 'Bowman Consulting Group Ltd.', 1847874: 'Mobile Infrastructure Corp', 1851048: 'Cyber App Solutions Corp.', 1856437: "Victoria's Secret & Co.", 1867072: 'Kyndryl Holdings, Inc.', 1868275: 'Constellation Energy Corp', 1868941: 'Fluence Energy, Inc.', 1869673: 'Berenson Acquisition Corp. I', 1872292: 'Rainmaker Worldwide Inc.', 1877322: 'ESAB Corp', 1885998: 'Roth CH Acquisition V Co.', 1889539: 'Corebridge Financial, Inc.', 1891101: 'BRC Inc.', 1897525: 'KB Global Holdings Ltd', 1911467: 'Circle Energy, Inc./NV'}

FEATURES_LABELS = {
    "total_assets": "Total assets", "roa": "Return on assets (ROA)",
    "roe_positive_equity": "Return on equity (ROE)",
    "liabilities_assets": "Liabilities / assets", "equity_assets": "Equity / assets",
    "cfo_assets": "Operating cash flow / assets", "cash_assets": "Cash / assets",
    "retained_earnings_assets": "Retained earnings / assets",
    "asset_turnover": "Asset turnover", "current_ratio": "Current ratio",
    "working_capital_assets": "Working capital / assets",
    "net_profit_margin": "Net profit margin",
    "current_cfo_negative": "Current negative cash flow flag",
}
PERCENT_FEATURES = {
    "roa", "roe_positive_equity", "liabilities_assets", "equity_assets",
    "cfo_assets", "cash_assets", "retained_earnings_assets",
    "working_capital_assets", "net_profit_margin",
}
GROUPS = {
    "Profitability": ["roa", "roe_positive_equity", "net_profit_margin", "retained_earnings_assets"],
    "Liquidity and debt": ["cfo_assets", "cash_assets", "current_ratio", "liabilities_assets", "equity_assets", "working_capital_assets"],
    "Size and efficiency": ["total_assets", "asset_turnover"],
}
HELP = {
    "total_assets": "Book value of assets, expressed in the dataset's reported currency.",
    "roa": "Net income relative to assets. Enter -30 for a return on assets of -30%.",
    "roe_positive_equity": "Return relative to positive equity; mark unavailable if it cannot be computed.",
    "net_profit_margin": "Net income divided by revenue.",
    "retained_earnings_assets": "Accumulated retained earnings relative to assets.",
    "cfo_assets": "Operating cash flow divided by assets. Enter -40 for a ratio of -40%.",
    "cash_assets": "Cash holdings relative to total assets.",
    "current_ratio": "Current assets divided by current liabilities; enter 1.5 for 1.5×.",
    "liabilities_assets": "Total liabilities relative to total assets.",
    "equity_assets": "Book equity relative to total assets.",
    "working_capital_assets": "Current assets less current liabilities, relative to total assets.",
    "asset_turnover": "Revenue relative to assets; enter 0.8 for 0.8×.",
}

def feature_label(feature):
    return FEATURES_LABELS.get(feature, feature.replace("_", " ").title())

def company_label(cik):
    return COMPANY_NAMES.get(int(cik), f"Company {int(cik):010d}")

def fmt_value(feature, value):
    if pd.isna(value):
        return "Unavailable"
    if feature in PERCENT_FEATURES:
        return f"{float(value):,.2%}"
    if feature in ("asset_turnover", "current_ratio"):
        return f"{float(value):,.2f}×"
    if feature == "total_assets":
        return f"{float(value):,.0f}"
    return str(value)

def load_saved_model(path, modified=None):
    # This file must be the trusted model exported by your own notebook.
    return joblib.load(path)

def load_dataset(path, modified=None):
    data = pd.read_csv(path)
    data["company_name"] = data["cik"].map(company_label)
    return data

def predict_scores(artifact, frame):
    inputs = frame.reindex(columns=artifact["features"]).replace([np.inf, -np.inf], np.nan)
    return np.asarray(artifact["pipeline"].predict_proba(inputs)[:, 1], dtype=float)

def predictions_for(artifact, frame):
    """Use exactly the thresholds and model exported by the notebook."""
    gb_score = predict_scores(artifact, frame)
    ratio_score = -frame["cfo_assets"].to_numpy(dtype=float)
    binary_score = frame["current_cfo_negative"].to_numpy(dtype=float)
    thresholds = artifact["thresholds"]
    return {
        "Gradient Boosting": (gb_score, (gb_score >= thresholds["Gradient Boosting"]).astype(int)),
        "CFO Ratio Baseline": (ratio_score, (ratio_score >= thresholds["CFO Ratio Baseline"]).astype(int)),
        "Binary Baseline": (binary_score, (binary_score >= thresholds.get("Binary Baseline", 0.5)).astype(int)),
    }

def heldout_metrics(artifact, data):
    test = data.loc[data["temporal_split"] == "test"].copy()
    outputs = predictions_for(artifact, test)
    truth = test[TARGET].astype(int).to_numpy()
    rows = []
    for name, (scores, labels) in outputs.items():
        rows.append({
            "Model": name, "Accuracy": accuracy_score(truth, labels),
            "Balanced Accuracy": balanced_accuracy_score(truth, labels),
            "Precision": precision_score(truth, labels, zero_division=0),
            "Recall": recall_score(truth, labels, zero_division=0),
            "F1-Score": f1_score(truth, labels, zero_division=0),
            "ROC-AUC": roc_auc_score(truth, scores),
        })
    test["model_score"] = outputs["Gradient Boosting"][0]
    test["forecast"] = outputs["Gradient Boosting"][1]
    return test, pd.DataFrame(rows), confusion_matrix(truth, test["forecast"], labels=[0, 1])

def forecast_text(flag):
    return "Negative cash flow forecast" if flag else "Non-negative cash flow forecast"

def sensitivity(artifact, row, reference):
    """One-feature-at-a-time comparison, not SHAP or a causal explanation."""
    row = row.reindex(columns=artifact["features"]).copy()
    original = float(predict_scores(artifact, row)[0])
    rows = []
    for feature in artifact["features"]:
        if feature == "current_cfo_negative" or feature not in reference:
            continue
        median = reference[feature]
        if not pd.notna(median):
            continue
        changed = row.copy()
        changed.loc[:, feature] = float(median)
        if feature == "cfo_assets":
            changed.loc[:, "current_cfo_negative"] = int(median < 0)
        delta = original - float(predict_scores(artifact, changed)[0])
        rows.append({"Financial indicator": feature_label(feature),
                     "Input": fmt_value(feature, row.iloc[0][feature]),
                     "Training median": fmt_value(feature, median),
                     "Difference (percentage points)": delta * 100})
    output = pd.DataFrame(rows)
    return output.reindex(output["Difference (percentage points)"].abs().sort_values(ascending=False).index) if not output.empty else output

CSS = """
<style>
:root {--navy:#132540; --ink:#142944; --muted:#60748a; --line:#dae3ee; --teal:#086f74}
[data-testid="stAppViewContainer"] {background:#f4f7fb}
[data-testid="stMain"] {background:#f4f7fb}
[data-testid="stHeader"] {background:rgba(244,247,251,.9)}
[data-testid="stSidebar"] {background:#132540}
[data-testid="stSidebar"] p,[data-testid="stSidebar"] span,[data-testid="stSidebar"] label {color:#eef5ff}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] strong {color:#fff}
[data-testid="stSidebar"] [data-testid="stRadio"] {padding-top:8px}
[data-testid="stSidebar"] [data-testid="stRadio"] label {padding:8px 0}
.block-container {max-width:1280px;padding-top:2.2rem;padding-bottom:2.5rem}
h1,h2,h3 {color:var(--ink);letter-spacing:-.025em}
[data-testid="stMetric"] {background:#fff;border:1px solid var(--line);border-radius:13px;padding:17px 19px;min-height:103px}
[data-testid="stMetricValue"] {font-weight:650;color:var(--ink)}
[data-testid="stMetricLabel"] p {color:var(--muted);font-size:.9rem}
[data-testid="stForm"] {background:#fff;border:1px solid var(--line);border-radius:15px;padding:18px}
[data-testid="stDataFrame"] {background:white;border-radius:10px}
[data-testid="stButton"] button,[data-testid="stFormSubmitButton"] button {border-radius:9px;font-weight:600}
.brand {font-size:23px;font-weight:750;color:#fff;letter-spacing:-.03em;padding:12px 0 0}
.brand-sub {font-size:12px;color:#aabed5;margin:2px 0 25px}
.forecast {border:1px solid;border-radius:15px;padding:23px;background:white;margin:5px 0 14px}
.forecast.bad {border-color:#f1cecc;background:#fff8f8;--accent:#b13b32}
.forecast.good {border-color:#b9e3d4;background:#f3fbf7;--accent:#157853}
.forecast-kicker {font-size:13px;text-transform:uppercase;letter-spacing:.07em;color:#60748a;font-weight:700}
.forecast h2 {margin:8px 0 3px;color:var(--accent);font-size:29px;line-height:1.15;}
.forecast p {font-size:15px;margin:6px 0 13px;color:#314761}
.score-line {margin-bottom:8px;font-size:15px;color:#314761}
.score-line b {color:#142944;font-size:25px;padding-right:8px}
.gauge {position:relative;background:#e6edf7;height:12px;border-radius:10px;margin:11px 0 4px;overflow:visible}
.gauge-fill {height:12px;border-radius:10px;background:var(--accent)}
.gauge-threshold {position:absolute;width:3px;height:20px;top:-4px;background:#142944;border-radius:2px}
.gauge-scale {display:flex;justify-content:space-between;font-size:12px;color:#60748a}
.method {background:white;border:1px solid var(--line);border-radius:11px;padding:15px 16px;min-height:120px}
.method .type {font-size:13px;color:#60748a;font-weight:650;margin-bottom:8px}
.method strong {display:block;font-size:17px;line-height:1.35;color:#142944}
.method small {color:#60748a;display:block;margin-top:8px}
.method .neg {color:#a6362e}.method .pos {color:#157853}
.section-note {color:#60748a;font-size:14px}
</style>
"""

def show_score_card(score, threshold, pred):
    color = "bad" if pred else "good"
    explanation = ("The model expects operating cash outflows to exceed operating cash inflows in the next reporting period."
                   if pred else "The model expects operating cash inflows to cover operating cash outflows in the next reporting period.")
    st.markdown(f"""
    <div class="forecast {color}">
      <div class="forecast-kicker">Gradient Boosting · next-period cash flow</div>
      <h2>{forecast_text(pred)}</h2>
      <p>{explanation}</p>
      <div class="score-line"><b>{score:.1%}</b> model score · decision threshold {threshold:.1%}</div>
      <div class="gauge"><div class="gauge-fill" style="width:{max(0,min(score*100,100)):.3f}%"></div>
      <div class="gauge-threshold" style="left:{max(0,min(threshold*100,100)):.3f}%"></div></div>
      <div class="gauge-scale"><span>0%</span><span>100%</span></div>
    </div>""", unsafe_allow_html=True)
    st.caption("A score at or above the threshold gives a negative cash-flow forecast. The score is not a calibrated probability. This is not a bankruptcy prediction.")
    if abs(score-threshold) <= .035:
        st.info("Near decision boundary (within 3.5 percentage points): a small change in the score could change this classification.")

def method_card(title, pred, detail):
    cls = "neg" if pred else "pos"
    return f'<div class="method"><div class="type">{escape(title)}</div><strong class="{cls}">{escape(forecast_text(pred))}</strong><small>{escape(detail)}</small></div>'

def show_assessment(artifact, row, reference, historical=None):
    if pd.isna(row.iloc[0]["cfo_assets"]):
        st.error("Enter operating cash flow / assets before forecasting.")
        return
    try:
        outputs = predictions_for(artifact, row)
    except Exception as exc:
        st.error(f"Cannot run the saved model: {exc}")
        return
    gb_score, gb_label = outputs["Gradient Boosting"]
    ratio_score, ratio_label = outputs["CFO Ratio Baseline"]
    binary_score, binary_label = outputs["Binary Baseline"]
    score = float(gb_score[0]); pred = int(gb_label[0])
    threshold = float(artifact["thresholds"]["Gradient Boosting"])
    st.subheader("Cash flow outlook")
    show_score_card(score, threshold, pred)
    if historical is not None:
        actual = int(historical[TARGET])
        if pred == actual:
            st.success(f"Historical outcome: {forecast_text(actual).replace('forecast','recorded')}. Forecast matched the recorded label.")
        else:
            st.warning(f"Historical outcome: {forecast_text(actual).replace('forecast','recorded')}. Forecast did not match the recorded label.")
        st.caption("The historical label is shown for comparison only; it is not an input to the model.")
    st.subheader("Independent baseline checks")
    left, right = st.columns(2)
    left.markdown(method_card("Current CFO sign", int(binary_label[0]), "Projects the current cash flow status forward."), unsafe_allow_html=True)
    right.markdown(method_card("Cash flow / assets", int(ratio_label[0]), f"Current CFO / assets: {float(row.iloc[0]['cfo_assets']):.1%}"), unsafe_allow_html=True)
    if len({pred, int(binary_label[0]), int(ratio_label[0])}) > 1:
        st.warning("The forecasting methods disagree. The result should be treated as uncertain rather than a consensus.")
    else:
        st.caption("All three forecasting methods agree for this report.")

    st.subheader("Financial indicators")
    cards = st.columns(4)
    for col, f in zip(cards, ["cfo_assets", "roa", "current_ratio", "liabilities_assets"]):
        col.metric(feature_label(f), fmt_value(f, row.iloc[0][f]))
    with st.expander("What moves the model score?"):
        st.caption("Each indicator is changed to the training-set median while other inputs stay fixed. A positive difference means the original input raises the score relative to that reference. These hypothetical substitutions can break relationships between financial ratios. This is a sensitivity check, not SHAP or a causal explanation.")
        effects = sensitivity(artifact, row, reference).head(6)
        effects["Difference (percentage points)"] = effects["Difference (percentage points)"].map(lambda x:f"{x:+.1f} pp")
        st.dataframe(effects, hide_index=True)
    with st.expander("All financial inputs"):
        st.dataframe(pd.DataFrame({"Indicator":[feature_label(f) for f in artifact["features"] if f != "current_cfo_negative"],
                                   "Value":[fmt_value(f,row.iloc[0][f]) for f in artifact["features"] if f != "current_cfo_negative"]}), hide_index=True)

def manual_inputs(artifact, reference, test):
    st.markdown("#### Enter company financial information")
    st.caption("Use percent values in percentage fields: -40 means -40% (internally -0.40). Missing indicators may be marked unavailable.")
    presets = ["Training median example", "Negative forecast example", "Non-negative forecast example"]
    preset = st.selectbox("Start with example values", presets, key="manual_preset")
    if preset == presets[0]:
        default = reference.copy()
    else:
        chosen = test.sort_values("model_score", ascending=(preset == presets[2])).iloc[0]
        default = chosen.reindex(artifact["features"])
        st.caption("Prefilled with a historical report selected for illustration of the forecast direction; edit any value.")
    inputs = {}
    with st.form("financial_inputs"):
        for group, group_features in GROUPS.items():
            st.markdown(f"##### {group}")
            cols = st.columns(3)
            for i, feature in enumerate(group_features):
                if feature not in artifact["features"]:
                    continue
                raw = default.get(feature, 0)
                unavailable_default = pd.isna(raw)
                if unavailable_default:
                    raw = reference.get(feature, 0)
                if pd.isna(raw) or not np.isfinite(raw):
                    raw = 0.0
                suffix = " (%)" if feature in PERCENT_FEATURES else (" (×)" if feature in ["asset_turnover", "current_ratio"] else "")
                display = float(raw)*100 if feature in PERCENT_FEATURES else float(raw)
                with cols[i%3]:
                    v = st.number_input(feature_label(feature)+suffix, value=display, format="%.4f", step=1.0 if feature in PERCENT_FEATURES else 0.1, help=HELP.get(feature), key=f"{preset}-{feature}")
                    unavailable = st.checkbox("Unavailable", value=unavailable_default, key=f"{preset}-{feature}-na") if feature not in {"total_assets","cfo_assets"} else False
                    inputs[feature] = np.nan if unavailable else (v/100 if feature in PERCENT_FEATURES else v)
        submitted = st.form_submit_button("Run cash flow assessment", type="primary")
    if submitted:
        if not np.isfinite(inputs.get("total_assets",np.nan)) or inputs["total_assets"] <= 0:
            st.error("Total assets must be a positive number.")
            st.session_state.pop("manual_forecast",None)
        elif not np.isfinite(inputs.get("cfo_assets",np.nan)):
            st.error("Operating cash flow / assets must be provided.")
            st.session_state.pop("manual_forecast",None)
        else:
            inputs["current_cfo_negative"] = int(inputs["cfo_assets"] < 0)
            st.session_state["manual_forecast"] = (preset, pd.DataFrame([inputs], columns=artifact["features"]))
    saved = st.session_state.get("manual_forecast")
    if saved is not None and saved[0] == preset:
        row = saved[1]
        st.caption("Results below are for the last submitted values. Run the assessment again after editing.")
        show_assessment(artifact, row, reference)
    else:
        st.info("Complete the inputs and select Run cash flow assessment.")

def historical_report(artifact, data, reference, test):
    modes = ["Choose company and filing", "Negative forecast example", "Non-negative forecast example"]
    mode = st.radio("Report selection", modes, index=1, horizontal=True)
    if mode == modes[0]:
        companies = sorted(data["cik"].unique(),key=lambda x: company_label(x).casefold())
        cik = st.selectbox("Company", companies, format_func=lambda x:f"{company_label(x)} · CIK {int(x):010d}", key="company_selector")
        reports = data[data["cik"]==cik].sort_values("filed",ascending=False)
        idx = st.selectbox("Financial report",reports.index.tolist(),format_func=lambda i:f"FY {int(reports.loc[i,'fiscal_year'])} · filed {reports.loc[i,'filed']} · {reports.loc[i,'temporal_split'].title()}",key=f"report_selector_{int(cik)}")
    else:
        negative = mode == modes[1]
        matches = test[(test["forecast"] == int(negative)) & (test[TARGET] == int(negative))]
        if matches.empty:
            matches = test[test["forecast"]==int(negative)]
        if matches.empty:
            st.warning("The loaded model did not produce this class on the test data.")
            return
        idx = matches.sort_values("model_score",ascending=not negative).index[0]
        st.caption("Illustrative held-out report selected to show this predicted class, not a measure of overall model performance.")
    record=data.loc[idx]
    st.markdown(f"### {escape(company_label(record['cik']))}")
    st.caption(f"Fiscal year {int(record['fiscal_year'])} | Filed {record['filed']} | {record['temporal_split'].title()} dataset")
    show_assessment(artifact, data.loc[[idx],artifact["features"]], reference, historical=record)

def overview(data, test):
    st.title("Portfolio overview")
    st.caption("Coverage of the historical financial dataset")
    cols=st.columns(4)
    cols[0].metric("Companies",f"{data['cik'].nunique():,}")
    cols[1].metric("Financial reports",f"{len(data):,}")
    cols[2].metric("Held-out reports",f"{len(test):,}")
    cols[3].metric("Negative cash-flow forecasts",f"{int(test['forecast'].sum()):,}")
    left,right=st.columns(2)
    with left:
        st.subheader("Financial reports by fiscal year")
        st.bar_chart(data.groupby("fiscal_year").size().rename("Reports"),color="#147d83")
    with right:
        st.subheader("Dataset composition")
        st.bar_chart(data["temporal_split"].value_counts().rename("Reports"),color="#647fa4")
    st.subheader("Choose an indicator")
    feature=st.selectbox("Financial indicator", [f for f in sorted(PERCENT_FEATURES) if f in data.columns]+["current_ratio","total_assets","asset_turnover"],format_func=feature_label)
    values=data[feature].replace([np.inf,-np.inf],np.nan)
    cols=st.columns(3)
    cols[0].metric("Median",fmt_value(feature,values.median()))
    cols[1].metric("Mean",fmt_value(feature,values.mean()))
    cols[2].metric("Missing",f"{values.isna().sum()} reports")
    annual=data.assign(value=values).groupby("fiscal_year")["value"].median()
    if feature in PERCENT_FEATURES: annual=annual*100
    st.line_chart(annual.rename("Annual median"+(" (%)" if feature in PERCENT_FEATURES else "")),color="#147d83")

def report_browser(data):
    st.title("Financial reports")
    search=st.text_input("Search by company name or CIK")
    years=sorted(data["fiscal_year"].unique())
    selected=st.multiselect("Fiscal years",years,default=years)
    mask=data["fiscal_year"].isin(selected)
    if search.strip():
        mask &= data["company_name"].str.contains(search,case=False,regex=False,na=False)|data["cik"].astype(str).str.contains(search,regex=False)
    subset=data.loc[mask,["company_name","cik","fiscal_year","filed","total_assets","cfo_assets","roa","current_ratio",TARGET]].copy()
    subset["Next-period outcome"]=subset[TARGET].map(lambda x:"Negative CFO" if x==1 else "Non-negative CFO")
    subset=subset.drop(columns=TARGET).rename(columns={"company_name":"Company","cik":"CIK","fiscal_year":"Fiscal year","filed":"Filed","total_assets":"Assets","cfo_assets":"CFO / assets","roa":"ROA","current_ratio":"Current ratio"})
    st.caption(f"{len(subset):,} matching financial reports")
    display=subset.copy()
    for col,fmt in {"Assets":"{:,.0f}","CFO / assets":"{:.2%}","ROA":"{:.2%}","Current ratio":"{:.2f}"}.items():
        display[col]=display[col].map(lambda x:fmt.format(x) if pd.notna(x) else "Unavailable")
    st.dataframe(display,hide_index=True)
    st.download_button("Download filtered reports",subset.to_csv(index=False),"filtered_financial_reports.csv","text/csv")

def model_validation(test, metrics, matrix, artifact):
    st.title("Model validation")
    st.caption("Predictions are recomputed from the frozen notebook model and its original threshold, using only the held-out test period.")
    gb=metrics.loc[metrics["Model"]=="Gradient Boosting"].iloc[0]
    cols=st.columns(4)
    cols[0].metric("Accuracy",f"{gb['Accuracy']:.2%}")
    cols[1].metric("ROC-AUC",f"{gb['ROC-AUC']:.2%}")
    cols[2].metric("Forecast negative",int(test["forecast"].sum()))
    cols[3].metric("Forecast non-negative",int((test["forecast"]==0).sum()))
    if test["forecast"].nunique()==2:
        st.success("Model check passed: both forecast classes are present in the test set.")
    else:
        st.warning("Only one forecast class is present. Verify the exported model or the input dataset.")
    st.subheader("Model and baseline comparison")
    display=metrics.copy()
    for col in display.columns.drop("Model"):
        display[col]=display[col].map(lambda x:f"{x:.2%}")
    st.dataframe(display,hide_index=True)
    st.bar_chart(metrics.set_index("Model")[["Accuracy","F1-Score","ROC-AUC"]])
    st.subheader("Gradient Boosting confusion matrix")
    st.dataframe(pd.DataFrame(matrix,index=["Actual non-negative","Actual negative"],columns=["Forecast non-negative","Forecast negative"]))
    st.caption(f"Correctly forecast {matrix[1,1]} of {matrix[1,:].sum()} observed negative outcomes. Threshold {float(artifact['thresholds']['Gradient Boosting']):.2%}.")
    if RESULTS_PATH.is_file():
        with st.expander("Original notebook evaluation (including SVM)"):
            saved=pd.read_csv(RESULTS_PATH)
            for col in saved.columns.drop("Model"):
                saved[col]=pd.to_numeric(saved[col],errors="coerce").map(lambda x:f"{x:.2%}")
            st.dataframe(saved,hide_index=True)
    st.info("The CFO ratio and binary baselines remain strong benchmarks. Small score differences do not establish statistically meaningful improvement.")

def main():
    global st
    import streamlit as st
    st.set_page_config(page_title="Cash Flow Intelligence",page_icon="📊",layout="wide")
    st.markdown(CSS,unsafe_allow_html=True)
    missing=[str(p.relative_to(BASE)) for p in (MODEL_PATH,DATA_PATH) if not p.is_file()]
    if missing:
        st.error("Project files not found.")
        st.code("\n".join(missing))
        st.info("Place app_v2.py beside the notebook's artifacts and data folders.")
        st.stop()
    try:
        artifact=st.cache_resource(load_saved_model)(str(MODEL_PATH),MODEL_PATH.stat().st_mtime)
        data=st.cache_data(load_dataset)(str(DATA_PATH),DATA_PATH.stat().st_mtime)
        required=set(artifact["features"])|{"cik","filed","fiscal_year","accession","temporal_split",TARGET}
        if not required.issubset(data.columns):
            raise ValueError(f"Dataset is missing: {sorted(required-set(data.columns))}")
        test,metrics,matrix=heldout_metrics(artifact,data)
        reference=data.loc[data.temporal_split=="train", artifact["features"]].median()
    except Exception as exc:
        st.error(f"Could not load and verify the saved forecasting model: {exc}")
        st.info("Run the dashboard in the same Python environment as your training notebook.")
        st.stop()
    st.sidebar.markdown('<div class="brand">Cash Flow Intelligence</div><div class="brand-sub">Corporate financial analytics</div>',unsafe_allow_html=True)
    page=st.sidebar.radio("Workspace",["Risk assessment","Portfolio overview","Financial reports","Model validation"],label_visibility="collapsed")
    st.sidebar.markdown("---")
    st.sidebar.caption(f"{len(data):,} reports · {data['cik'].nunique():,} companies")
    st.sidebar.caption("Forecast: next-period operating cash flow")
    if page=="Risk assessment":
        st.title("Company cash flow forecast")
        st.caption("Will operating cash flow be negative in the next financial reporting period?")
        mode=st.radio("Input source",["Historical company report","Manual inputs"],horizontal=True)
        if mode=="Historical company report":
            historical_report(artifact,data,reference,test)
        else:
            manual_inputs(artifact,reference,test)
    elif page=="Portfolio overview":
        overview(data,test)
    elif page=="Financial reports":
        report_browser(data)
    else:
        model_validation(test,metrics,matrix,artifact)

if __name__=="__main__":
    main()

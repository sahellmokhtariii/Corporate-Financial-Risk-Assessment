"""Build a reproducible SQLite database from original SEC financial reports.

Run next to collect_v2.py (Python 3.9+, no external libraries):
    python build_database.py
"""
import argparse
import csv
import datetime as dt
import json
import math
import sqlite3
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent
FIELDS = ("revenue", "net_income", "total_assets", "total_liabilities",
          "current_assets", "current_liabilities", "equity",
          "operating_cash_flow", "cash", "retained_earnings")

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE companies (
    cik TEXT PRIMARY KEY CHECK(length(cik) = 10),
    last_observed_name TEXT NOT NULL
);
CREATE TABLE financial_reports (
    accession TEXT PRIMARY KEY,
    cik TEXT NOT NULL REFERENCES companies(cik),
    reported_name TEXT NOT NULL,
    filed TEXT NOT NULL,
    period_end TEXT NOT NULL,
    fiscal_year INTEGER NOT NULL,
    source_url TEXT NOT NULL,
    revenue REAL,
    net_income REAL,
    total_assets REAL,
    total_liabilities REAL,
    current_assets REAL,
    current_liabilities REAL,
    equity REAL,
    operating_cash_flow REAL,
    cash REAL,
    retained_earnings REAL,
    UNIQUE(cik, period_end),
    CHECK(period_end <= filed)
);
CREATE INDEX idx_reports_cik_date ON financial_reports(cik, period_end);
CREATE INDEX idx_reports_filed ON financial_reports(filed);
CREATE TABLE reported_event_labels (
    accession TEXT PRIMARY KEY REFERENCES financial_reports(accession),
    target_8k_103 INTEGER CHECK(target_8k_103 IN (0,1)),
    event_filed TEXT,
    event_accession TEXT,
    status TEXT NOT NULL,
    horizon_end TEXT NOT NULL
);
CREATE TABLE cashflow_outcomes (
    base_accession TEXT PRIMARY KEY REFERENCES financial_reports(accession),
    next_accession TEXT NOT NULL REFERENCES financial_reports(accession),
    label_available_date TEXT NOT NULL,
    target_negative_cfo INTEGER NOT NULL CHECK(target_negative_cfo IN (0,1)),
    CHECK(base_accession <> next_accession)
);
CREATE INDEX idx_outcomes_known ON cashflow_outcomes(label_available_date);
CREATE VIEW financial_features AS
SELECT accession, cik, filed, period_end, fiscal_year,
       total_assets,
       CASE WHEN total_assets > 0 THEN net_income / total_assets END AS roa,
       CASE WHEN equity > 0 THEN net_income / equity END AS roe_positive_equity,
       CASE WHEN total_assets > 0 THEN total_liabilities / total_assets END AS liabilities_assets,
       CASE WHEN total_assets > 0 THEN equity / total_assets END AS equity_assets,
       CASE WHEN total_assets > 0 THEN operating_cash_flow / total_assets END AS cfo_assets,
       CASE WHEN total_assets > 0 THEN cash / total_assets END AS cash_assets,
       CASE WHEN total_assets > 0 THEN retained_earnings / total_assets END AS retained_earnings_assets,
       CASE WHEN total_assets > 0 THEN revenue / total_assets END AS asset_turnover,
       CASE WHEN current_liabilities > 0 THEN current_assets / current_liabilities END AS current_ratio,
       CASE WHEN total_assets > 0 THEN (current_assets-current_liabilities)/total_assets END AS working_capital_assets,
       CASE WHEN revenue > 0 THEN net_income/revenue END AS net_profit_margin,
       CASE WHEN operating_cash_flow IS NOT NULL THEN CAST(operating_cash_flow < 0 AS INTEGER) END AS current_cfo_negative
FROM financial_reports;
CREATE VIEW ml_dataset AS
SELECT f.*, o.label_available_date, o.target_negative_cfo
FROM financial_features f JOIN cashflow_outcomes o ON f.accession = o.base_accession;
"""


def parse_date(s):
    return dt.date.fromisoformat(s)


def amount(s):
    if s is None or s.strip() == "":
        return None
    value = float(s)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite financial value: {s}")
    return value


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    if any(None in row for row in rows):
        raise ValueError(f"Unexpected CSV columns in {path}")
    return rows


def make_outcomes(reports):
    """Consecutive original filings; use actual next-year cash flow, never a guess.

    Base predictors require reported current CFO and positive assets. The next
    fiscal period must finish 330–400 days later and its filing must be later.
    Rows without subsequent observed CFO are not labeled.
    """
    grouped = defaultdict(list)
    for r in reports:
        grouped[r["cik"]].append(r)
    for rows in grouped.values():
        rows.sort(key=lambda x: x["period_end"])
        for base, following in zip(rows, rows[1:]):
            gap = (parse_date(following["period_end"]) - parse_date(base["period_end"])).days
            if not 330 <= gap <= 400:
                continue
            if not (base["filed"] < following["period_end"] <= following["filed"]):
                continue
            if following["operating_cash_flow"] is None or base["operating_cash_flow"] is None:
                continue
            if base["total_assets"] is None or base["total_assets"] <= 0:
                continue
            yield (base["accession"], following["accession"], following["filed"],
                   int(following["operating_cash_flow"] < 0))


def build(reports_path, labels_path, db_path, export_path, cutoff):
    reports = read_csv(reports_path)
    labels = read_csv(labels_path)
    if not reports:
        raise ValueError("No financial reports.")
    for r in reports:
        r["cik"] = r["cik"].zfill(10)
        parse_date(r["filed"])
        parse_date(r["period_end"])
        for field in FIELDS:
            r[field] = amount(r[field])
    accessions = {r["accession"] for r in reports}
    if len(accessions) != len(reports):
        raise ValueError("Duplicate original accession numbers.")
    if {r["accession"] for r in labels} != accessions or len(labels) != len(reports):
        raise ValueError("Risk labels are not a one-to-one match to reports.")
    companies = {}
    for r in sorted(reports, key=lambda x: (x["filed"], x["accession"])):
        companies[r["cik"]] = r["name"]
    outcomes = list(make_outcomes(reports))
    db_path.parent.mkdir(parents=True, exist_ok=True)
    if db_path.exists():
        raise FileExistsError(f"Database already exists: {db_path}. Choose a new --output path.")
    with sqlite3.connect(str(db_path)) as db:
        db.executescript(SCHEMA)
        db.executemany("INSERT INTO companies VALUES (?,?)", companies.items())
        columns = ["accession", "cik", "reported_name", "filed", "period_end", "fiscal_year", "source_url", *FIELDS]
        sql = "INSERT INTO financial_reports (" + ",".join(columns) + ") VALUES (" + ",".join("?" for _ in columns) + ")"
        db.executemany(sql, [(r["accession"], r["cik"], r["name"], r["filed"], r["period_end"],
                              int(r["fiscal_year"]), r["source_url"], *[r[k] for k in FIELDS]) for r in reports])
        db.executemany("INSERT INTO reported_event_labels VALUES (?,?,?,?,?,?)",
                       [(r["accession"], int(r["target_8k_103"]) if r["target_8k_103"] else None,
                         r["event_filed"] or None, r["event_accession"] or None, r["status"], r["horizon_end"])
                        for r in labels])
        db.executemany("INSERT INTO cashflow_outcomes VALUES (?,?,?,?)", outcomes)
        if db.execute("PRAGMA integrity_check").fetchone()[0] != "ok":
            raise RuntimeError("SQLite integrity check failed.")
        if db.execute("PRAGMA foreign_key_check").fetchall():
            raise RuntimeError("Foreign key violations.")
        cursor = db.execute("""
            SELECT *, CASE WHEN label_available_date < ? THEN 'train'
                           WHEN filed >= ? THEN 'test' ELSE 'purged' END AS temporal_split
            FROM ml_dataset ORDER BY filed, accession
        """, (cutoff, cutoff))
        headers = [x[0] for x in cursor.description]
        dataset = cursor.fetchall()
        export_path.parent.mkdir(parents=True, exist_ok=True)
        with export_path.open("w", encoding="utf-8-sig", newline="") as file:
            writer = csv.writer(file); writer.writerow(headers); writer.writerows(dataset)
        splits = defaultdict(lambda: {"rows": 0, "positive": 0, "negative": 0})
        for r in dataset:
            split = r[headers.index("temporal_split")]
            target = r[headers.index("target_negative_cfo")]
            splits[split]["rows"] += 1
            splits[split]["positive" if target else "negative"] += 1
        summary = {"companies": len(companies), "reports": len(reports),
                   "reported_event_positive": sum(r["target_8k_103"] == "1" for r in labels),
                   "usable_cashflow_examples": len(outcomes),
                   "positive": sum(r[3] for r in outcomes),
                   "negative": sum(1-r[3] for r in outcomes),
                   "cutoff": cutoff, "splits": dict(splits),
                   "integrity_check": "ok"}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT/"data"/"processed"/"financial_reports.csv")
    parser.add_argument("--labels", type=Path, default=ROOT/"data"/"processed"/"risk_labels.csv")
    parser.add_argument("--output", type=Path, default=ROOT/"data"/"corporate_financial_risk.db")
    parser.add_argument("--export", type=Path, default=ROOT/"data"/"processed"/"ml_dataset.csv")
    parser.add_argument("--cutoff", default="2023-01-01")
    args = parser.parse_args()
    parse_date(args.cutoff)
    print(json.dumps(build(args.reports, args.labels, args.output, args.export, args.cutoff), indent=2))


if __name__ == "__main__":
    main()

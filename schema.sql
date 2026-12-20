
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

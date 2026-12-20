"""Phase 1: reproducible collection of SEC EDGAR financial facts.

Python 3.9+, standard library only. No contact details are stored.
"""
import argparse
import csv
import datetime as dt
import getpass
import hashlib
import http.client
import json
import math
import os
import random
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
OUT = ROOT / "data" / "processed"
API = "https://data.sec.gov"
INDEX = "https://www.sec.gov/Archives/edgar/full-index"
DAY = dt.timedelta(days=1)
SEED = 42

# Each item is (stock or annual flow, ordered alternative US-GAAP tags).
FEATURES = {
    "revenue": ("flow", ("RevenueFromContractWithCustomerExcludingAssessedTax",
                         "Revenues", "SalesRevenueNet")),
    "net_income": ("flow", ("NetIncomeLoss", "ProfitLoss")),
    "total_assets": ("stock", ("Assets",)),
    "total_liabilities": ("stock", ("Liabilities",)),
    "current_assets": ("stock", ("AssetsCurrent",)),
    "current_liabilities": ("stock", ("LiabilitiesCurrent",)),
    "equity": ("stock", ("StockholdersEquity", "StockholdersEquityIncludingPortionAttributableToNoncontrollingInterest")),
    "operating_cash_flow": ("flow", ("NetCashProvidedByUsedInOperatingActivities",)),
    "cash": ("stock", ("CashAndCashEquivalentsAtCarryingValue",)),
    "retained_earnings": ("stock", ("RetainedEarningsAccumulatedDeficit",)),
}


class SEC:
    def __init__(self, contact):
        if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", contact):
            raise ValueError("Provide a valid contact email for the SEC User-Agent.")
        self.headers = {"User-Agent": "Corporate Financial Risk Research " + contact,
                        "Accept-Encoding": "identity", "Accept": "*/*"}

    def get(self, url):
        name = hashlib.sha256(url.encode()).hexdigest()[:16] + "_" + url.rsplit("/", 1)[-1]
        path = RAW / name
        if path.exists():
            return path.read_bytes()
        RAW.mkdir(parents=True, exist_ok=True)
        # Conservative pace, with bounded retries for a dropped connection.
        for attempt in range(5):
            time.sleep(1.0)
            try:
                request = urllib.request.Request(url, headers=self.headers)
                with urllib.request.urlopen(request, timeout=45) as response:
                    data = response.read()
            except urllib.error.HTTPError as error:
                if error.code == 403:
                    raise RuntimeError("SEC returned 403; stop and review fair-access requirements.") from error
                if error.code == 429 and attempt == 4:
                    raise RuntimeError("SEC rate limit persists; stop and wait before resuming.") from error
                if error.code not in (429, 500, 502, 503, 504) or attempt == 4:
                    raise
                retry_after = error.headers.get("Retry-After", "")
                delay = max(15 * (attempt + 1), int(retry_after) if retry_after.isdigit() else 0)
                print(f"HTTP {error.code}; retrying in {delay}s ({attempt + 1}/4)", flush=True)
                time.sleep(delay)
                continue
            except (urllib.error.URLError, http.client.HTTPException, OSError) as error:
                if attempt == 4:
                    raise urllib.error.URLError(error) from error
                delay = 5 * (2 ** attempt)
                print(f"{type(error).__name__}; retrying in {delay}s ({attempt + 1}/4)", flush=True)
                time.sleep(delay)
                continue
            # Only completed response bodies become usable cache entries.
            temporary = path.with_suffix(path.suffix + ".part")
            temporary.write_bytes(data)
            temporary.replace(path)
            return data
        raise RuntimeError("Download failed")

    def json(self, url):
        return json.loads(self.get(url))


def parse_index(content):
    """Parse only original 10-Ks from historical EDGAR master indexes."""
    for line in content.splitlines():
        fields = line.strip().split("|")
        if len(fields) != 5 or not fields[0].isdigit() or fields[2] != "10-K":
            continue
        cik, name, form, filed, path = fields
        accession = path.rsplit("/", 1)[-1].removesuffix(".txt")
        if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
            continue
        yield {"cik": cik.zfill(10), "name": name, "accession": accession,
               "filed": filed, "source_url": "https://www.sec.gov/Archives/" + path}


def date(s):
    return dt.date.fromisoformat(s)


def rows_from_columns(columns):
    accessions = columns.get("accessionNumber", [])
    for i, acc in enumerate(accessions):
        row = {"accessionNumber": acc}
        for key in ("filingDate", "reportDate", "form", "items"):
            vals = columns.get(key, [])
            row[key] = vals[i] if i < len(vals) else ""
        if row["filingDate"]:
            yield row


def filing_history(sec, cik, start, end):
    doc = sec.json(f"{API}/submissions/CIK{cik}.json")
    filings = doc.get("filings", {})
    rows = list(rows_from_columns(filings.get("recent", {})))
    for entry in filings.get("files", []):
        if entry.get("filingTo", "") < start or entry.get("filingFrom", "") > end:
            continue
        archive = sec.json(f"{API}/submissions/{entry['name']}")
        rows.extend(rows_from_columns(archive))
    unique = {row["accessionNumber"]: row for row in rows}
    return doc, list(unique.values())


def select_fact(facts, tags, kind, accession, filed, report_end):
    """Use original filing accession only, never later restatements.

    Annual flows must span 330-400 days; stocks are point-in-time.
    Ambiguous values are left missing instead of guessed.
    """
    for tag in tags:
        entries = facts.get(tag, {}).get("units", {}).get("USD", [])
        values = set()
        for item in entries:
            if (item.get("accn") != accession or item.get("filed") != filed
                    or item.get("end") != report_end or item.get("form") != "10-K"):
                continue
            start = item.get("start")
            if kind == "flow":
                if not start or not 330 <= (date(report_end) - date(start)).days <= 400:
                    continue
            elif start:
                continue
            val = item.get("val")
            if isinstance(val, (int, float)) and math.isfinite(val):
                values.add(val)
        if len(values) == 1:
            return values.pop(), tag
        if len(values) > 1:
            return None, None
    return None, None


def classify_event(history, filed):
    """Label subsequent observed Item 1.03 filings, not verified legal bankruptcy.

    Censor rows with a recent prior event or without post-horizon follow-up.
    The label is a reported-event proxy; manual review is still required.
    """
    base = date(filed)
    horizon = base + 365 * DAY
    prior = base - 365 * DAY
    events = sorted((date(r["filingDate"]), r["accessionNumber"]) for r in history
                    if r["form"] == "8-K" and "1.03" in re.findall(r"\d+\.\d+", r["items"] or ""))
    if any(prior <= event <= base for event, _ in events):
        return None, "", "", "prior_item_103"
    future = [(event, acc) for event, acc in events if base < event <= horizon]
    if future:
        event, acc = future[0]
        return 1, event.isoformat(), acc, "observed_item_103"
    if horizon >= dt.date.today():
        return None, "", "", "incomplete_horizon"
    if not any(horizon <= date(r["filingDate"]) <= horizon + 365 * DAY
               and r["form"] in ("10-K", "10-Q", "8-K") for r in history):
        return None, "", "", "no_post_horizon_followup"
    return 0, "", "", "no_observed_item_103"


def save_csv(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def collect(sec, years, limit):
    candidate = {}
    for year in years:
        for quarter in range(1, 5):
            url = f"{INDEX}/{year}/QTR{quarter}/master.idx"
            print(f"Reading historical index {year} Q{quarter} ...", flush=True)
            body = sec.get(url).decode("latin-1")
            for record in parse_index(body):
                candidate.setdefault(record["cik"], {})[record["accession"]] = record
    ciks = sorted(candidate)
    random.Random(SEED).shuffle(ciks)
    ciks = ciks[:limit]
    print(f"Historical company universe: {len(candidate)}; selected: {len(ciks)}", flush=True)
    sample = [record for cik in ciks for record in candidate[cik].values()]
    save_csv(OUT / "sample_filings.csv", sample,
             ["cik", "name", "accession", "filed", "source_url"])
    companies, reports, facts_long, labels, failures = [], [], [], [], []
    def write_summary(processed, complete):
        summary = {"seed": SEED, "filing_years": years, "candidate_companies": len(candidate),
                   "sampled_companies": len(ciks), "companies_processed": processed,
                   "complete": complete, "companies_retrieved": len(companies),
                   "reports": len(reports), "known_positive": sum(r["target_8k_103"] == 1 for r in labels),
                   "known_negative": sum(r["target_8k_103"] == 0 for r in labels),
                   "censored": sum(r["target_8k_103"] is None for r in labels),
                   "company_failures": len(failures), "run_date": dt.date.today().isoformat(),
                   "missing_fields": {f: sum(r[f] is None for r in reports) for f in FEATURES}}
        (OUT / "collection_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary
    write_summary(0, False)
    for i, cik in enumerate(ciks, 1):
        print(f"[{i}/{len(ciks)}] CIK {cik}", flush=True)
        try:
            originals = sorted(candidate[cik].values(), key=lambda r: r["filed"])
            start = (date(originals[0]["filed"]) - 365 * DAY).isoformat()
            end = (date(originals[-1]["filed"]) + 730 * DAY).isoformat()
            meta, history = filing_history(sec, cik, start, end)
            by_acc = {r["accessionNumber"]: r for r in history}
            doc = sec.json(f"{API}/api/xbrl/companyfacts/CIK{cik}.json")
            gaap = doc.get("facts", {}).get("us-gaap", {})
            companies.append({"cik": cik, "name": meta.get("name", originals[0]["name"]),
                              "sic_current": meta.get("sic", "")})
            periods = set()
            for original in originals:
                acc, filed = original["accession"], original["filed"]
                period = by_acc.get(acc, {}).get("reportDate")
                if not period or period > filed or period in periods:
                    continue
                periods.add(period)
                values = {}
                for field, (kind, tags) in FEATURES.items():
                    val, tag = select_fact(gaap, tags, kind, acc, filed, period)
                    values[field] = val
                    if val is not None:
                        facts_long.append({"accession": acc, "field": field, "tag": tag,
                                           "value_usd": val, "period_end": period,
                                           "filed": filed, "cik": cik})
                reports.append({**original, "period_end": period,
                                "fiscal_year": date(period).year, **values})
                target, event_date, event_acc, status = classify_event(history, filed)
                labels.append({"accession": acc, "target_8k_103": target,
                               "event_filed": event_date, "event_accession": event_acc,
                               "status": status, "horizon_end": (date(filed) + 365 * DAY).isoformat()})
        except RuntimeError:
            # Stop on access restrictions rather than hammering the service.
            raise
        except (urllib.error.URLError, ValueError, KeyError) as error:
            failures.append({"cik": cik, "reason": type(error).__name__ + ": " + str(error)})
        if i % 10 == 0 or i == len(ciks):
            save_csv(OUT / "companies.csv", companies, ["cik", "name", "sic_current"])
            save_csv(OUT / "financial_reports.csv", reports,
                     ["cik", "name", "accession", "filed", "period_end", "fiscal_year", "source_url", *FEATURES])
            save_csv(OUT / "financial_facts.csv", facts_long,
                     ["accession", "cik", "field", "tag", "value_usd", "period_end", "filed"])
            save_csv(OUT / "risk_labels.csv", labels,
                     ["accession", "target_8k_103", "event_filed", "event_accession", "status", "horizon_end"])
            save_csv(OUT / "failures.csv", failures, ["cik", "reason"])
            write_summary(i, i == len(ciks))
    summary = write_summary(len(ciks), True)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe", action="store_true", help="Download and check one company's facts")
    parser.add_argument("--years", type=int, nargs="+", default=[2021, 2022, 2023])
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("--limit must be at least one.")
    contact = os.getenv("SEC_CONTACT") or getpass.getpass("SEC contact email (not saved): ")
    sec = SEC(contact)
    if args.probe:
        result = sec.json(f"{API}/api/xbrl/companyfacts/CIK0000320193.json")
        print("Connected:", result.get("entityName"), "| US-GAAP concepts:", len(result.get("facts", {}).get("us-gaap", {})))
    else:
        if max(args.years) >= dt.date.today().year - 1:
            parser.error("Use older complete filing years to allow a full outcome window.")
        collect(sec, sorted(set(args.years)), args.limit)


if __name__ == "__main__":
    main()

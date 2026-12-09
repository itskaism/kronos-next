"""E1: Apple's reported quarterly actuals, independent statement checks and two availability clocks."""

import argparse
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
from pathlib import Path
import re
import subprocess
from html.parser import HTMLParser
from urllib.parse import urljoin

QUARTERS = ("first", "second", "third", "fourth")
SNAPSHOT = (
    Path(__file__).resolve().parents[1] / "evidence/benchmarks/apple-earnings-e1.json"
)


class Visible(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts = []
        self.hidden = False
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style"):
            self.hidden = True
        if tag == "a":
            self.links.append(dict(attrs).get("href", ""))

    def handle_endtag(self, tag):
        if tag in ("script", "style"):
            self.hidden = False

    def handle_data(self, data):
        if not self.hidden:
            self.parts.append(data)


def extract_release(html):
    visible = Visible()
    visible.feed(html)
    text = " ".join(" ".join(visible.parts).split())
    body = re.search(
        r"Apple today announced financial results for its fiscal (\d{4}) (\w+) quarter ended ([A-Za-z]+ \d+, \d{4})\. The Company posted (.{10,400}?)“",
        text,
    )
    if not body:
        raise ValueError("missing quarterly announcement lead")
    lead = body[4]
    revenue = re.search(r"revenue(?: record)? of \$([\d.]+) billion", lead)
    eps = re.search(
        r"(?:quarterly (?:diluted earnings per share|earnings per diluted share) of|Diluted earnings per share was) \$(\d+\.\d{2})",
        lead,
    )
    if not revenue or not eps:
        raise ValueError("missing headline actual")
    dates = set(re.findall(r'"datePublished"\s*:\s*"(\d{4}-\d{2}-\d{2})Z"', html))
    if len(dates) != 1:
        raise ValueError("ambiguous date of publication")
    return (
        int(body[1]),
        QUARTERS.index(body[2]) + 1,
        datetime.strptime(body[3], "%B %d, %Y").date(),
        dates.pop(),
        Decimal(revenue[1]),
        Decimal(eps[1]),
        visible.links,
    )


def extract_statement(text, period):
    page = text.split("\f")[0]
    head = page.partition("Net sales:")[0]
    if not all(
        s in head
        for s in (
            "Apple Inc.",
            "CONSOLIDATED STATEMENTS OF OPERATIONS",
            "In millions",
            "Three Months Ended",
        )
    ):
        raise ValueError("statement issuer, frequency or units differ")
    header = head.partition("Three Months Ended")[2]
    col = re.search(r"(?m)^\s*([A-Za-z]+ \d+,)[^\n]*\n\s*(\d{4})", header)
    if not col or datetime.strptime(f"{col[1]} {col[2]}", "%B %d, %Y").date() != period:
        raise ValueError("statement current quarter differs from headline")
    sales = re.search(r"Total net sales\s*(?:\(1\))?\s*[$!]?\s*([\d,]+)", page)
    eps_block = page.partition("Earnings per share:")[2].partition("Shares used")[0]
    eps = re.search(r"\bDiluted\s+[$!]?\s*(\d+\.\d{2})\b", eps_block)
    if not sales or not eps:
        raise ValueError("missing GAAP sales or diluted EPS")
    return int(sales[1].replace(",", "")), Decimal(eps[1])


def extract(folder):
    meta = json.loads((folder / "source.json").read_text())
    html = (folder / "release.html").read_bytes()
    pdf = (folder / "statement.pdf").read_bytes()
    year, q, end, pub, headline, eps, links = extract_release(html.decode())
    if meta["statement_url"] not in {
        urljoin(meta["release_url"], link) for link in links
    }:
        raise ValueError("statement not linked by release")
    pdftext = subprocess.run(
        ["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True, check=True
    ).stdout.decode()
    sales, report_eps = extract_statement(pdftext, end)
    rounded = (Decimal(sales) / 1000).quantize(Decimal(".1"), rounding=ROUND_HALF_UP)
    if end >= date.fromisoformat(pub) or rounded != headline or eps != report_eps:
        raise ValueError(f"failed independent check: FY{year} Q{q}")
    return dict(
        **meta,
        entity="CIK0000320193",
        year=year,
        quarter=q,
        period_end=end.isoformat(),
        publication_date=pub,
        release_sha256=hashlib.sha256(html).hexdigest(),
        statement_sha256=hashlib.sha256(pdf).hexdigest(),
        revenue_usd_millions=sales,
        headline_usd_billions=str(headline),
        diluted_gaap_eps_usd=str(eps),
    )


def asof(records, at, *, clock):
    if clock not in ("observed", "release_plus_2d") or at.utcoffset() is None:
        raise ValueError("explicit clock and timezone required")
    result = {}
    first = set()
    for row in sorted(records, key=lambda r: datetime.fromisoformat(r["retrieved_at"])):
        key = (row["entity"], row["year"], row["quarter"])
        seen = datetime.fromisoformat(row["retrieved_at"])
        if seen.utcoffset() is None:
            raise ValueError("observation must have a timezone")
        release = datetime.fromisoformat(row["publication_date"]).replace(
            tzinfo=timezone.utc
        ) + timedelta(days=2)
        # Only the first captured version can enter the modeled historical arm. Later corrections enter when observed.
        available = release if clock == "release_plus_2d" and key not in first else seen
        first.add(key)
        if available <= at:
            result[key] = row
    return result


def evaluate(records):
    ordered = sorted(records, key=lambda r: (r["year"], r["quarter"]))
    if [(r["entity"], r["year"], r["quarter"]) for r in ordered] != [
        ("CIK0000320193", y, q) for y in range(2022, 2026) for q in range(1, 5)
    ]:
        raise ValueError("expected all 16 distinct quarterly releases")
    rows = []
    for i in range(8, 16):
        target = ordered[i]
        last = ordered[i - 1]
        at = datetime.fromisoformat(last["publication_date"]).replace(
            tzinfo=timezone.utc
        ) + timedelta(days=2)
        if at.date() >= date.fromisoformat(target["publication_date"]):
            raise ValueError("forecast origin is not before target release")

        def key(r):
            return r["entity"], r["year"], r["quarter"]

        required = [key(ordered[j]) for j in (i - 4, i - 1, i - 5)]
        obs = asof(records, at, clock="observed")
        modeled = asof(records, at, clock="release_plus_2d")
        seasonal, latest, previous = [modeled[k] for k in required]
        base = float(seasonal["diluted_gaap_eps_usd"])
        rows.append(
            dict(
                target=target["period_end"],
                origin=at.isoformat(),
                observed_inputs=all(k in obs for k in required),
                seasonal=base,
                scaled=base
                * latest["revenue_usd_millions"]
                / previous["revenue_usd_millions"],
                actual=float(target["diluted_gaap_eps_usd"]),
            )
        )
    return {
        "protocol": "E1-20263685",
        "labels": len(rows),
        "observed_complete": sum(r["observed_inputs"] for r in rows),
        "modeled_mae_usd_per_share": {
            k: sum(abs(r[k] - r["actual"]) for r in rows) / len(rows)
            for k in ("seasonal", "scaled")
        },
        "rows": rows,
    }


def capture(folder):
    """Fetch the registered URL pairs, refuse replacement or drift, retain retrieval times."""
    from urllib.request import urlopen

    folder.mkdir(parents=True, exist_ok=False)
    for row in json.loads(SNAPSHOT.read_text())["records"]:
        dest = folder / f"{row['year']}q{row['quarter']}"
        dest.mkdir()
        for kind, filename in [
            ("release", "release.html"),
            ("statement", "statement.pdf"),
        ]:
            url = row[kind + "_url"]
            with urlopen(url, timeout=30) as response:
                body = response.read()
            if hashlib.sha256(body).hexdigest() != row[kind + "_sha256"]:
                raise ValueError(
                    f"{url}: archived version changed; refusing substitution"
                )
            (dest / filename).write_bytes(body)
        (dest / "source.json").write_text(
            json.dumps(
                {
                    "release_url": row["release_url"],
                    "statement_url": row["statement_url"],
                    "retrieved_at": datetime.now(timezone.utc).isoformat(),
                }
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--rebuild",
        type=Path,
        help="16 YYYYqN directories with release.html, statement.pdf and source.json",
    )
    mode.add_argument(
        "--capture",
        type=Path,
        help="capture the pinned primary sources in a new directory, then rebuild (requires pdftotext)",
    )
    args = parser.parse_args()
    if args.capture:
        capture(args.capture)
        args.rebuild = args.capture
    if args.rebuild:
        data = {
            "protocol": "E1-20263685",
            "extractor_version": 1,
            "rights": "Issuer-owned texts and statements not redistributed. Numeric facts and source references only.",
            "records": [
                extract(args.rebuild / f"{y}q{q}")
                for y in range(2022, 2026)
                for q in range(1, 5)
            ],
        }
    else:
        data = evaluate(json.loads(SNAPSHOT.read_text())["records"])
    print(json.dumps(data, indent=2, allow_nan=False))

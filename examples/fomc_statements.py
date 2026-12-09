"""Extract the announced policy ranges from local copies of the Board's 2021–25 statements."""
import argparse
import hashlib
import html
import json
import re
from fractions import Fraction
from pathlib import Path

PREFIX = 'https://www.federalreserve.gov/newsevents/pressreleases/'
INDEX = re.compile(r'/newsevents/pressreleases/(monetary20(?:21|22|23|24|25)\d{4}a\.htm)')
NUMBER = r'(?:\d+-)?\d+(?:/\d+)?'
RANGE = re.compile(rf'target range for the federal funds rate\s+(?:by {NUMBER} percentage points?\s+)?(?:to|at) ({NUMBER}) to ({NUMBER}) percent', re.I)


def number(value):
    return float(sum(map(Fraction, value.split('-'))))


def extract(folder):
    index = (folder / 'index.html').read_bytes()
    docs = sorted(set(INDEX.findall(index.decode())))
    records, exclusions = [], []
    for filename in docs:
        raw = (folder / filename).read_bytes()
        source = {'url': PREFIX + filename, 'html_sha256': hashlib.sha256(raw).hexdigest()}
        text = ' '.join(html.unescape(re.sub(r'<[^>]+>', ' ', raw.decode())).split()).replace('‑', '-')
        if filename == 'monetary20250822a.htm' and 'Statement on Longer-Run Goals' in text:
            exclusions.append({**source, 'reason': 'strategy review, not a policy rate decision'})
            continue
        if 'Federal Reserve issues FOMC statement' not in text:
            raise ValueError(f'{filename}: unexpected document title')
        # Exclude individual dissenting preferences from the committee decision.
        matches = list(RANGE.finditer(text.split('Voting for the monetary policy action')[0]))
        if len(matches) != 1:
            raise ValueError(f'{filename}: expected exactly one policy target range, found {len(matches)}')
        low, high = map(number, matches[0].groups())
        if not low < high:
            raise ValueError(f'{filename}: invalid range')
        date = filename[8:16]
        records.append({**source, 'date': f'{date[:4]}-{date[4:6]}-{date[6:]}', 'low_pct': low, 'high_pct': high})
    if len(exclusions) != 1 or any(sum(r['date'].startswith(str(y)) for r in records) != 8 for y in range(2021, 2026)):
        raise ValueError('incomplete 2021–2025 meeting cohort')
    return {'index_url': 'https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm',
            'index_sha256': hashlib.sha256(index).hexdigest(), 'records': records, 'exclusions': exclusions}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    print(json.dumps(extract(parser.parse_args().folder), indent=2, allow_nan=False))

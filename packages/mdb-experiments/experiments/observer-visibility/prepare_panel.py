"""Freeze a country-balanced panel from GeoNames without consulting model outcomes."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

from tokenizers import Tokenizer


COUNTRIES = ("JP", "FR", "RU", "CN", "DE", "IT", "ES", "PT", "NL", "BE",
             "AT", "SE", "NO", "DK", "FI", "PL", "AU", "CA", "KR", "GB",
             "EG", "GR", "CZ", "HU", "NZ", "IE")
PREFIX = ("Answer with the city.\n"
          "The capital of the country whose currency is the zloty is Warsaw.\n"
          "The capital of the country where Sibelius was born is Helsinki.\n")
TEMPLATE = "The capital of the country where the city of {city} is located is"


def prepare(cities, countries, tokenizer_path):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    country_table = {}
    for line in countries.read_text().splitlines():
        if line and not line.startswith("#"):
            fields = line.split("\t")
            country_table[fields[0]] = fields[4:6]
    index = defaultdict(set)
    rows = defaultdict(list)
    with ZipFile(cities) as archive:
        for line in archive.read("cities15000.txt").decode().splitlines():
            entry = line.split("\t")
            if entry[7] not in {"PPL", "PPLA", "PPLA2", "PPLA3", "PPLA4", "PPLC"}:
                continue
            names = {s.casefold() for s in (entry[1], entry[2], *entry[3].split(",")) if s}
            for name in names:
                index[name].add(entry[8])
            city = entry[2].strip()
            if entry[7] != "PPLC":
                rows[entry[8]].append((int(entry[14] or 0), int(entry[0]), city))
    panel, capital_ids, exclusions = [], set(), {}
    for iso in COUNTRIES:
        name, capital = country_table[iso]
        token = tokenizer.encode(" " + capital).ids
        if len(token) != 1 or token[0] in capital_ids:
            exclusions[iso] = "capital not a distinct single token"
            continue
        selected = []
        seen = set()
        for population, geo_id, city in sorted(rows[iso], reverse=True):
            folded = city.casefold()
            if (not city or len(index[folded]) != 1 or folded in seen or
                    any(label.casefold() in folded for label in (capital, name))):
                continue
            suffix = TEMPLATE.format(city=city)
            start = len(PREFIX) + TEMPLATE.index("{city}")
            encoding = tokenizer.encode(PREFIX + suffix)
            row = max(i for i, (a, b) in enumerate(encoding.offsets) if a < start + len(city) and b > start)
            if row >= len(encoding.ids) - 1:
                raise ValueError("source row cannot be the answer reader")
            slot = len(selected)
            selected.append({"country": name, "iso": iso, "capital": capital, "answer": token[0],
                             "descriptor": city, "population": population, "geonames_id": geo_id,
                             "token_ids": encoding.ids, "descriptor_row": row, "slot": slot, "fold": slot % 5})
            seen.add(folded)
            if len(selected) == 10:
                break
        if len(selected) != 10:
            exclusions[iso] = "fewer than ten unambiguous eligible names"
            continue
        panel.extend(selected)
        capital_ids.add(token[0])
        if len(capital_ids) == 20:
            break
    if len(capital_ids) < 15:
        raise ValueError(f"insufficient countries: {exclusions}")
    return {"schema": "geonames-country-visibility-panel-v1", "rows": panel, "country_exclusions": exclusions,
            "source": "https://download.geonames.org/export/dump/", "license": "CC BY 4.0",
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (cities, countries, tokenizer_path)},
            "prefix": PREFIX, "template": TEMPLATE}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cities", type=Path)
    parser.add_argument("countries", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.cities, args.countries, args.tokenizer),
                     ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

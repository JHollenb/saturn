"""Build new fixed country consumers and city-identity views for the existing panel."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import unicodedata
from zipfile import ZipFile

from tokenizers import Tokenizer


CURRENCY = dict(JPY="yen", EUR="euro", RUB="ruble", CNY="yuan", SEK="krona", NOK="krone",
                DKK="krone", PLN="zloty", AUD="dollar", CAD="dollar", KRW="won", GBP="pound")
LANGUAGE = dict(ja="Japanese", fr="French", ru="Russian", zh="Chinese", de="German", it="Italian",
                es="Spanish", pt="Portuguese", nl="Dutch", sv="Swedish", no="Norwegian", da="Danish",
                fi="Finnish", pl="Polish", en="English", ko="Korean")
CONSUMERS = {
    "currency": ("Name the currency in English.\nThe currency of Mexico is the peso.\n"
                 "The currency of India is the rupee.\nThe currency of the country where the city of {} is located is the"),
    "language": ("Name the main language in English.\nThe main language of Mexico is Spanish.\n"
                 "The main language of Greece is Greek.\n"
                 "The main language of the country where the city of {} is located is"),
}


def encoded(tokenizer, template, descriptor):
    left, right = template.split("{}")
    ids = tokenizer.encode(left + descriptor + right)
    row = max(i for i, (a, b) in enumerate(ids.offsets)
              if a < len(left) + len(descriptor) and b > len(left))
    return {"token_ids": ids.ids, "descriptor_row": row}


def stripped(text):
    return "".join(c for c in unicodedata.normalize("NFD", text.casefold()) if c.isalnum())


def prepare(source, countries_path, gazetteer, tokenizer_path):
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    original = json.loads(source.read_text())
    countries = {line.split("\t")[0]: line.split("\t")
                 for line in countries_path.read_text().splitlines() if line and not line.startswith("#")}
    wanted = {row["geonames_id"] for row in original["rows"]}
    alternate_names = {}
    uniqueness = defaultdict(set)
    with ZipFile(gazetteer) as archive:
        for line in archive.read("cities15000.txt").decode().splitlines():
            entry = line.split("\t")
            geo = int(entry[0])
            names = {entry[1], entry[2], *entry[3].split(",")}
            for name in names:
                uniqueness[name.casefold()].add(geo)
            if geo in wanted:
                alternate_names[geo] = names
    result = {"capital": original["rows"], "currency": [], "language": [], "city_views": []}
    omitted = {"currency": {}, "language": {}}
    city_template = original["prefix"] + "The city of {} is located in a country whose capital is"
    for i, row in enumerate(original["rows"]):
        iso = row["iso"]
        code = countries[iso]
        labels = {"currency": CURRENCY.get(code[10]),
                  "language": LANGUAGE.get(code[15].split(",")[0].split("-")[0])}
        if iso in {"BE", "CA"}:
            labels["language"] = None  # one canonical answer is too restrictive here
        for name, label in labels.items():
            tokens = tokenizer.encode(" " + label).ids if label else []
            if len(tokens) != 1:
                omitted[name][iso] = "no unambiguous selected single-token label"
                continue
            result[name].append({**row, **encoded(tokenizer, CONSUMERS[name], row["descriptor"]),
                                 "answer": tokens[0], "consumer_label": label})
        city = row["descriptor"]
        result["city_views"].append({**encoded(tokenizer, city_template, city), "index": i,
                                     "view": "paraphrase", "text": city})
        original_tail = row["token_ids"][row["descriptor_row"]]
        names = []
        for name in alternate_names[row["geonames_id"]]:
            if (name.casefold() == city.casefold() or len(name) < 4 or
                    any(c.isdigit() for c in name) or len(uniqueness[name.casefold()]) != 1 or
                    row["country"].casefold() in name.casefold()):
                continue
            identity = encoded(tokenizer, city_template, name)
            if identity["token_ids"][identity["descriptor_row"]] != original_tail:
                ascii_transliteration = stripped(name) == stripped(city)
                latin = all(not c.isalpha() or "LATIN" in unicodedata.name(c, "") for c in name)
                names.append(((not ascii_transliteration, not latin, abs(len(name) - len(city)), name),
                              identity))
        if names:
            (_, _, _, alias), encoded_alias = min(names, key=lambda candidate: candidate[0])
            result["city_views"].append({**encoded_alias, "index": i, "view": "alternate-name",
                                         "text": alias})
    # Retain a separate forward/candidate label even when one currency is shared by countries.
    return {**result, "omitted": omitted, "schema": "country-generality-panel-v1",
            "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (source, countries_path, gazetteer, tokenizer_path)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("countries", type=Path)
    parser.add_argument("gazetteer", type=Path)
    parser.add_argument("tokenizer", type=Path)
    args = parser.parse_args()
    print(json.dumps(prepare(args.source, args.countries, args.gazetteer, args.tokenizer),
                     ensure_ascii=False, separators=(",", ":")))


if __name__ == "__main__":
    main()

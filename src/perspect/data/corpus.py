"""Import the nine-column release into an isolated folder or export a full corpus."""
import argparse
import ast
import csv
from pathlib import Path

from perspect.utils.io import iter_jsonl, pair_key, write_jsonl
from perspect.utils.records import (load_pairs_index, load_profiles_index, profile_for,
                                    require_coverage, summary_text, unique_index)

FIELDS = ("UserID", "ArticleID", "original_headline", "generated_headline", "category",
          "topic", "news_body", "user_profile", "generated_summary")


def parse_profile(text):
    result = {}
    for line in text.splitlines():
        name, sep, raw = line.partition(":")
        name = name.lower()
        if not sep or name not in ("categories", "topics") or name in result:
            raise ValueError("Invalid profile field")
        items = ast.literal_eval(raw.strip())
        if not isinstance(items, list):
            raise ValueError("Expected a ranked list")
        counts = {}
        for label, count in items:
            if (not isinstance(label, str) or not label.strip() or label in counts
                    or type(count) is not int or count < 1):
                raise ValueError("Invalid profile entry")
            counts[label] = count
        if list(counts.values()) != sorted(counts.values(), reverse=True):
            raise ValueError("Profile is not ranked")
        result[name] = list(counts.items())
    if set(result) != {"categories", "topics"}:
        raise ValueError("Incomplete profile")
    return result


def import_csv(source, folder):
    folder = Path(folder)
    profiles, pairs, summaries, articles = {}, {}, [], {}
    with open(source, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"Expected columns {FIELDS}")
        for row in reader:
            if None in row or not all((row[k] or "").strip() for k in FIELDS):
                raise ValueError(f"Incomplete record near line {reader.line_num}")
            key = pair_key(row)
            if key in pairs:
                raise ValueError(f"Duplicate pair {key}")
            article = {k: row[k] for k in ("category", "topic", "original_headline", "news_body")}
            if articles.setdefault(row["ArticleID"], article) != article:
                raise ValueError(f"Conflicting article metadata for {key}")
            p = parse_profile(row["user_profile"])
            pid = (row["UserID"], tuple(p["categories"]), tuple(p["topics"]))
            profile = profiles.setdefault(pid, dict(p, row_index=len(profiles), UserID=row["UserID"]))
            ids = dict(UserID=row["UserID"], ArticleID=row["ArticleID"], row_index=profile["row_index"])
            pairs[key] = dict(ids, **article, personalized_headline=row["generated_headline"])
            summaries.append(dict(ids, summary=row["generated_summary"], mode="personalized"))
    if not pairs:
        raise ValueError("Empty corpus")
    folder.mkdir(parents=True, exist_ok=False)
    write_jsonl(folder / "profiles.jsonl", profiles.values())
    write_jsonl(folder / "pairs.jsonl", pairs.values())
    write_jsonl(folder / "perspect.jsonl", summaries)
    print(f"Imported {len(pairs)} pairs, {len(profiles)} profiles, {len(articles)} articles")


def export_csv(folder, target, summaries=None):
    folder = Path(folder)
    pairs = load_pairs_index(folder / "pairs.jsonl")
    profiles = load_profiles_index(folder / "profiles.jsonl")
    records = unique_index(iter_jsonl(summaries or folder / "perspect.jsonl"))
    require_coverage(pairs, records)
    if not pairs:
        raise ValueError("Empty corpus")
    rows = []
    for key, pair in pairs.items():
        rec = records[key]
        if rec.get("mode", "personalized") != "personalized":
            raise ValueError(f"Wrong generation mode for {key}")
        p = profile_for(rec, pairs, profiles)
        for field in ("categories", "topics"):
            if field in rec and rec[field] != p[field]:
                raise ValueError(f"Stale {field} for {key}")
        text = f"Categories: {list(map(tuple, p['categories']))}\nTopics: {list(map(tuple, p['topics']))}"
        row = {k: pair[k] for k in FIELDS if k in pair}
        row.update(user_profile=text, generated_headline=pair["personalized_headline"],
                   generated_summary=summary_text(rec))
        rows.append(row)
    with open(target, "x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["import", "export"])
    parser.add_argument("csv")
    parser.add_argument("folder")
    parser.add_argument("--summaries", help="Export from a separate generated JSONL")
    args = parser.parse_args()
    if args.action == "import":
        import_csv(args.csv, args.folder)
    else:
        export_csv(args.folder, args.csv, args.summaries)

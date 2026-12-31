"""Paired comparison of two score files on the pairs that both contain (no LLM).

Example: the profile condition against the headline condition.
Works for personalization_judge and geval outputs."""
import argparse
import json
from pathlib import Path

from perspect import config
from perspect.utils.records import load_pairs_index
from perspect.utils.stats import paired_difference


def compare(a, b):
    first = next(iter(a.values()))
    criteria = config.JUDGE_CRITERIA if config.JUDGE_CRITERIA[0] in first else config.GEVAL_DIMENSIONS
    judges = {r.get("judge_model") for r in [*a.values(), *b.values()]} - {None}
    if len(judges) > 1:
        raise ValueError(f"Scores come from different judges: {sorted(judges)}")
    keys = [k for k in sorted(set(a) & set(b))
            if all(r[k].get(c) is not None for r in (a, b) for c in criteria)]
    if not keys:
        raise ValueError("The files share no completely scored pair")
    articles = [k.split("::", 1)[1] for k in keys]
    result = {"n": len(keys), "articles": len(set(articles))}
    for name in criteria + ["overall"]:
        used = criteria if name == "overall" else [name]
        x, y = ([sum(r[k][c] for c in used) / len(used) for k in keys] for r in (a, b))
        d, low, high = paired_difference(x, y, articles)
        result[name] = {"a": sum(x) / len(x), "b": sum(y) / len(y), "difference": d, "ci95": [low, high]}
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--output", help="Optional JSON file for the result.")
    args = p.parse_args()
    result = compare(load_pairs_index(args.a), load_pairs_index(args.b))
    text = json.dumps(result, indent=2)
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()

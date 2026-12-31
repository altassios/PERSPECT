"""Look for profile information or mixed-up files in the headline condition (no LLM).

Headline-conditioned generation must not see the reader's profile. This script checks the stored
files, then uses readers who share BOTH the article and the headline. Their prompts are identical,
so a reader's headline summary must not resemble that reader's profile summary more than it
resembles the profile summaries of the others. A clear positive difference means a leak.

Follow with `shuffled_profile --choice same_headline`, which applies the same idea to the judge."""
import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from perspect import config
from perspect.utils.records import load_pairs_index, summary_text
from perspect.utils.run import digest
from perspect.utils.stats import paired_difference


def overlap(a, b):
    """Unigram F1."""
    x, y = (Counter(re.findall(r"\w+", t.lower())) for t in (a, b))
    total = sum(x.values()) + sum(y.values())
    return 2 * sum((x & y).values()) / total if total else 0.0


def audit(pairs, headline, personalized, judge_headline=None, judge_personalized=None):
    problems, info = [], {}
    if set(headline) != set(pairs):
        problems.append(f"coverage: {len(set(pairs) - set(headline))} pairs missing, "
                        f"{len(set(headline) - set(pairs))} unexpected")
    keys = [k for k in pairs if k in headline and k in personalized]

    wrong_mode = sum(headline[k].get("mode") != "headline" for k in keys)
    if wrong_mode:
        problems.append(f"{wrong_mode} records are not marked as headline mode")
    with_profile = sum(bool(headline[k].get("categories") or headline[k].get("topics")) for k in keys)
    if with_profile:
        problems.append(f"{with_profile} headline records contain profile fields")
    wrong_headline = sum(headline[k].get("personalized_headline") != pairs[k]["personalized_headline"]
                         for k in keys)
    if wrong_headline:
        problems.append(f"{wrong_headline} records have a missing or different personalized headline")
    same_text = sum(summary_text(headline[k]) == summary_text(personalized[k]) for k in keys)
    info["identical_to_profile_summary"] = same_text
    if same_text > 0.01 * len(keys):
        problems.append(f"{same_text} headline summaries are identical to the profile summary")

    groups = defaultdict(list)
    for k in keys:
        groups[pairs[k]["ArticleID"], pairs[k]["personalized_headline"]].append(k)
    own, others, articles = [], [], []
    for (article, _), members in groups.items():
        for k in members if len(members) > 1 else []:
            text = summary_text(headline[k])
            own.append(overlap(text, summary_text(personalized[k])))
            rest = [overlap(text, summary_text(personalized[o])) for o in members if o != k]
            others.append(sum(rest) / len(rest))
            articles.append(article)
    if own:
        d, low, high = paired_difference(own, others, articles)
        info["same_headline_overlap"] = {"pairs": len(own), "articles": len(set(articles)),
                                         "own_profile_summary": sum(own) / len(own),
                                         "others_profile_summary": sum(others) / len(others),
                                         "difference": d, "ci95": [low, high]}
        if low > 0:
            problems.append(f"leak signal: overlap with the reader's own profile summary is higher by "
                            f"{d:.3f} (95% CI {low:.3f} to {high:.3f}) although the prompts are identical")

    if judge_headline and judge_personalized:
        both = [k for k in keys if k in judge_headline and k in judge_personalized]
        texts = [(judge_headline[k].get("rationale"), judge_personalized[k].get("rationale")) for k in both]
        same = sum(a is not None and a == b for a, b in texts)
        info["identical_judge_rationales"] = {"n": same, "of": len(both)}
        if same > max(same_text, 0.01 * len(both)):
            problems.append(f"{same} judge rationales are identical in both conditions: "
                            "the judge may have read the wrong summaries file")
    return problems, info


def check_manifest(scores_path, summaries_path):
    """Compare the summaries file recorded by the judge run with the given file."""
    path = Path(f"{scores_path}.manifest.json")
    if not path.exists():
        return f"no manifest next to {scores_path}: cannot prove which summaries were judged", False
    recorded = json.loads(path.read_text(encoding="utf-8"))["files"].get("summaries")
    if recorded != digest(summaries_path):
        return f"{scores_path} was computed from a different or older version of {summaries_path}", True
    return f"{scores_path} matches {summaries_path}", False


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pairs", default=config.PAIRS_JSONL)
    p.add_argument("--headline", default=config.HEADLINE_JSONL)
    p.add_argument("--personalized", default=config.PERSONALIZED_JSONL)
    p.add_argument("--judge_headline")
    p.add_argument("--judge_personalized")
    args = p.parse_args()
    load = lambda path: load_pairs_index(path) if path else None
    problems, info = audit(load(args.pairs), load(args.headline), load(args.personalized),
                           load(args.judge_headline), load(args.judge_personalized))
    print(json.dumps(info, indent=2))
    for scores, summaries in ((args.judge_headline, args.headline), (args.judge_personalized, args.personalized)):
        if scores:
            message, bad = check_manifest(scores, summaries)
            print(message)
            if bad:
                problems.append(message)
    print("\nPROBLEMS" if problems else "\nNo problem found")
    for message in problems:
        print(f"- {message}")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()

"""Corpus statistics."""
import argparse
import json
from collections import Counter
from statistics import mean

from perspect import config
from perspect.utils.records import load_pairs_index, load_profiles_index, require_coverage, profile_for
from perspect.utils.records import summary_text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pairs", default=config.PAIRS_JSONL)
    p.add_argument("--profiles", default=config.PROFILES_JSONL)
    p.add_argument("--summaries", default=config.PERSONALIZED_JSONL)
    args = p.parse_args()

    index = load_pairs_index(args.pairs)
    pairs = list(index.values())
    profile_index = load_profiles_index(args.profiles)
    if not pairs:
        raise ValueError("Empty corpus")
    active = {p["row_index"]: profile_for(p, index, profile_index) for p in pairs}
    profiles = list(active.values())
    distinct = {(p["UserID"], tuple(map(tuple, p["categories"])), tuple(map(tuple, p["topics"])))
                for p in profiles}
    users = Counter(uid for uid, _, _ in distinct)

    users_per_article = Counter(a for a, _ in {(p["ArticleID"], p["UserID"]) for p in pairs}).values()

    stats = {
        "Active profile rows": len(profiles),
        "Distinct user profiles": len(distinct),
        "Users with multiple profiles": sum(n > 1 for n in users.values()),
        "Mean categories per profile": round(mean(len(c) for _, c, _ in distinct), 2),
        "Mean topics per profile": round(mean(len(t) for _, _, t in distinct), 2),
        "Eligible mismatched pairs": sum(n for n in users_per_article if n > 1),
        "Unique user IDs": len({p["UserID"] for p in profiles}),
        "User–article pairs": len(pairs),
        "Unique articles": len({p["ArticleID"] for p in pairs}),
        "Users per article (mean)": round(mean(users_per_article), 1),
        "Users per article (min)": min(users_per_article),
        "Users per article (max)": max(users_per_article),
        "Articles with one user": sum(n == 1 for n in users_per_article),
        "Articles with two or more users": sum(n > 1 for n in users_per_article),
        "Categories (in target articles)": len({p["category"] for p in pairs}),
        "Topics (in target articles)": len({p["topic"] for p in pairs}),
        "Categories (in profiles)": len({c for p in profiles for c, _ in p["categories"]}),
        "Topics (in profiles)": len({t for p in profiles for t, _ in p["topics"]}),
        "Avg. article length (words)": round(mean(len(p["news_body"].split()) for p in pairs), 1),
    }

    if all("history_length" in p for p in profiles):
        for field in ("history_length", "filtered_history_length"):
            stats[field] = round(mean(p[field] for p in profiles), 2)
    try:
        by_pair = load_pairs_index(args.summaries)
        require_coverage(index, by_pair)
        summaries = list(by_pair.values())
        lengths = [len(summary_text(s).split()) for s in summaries]
        stats["Personalized summaries"] = len(summaries)
        stats["Avg. summary length (words)"] = round(mean(lengths), 2)
    except FileNotFoundError:
        print(f"(No summaries found at {args.summaries}; summary statistics skipped.)")

    print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

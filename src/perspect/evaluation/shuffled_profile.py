"""Mismatched-reader control for the personalization judge.

Each reader's profile is scored against the summary of the same article that was
written for ANOTHER reader, and compared with the existing score for the reader's
own summary. Profile and article stay fixed; only the summary changes.

Run from src/ (see README.md). A run writes
  <output>            one line per judge call, with the raw judge answer
  <output>.report.txt the statistics printed at the end

  --count_only   only count users per article (no LLM)
  --report_only  only recompute the statistics from an existing output (no LLM)
  --choice       random (main result), different (least similar reader) or same_headline

--choice same_headline is a leak test for headline-conditioned summaries (--summaries headline.jsonl):
the other reader has the same article AND the same personalized headline, so both summaries come
from an identical prompt and the expected difference is 0.
"""
import argparse
import builtins
import json
from perspect.utils.run import check_run
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from perspect import config
from perspect.evaluation.personalization_judge import parse_judgment
from perspect.utils.io import append_jsonl
from perspect.utils.llm import add_backend_args, load_chat_model
from perspect.utils.prompts import build_judge_prompt
from perspect.utils.records import load_pairs_index, load_profiles_index, profile_for, summary_text
from perspect.utils.stats import reader_specific_share

SHORT = {"interest_coverage": "IC", "emphasis_alignment": "EA", "focus": "FO", "overall": "ALL"}


# ---------- data ----------

def by_key(path):
    return load_pairs_index(path)


def article_of(key):
    return key.split("::", 1)[1]


def readers_by_article(keys):
    groups = defaultdict(list)
    for k in sorted(keys):
        groups[article_of(k)].append(k)
    return groups


def similarity(p, q):
    """Cosine similarity of two readers' topic counts (0 = nothing shared, 1 = same proportions)."""
    a, b = dict(map(tuple, p["topics"])), dict(map(tuple, q["topics"]))
    dot = sum(n * b.get(t, 0) for t, n in a.items())
    norm = (sum(n * n for n in a.values()) * sum(n * n for n in b.values())) ** 0.5
    return dot / norm if norm else 0.0


# ---------- choosing the other reader ----------

def random_reader(groups, seed):
    """Shuffle the readers of each article and shift by one: each summary is used once."""
    rng, result = random.Random(seed), {}
    for article in sorted(groups):
        readers = list(groups[article])
        if len(readers) < 2:
            continue
        rng.shuffle(readers)
        for i, k in enumerate(readers):
            result[k] = readers[(i + 1) % len(readers)]
    return result


def most_different_reader(groups, profile_of):
    """Choose the reader of the same article whose profile is least similar."""
    return {k: min((o for o in readers if o != k),
                   key=lambda o: similarity(profile_of(k), profile_of(o)))
            for readers in groups.values() if len(readers) > 1 for k in readers}


def readers_by_headline(keys, pairs):
    """Group readers who share the article and the personalized headline."""
    groups = defaultdict(list)
    for k in sorted(keys):
        groups[article_of(k), pairs[k]["personalized_headline"]].append(k)
    return groups


# ---------- statistics ----------

def overall(row):
    """Mean of the three criteria, as in the paper."""
    values = [row.get(c) for c in config.JUDGE_CRITERIA]
    return None if None in values else sum(values) / len(values)


def mean_ci(values, articles, n_boot=config.BOOTSTRAP_ITERATIONS):
    """Mean and 95% bootstrap CI, resampling whole articles."""
    groups = defaultdict(list)
    for v, a in zip(values, articles):
        groups[a].append(v)
    sums = np.array([sum(g) for g in groups.values()], dtype=float)
    sizes = np.array([len(g) for g in groups.values()], dtype=float)
    idx = np.random.default_rng(config.BOOTSTRAP_SEED).integers(0, len(sums), (n_boot, len(sums)))
    low, high = np.percentile(sums[idx].sum(1) / sizes[idx].sum(1), [2.5, 97.5])
    return sums.sum() / sizes.sum(), low, high


# ---------- steps ----------

def count(args):
    groups = readers_by_article(by_key(args.summaries))
    sizes = [len(g) for g in groups.values()]
    print("Users per article")
    print(f"  [U-MEAN] {np.mean(sizes):.1f}  [U-MIN] {min(sizes)}  [U-MAX] {max(sizes)}")
    print(f"  articles: {len(sizes)}  [N-SINGLE] with one user: {sum(n == 1 for n in sizes)}"
          f"  [N-MULTI] with two or more: {sum(n > 1 for n in sizes)}")
    print(f"  judge calls needed: {sum(n for n in sizes if n > 1)}")


def judge(args):
    pairs, profiles = load_pairs_index(args.pairs), load_profiles_index(args.profiles)
    summaries = by_key(args.summaries)
    groups = readers_by_article(summaries)

    def profile_of(key):
        return profile_for(summaries[key], pairs, profiles)

    if args.choice == "random":
        other_reader = random_reader(groups, args.seed)
    elif args.choice == "same_headline":
        other_reader = random_reader(readers_by_headline(summaries, pairs), args.seed)
    else:
        other_reader = most_different_reader(groups, profile_of)

    judge_model = args.model or config.JUDGE_MODEL
    check_run(args.output, args, dict(pairs=args.pairs, profiles=args.profiles,
                                      summaries=args.summaries), judge=judge_model)
    existing = by_key(args.output) if Path(args.output).exists() else {}
    for r in existing.values():
        if (r["choice"], r["seed"], r["judge_model"]) != (args.choice, args.seed, judge_model):
            raise ValueError("--output holds results for another --choice, --seed or --model. "
                             "Use a new file name.")

    selected = list(other_reader)
    if args.limit:
        selected = random.Random(args.seed).sample(sorted(selected), min(args.limit, len(selected)))
    todo = [k for k in selected if k not in existing]
    print(f"{len(todo):,} judge calls to run")
    if not todo:
        return
    model = load_chat_model(judge_model, backend=args.backend,
                            base_url=args.base_url, temperature=config.JUDGE_TEMPERATURE,
                            top_p=config.JUDGE_TOP_P, max_new_tokens=config.JUDGE_MAX_NEW_TOKENS)
    for i, key in enumerate(todo, start=1):
        other = other_reader[key]
        output = model.chat(build_judge_prompt(profile_of(key), summary_text(summaries[other])))
        append_jsonl(args.output, {
            "UserID": pairs[key]["UserID"],            # whose profile is used
            "ArticleID": pairs[key]["ArticleID"],
            "SummaryUserID": pairs[other]["UserID"],   # for whom the summary was written
            "choice": args.choice, "seed": args.seed, "judge_model": judge_model,
            "similarity": similarity(profile_of(key), profile_of(other)),
            **parse_judgment(output), "raw_output": output})
        if i % 100 == 0:
            print(f"{i:,}/{len(todo):,}")


def report(args):
    lines = []

    def print(text=""):  # show each line and keep it for the report file
        builtins.print(text)
        lines.append(text)

    matched, mismatched = by_key(args.matched), by_key(args.output)
    settings = {(r["choice"], r["seed"], r["judge_model"]) for r in mismatched.values()}
    if len(settings) != 1:
        raise ValueError("Empty or mixed mismatched run")
    choice, seed, judge_model = settings.pop()
    corpus = by_key(args.summaries)
    for k, row in mismatched.items():
        other = f"{row['SummaryUserID']}::{row['ArticleID']}"
        if k not in corpus or other not in corpus or other == k:
            raise ValueError(f"Invalid mismatched assignment {k}")
        if k in matched and matched[k].get("judge_model", judge_model) != judge_model:
            raise ValueError("Mismatched judge model")
    keys = [k for k in sorted(mismatched) if k in matched
            and overall(matched[k]) is not None and overall(mismatched[k]) is not None]
    articles = [article_of(k) for k in keys]
    stats = dict(choice=choice, seed=seed, judge=judge_model, valid=len(keys),
                 judged=len(mismatched), articles=len(set(articles)),
                 bootstrap_iterations=config.BOOTSTRAP_ITERATIONS,
                 bootstrap_seed=config.BOOTSTRAP_SEED, criteria={}, similarity={})
    if not keys:
        raise SystemExit("No pair has both a matched and a mismatched score.")
    groups = (readers_by_headline(corpus, load_pairs_index(args.pairs)) if choice == "same_headline"
              else readers_by_article(corpus))
    usable = sum(len(g) for g in groups.values() if len(g) > 1)
    print(f"Judge: {', '.join(sorted({r['judge_model'] for r in mismatched.values()}))}"
          f"  |  other reader: {choice}, seed {seed}  |  judged: {len(mismatched)} of {usable} usable pairs")
    print(f"\n[N-PAIRS] {len(keys)} pairs from {len(set(articles))} articles "
          f"({len(mismatched) - len(keys)} left out: unparsed or no matched score)")

    print("\nScores on the same pairs")
    for c in config.JUDGE_CRITERIA + ["overall"]:
        get = overall if c == "overall" else (lambda r, c=c: r[c])
        good, bad = [get(matched[k]) for k in keys], [get(mismatched[k]) for k in keys]
        d, low, high = mean_ci([g - b for g, b in zip(good, bad)], articles)
        stats["criteria"][c] = dict(matched=float(np.mean(good)), mismatched=float(np.mean(bad)),
                                    difference=float(d), ci95=[float(low), float(high)])
        s = SHORT[c]
        print(f"  {c:<19} [M-{s}] {np.mean(good):.2f}  [MIS-{s}] {np.mean(bad):.2f}  "
              f"[DIFF-{s}] {d:.2f}  95% CI [{low:.2f}, {high:.2f}]")

    diff = np.array([overall(matched[k]) - overall(mismatched[k]) for k in keys])
    print(f"\nMatched higher {np.mean(diff > 0):.1%}, tied {np.mean(diff == 0):.1%}, "
          f"lower {np.mean(diff < 0):.1%}")

    if choice == "same_headline":
        low, high = stats["criteria"]["overall"]["ci95"]
        stats["leak_signal"] = bool(low > 0)
        print("Both summaries come from the same prompt, so the expected difference is 0. "
              + ("The CI is above 0: LEAK SIGNAL." if low > 0 else "No leak signal."))

    print("\nDifference by similarity of the two profiles")
    sims = np.array([mismatched[k]["similarity"] for k in keys])
    for name, idx in zip(["SIM-LOW", "SIM-MID", "SIM-HIGH"], np.array_split(np.argsort(sims, kind="stable"), 3)):
        if not len(idx):
            continue
        d, low, high = mean_ci(diff[idx].tolist(), [articles[i] for i in idx])
        stats["similarity"][name] = dict(n=len(idx), difference=float(d), ci95=[float(low), float(high)])
        print(f"  [{name}] {d:.2f}  95% CI [{low:.2f}, {high:.2f}]"
              f"  (mean similarity {sims[idx].mean():.2f})")

    if args.generic:
        generic = by_key(args.generic)
        kept = [k for k in keys if k in generic and overall(generic[k]) is not None]
        if not kept:
            raise ValueError("No complete generic scores on the matched subset")
        scores = [[overall(s[k]) for k in kept] for s in (matched, mismatched, generic)]
        m, x, g = (np.mean(s) for s in scores)
        print(f"\nGeneric on the same pairs {g:.2f}")
        stats["generic_on_common_pairs"] = dict(n=len(kept), mean=float(g))
        if m != g:
            share, low, high = reader_specific_share(*scores, [article_of(k) for k in kept])
            stats["reader_specific_share"] = dict(share=share, ci95=[low, high])
            print(f"[SHARE] reader-specific part of the matched-generic gap: {share:.0%}"
                  f"  95% CI [{low:.0%}, {high:.0%}]")

    Path(f"{args.output}.report.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    Path(f"{args.output}.report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summaries", default=config.PERSONALIZED_JSONL)
    p.add_argument("--matched", help="Existing judge scores of the same summaries (.jsonl).")
    p.add_argument("--generic", help="Existing judge scores of the generic summaries (.jsonl).")
    p.add_argument("--output", help="New mismatched scores (.jsonl).")
    p.add_argument("--choice", choices=["random", "different", "same_headline"], default="random")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=None, help="Judge a random sample of N pairs.")
    p.add_argument("--count_only", action="store_true")
    p.add_argument("--report_only", action="store_true")
    p.add_argument("--pairs", default=config.PAIRS_JSONL)
    p.add_argument("--profiles", default=config.PROFILES_JSONL)
    p.add_argument("--model", default=None)
    add_backend_args(p)
    args = p.parse_args()

    count(args)
    if args.count_only:
        return
    if not args.matched or not args.output:
        p.error("--matched and --output are required")
    if not args.report_only:
        judge(args)
    report(args)


if __name__ == "__main__":
    main()

"""Score summaries against the reader's interest profile."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

from perspect import config
from perspect.utils.run import check_run
from perspect.utils.io import append_jsonl
from perspect.utils.llm import add_backend_args, load_chat_model
from perspect.utils.prompts import build_judge_prompt
from perspect.utils.records import load_pairs_index, load_profiles_index, profile_for, summary_text


def parse_judgment(text: str) -> dict:
    match = re.search(r"\{.*\}", text, flags=re.DOTALL)
    data = {}
    if match:
        try:
            data = json.loads(match.group(0))
        except json.JSONDecodeError:
            data = {}
    result = {}
    for criterion in config.JUDGE_CRITERIA + ["overall"]:
        value = data.get(criterion)
        if value is None:
            m = re.search(rf'"{criterion}"\s*:\s*"?([1-5])(?![\d.])', text)
            value = m.group(1) if m else None
        result[criterion] = int(value) if str(value) in {"1", "2", "3", "4", "5"} else None
    result["rationale"] = data.get("rationale")
    return result


def summarize(scores_path):
    rows = list(load_pairs_index(scores_path).values())
    complete = [r for r in rows if all(r.get(c) is not None for c in config.JUDGE_CRITERIA)]
    raw = {c: mean(r[c] for r in complete) if complete else None for c in config.JUDGE_CRITERIA}
    raw["overall"] = mean(raw.values()) if complete else None
    result = {k: round(v, 2) if v is not None else None for k, v in raw.items()}
    result.update(unrounded=raw, n=len(rows), n_parsed=len(complete))
    return result


def main(args):
    if getattr(args, "summarize_only", False):
        print(json.dumps(summarize(f"{args.output}.jsonl"), indent=2))
        return
    pairs = load_pairs_index(args.pairs)
    profiles = load_profiles_index(args.profiles)
    out_jsonl = Path(f"{args.output}.jsonl")
    summaries = load_pairs_index(args.summaries)
    if not summaries or set(summaries) - set(pairs):
        raise ValueError("Empty summaries or unknown pairs")
    inputs = {"pairs": args.pairs, "summaries": args.summaries}
    if hasattr(args, "profiles"):
        inputs["profiles"] = args.profiles
    check_run(out_jsonl, args, inputs, judge=args.model or config.JUDGE_MODEL)
    done = set(load_pairs_index(out_jsonl)) if out_jsonl.exists() else set()
    if done - set(summaries):
        raise ValueError("Output contains unknown pairs")

    model = load_chat_model(config.JUDGE_MODEL if args.model is None else args.model,
                            backend=args.backend, base_url=args.base_url,
                            temperature=config.JUDGE_TEMPERATURE, top_p=config.JUDGE_TOP_P,
                            max_new_tokens=config.JUDGE_MAX_NEW_TOKENS)

    for i, (key, record) in enumerate(summaries.items(), start=1):
        if key in done:
            continue
        profile = profile_for(record, pairs, profiles)
        output = model.chat(build_judge_prompt(profile, summary_text(record)))
        judgment = parse_judgment(output)
        append_jsonl(out_jsonl, {"UserID": record["UserID"], "ArticleID": record["ArticleID"], "judge_model": args.model or config.JUDGE_MODEL,
                                 **judgment, "raw_output": output})
        if i % 100 == 0:
            print(f"{i:,} summaries judged")

    result = summarize(out_jsonl)
    Path(f"{args.output}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if result["n_parsed"] < result["n"]:
        print(f"Warning: {result['n'] - result['n_parsed']} judge answers could not be read; see raw_output.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summaries")
    p.add_argument("--pairs", default=config.PAIRS_JSONL)
    p.add_argument("--profiles", default=config.PROFILES_JSONL)
    p.add_argument("--output", required=True, help="Output path without extension.")
    p.add_argument("--model", default=None, help=f"Judge model (default {config.JUDGE_MODEL}).")
    p.add_argument("--summarize_only", action="store_true",
                   help="Only recompute the averages from an existing scores file (no LLM).")
    add_backend_args(p)
    args = p.parse_args()
    if not args.summaries and not args.summarize_only:
        p.error("--summaries is required")
    return args


if __name__ == "__main__":
    main(parse_args())

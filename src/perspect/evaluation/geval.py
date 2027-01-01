"""Score summaries against their article (G-Eval dimensions, direct scoring without reasoning)."""
import argparse
import json
import re
from pathlib import Path
from statistics import mean

from perspect import config
from perspect.utils.run import check_run
from perspect.utils.io import append_jsonl
from perspect.utils.llm import add_backend_args, load_chat_model
from perspect.utils.prompts import build_geval_prompt
from perspect.utils.records import load_pairs_index, summary_text


def parse_score(text: str):
    """Reject ambiguous answers instead of interpreting enumerated steps as scores."""
    match = re.fullmatch(
        r"(?:(?:score|rating|coherence|consistency|fluency|relevance)\s*:\s*)?"
        r"([1-5])(?:\.0)?(?:\s*(?:/|out of)\s*5)?\.?", text.replace("*", "").strip(), flags=re.I)
    return int(match.group(1)) if match else None


def summarize(scores_path, dimensions):
    rows = list(load_pairs_index(scores_path).values())
    complete = [r for r in rows if all(r.get(d) is not None for d in dimensions)]
    raw = {d: mean(r[d] for r in complete) if complete else None for d in dimensions}
    raw["overall"] = mean(raw.values()) if complete else None
    result = {k: round(v, 2) if v is not None else None for k, v in raw.items()}
    result.update(unrounded=raw, n=len(rows), n_complete=len(complete),
                  n_parsed={d: sum(r.get(d) is not None for r in rows) for d in dimensions})
    return result


def main(args):
    if getattr(args, "summarize_only", False):
        print(json.dumps(summarize(f"{args.output}.jsonl", config.GEVAL_DIMENSIONS), indent=2))
        return
    pairs = load_pairs_index(args.pairs)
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
                            max_new_tokens=16)

    for i, (key, record) in enumerate(summaries.items(), start=1):
        if key in done:
            continue
        article = pairs[key]["news_body"]
        summary = summary_text(record)

        scores = {"UserID": record["UserID"], "ArticleID": record["ArticleID"], "judge_model": args.model or config.JUDGE_MODEL}
        for dimension in config.GEVAL_DIMENSIONS:
            output = model.chat(build_geval_prompt(dimension, article, summary))
            scores[dimension] = parse_score(output)
            scores[f"{dimension}_raw"] = output
        append_jsonl(out_jsonl, scores)

        if i % 100 == 0:
            print(f"{i:,} summaries scored")

    result = summarize(out_jsonl, config.GEVAL_DIMENSIONS)
    Path(f"{args.output}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    if min(result["n_parsed"].values(), default=0) < result["n"]:
        print("Warning: some scores could not be read; see the *_raw fields.")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--summaries", help="JSONL file of summaries to evaluate.")
    p.add_argument("--pairs", default=config.PAIRS_JSONL)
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

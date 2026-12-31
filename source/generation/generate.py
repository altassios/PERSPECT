"""Generate personalized, generic or headline-conditioned summaries with Gemini."""
import argparse
import os
import time
from pathlib import Path

from perspect import config
from perspect.utils.records import load_pairs_index, load_profiles_index, profile_for, summary_text
from perspect.utils.run import check_run
from perspect.utils.io import append_jsonl, iter_jsonl, pair_key
from perspect.utils.prompts import build_generation_prompt

DEFAULT_OUTPUTS = {
    "personalized": config.PERSONALIZED_JSONL,
    "generic": config.GENERIC_JSONL,
    "headline": config.HEADLINE_JSONL,
}


def make_client():
    from google import genai

    api_key = os.environ.get(config.GEMINI_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"Set the {config.GEMINI_API_KEY_ENV} environment variable with your Gemini API key."
        )
    return genai.Client(api_key=api_key)


def make_config():
    """Decoding settings only: no condition uses a system instruction."""
    from google.genai import types

    return types.GenerateContentConfig(temperature=config.GEMINI_TEMPERATURE, top_p=config.GEMINI_TOP_P)


def extract_text(response) -> str:
    parts = response.candidates[0].content.parts or []
    return "".join(p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)).strip()


def generate_one(client, gen_config, prompt: str, model: str) -> str:
    last_error = None
    for attempt in range(config.GENERATION_MAX_RETRIES):
        try:
            response = client.models.generate_content(model=model, contents=prompt, config=gen_config)
            text = extract_text(response)
            if text:
                return text
            last_error = RuntimeError("Empty response")
        except Exception as e:
            last_error = e
        time.sleep(2 ** attempt)
    raise last_error


def main(args):
    pairs = load_pairs_index(args.pairs)
    inputs = {"pairs": args.pairs}
    profiles = {}
    if args.mode == "personalized":
        inputs["profiles"] = args.profiles
        profiles = load_profiles_index(args.profiles)
    output = Path(args.output)
    check_run(output, args, inputs, temperature=config.GEMINI_TEMPERATURE, top_p=config.GEMINI_TOP_P)
    done, cache = {}, {}
    if output.exists():
        done = load_pairs_index(output)
        for key, record in done.items():
            text = summary_text(record)
            if key not in pairs or record["mode"] != args.mode:
                raise ValueError(f"Unexpected output record {key}")
            if args.mode == "generic" and cache.setdefault(record["ArticleID"], text) != text:
                raise ValueError(f"Conflicting generic summaries for {key}")
    todo = [p for key, p in pairs.items() if key not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(pairs):,} pairs, {len(done):,} already generated, {len(todo):,} to generate")

    client = gen_config = None
    failures = 0
    failed_articles = set()
    for i, pair in enumerate(todo, start=1):
        aid = pair["ArticleID"]
        generic = args.mode == "generic"
        if generic and aid in failed_articles:
            failures += 1
            continue
        if generic and aid in cache:
            summary = cache[aid]
        else:
            profile = profile_for(pair, pairs, profiles) if args.mode == "personalized" else None
            prompt = build_generation_prompt(args.mode, pair, profile)
            if client is None:
                client = make_client()
                gen_config = make_config()
            try:
                summary = generate_one(client, gen_config, prompt, args.model)
            except Exception as e:
                failures += 1
                if generic:
                    failed_articles.add(aid)
                print(f"[{i}/{len(todo)}] ERROR {pair_key(pair)}: {e}")
                continue
            if generic:
                cache[aid] = summary
            time.sleep(config.GENERATION_DELAY_SECONDS)

        record = {
            "UserID": pair["UserID"],
            "row_index": pair["row_index"],
            "ArticleID": pair["ArticleID"],
            "mode": args.mode,
            "model": args.model,
            "summary": summary,
        }
        if args.mode == "personalized":
            record["categories"] = profile["categories"]
            record["topics"] = profile["topics"]
        if args.mode == "headline":
            record["personalized_headline"] = pair["personalized_headline"]
        append_jsonl(output, record)

        if i % config.CHECKPOINT_EVERY == 0 or i == len(todo):
            print(f"[{i}/{len(todo)}] last: {pair_key(pair)} ({len(summary.split())} words)")

    print(f"Done. Output: {output}. Failures: {failures} (re-run the script to retry them).")
    if failures:
        raise SystemExit(1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=list(DEFAULT_OUTPUTS), required=True)
    p.add_argument("--pairs", default=config.PAIRS_JSONL)
    p.add_argument("--profiles", default=config.PROFILES_JSONL)
    p.add_argument("--output", default=None)
    p.add_argument("--model", default=config.GEMINI_MODEL)
    p.add_argument("--limit", type=int, default=None, help="Generate only the first N remaining pairs.")
    args = p.parse_args()
    if args.output is None:
        args.output = DEFAULT_OUTPUTS[args.mode]
    return args


if __name__ == "__main__":
    main(parse_args())

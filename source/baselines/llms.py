"""Open LLMs prompted with the user profile."""
from perspect import config
from perspect.baselines.common import base_parser, load_todo, profiles_for
from perspect.utils.io import append_jsonl, iter_jsonl
from perspect.utils.llm import add_backend_args, load_chat_model
from perspect.utils.prompts import build_generation_prompt


def fit_prompt(model, pair, profile):
    """Build the prompt. If it is too long for the model, shorten only the article body (from the
    end). Returns the prompt and the number of article words kept, or None if nothing was cut."""
    prompt = build_generation_prompt("personalized", pair, profile)
    if model.fits(prompt):
        return prompt, None
    words = pair["news_body"].split()

    def shortened(n):
        return build_generation_prompt("personalized", dict(pair, news_body=" ".join(words[:n])), profile)

    low, high = 0, len(words)
    while low < high:
        middle = (low + high + 1) // 2
        if model.fits(shortened(middle)):
            low = middle
        else:
            high = middle - 1
    if low == 0:
        raise ValueError(f"No room for the article: {pair['UserID']}::{pair['ArticleID']}")
    return shortened(low), low


def main():
    p = base_parser(__doc__, "llm.jsonl")
    p.add_argument("--llm", choices=list(config.BENCHMARK_LLMS), required=True)
    add_backend_args(p)
    args = p.parse_args()
    if args.output.endswith("llm.jsonl"):
        args.output = args.output.replace("llm.jsonl", f"{args.llm}.jsonl")

    profiles = profiles_for(args)
    todo = load_todo(args, config.BENCHMARK_LLMS[args.llm])
    model = load_chat_model(config.BENCHMARK_LLMS[args.llm], backend=args.backend, base_url=args.base_url,
                            temperature=config.BENCHMARK_LLM_TEMPERATURE, top_p=config.BENCHMARK_LLM_TOP_P,
                            max_new_tokens=config.BENCHMARK_LLM_MAX_NEW_TOKENS)

    for i, pair in enumerate(todo, start=1):
        prompt, words_kept = fit_prompt(model, pair, profiles[pair["row_index"]])
        summary = model.chat(prompt)
        append_jsonl(args.output, {"UserID": pair["UserID"], "row_index": pair["row_index"], "ArticleID": pair["ArticleID"],
                                   "method": args.llm, "summary": summary,
                                   "article_words_kept": words_kept})
        if i % 50 == 0 or i == len(todo):
            print(f"{i:,}/{len(todo):,}")
    shortened = sum(r.get("article_words_kept") is not None for r in iter_jsonl(args.output))
    print(f"Articles shortened to fit the context: {shortened:,} pairs")


if __name__ == "__main__":
    main()

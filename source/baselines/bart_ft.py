"""QFS-BART with a query built from the user's top categories and topics.

The released model of Su et al. (2021) was trained on "article [SEP] query" and adds answer
relevance scores from a QA model to the cross-attention. Those scores are not used here: the query
is a list of labels, not a question. `--input_format original` gives the model the input layout it
was trained on. The default, `pair`, is query first with BART separators (earlier runs)."""
from pathlib import Path

from perspect import config
from perspect.baselines.common import (Seq2SeqSummarizer, base_parser, load_todo, profiles_for,
                                       run_batched, use_plain_labels)
from perspect.utils.labels import plain_label, top_labels

QUERY_TEMPLATE = "Categories: {categories}; Topics: {topics}"


def build_query(profile, k, plain=False):
    def labels(entries):
        found = top_labels(entries, k)
        return ", ".join(plain_label(x) for x in found) if plain else ", ".join(found)

    return QUERY_TEMPLATE.format(categories=labels(profile["categories"]),
                                 topics=labels(profile["topics"]))


def article_then_query(tokenizer, article, query, max_tokens):
    """Training layout of QFS-BART. Only the article is shortened, so the query always survives."""
    tail = f" [SEP] {query}"
    room = max_tokens - len(tokenizer(tail, add_special_tokens=False)["input_ids"]) - 2
    if room < 1:
        raise ValueError("No room for the article")
    ids = tokenizer(article, add_special_tokens=False)["input_ids"]
    cut = room
    while len(ids) > room:
        article = tokenizer.decode(ids[:cut], skip_special_tokens=True)
        ids = tokenizer(article, add_special_tokens=False)["input_ids"]
        cut -= 1  # decoding can change the token count, so the next cut is shorter
    return article.strip() + tail


def main():
    p = base_parser(__doc__, "bart_ft.jsonl")
    p.add_argument("--checkpoint", default=config.BART_FT_CHECKPOINT)
    p.add_argument("--top_k", type=int, default=config.CONTROL_TOP_K)
    p.add_argument("--plain_labels", action="store_true",
                   help="Convert labels such as 'newspolitics' to 'politics' before use.")
    p.add_argument("--input_format", choices=["pair", "original"], default="pair")
    args = p.parse_args()
    use_plain_labels(args)
    if args.input_format == "original" and "_original" not in Path(args.output).stem:
        path = Path(args.output)
        args.output = str(path.with_name(f"{path.stem}_original{path.suffix}"))

    profiles = profiles_for(args)
    todo = load_todo(args, args.checkpoint)
    summarizer = Seq2SeqSummarizer(args.checkpoint)

    def build_input(pair):
        query = build_query(profiles[pair["row_index"]], args.top_k, args.plain_labels)
        if args.input_format == "original":
            return article_then_query(summarizer.tokenizer, pair["news_body"], query,
                                      summarizer.max_input_tokens)
        return query, pair["news_body"]

    run_batched(todo, build_input, summarizer, args.output, "BART-FT", args.batch_size,
                use_pairs=args.input_format == "pair")


if __name__ == "__main__":
    main()

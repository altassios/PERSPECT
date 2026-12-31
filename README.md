# PERSPECT

An evaluation corpus for personalized news summarization, built on PENS and DT-PENS.

## Setup

```bash
pip install -r requirements.txt
cd src                              # all commands below are run from src/
export GEMINI_API_KEY=...           # only for generating summaries
```

Place the source data here:

```
data/raw/PENS/news.tsv              PENS articles
data/raw/DT-PENS/dt-pens.tsv        DT-PENS users, histories and headlines
```

## Running the code

```bash
# 1. Profiles and user-article pairs, corpus statistics
python -m perspect.data.build_profiles
python -m perspect.generation.generate --mode personalized
python -m perspect.generation.generate --mode generic
python -m perspect.generation.generate --mode headline
python -m perspect.analysis.stats

# 2. Alignment with the article (repeat with generic.jsonl and headline.jsonl)
python -m perspect.evaluation.geval --summaries ../data/perspect/perspect.jsonl --output ../results/geval_personalized

# 3. Alignment with the reader
for m in perspect generic headline; do
  python -m perspect.evaluation.personalization_judge --summaries ../data/perspect/$m.jsonl --output ../results/judge_$m
done

# 4. Mismatched-reader control
python -m perspect.evaluation.shuffled_profile --count_only
python -m perspect.evaluation.shuffled_profile \
  --matched ../results/judge_perspect.jsonl --generic ../results/judge_generic.jsonl \
  --output ../results/mismatched_profile.jsonl

# 5. Headline condition: file checks, then the judge on readers with identical headline prompts
python -m perspect.evaluation.audit_headline \
  --judge_headline ../results/judge_headline.jsonl --judge_personalized ../results/judge_perspect.jsonl
python -m perspect.evaluation.shuffled_profile --choice same_headline \
  --summaries ../data/perspect/headline.jsonl --matched ../results/judge_headline.jsonl \
  --output ../results/same_headline.jsonl

# 6. Benchmark: run the scripts in baselines/, then for each output
python -m perspect.evaluation.metrics --predictions ../results/outputs/bart.jsonl --name bart
```

Interrupted runs continue when the same command is started again.

## Notes on the settings

- **Profiles** use all clicks in the DT-PENS history. Dwell time is not used unless
  `build_profiles --dwell_min N` is given.
- **Instructions.** No model receives a system instruction. The files in `prompts/` are the full prompts.
  Generic mode caches one answer per article and writes one record per reader.
  Use fresh output locations for these protocols. Never combine earlier scores with fresh runs.
- **G-Eval** is used in a direct-scoring form: the judge returns a score without reasoning.
- **CTRLsum and QFS-BART** receive the dataset labels as they are (e.g. `newspolitics`).
  `--plain_labels` converts them (`politics`, `US news`) and writes a separate `*_plain.jsonl` file.
- **Output length.** Encoder-decoder models generate 56-142 tokens, the benchmark LLMs at most
  512. No limit is set for Gemini.
- **Tokenization.** HF chat templates supply special tokens. If a benchmark LLM input is longer
  than the model's context, only the article body is shortened, from the end. The output field
  `article_words_kept` marks these pairs, and the script prints how many there are.
- **Sampling.** Top-k is off for all benchmark LLMs, so that they share the same settings.
- **BERTScore.** The default is roberta-large without IDF or rescaling.
- **Resume.** Keep the manifest next to the output. Existing files without a matching
  manifest cannot be resumed. Use a fresh path for older runs or changed settings.
  The manifest covers inputs, prompts, options, package versions and generation settings, not
  source code: use a fresh path after changing how outputs are produced.
- **Existing scores.** `geval` and `personalization_judge` accept `--summarize_only --output PATH`
  to recompute the averages of an older scores file without a manifest or a model.
- **Checkpoints.** A manifest records checkpoint identifiers, not the contents of externally supplied weights.

- **BART-FT.** The answer-relevance scores of Su et al. (2021) are not used. `--input_format original`
  uses the training layout `article [SEP] query` and writes `*_original.jsonl`. The default `pair`
  puts the query first.

## Offline CSV workflow

Run from src/ with a fresh destination directory. The CSV remains untouched.
Imported row indices are local to this directory. Keep these profiles and pairs together.
The CSV contains no historical article IDs. Use raw TSV preprocessing for tag models
and history cosine. Do not mix the imported identifiers with raw preprocessing outputs.

```bash
D=../data/release
python -m perspect.data.corpus import ../data/perspect/perspect.csv "$D"
python -m perspect.analysis.stats --pairs "$D/pairs.jsonl" --profiles "$D/profiles.jsonl" --summaries "$D/perspect.jsonl"
python -m perspect.evaluation.shuffled_profile --summaries "$D/perspect.jsonl" --count_only
python -m perspect.data.corpus export ../data/roundtrip.csv "$D"
```

For scoring, pass the same paths to the evaluation commands above. G-Eval needs only
--pairs and --summaries. Metrics uses --references in place of --summaries. To export
a fresh generation use the processed directory as the folder and pass --summaries
../data/perspect/perspect.jsonl. Export refuses to overwrite an existing CSV.

Run offline tests from the project root with
`PYTHONPATH=src PERSPECT_CSV=/path/to/release.csv python -m unittest discover -s tests -v`.
Model calls in tests are simulated. No credentials are needed.

## Files

### `prompts/`

| File | Content |
|---|---|
| `personalized.txt` | prompt for personalized summaries (article + user interest profile) |
| `generic.txt` | prompt for generic summaries (article only) |
| `headline.txt` | prompt for summaries conditioned on the DT-PENS personalized headline |
| `geval.txt` | G-Eval prompt for scoring a summary against its article |
| `geval_definitions.txt` | definitions of coherence, consistency, fluency and relevance |
| `personalization_judge.txt` | prompt for scoring a summary against the user's interest profile |

### `src/perspect/`

| File | Content |
|---|---|
| `config.py` | file paths, profile settings, model names and generation parameters |

**`data/`**

| File | Content |
|---|---|
| `load_pens.py` | reads the PENS articles and the DT-PENS users, histories and headlines |
| `build_profiles.py` | builds each user's interest profile and the user–article pairs |

**`generation/`**

| File | Content |
|---|---|
| `generate.py` | generates personalized, generic or headline-conditioned summaries with Gemini |
| `export_csv.py` | converts a summaries file from JSONL to CSV |

**`evaluation/`**

| File | Content |
|---|---|
| `geval.py` | scores summaries against their article (coherence, consistency, fluency, relevance) |
| `personalization_judge.py` | scores summaries against the user profile (interest coverage, emphasis alignment, focus) |
| `shuffled_profile.py` | mismatched-reader control: scores each profile against the summary written for another reader of the same article |
| `audit_headline.py` | checks the headline condition for leaked profiles and mixed-up files |
| `compare.py` | paired comparison of two score files with article-level confidence intervals |
| `metrics.py` | computes ROUGE, BERTScore and mean length for the benchmarked methods; cosine similarity is optional |

**`baselines/`**

| File | Content |
|---|---|
| `common.py` | shared code for running the encoder–decoder summarization models |
| `bart_pegasus.py` | BART and PEGASUS (article only, no personalization) |
| `ctrlsum.py` | CTRLsum with the user's top categories and topics as keywords |
| `bart_ft.py` | QFS-BART (BART-FT) with a query built from the user's top categories and topics |
| `tag_models.py` | BART_tag and PEGASUS_tag: tags article words related to the user's reading history |
| `llms.py` | Mistral 7B, Llama3 8B and Qwen3 8B prompted with the user profile |

**`analysis/`**

| File | Content |
|---|---|
| `stats.py` | corpus statistics (users, articles, summaries, categories, topics) |

**`utils/`**

| File | Content |
|---|---|
| `io.py` | reading and writing JSONL and CSV files |
| `prompts.py` | loads the prompt files and fills them with article, profile and summary |
| `llm.py` | runs open LLMs locally (transformers) or through an OpenAI-compatible server |
| `records.py` | links summaries to their article and user profile |
| `stats.py` | article-level bootstrap |
| `labels.py` | helpers for category and topic labels |

The `__init__.py` files only mark the folders as Python packages.

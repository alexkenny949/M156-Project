# Do LLM Embeddings Encode Truth?

Course project for UCLA MATH 156, Fall 2026. It was assigned as a group project; I did the design, code and analysis.

**Question.** If you turn a simple factual sentence such as "The city of Abidjan is in Côte d'Ivoire." into an embedding (a list of numbers from an AI embedding model), can a basic classifier tell true sentences from false ones?

**Answer.** For these simple sentences, yes, almost perfectly. Logistic regression and random forest both reach 99.7% test accuracy (1 error in 300 test sentences). Truth is also the single biggest pattern in the embeddings: an unsupervised method (PCA plus k-means) recovers the true/false split at 98.4% on the training set without seeing any labels. The result does not carry over cleanly to negated sentences ("is not in"): accuracy drops to 73% to 94%, though the ranking of true over false still holds (AUC 0.99 or higher).

**Why it is less impressive than it sounds.** A large chat model asked "True or False?" directly scores about the same (99.3%). These are short, templated statements about well-known cities, so the result says little about real-world claims. See Limitations.

## Data

- Statements: the `cities` and `neg_cities` datasets from Marks and Tegmark, "The Geometry of Truth: Emergent Linear Structure in Large Language Model Representations of True/False Datasets" (COLM 2024), [github.com/saprmarks/geometry-of-truth](https://github.com/saprmarks/geometry-of-truth), [arXiv:2310.06824](https://arxiv.org/abs/2310.06824). 1,496 statements each, balanced true/false, 748 cities, 108 countries. The city and country facts come from GeoNames, as described in the paper.
- The dataset files are not stored in this repo. `src/download_data.py` downloads them from a pinned commit of the source repo and checks them by SHA-256, so the rows line up with the cached embeddings.
- Embeddings: `Qwen/Qwen3-Embedding-8B` (4,096 numbers per sentence) through the Nebius Token Factory API, cached in `data/embeddings/`, so the analysis reruns without an API key.
- Statements that appear in results (errors, hard negatives, chat-model answers) are quoted in `results/` and `data/baseline/`.

## Method

- Every city appears in one true and one false sentence, so all splits keep both sentences of a city on the same side (598 training cities, 150 test cities).
- Logistic regression (L1 and L2) and random forest, each tuned with 5-fold city-grouped cross-validation on the training set only. Scaling and PCA are fit inside each fold.
- 95% confidence intervals from 1,000 city-level bootstrap resamples; McNemar test for the paired comparison.
- The expected outcomes and what each would mean were written down before the results were run (`CLAUDE.md`, section 6). Two follow-up checks (learning curve, hard negatives) were added after and are labeled that way.

## Results

| Test | Logistic regression | Random forest |
|---|---|---|
| Test accuracy, affirmative sentences | 99.7% [99.0, 100] | 99.7% [99.0, 100] |
| Trained on affirmative, tested on negated (unseen cities) | 86.7% | 94.3% |
| Trained on negated, tested on affirmative (unseen cities) | 72.7% | 93.0% |
| Accuracy with only 10 training cities (re-tuned, mean of 5 runs) | 98.5% | 98.3% |

- The two methods do not differ (difference 0.0 points, McNemar p = 1.0). The selected logistic regression uses only 39 of 4,096 dimensions.
- The single error for both models is "The city of Tangerang is in Indonesia." (true, predicted false).
- Full numbers: [`results/results_table.csv`](results/results_table.csv) and [`results/summary.md`](results/summary.md). Figures: [`figures/`](figures/).

## Limitations

- Simple, templated sentences about large cities only. Real claims are longer and less clear-cut.
- This tests an embedding model's final output, not the internal layers of a chat model.
- A classifier separating true from false does not mean the model "knows" the truth; it may pick up correlates such as specific city and country pairs.
- One embedding model, one dataset family, and a 300-sentence test set.
- The test set was scored about 30 times (main results, transfer, learning curve, hard negatives). Settings were always fixed beforehand by cross-validation on the training set, but repeated looks at one test set are still a weakness.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/download_data.py   # dataset CSVs from the pinned source commit
python src/tune.py            # tuning; cross-validation results to results/
python src/evaluate.py        # test metrics, transfer, figures
```

Re-running these from the cached embeddings reproduces the headline numbers (checked December 2026 with the pinned versions in `requirements.txt`). Runtimes differ, and a few random forest figures move by less than 0.1 percentage point between runs. Re-creating the embeddings (`src/embed.py`) or the chat-model baseline (`src/chat_baseline.py`) needs a `NEBIUS_API_KEY`.

## How AI was used

<!-- DRAFT from the repo evidence; correct it before publishing. -->
Claude Code (Claude Opus 5.5) wrote the analysis code and first drafts of the results write-up. It worked one step at a time from the project spec in `CLAUDE.md` and stopped after each step for review. I set the research question, data, methods and evaluation rules, wrote down the expected outcomes before running anything, reviewed each step's output before the next one, chose the follow-up checks, and wrote and presented the conclusions. Every commit after the spec was uploaded carries a `Co-Authored-By: Claude` line.

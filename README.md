# Late Again

**Can a model beat a one-line rule at predicting which small 401(k) plans will deposit workers' money late next year?**

Yes, on 584,775 plans it had never seen. Among the 1% of plans each method ranked riskiest, 44% of the model's picks
reported a new late deposit in 2024. The rule "late last year, so late again" managed 30%, and picking at random, 4%.

![Share of each method's riskiest 1% that were newly late in 2024](docs/precision.png)

[Interactive report](https://forge.coreweave.com/wandb/rtorres1980-arc-intelligence/late-again/reports/Late-Again--VmlldzoxODQ3Nzk5Mw==) · [All 23 runs on Weights & Biases](https://forge.coreweave.com/wandb/rtorres1980-arc-intelligence/late-again) ·
[Notebook on Kaggle](https://www.kaggle.com/code/roberttorres1980/which-401-k-plans-will-pay-workers-late) ·
[Model on Hugging Face](https://huggingface.co/Torres1980/late-again) ·
[API design on Postman](https://www.postman.com/rtorres1980)

This follows [The Seventh Business Day](https://doi.org/10.5281/zenodo.25644405), a report on late deposits, missing
bonds and fees in small 401(k) plans.

## Results on the test year (2023 filings predicting 2024)

| Method | Newly late, riskiest 1% (5,848 plans) | Newly late, riskiest 5% (29,239 plans) | Average precision |
|---|---|---|---|
| Late last year | 29.6% | 29.6% | 0.150 |
| Two-year record | 29.8% | 29.6% | 0.161 |
| Logistic regression | 41.2% | 31.9% | 0.222 |
| **Gradient boosting** | **44.3%** | **32.8%** | **0.247** |

In the riskiest 1%, the model finds about 860 more newly late plans than the simple rule (95% interval 796 to 927).

## What the results do not say

- **The edge shrinks quickly.** At 5% of plans the gain is about 3 percentage points. The model is mainly good at sorting
  the plans that were already late: what matters most is lateness last year and how large it was next to the year's
  contributions.
- **First-time lateness is hard to see coming.** Among plans with a clean 2023, 15% of the model's riskiest 1% were late in
  2024. That is six times the 2.6% average for those plans, and still wrong 85% of the time.
- **It ran too high in 2024.** Reported lateness fell that year. In the riskiest tenth of plans the model expected 29% to be
  newly late and 22% were. Use the ranking, not the percentage.
- **These are employers' own answers.** The model predicts what a plan will report, not what happened. A plan that never
  admits a problem looks clean here. A high score is a reason to ask a question, never evidence of wrongdoing.

No employer is named or ranked in this repository.

## How the test was kept fair

| Step | Learns from | Predicts | Used for |
|---|---|---|---|
| Train | 2021 filings | 2022 | fitting |
| Validate | 2022 filings | 2023 | choosing settings and the final model |
| Test | 2023 filings | 2024 | the results above |

- **Old failures are not counted as new.** The form tells a plan to keep answering "yes" until an old failure is
  [fully corrected](https://www.dol.gov/sites/dolgov/files/ebsa/employers-and-advisers/plan-administration-and-compliance/reporting-and-filing/form-5500/2024-sf-instructions.pdf).
  If a plan reports the identical dollar amount two years running, the second is treated as the first one carried forward.
- **No peeking.** Every feature comes from filings for the current year or the one before. A test checks it.
- **Ties are averaged.** The simple rule gives thousands of plans the same score, so its result is the expected number of
  hits if those plans were picked at random.
- **Only plans that filed in both years count.** Plans that closed, merged or moved to the longer Form 5500 are not scored.

## Run it

```bash
pip install -r requirements.txt
python -m pytest                              # uses invented filings, no download
python -m late_again.download --data data     # public files from the Department of Labor
python -m late_again.run --data data --out results
```

Set `WANDB_API_KEY` to log every run to Weights & Biases. The `train` workflow does the same on GitHub and publishes its
output to the [`results`](../../tree/results) branch. The figures above are saved in
[docs/results-2024.json](docs/results-2024.json).

## API design

`api/` holds an OpenAPI design for ranking plans, with a Postman collection and mock server. It is not a live service. Every
example is computed from the published logistic model by `python -m api.build`, for invented plans, and a test checks that they
match.

## Data

[Form 5500-SF filings, 2020 to 2024](https://www.dol.gov/agencies/ebsa/about-ebsa/our-activities/public-disclosure/foia/form-5500-datasets),
U.S. Department of Labor, "Latest" files downloaded December 25, 2026. Limited to 401(k) plans.

## Author

Robert Torres, [Arc Intelligence](https://arcintelligence.net/), Salt Lake City.
[ORCID](https://orcid.org/0009-0003-8528-577X) · [LinkedIn](https://www.linkedin.com/in/robert-torres-394535381) ·
[Plan Health Explorer](https://huggingface.co/spaces/Torres1980/plan-health-explorer)

Code under the MIT License. Not legal, tax or investment advice.

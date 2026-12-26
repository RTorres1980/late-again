"""Write the Weights & Biases report from results.json, so its numbers always match the run.

    python -m late_again.report results/results.json
"""

import json
import os
import sys

from .run import PROJECT


def pct(x):
    return f"{x * 100:.0f}%"


def text(r):
    best, rule = r["results"][r["champion"]], r["results"]["last-year rule"]
    first = best["first_timers"]
    extra = r["comparisons"][f"{r['champion']} vs last-year rule @1%"]
    top = best["calibration"][-1]
    last = r["years"][-1]
    k = r["budgets"]["1%"]
    return {
        "intro": f"Small employers tell the Department of Labor each year whether they were late depositing workers' "
                 f"401(k) money. This project asks whether a model can predict who will report a new late deposit next "
                 f"year better than the simple rule \"late last year, so late again\". It was tested once on "
                 f"{r['test_plans']:,} plans.",
        "answer": f"Yes. Of the {k:,} plans the model ranked riskiest, {pct(best['precision@1%'])} were newly late in "
                  f"{last}, against {pct(rule['precision@1%'])} for the rule and {pct(best['base_rate'])} for plans "
                  f"picked at random. That is about {extra['diff']:.0f} more late plans found (95% interval "
                  f"{extra['low']:.0f} to {extra['high']:.0f}).",
        "limits": f"The edge shrinks when more plans are checked: at 5% of plans it is {pct(best['precision@5%'])} "
                  f"against {pct(rule['precision@5%'])}. First-time lateness is hard to predict: among plans with a "
                  f"clean record, {pct(first['precision@1%'])} of the riskiest 1% were late. In the riskiest tenth of "
                  f"plans the model expected {pct(top['predicted'])} and {pct(top['actual'])} were late, so trust the "
                  f"ranking more than the percentage. The answers are self-reported, and a high score is a reason to "
                  f"ask a question, never evidence of wrongdoing.",
        "method": "Models learned from 2021 filings predicting 2022, settings were chosen on 2022 predicting 2023, and "
                  "the results come from 2023 predicting 2024. When a plan repeats the identical dollar amount, it is "
                  "treated as an old failure carried forward and not a new one, because the form requires plans to keep "
                  "reporting a failure until it is fully corrected.",
    }


def main(path):
    if not os.environ.get("WANDB_API_KEY"):
        print("No WANDB_API_KEY, so no report was written.")
        return
    import wandb
    import wandb_workspaces.reports.v2 as wr
    r = json.load(open(path))
    t = text(r)
    entity = wandb.Api().default_entity
    project = os.environ.get("WANDB_PROJECT", PROJECT)
    group = r["run_date"]

    def runs(job):
        return wr.Runset(entity=entity, project=project, name=job, filters=f"JobType == '{job}' and Group == '{group}'")

    report = wr.Report(entity=entity, project=project, title="Late Again: which 401(k) plans will be late next year?",
                       description="Robert Torres, Arc Intelligence")
    report.blocks = [
        wr.P(t["intro"]),
        wr.H2("Can it beat the simple rule?"), wr.P(t["answer"]),
        wr.PanelGrid(runsets=[runs("test")], panels=[
            wr.BarPlot(title="Share newly late, riskiest 1% of plans", metrics=["precision@1%"], layout=wr.Layout(w=12, h=8)),
            wr.BarPlot(title="Share newly late, riskiest 5% of plans", metrics=["precision@5%"], layout=wr.Layout(x=12, w=12, h=8)),
        ]),
        wr.H2("What it does not say"), wr.P(t["limits"]),
        wr.H2("How it was tested"), wr.P(t["method"]),
        wr.PanelGrid(runsets=[runs("tune")], panels=[
            wr.BarPlot(title="Tuning on the validation year: average precision", metrics=["average_precision"],
                       layout=wr.Layout(w=24, h=10)),
        ]),
        wr.H2("Links"),
        wr.MarkdownBlock(text="[Code and full results](https://github.com/RTorres1980/late-again) | "
                              "[The Seventh Business Day, the report behind this project](https://doi.org/10.5281/zenodo.25644405) | "
                              "[Plan Health Explorer](https://huggingface.co/spaces/Torres1980/plan-health-explorer)"),
    ]
    report.save(draft=False)
    print("REPORT", report.url)


if __name__ == "__main__":
    main(sys.argv[1])

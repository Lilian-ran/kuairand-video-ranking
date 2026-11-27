"""Check the rounded portfolio claims against bundled aggregate results (stdlib only)."""

import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("hr@10", "ndcg@10", "hr@50", "ndcg@50")
SEEDS = ("42", "2026")


def read(relative):
    return json.loads((ROOT / relative).read_text(encoding="utf-8-sig"))


def from_local_reports():
    """Extract public, aggregate fields from the original experiment reports."""
    def run(directory, name="report.json"):
        return read(f"outputs/{directory}/{name}")

    audit = "multichannel_candidates_top100_audit"
    pool = run(audit)
    baselines = run(audit, "ranking_baselines.json")
    tree = run("learned_candidate_ranker_v1")
    fusion = {
        "period": pool["protocol"]["evaluation_period"],
        "per_route_limit": pool["protocol"]["top_k_per_route"],
        "queries": pool["queries"],
        "candidate_rows": baselines["candidate_rows"],
        "average_candidates": pool["average_union_candidates"],
        "target_recall_itemcf": pool["routes"]["itemcf"]["target_recall"],
        "target_recall_union": pool["union"]["target_recall"],
        "rrf_k60": {k: baselines["methods"]["rrf_k60"][k] for k in METRICS},
        "tree": {k: tree["validation_metrics"][k] for k in METRICS},
    }
    final_pool = run("multichannel_final_v2_fine", "ranking_baselines.json")
    frozen = {
        "period": run("multichannel_final_v2_fine")["protocol"]["evaluation_period"],
        "queries": final_pool["queries"],
        "itemcf_hr10": final_pool["methods"]["itemcf"]["hr@10"],
        "din_hr10": {},
    }
    model_selection = {}
    rolling = read("artifacts/funnel_alpha_rolling_seed42.json")
    funnel = {
        "selection_period": run("multichannel_train_v2_fine")["protocol"]["evaluation_period"],
        "evaluation_period": pool["protocol"]["evaluation_period"],
        "selection_bce": {
            k: run("rolling_bce_seed42")["validation_metrics"][k] for k in ("hr@10", "ndcg@10")
        },
        "minimum_hr50": rolling["minimum_hr50"],
        "alpha_grid": [
            {k: row[k] for k in ("alpha", "hr@10", "ndcg@10", "hr@50")}
            for row in rolling["results"]
        ],
        "fixed_alpha": rolling["selected"]["alpha"],
        "seeds": {},
    }
    for seed in SEEDS:
        din = run(f"candidate_din_matched_v2_fine_noduration_seed{seed}")
        suffix = "" if seed == "42" else f"_seed{seed}"
        mixer = run(f"candidate_multi_route_rankmixer_v2_fine_noduration{suffix}")
        model_selection[seed] = {
            "din_parameters": din["parameter_count"],
            "rankmixer_parameters": mixer["parameter_count"],
            "din_ndcg10": din["validation_metrics"]["ndcg@10"],
            "rankmixer_ndcg10": mixer["validation_metrics"]["ndcg@10"],
        }
        frozen["din_hr10"][seed] = run(f"candidate_din_matched_final_v2_seed{seed}")["validation_metrics"]["hr@10"]
        calibrated = read(f"artifacts/funnel_alpha_main_seed{seed}.json")["selected"]
        single = run(f"random_querybatch_bce_seed{seed}")["validation_metrics"]
        prefix = "funnel_alpha_main" if seed == "42" else f"funnel_alpha_main_seed{seed}"
        bootstrap = read(f"artifacts/{prefix}_vs_bce_bootstrap.json")
        for metric in METRICS:
            if calibrated[metric] != bootstrap["first_mean"][metric] or single[metric] != bootstrap["second_mean"][metric]:
                raise ValueError(f"Seed {seed}: paired bootstrap and scoring report disagree on {metric}")
        funnel["seeds"][seed] = {
            "alpha": calibrated["alpha"],
            "click_loss_weight": run(f"funnel_w02_seed{seed}")["auxiliary_weight"],
            "queries": bootstrap["queries"],
            "bootstrap_resamples": bootstrap["repetitions"],
            "single_din": {k: single[k] for k in METRICS},
            "funnel": {k: calibrated[k] for k in METRICS},
            "paired_ci95_difference": {k: bootstrap["paired_query_bootstrap"][k]["ci95"] for k in METRICS},
        }
    return {"fusion": fusion, "model_selection": model_selection, "frozen_din": frozen, "development_funnel": funnel}


def check(claim, actual, expected):
    if actual != expected:
        raise ValueError(f"{claim}: expected {expected}, got {actual}")


def verify(data):
    fusion = data["fusion"]
    check("per-route limit", fusion["per_route_limit"], 100)
    check("candidate ratio", fusion["candidate_rows"] / fusion["queries"], fusion["average_candidates"])
    check("candidates per query", round(fusion["average_candidates"]), 274)
    check("ItemCF/union target recall", [round(100 * fusion[k], 2) for k in ("target_recall_itemcf", "target_recall_union")], [30.78, 40.42])
    fusion_hr = [round(100 * fusion[k]["hr@10"], 2) for k in ("rrf_k60", "tree")]
    check("RRF/tree HR@10 (%)", fusion_hr, [15.82, 17.08])
    print(f"Fusion | {fusion['queries']:,} queries, {fusion['average_candidates']:.2f} candidates/query; HR@10 {fusion_hr[0]}% -> {fusion_hr[1]}%")

    matched = data["model_selection"]
    for seed in SEEDS:
        row = matched[seed]
        check(f"matched parameters, seed {seed}", [row["din_parameters"], row["rankmixer_parameters"]], [734372, 734303])
        check(f"NDCG@10 ordering, seed {seed}", row["din_ndcg10"] > row["rankmixer_ndcg10"], True)
    ndcg = [round(100 * mean(matched[s][k] for s in SEEDS), 2) for k in ("din_ndcg10", "rankmixer_ndcg10")]
    check("two-seed DIN/RankMixer NDCG@10 (%)", ndcg, [5.46, 5.29])
    frozen = data["frozen_din"]
    gain = 100 * (mean(frozen["din_hr10"][s] for s in SEEDS) - frozen["itemcf_hr10"])
    check("frozen DIN HR@10 gain (pp)", round(gain, 2), 4.26)
    print(f"Model selection | NDCG@10 DIN {ndcg[0]}%, RankMixer {ndcg[1]}%; frozen DIN vs ItemCF HR@10 +{gain:.2f} pp")

    development = data["development_funnel"]
    grid = development["alpha_grid"]
    eligible = [r for r in grid if r["hr@50"] >= development["minimum_hr50"]]
    winner = max(eligible, key=lambda r: (r["ndcg@10"], r["hr@10"]))
    check("chosen alpha", [winner["alpha"], development["fixed_alpha"]], [0.5, 0.5])
    product = next(r for r in grid if r["alpha"] == 1)
    check("early-window raw product", product["ndcg@10"] < development["selection_bce"]["ndcg@10"], True)
    seeds = development["seeds"]
    for seed in SEEDS:
        row = seeds[seed]
        check(f"fixed alpha/loss weight, seed {seed}", [row["alpha"], row["click_loss_weight"]], [0.5, 0.2])
        for metric in METRICS:
            lo, hi = row["paired_ci95_difference"][metric]
            check(f"paired bootstrap, seed {seed}, {metric}", 0 < lo <= hi, True)
    hr = [round(100 * mean(seeds[s][model]["hr@10"] for s in SEEDS), 2) for model in ("single_din", "funnel")]
    gain = 100 * mean(seeds[s]["funnel"]["ndcg@10"] - seeds[s]["single_din"]["ndcg@10"] for s in SEEDS)
    check("forward development window HR@10 (%)", hr, [18.76, 19.18])
    check("NDCG@10 gain (pp)", round(gain, 2), 0.14)
    print(f"Forward development window | alpha {winner['alpha']}; HR@10 {hr[0]}% -> {hr[1]}%; NDCG@10 +{gain:.2f} pp")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-local", action="store_true", help="also compare the bundle with original run reports under outputs/ and artifacts/")
    args = parser.parse_args()
    data = read("artifacts/resume_results.json")
    verify(data)
    if args.check_local:
        if data != from_local_reports():
            raise ValueError("Bundled figures differ from local experiment reports")
        print("Local experiment reports match the bundle.")


if __name__ == "__main__":
    main()

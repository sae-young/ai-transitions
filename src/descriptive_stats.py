# src/descriptive_stats.py
import argparse
import json
from pathlib import Path
import pandas as pd
import os
import torch
from src.data.iso import ISO_TO_COUNTRY

THRESHOLD_TO_INCLUDE_COUNTRY = 0.01
MAX_SEQ_LEN = 63

def load_researchers(year, window, input_path):
    fileName = f'{year-window}-{year-1}>>{year}'
    # fileName += '_broader_ai'
    fileName += '.pt'
    dataPath = os.path.join(input_path, fileName)
    researcherData = torch.load(dataPath)
    return researcherData

def task_pub_count(researcherData, year, window, out_dir):
    n = researcherData.x[:,1:].count_nonzero(dim=-1).float()
    summary = {
        "mean": n.mean().item(),
        "median": n.median().item(),
        ">=63": (n == 63).float().mean().item(),
    }
    with open(out_dir / f"Sec_3_1-pub_count_stats-{window}-{year}.json", "w") as f:
        json.dump(summary, f, indent=2)

def task_country_dist(researcherData, year, window, out_dir):
    input_mask = researcherData.input_mask
    nation = researcherData.nation_tensor[input_mask]
    frac = researcherData.nation_frac_tensor[input_mask]
    mobile = researcherData.mobile_tensor[input_mask]
    mobile_US_CN = researcherData.mobile_US_CN_tensor[input_mask]
    categories = researcherData.affil_nation_categories
    valid = (frac > 0) & ((frac <= 0.5) | (nation > 0))

    nation_valid = nation[valid].cpu().numpy()
    frac_valid = frac[valid].cpu().numpy()

    summary = {
        "total_researchers": input_mask.sum().item(),
        "researchers_with_valid_nation": (valid).sum().item(),
        "mobile_researchers": mobile[valid].sum().item(),
        "mobile_US_CN_researchers": mobile_US_CN[valid].sum().item(),
        "researchers_excluded_below_threshold_0.5": int(((frac_valid <= 0.5)).sum()),
        "researchers_excluded_below_threshold_0.8": int(((frac_valid <= 0.8)).sum()),
        "researchers_excluded_below_threshold_1.0": int(((frac_valid < 1.0)).sum()),
    }
    with open(out_dir / f"Sec_3_1-researchers_count_stats-{window}-{year}.json", "w") as f:
        json.dump(summary, f, indent=2)

    nation_valid = nation_valid[frac_valid > 0.5]
    s = pd.Series(nation_valid).map(lambda c: categories[c]).value_counts()
    total = s.sum()
    pct = s / total * 100
    main = s[pct >= THRESHOLD_TO_INCLUDE_COUNTRY * 100]
    others = s[pct < THRESHOLD_TO_INCLUDE_COUNTRY * 100].sum()

    df = pd.DataFrame({"country": [ISO_TO_COUNTRY.get(c, c) for c in main.index], "n_researchers": main.values, "proportion_pct": pct[main.index].round(2).values})
    df.loc[len(df)] = ["Sum", main.sum(), round(main.sum() / total * 100, 2)]
    df.loc[len(df)] = ["Rest of World", others, round(others / total * 100, 2)]
    df.loc[len(df)] = ["Total", total, 100.0]

    df.to_csv(out_dir / f"Sec_3_1-table1-country_distribution-{window}-{year}-0.5.csv", index=False)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--data-dir", type=str, required=True)
    p.add_argument("--output-dir", type=str, required=True)
    args = p.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    researcherData = load_researchers(args.year, args.window, args.data_dir)

    task_pub_count(researcherData, args.year, args.window, out_dir)
    task_country_dist(researcherData, args.year, args.window, out_dir)
if __name__ == "__main__":
    main()

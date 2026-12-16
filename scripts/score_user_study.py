"""Score the blind user study.

Input: a CSV exported from the form, one row per participant, one column per
question (q01, q02, ...), each cell the letter chosen as the best image
(e.g. "C"). Columns not starting with "q" are ignored.

    python scripts/score_user_study.py --answers answers.csv --key results/user_study/key.json
"""
import argparse
import json
from collections import Counter

import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--answers", required=True)
    ap.add_argument("--key", default="results/user_study/key.json")
    args = ap.parse_args()

    key = json.load(open(args.key))
    df = pd.read_csv(args.answers)
    votes, total = Counter(), 0
    for q, info in key.items():
        if q not in df.columns:
            continue
        for ans in df[q].dropna():
            letter = str(ans).strip().upper()[:1]
            if letter in info["letters"]:
                votes[info["letters"][letter]] += 1
                total += 1
    print(f"{total} votes from {len(df)} participants")
    for m, v in votes.most_common():
        print(f"{m:15s} {v:4d}  {100 * v / max(total, 1):5.1f}%")


if __name__ == "__main__":
    main()

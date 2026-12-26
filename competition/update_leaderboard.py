
"""Insert or update a team's leaderboard entry."""

from __future__ import annotations

import argparse
import csv
import math

from datetime import datetime, timezone
from pathlib import Path


LEADERBOARD = (
    Path(__file__).resolve().parent
    / "leaderboard"
    / "leaderboard.csv"
)

FIELDS = [
    "rank",
    "team",
    "model",
    "description",
    "map_50_95",
    "submission_date",
    "submitter",
    "pr_number"
]


def update(args):

    rows = []

    if LEADERBOARD.exists():

        with LEADERBOARD.open(
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)

            if reader.fieldnames and reader.fieldnames != FIELDS:
                raise ValueError(
                    "Leaderboard CSV has an unexpected header."
                )

            rows = list(reader)

    # One current entry per team.
    rows = [
        row for row in rows
        if row.get("team", "").casefold()
        != args.team.casefold()
    ]

    rows.append({
        "rank": "",
        "team": args.team,
        "model": args.model,
        "description": args.description,
        "map_50_95": f"{args.map_50_95:.6f}",
        "submission_date": datetime.now(
            timezone.utc
        ).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "submitter": args.submitter,
        "pr_number": str(args.pr_number)
    })

    # Higher mAP is better.
    rows.sort(
        key=lambda row: (
            -float(row["map_50_95"]),
            row["team"].casefold()
        )
    )

    for rank, row in enumerate(rows, start=1):
        row["rank"] = str(rank)

    LEADERBOARD.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with LEADERBOARD.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=FIELDS
        )

        writer.writeheader()
        writer.writerows(rows)

    rank = next(
        i for i, row in enumerate(rows, start=1)
        if row["team"].casefold() == args.team.casefold()
    )

    print(
        f"Leaderboard updated: {args.team} "
        f"(rank {rank})"
    )


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument("--team", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--description", default="")
    parser.add_argument("--map-50-95", type=float, required=True)
    parser.add_argument("--submitter", default="")
    parser.add_argument("--pr-number", type=int, required=True)

    args = parser.parse_args()

    if (
        not math.isfinite(args.map_50_95)
        or not 0.0 <= args.map_50_95 <= 1.0
    ):
        raise ValueError(
            "mAP must be between 0 and 1."
        )

    if (
        not args.team.strip()
        or len(args.team) > 40
        or not args.model.strip()
        or len(args.model) > 100
        or len(args.description) > 500
    ):
        raise ValueError(
            "Metadata field is empty or exceeds its allowed length."
        )

    update(args)


if __name__ == "__main__":
    main()

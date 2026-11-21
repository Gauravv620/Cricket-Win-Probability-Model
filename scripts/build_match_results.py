"""
Build an IPL match-level master CSV from Cricsheet, with verified exceptions.

Run from project root:
    python scripts/build_match_results.py

Output:
    data/ipl/match_results.csv

The existing all_matches.csv is only used to cross-check coverage. It is not
merged into the master, and the Random Forest model is not modified.

Match-count guidance:
- Count distinct fixtures by team and season.
- Exclude status='abandoned_voided_rescheduled' from official fixture counts,
  because that match was voided and replayed under a new fixture.
- No-result matches that officially awarded points remain fixtures.
- Season completeness should still be checked against official schedules.
"""

import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

BALL_FILE = ROOT / "data" / "ipl" / "all_matches.csv"
OUT_FILE = ROOT / "data" / "ipl" / "match_results.csv"

CRICSHEET_URL = "https://cricsheet.org/downloads/ipl_json.zip"


# Matches that may not be represented in the ball-by-ball archive.
NO_DELIVERY_MATCHES = [
    {
        "match_id": "IPL_2024_GT_KKR_2024-05-13",
        "season": "2024",
        "date": "2024-05-13",
        "team1": "Gujarat Titans",
        "team2": "Kolkata Knight Riders",
        "venue": "Narendra Modi Stadium, Ahmedabad",
        "result": "Abandoned without a ball being bowled",
        "status": "abandoned_no_delivery",
        "source": "Official IPL match report",
    },
    {
        "match_id": "IPL_2024_SRH_GT_2024-05-16",
        "season": "2024",
        "date": "2024-05-16",
        "team1": "Sunrisers Hyderabad",
        "team2": "Gujarat Titans",
        "venue": "Rajiv Gandhi International Stadium, Hyderabad",
        "result": "Abandoned without a ball being bowled",
        "status": "abandoned_no_delivery",
        "source": "Official IPL schedule/results",
    },
    {
        "match_id": "IPL_2024_RR_KKR_2024-05-19",
        "season": "2024",
        "date": "2024-05-19",
        "team1": "Rajasthan Royals",
        "team2": "Kolkata Knight Riders",
        "venue": "Barsapara Cricket Stadium, Guwahati",
        "result": "Abandoned due to rain",
        "status": "abandoned_no_delivery",
        "source": "Official IPL schedule/results",
    },
    {
        "match_id": "IPL_2025_RCB_KKR_2025-05-17",
        "season": "2025",
        "date": "2025-05-17",
        "team1": "Royal Challengers Bengaluru",
        "team2": "Kolkata Knight Riders",
        "venue": "M. Chinnaswamy Stadium, Bengaluru",
        "result": "Abandoned without a ball being bowled",
        "status": "abandoned_no_delivery",
        "source": "Official IPL match centre",
    },
]


# Normalize historical team names to current names.
TEAM_ALIASES = {
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Royal Challengers Bengaluru": "Royal Challengers Bengaluru",
    "Delhi Daredevils": "Delhi Capitals",
    "Delhi Capitals": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Punjab Kings": "Punjab Kings",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


COLUMNS = [
    "match_id",
    "season",
    "date",
    "team1",
    "team2",
    "venue",
    "result",
    "status",
    "source",
]


def norm_team(name):
    """Normalize a team name."""
    if not name:
        return ""

    name = re.sub(r"\s+", " ", str(name)).strip()

    return TEAM_ALIASES.get(name, name)


def season_from_date(date_value):
    """Get the calendar year from a date."""
    dt = pd.to_datetime(date_value, errors="coerce")

    if pd.notna(dt):
        return str(dt.year)

    return ""


def match_key(row):
    """Identify a match by date and the two normalized team names."""
    date = str(row["date"])[:10]

    teams = sorted(
        [
            norm_team(row["team1"]),
            norm_team(row["team2"]),
        ]
    )

    return date, "|".join(teams)


def download_cricsheet():
    """Download and parse Cricsheet's IPL JSON archive."""
    print("Downloading Cricsheet IPL JSON archive...")

    request = urllib.request.Request(
        CRICSHEET_URL,
        headers={
            "User-Agent": "IPL-local-data-builder/1.0"
        },
    )

    with urllib.request.urlopen(request, timeout=90) as response:
        payload = response.read()

    rows = []

    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        json_files = [
            name
            for name in archive.namelist()
            if name.lower().endswith(".json")
        ]

        for name in json_files:
            try:
                raw_data = archive.read(name).decode("utf-8")
                obj = json.loads(raw_data)

            except (ValueError, UnicodeDecodeError):
                print(f"WARNING: Could not parse {name}")
                continue

            info = obj.get("info", {})

            dates = info.get("dates") or []
            date = str(dates[0])[:10] if dates else ""

            teams = info.get("teams") or []

            if not date or len(teams) < 2:
                continue

            season = str(
                info.get("season")
                or season_from_date(date)
            )

            venue = info.get("venue") or ""

            outcome = info.get("outcome") or {}
            winner = outcome.get("winner", "")
            by = outcome.get("by") or {}

            result = ""

            if winner:
                result = f"{winner} won"

            if by:
                detail_type, detail_value = next(iter(by.items()))

                if result:
                    result += f" by {detail_value} {detail_type}"
                else:
                    result = f"{detail_value} {detail_type}"

            rows.append(
                {
                    "match_id": f"cricsheet_{Path(name).stem}",
                    "season": season,
                    "date": date,
                    "team1": norm_team(teams[0]),
                    "team2": norm_team(teams[1]),
                    "venue": venue,
                    "result": result,
                    "status": "cricsheet_match",
                    "source": "Cricsheet IPL JSON",
                }
            )

    return rows


def load_ball_keys():
    """
    Read existing ball-by-ball data to cross-check match coverage.

    These rows are not added to the master CSV.
    """
    if not BALL_FILE.exists():
        print(
            f"WARNING: {BALL_FILE} not found. "
            "Skipping local coverage check."
        )
        return set()

    df = pd.read_csv(BALL_FILE, low_memory=False)

    required = {
        "match_id",
        "start_date",
        "batting_team",
        "bowling_team",
    }

    if not required.issubset(df.columns):
        print(
            "WARNING: all_matches.csv is missing columns "
            "needed for the coverage check."
        )
        return set()

    local_keys = set()

    for _, group in df.groupby("match_id", dropna=True):
        first = group.iloc[0]

        teams = []

        for column in ("batting_team", "bowling_team"):
            values = group[column].dropna().astype(str)

            for value in values:
                team = norm_team(value)

                if team and team not in teams:
                    teams.append(team)

        if len(teams) < 2:
            continue

        row = {
            "date": str(first["start_date"])[:10],
            "team1": teams[0],
            "team2": teams[1],
        }

        local_keys.add(match_key(row))

    return local_keys


def apply_known_2025_statuses(df):
    """Label known 2025 no-result and voided fixtures accurately."""
    df["_key"] = df.apply(match_key, axis=1)

    # Punjab Kings vs Kolkata Knight Riders, 26 April 2025.
    # The match was abandoned after play began and had no result.
    known_no_results = [
        {
            "date": "2025-04-26",
            "team1": "Kolkata Knight Riders",
            "team2": "Punjab Kings",
            "result": "No result; abandoned after play began",
        },
        {
            "date": "2025-05-05",
            "team1": "Sunrisers Hyderabad",
            "team2": "Delhi Capitals",
            "result": "No result; abandoned due to rain",
        },
    ]

    for item in known_no_results:
        key = match_key(item)
        mask = df["_key"] == key

        if mask.any():
            df.loc[mask, "result"] = item["result"]
            df.loc[mask, "status"] = "no_result_abandoned"
            df.loc[mask, "source"] = "Official IPL match report"

    # Punjab Kings vs Delhi Capitals, 8 May 2025.
    # This fixture was voided and replayed on 24 May.
    # Retain it for auditing, but exclude it from official fixture counts.
    voided = {
        "date": "2025-05-08",
        "team1": "Punjab Kings",
        "team2": "Delhi Capitals",
    }

    mask = df["_key"] == match_key(voided)

    if mask.any():
        df.loc[mask, "result"] = (
            "Abandoned and voided; replayed on 24 May 2025"
        )
        df.loc[mask, "status"] = "abandoned_voided_rescheduled"
        df.loc[mask, "source"] = (
            "Official IPL revised schedule/results"
        )

    # Delhi Capitals vs Rajasthan Royals, 16 April 2025.
    # The match was tied and decided by a Super Over.
    dc_rr = {
        "date": "2025-04-16",
        "team1": "Delhi Capitals",
        "team2": "Rajasthan Royals",
    }

    mask = df["_key"] == match_key(dc_rr)

    if mask.any():
        df.loc[mask, "result"] = (
            "Delhi Capitals won the Super Over after a tie"
        )
        df.loc[mask, "status"] = "completed_super_over"
        df.loc[mask, "source"] = "Official IPL match report"

    return df.drop(columns="_key")


def main():
    """Build and save the match-level master CSV."""

    # Download Cricsheet as the primary match-level source.
    try:
        rows = download_cricsheet()

        if not rows:
            raise RuntimeError(
                "The Cricsheet archive contained no match records."
            )

    except Exception as exc:
        raise SystemExit(
            "\nERROR: Could not download Cricsheet data.\n"
            f"Reason: {exc}\n"
            "Check your internet connection and run the script again. "
            "No new output was written."
        )

    print(f"Read {len(rows)} Cricsheet match records.")

    df = pd.DataFrame(rows, columns=COLUMNS)

    # Normalize fields.
    df["date"] = df["date"].astype(str).str[:10]
    df["team1"] = df["team1"].map(norm_team)
    df["team2"] = df["team2"].map(norm_team)

    # Remove duplicate records from the primary source.
    df["_key"] = df.apply(match_key, axis=1)

    duplicate_count = int(df.duplicated("_key").sum())

    if duplicate_count:
        print(
            f"Removing {duplicate_count} duplicate "
            "Cricsheet records."
        )

    df = df.drop_duplicates("_key", keep="first").drop(
        columns="_key"
    )

    existing_keys = {
        match_key(row)
        for row in df.to_dict("records")
    }

    # Add verified no-delivery matches only when absent.
    supplements_added = 0

    for supplement in NO_DELIVERY_MATCHES:
        item = {
            **supplement,
            "team1": norm_team(supplement["team1"]),
            "team2": norm_team(supplement["team2"]),
        }

        key = match_key(item)

        if key not in existing_keys:
            df = pd.concat(
                [
                    df,
                    pd.DataFrame([item], columns=COLUMNS),
                ],
                ignore_index=True,
            )

            existing_keys.add(key)
            supplements_added += 1

    print(
        "Verified no-delivery supplements added: "
        f"{supplements_added}"
    )

    # Apply known 2025 match-status corrections.
    df = apply_known_2025_statuses(df)

    # Cross-check the master against the user's ball-by-ball CSV.
    local_keys = load_ball_keys()

    master_keys = {
        match_key(row)
        for row in df.to_dict("records")
    }

    if local_keys:
        missing_from_master = local_keys - master_keys

        if missing_from_master:
            print(
                "\nWARNING: "
                f"{len(missing_from_master)} local matches "
                "could not be matched by date and team names."
            )

            print(
                "Possible causes include team-name differences, "
                "date differences, or missing Cricsheet records."
            )

            print("First 20 unmatched local keys:")

            for key in sorted(missing_from_master)[:20]:
                print("  ", key)

        else:
            print(
                "\nCoverage check: every local ball-by-ball "
                "match matched a master row."
            )

    # Select the final columns and sort.
    df = df[COLUMNS].copy()

    df["season"] = df["season"].astype(str)

    df = df.sort_values(
        ["season", "date", "team1"],
        kind="stable",
    )

    # Save output.
    OUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        OUT_FILE,
        index=False,
        encoding="utf-8",
    )

    print("\nMaster CSV saved successfully:")
    print(OUT_FILE)

    print(f"\nTotal unique match rows: {len(df)}")

    print("\nMatch rows by season:")
    print(df.groupby("season").size().to_string())

    print("\nStatus counts:")
    print(df["status"].value_counts().to_string())

    print(
        "\nIMPORTANT: These counts are based on Cricsheet "
        "plus verified supplements. They are not proof that "
        "every official IPL fixture is present. Compare them "
        "with official season schedules before using them "
        "for final match-count answers."
    )

    print(
        "\nFor official fixture counts, exclude rows where status is "
        "'abandoned_voided_rescheduled'. No-result fixtures that awarded "
        "points remain valid fixtures. Validate all seasons against official "
        "schedules before treating the file as complete."
    )


if __name__ == "__main__":
    main()
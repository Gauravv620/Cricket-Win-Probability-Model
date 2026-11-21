"""Dataset-backed IPL query engine.

Uses the local ball-by-ball CSV for verified statistics. Supports flexible
wording for season lists, match counts (overall/by team), top batter runs,
credited wickets, and individual player totals. Unsupported requests return None
so the caller can use the local LLM for general cricket knowledge.
"""
from functools import lru_cache
from pathlib import Path
import re
import unicodedata

import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parent
IPL_CSV = PROJECT_DIR / "data" / "ipl" / "all_matches.csv"
MATCHES_CSV = PROJECT_DIR / "data" / "ipl" / "match_results.csv"
VOIDED_STATUS = "abandoned_voided_rescheduled"

TEAM_ALIASES = {
    "Chennai Super Kings": ["chennai super kings", "csk", "super kings"],
    "Delhi Capitals": ["delhi capitals", "dc", "delhi daredevils"],
    "Gujarat Titans": ["gujarat titans", "gt"],
    "Kolkata Knight Riders": ["kolkata knight riders", "kkr", "knight riders"],
    "Lucknow Super Giants": ["lucknow super giants", "lsg"],
    "Mumbai Indians": ["mumbai indians", "mi"],
    "Punjab Kings": ["punjab kings", "pbks", "kings xi punjab", "kxip"],
    "Rajasthan Royals": ["rajasthan royals", "rr"],
    "Royal Challengers Bengaluru": [
        "royal challengers bengaluru", "royal challengers bangalore", "rcb"
    ],
    "Sunrisers Hyderabad": ["sunrisers hyderabad", "srh"],
    "Deccan Chargers": ["deccan chargers"],
    "Kochi Tuskers Kerala": ["kochi tuskers kerala"],
    "Pune Warriors": ["pune warriors"],
    "Rising Pune Supergiants": ["rising pune supergiants", "rising pune supergiant", "rps"],
    "Gujarat Lions": ["gujarat lions", "gl"],
}


# Common full-name spellings mapped to the abbreviated names used in the CSV.
# Targets are still checked against names present in the loaded dataset.
PLAYER_ALIASES = {
    "virat kohli": ["v kohli", "virat kohli"],
    "david warner": ["da warner", "david warner"],
    "yuzvendra chahal": ["ys chahal", "yuzvendra chahal"],
    "ravichandran ashwin": ["r ashwin", "ravichandran ashwin"],
    "rohit sharma": ["rg sharma", "rohit sharma"],
    "shikhar dhawan": ["s dhawan", "shikhar dhawan"],
    "jasprit bumrah": ["jj bumrah", "jasprit bumrah"],
    "hardik pandya": ["hh pandya", "hardik pandya"],
    "ms dhoni": ["ms dhoni", "mahendra singh dhoni"],
    "mahendra singh dhoni": ["ms dhoni", "mahendra singh dhoni"],
}

EXCLUDED_BOWLER_DISMISSALS = {
    "run out", "retired hurt", "retired out", "obstructing the field"
}


def _normalize(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = value.replace("’", "'")
    value = re.sub(r"[^\w/.' -]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


@lru_cache(maxsize=1)
def load_ipl_data():
    """Load and lightly normalize the ball-by-ball CSV once per process."""
    if not IPL_CSV.exists():
        raise FileNotFoundError(f"IPL dataset not found: {IPL_CSV}")
    df = pd.read_csv(IPL_CSV, low_memory=False)
    for column in ("runs_off_bat", "extras", "match_id", "innings", "runs_off_bat"):
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
    if "season" not in df.columns:
        raise ValueError("The IPL CSV does not contain a 'season' column.")
    df["_season_normalized"] = (
        df["season"].astype("string").str.strip().str.replace(r"\.0$", "", regex=True)
    )
    for col in ("batting_team", "bowling_team", "striker", "bowler", "wicket_type"):
        if col in df.columns:
            df[f"_{col}_norm"] = df[col].astype("string").fillna("").map(_normalize)
    return df


@lru_cache(maxsize=1)
def load_match_results():
    """Load the match-level master CSV and normalize its team/season/status fields."""
    if not MATCHES_CSV.exists():
        raise FileNotFoundError(f"IPL match master CSV not found: {MATCHES_CSV}")
    matches = pd.read_csv(MATCHES_CSV, low_memory=False)
    # Accept common column-name variants from the master CSV builder.
    aliases = {
        "season": ("season", "season_year"),
        "team1": ("team1", "team_1", "team_a", "first_team", "team"),
        "team2": ("team2", "team_2", "team_b", "second_team", "opponent"),
        "status": ("status", "match_status"),
    }
    lower_to_original = {str(c).strip().casefold(): c for c in matches.columns}
    for target, candidates in aliases.items():
        if target not in matches.columns:
            for candidate in candidates:
                original = lower_to_original.get(candidate.casefold())
                if original is not None:
                    matches[target] = matches[original]
                    break
    missing = [c for c in ("season", "team1", "team2") if c not in matches.columns]
    if missing:
        raise ValueError(
            f"{MATCHES_CSV.name} is missing required columns {missing}. "
            f"Available columns: {list(matches.columns)}"
        )
    matches["season"] = matches["season"].astype("string").str.strip().str.replace(r"\\.0$", "", regex=True)
    matches["_season_normalized"] = matches["season"]
    matches["_team1_norm"] = matches["team1"].fillna("").map(_normalize)
    matches["_team2_norm"] = matches["team2"].fillna("").map(_normalize)
    if "status" not in matches.columns:
        matches["status"] = ""
    matches["_status_norm"] = matches["status"].fillna("").map(_normalize)
    if "stage" in matches.columns:
        matches["_stage_norm"] = matches["stage"].fillna("").map(_normalize)
    else:
        matches["_stage_norm"] = ""
    # The rescheduled/voided abandoned fixture is retained for audit but not
    # counted as an official fixture in match totals.
    return matches


def _master_season_data(question, master, fallback_season=None):
    season = _season_label_for_question(question, master)
    if season is None:
        season = fallback_season
    if season is None:
        return master[master["_status_norm"] != VOIDED_STATUS], None
    if str(season).startswith("__NOT_FOUND__:"):
        return master.iloc[0:0], str(season).split(":", 1)[1]
    selected = master[master["_season_normalized"] == str(season)]
    selected = selected[selected["_status_norm"] != VOIDED_STATUS]
    return selected, str(season)


def _master_team_mask(data, team):
    aliases = {_normalize(team), *(_normalize(a) for a in TEAM_ALIASES.get(team, []))}
    if team == "Royal Challengers Bengaluru":
        aliases.update({"royal challengers bangalore", "royal challengers bengaluru"})
    if team == "Delhi Capitals":
        aliases.update({"delhi daredevils", "delhi capitals"})
    if team == "Punjab Kings":
        aliases.update({"kings xi punjab", "punjab kings"})
    return data["_team1_norm"].isin(aliases) | data["_team2_norm"].isin(aliases)


def _master_match_count_answer(question, master, team=None):
    data, season = _master_season_data(question, master)
    if str(season).startswith("__NOT_FOUND__:"):
        return f"No match records were found for IPL season {season} in the match master CSV."
    if team:
        count = int(_master_team_mask(data, team).sum())
        if count == 0:
            return f"No matches involving {team} were found {_season_description(season)} in the match master CSV."
        return f"The local match master contains {count} match records involving {team} {_season_description(season)}. This total includes recorded playoffs and abandoned/no-result fixtures where present; use league-stage-only wording if you want league matches only."
    return f"The local match master contains {len(data)} match records {_season_description(season)}. Coverage and fixture status depend on the local dataset."


def _season_label_for_question(text, df):
    """Resolve a year/range to the season labels present in the dataset."""
    match = re.search(r"\b(20\d{2})(?:\s*/\s*(\d{2}|20\d{2}))?\b", text)
    if not match:
        return None
    year = match.group(1)
    requested = re.sub(r"\s+", "", match.group(0))
    labels = [str(x) for x in df["_season_normalized"].dropna().unique()]
    if requested in labels:
        return requested
    starts = [s for s in labels if re.match(rf"^{re.escape(year)}(?:$|/)", s)]
    if starts:
        return sorted(starts)[0]
    yy = year[-2:]
    ends = [s for s in labels if re.search(rf"/\s*{re.escape(yy)}$", s) or re.search(rf"/\s*{re.escape(year)}$", s)]
    if ends:
        return sorted(ends)[0]
    return f"__NOT_FOUND__:{year}"


def _season_filtered_data(question, df):
    season = _season_label_for_question(question, df)
    if season is None:
        return df, None, None
    if season.startswith("__NOT_FOUND__:"):
        year = season.split(":", 1)[1]
        return df.iloc[0:0], year, f"No records for IPL season {year} were found in the local CSV."
    filtered = df[df["_season_normalized"] == season]
    if filtered.empty:
        return filtered, season, f"No records were found for IPL season {season}."
    return filtered, season, None


def _season_description(season):
    return f"in IPL season {season}" if season else "across all seasons in the dataset"


def _find_team(text):
    """Find a team alias as a whole phrase; prefer longer aliases over abbreviations."""
    candidates = []
    for canonical, aliases in TEAM_ALIASES.items():
        for alias in aliases:
            candidates.append((alias, canonical))
    for alias, canonical in sorted(candidates, key=lambda item: len(item[0]), reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text):
            return canonical
    # Also accept exact canonical names that may not be in aliases.
    return None


def _team_row_mask(data, team):
    aliases = {_normalize(x) for x in TEAM_ALIASES.get(team, [])}
    aliases.add(_normalize(team))
    batting_col = data.get("_batting_team_norm", pd.Series("", index=data.index))
    bowling_col = data.get("_bowling_team_norm", pd.Series("", index=data.index))
    # Handle historic spelling/name variants within the source data.
    if team == "Royal Challengers Bengaluru":
        aliases.update({"royal challengers bangalore", "royal challengers bengaluru"})
    if team == "Delhi Capitals":
        aliases.add("delhi daredevils")
    if team == "Punjab Kings":
        aliases.add("kings xi punjab")
    return batting_col.isin(aliases) | bowling_col.isin(aliases)


def _top_runs(data, season, limit=10):
    if "striker" not in data.columns or "runs_off_bat" not in data.columns:
        return "The CSV is missing the batter or batter-runs columns needed for this query."
    stats = data.groupby("striker", dropna=True)["runs_off_bat"].sum().sort_values(ascending=False).head(limit)
    if stats.empty:
        return f"No batter-run records were found {_season_description(season)}."
    lines = [f"Top {len(stats)} run scorers {_season_description(season)} (batter runs):"]
    lines.extend(f"{i}. {player}: {int(runs)} runs" for i, (player, runs) in enumerate(stats.items(), 1))
    return "\n".join(lines)


def _credited_wickets_data(data):
    """Only count dismissals credited to the bowler, not blank delivery rows or run-outs."""
    if not {"wicket_type", "bowler"}.issubset(data.columns):
        return None
    dismissal = (
        data["_wicket_type_norm"].astype("string").fillna("").str.strip().str.casefold()
        if "_wicket_type_norm" in data.columns
        else data["wicket_type"].astype("string").fillna("").str.strip().str.casefold()
    )
    credited_types = {
        "bowled", "caught", "caught and bowled", "lbw", "stumped",
        "hit wicket", "hit the ball twice",
    }
    has_bowler = data["bowler"].astype("string").fillna("").str.strip().ne("")
    mask = dismissal.isin(credited_types) & has_bowler
    if "player_dismissed" in data.columns:
        mask &= data["player_dismissed"].astype("string").fillna("").str.strip().ne("")
    return data.loc[mask]


def _top_wickets(data, season, limit=10):
    credited = _credited_wickets_data(data)
    if credited is None:
        return "The CSV is missing the bowler or dismissal columns needed for this query."
    stats = credited.groupby("bowler")["wicket_type"].count().sort_values(ascending=False).head(limit)
    if stats.empty:
        return f"No credited-wicket records were found {_season_description(season)}."
    lines = [f"Top {len(stats)} bowlers by credited wickets {_season_description(season)}:"]
    lines.extend(f"{i}. {player}: {int(wickets)} wickets" for i, (player, wickets) in enumerate(stats.items(), 1))
    return "\n".join(lines)


def _fuzzy_player_match(query_token, player_surnames):
    """Check if query_token is a prefix of any surname (min 3 chars prefix match).

    Returns list of matching surnames.
    """
    if len(query_token) < 3:
        return []
    matches = [s for s in player_surnames if s.startswith(query_token)]
    return matches


# Common phonetic misspelling corrections for player names.
_PHONETIC_CORRECTIONS = {
    "kohly": "kohli",
    "bumra": "bumrah",
    "bumraah": "bumrah",
    "dhavhan": "dhawan",
    "dhawaan": "dhawan",
    "dhawhan": "dhawan",
    "tendulkr": "tendulkar",
    "tendulkkar": "tendulkar",
    "yuvraj": "yuvraj",
    "yuvi": "yuvraj",
    "dhoney": "dhoni",
    "dhoney": "dhoni",
    "gayle": "gayle",
    "rohitt": "rohit",
    "pandiya": "pandya",
    "pandyaa": "pandya",
    "pollard": "pollard",
    "malinga": "malinga",
}


def _find_player(text, data):
    """Find any player in the loaded dataset, supporting abbreviated/full names.

    Extended with fuzzy matching:
    1. Partial surname substring match (min 4 chars, unambiguous).
    2. Phonetic approximation via _PHONETIC_CORRECTIONS table.
    3. Prefix match via _fuzzy_player_match (min 3 chars, unambiguous).
    """
    columns = ("striker", "bowler", "non_striker", "player_dismissed")
    names = set()
    for col in columns:
        if col in data.columns:
            names.update(str(x).strip() for x in data[col].dropna().unique() if str(x).strip())
    q = _normalize(text)
    normalized = {_normalize(name): name for name in names}

    # Exact source-label match first, longest names first.
    for norm_name in sorted(normalized, key=len, reverse=True):
        if norm_name and re.search(r"(?<![a-z0-9])" + re.escape(norm_name) + r"(?![a-z0-9])", q):
            return normalized[norm_name]

    # Match full name to source labels such as "V Kohli", "YS Chahal", "S Gill".
    # Require surname and first-name initial(s); refuse ambiguous matches.
    ignored = {
        "how", "many", "runs", "run", "wickets", "wicket", "did", "does", "do",
        "take", "took", "score", "scored", "make", "made", "get", "got", "in",
        "ipl", "season", "during", "for", "the", "player", "stats", "statistics",
        "total", "most", "top", "who", "what", "is", "was", "are", "of", "by",
        "bowling", "batting", "against", "vs", "versus", "team", "match", "matches",
    }
    q_tokens = [x for x in re.findall(r"[a-z]+", q) if x not in ignored]
    candidates = []
    for name in names:
        tokens = re.findall(r"[a-z]+", _normalize(name))
        if len(tokens) < 2:
            continue
        surname = tokens[-1]
        if surname not in q_tokens:
            continue
        q_before = q_tokens[:q_tokens.index(surname)] if surname in q_tokens else []
        first = tokens[0]
        if not q_before:
            continue
        initials = "".join(t[0] for t in tokens[:-1])
        q_initials = "".join(t[0] for t in q_before if t)
        if first in q_before or (q_initials and initials.startswith(q_initials)):
            candidates.append(name)
    # De-duplicate names differing only by case and only return unambiguous result.
    candidates = sorted(set(candidates), key=str.casefold)
    if len(candidates) == 1:
        return candidates[0]

    # --- Fuzzy matching extensions ---

    # Build a surname → canonical name mapping from dataset names.
    surname_to_names: dict[str, list[str]] = {}
    for name in names:
        tokens = re.findall(r"[a-z]+", _normalize(name))
        if len(tokens) >= 2:
            sn = tokens[-1]
            surname_to_names.setdefault(sn, []).append(name)

    all_surnames = list(surname_to_names.keys())

    # Apply phonetic corrections to each query token before fuzzy checks.
    corrected_tokens = [_PHONETIC_CORRECTIONS.get(tok, tok) for tok in q_tokens]

    # 1. Partial surname substring match (min 4 chars, unambiguous).
    fuzzy_candidates: list[str] = []
    for tok in corrected_tokens:
        if len(tok) < 4:
            continue
        partial_matches = [sn for sn in all_surnames if tok in sn or sn in tok]
        for sn in partial_matches:
            fuzzy_candidates.extend(surname_to_names[sn])
    fuzzy_candidates = sorted(set(fuzzy_candidates), key=str.casefold)
    if len(fuzzy_candidates) == 1:
        return fuzzy_candidates[0]

    # 2. Prefix match via _fuzzy_player_match (min 3 chars, unambiguous).
    prefix_candidates: list[str] = []
    for tok in corrected_tokens:
        prefix_matches = _fuzzy_player_match(tok, all_surnames)
        for sn in prefix_matches:
            prefix_candidates.extend(surname_to_names[sn])
    prefix_candidates = sorted(set(prefix_candidates), key=str.casefold)
    if len(prefix_candidates) == 1:
        return prefix_candidates[0]

    return None


def _requested_limit(text, default=10):
    patterns = [r"\btop\s+(\d{1,2})\b", r"\bfirst\s+(\d{1,2})\b", r"\b(\d{1,2})\s+(?:best|top|leading)\b"]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return max(1, min(50, int(match.group(1))))
    if re.search(r"\b(top|leaders?|leading|most|highest|maximum|max)\b", text):
        return default
    return default



def _teams_in_data(data):
    """Return distinct team names actually present in the selected CSV rows."""
    values = set()
    for column in ("batting_team", "bowling_team"):
        if column in data.columns:
            values.update(
                str(value).strip()
                for value in data[column].dropna().unique()
                if str(value).strip()
            )
    # Normalize known spelling/name variants for counting while retaining
    # the source's season-specific names for display.
    return sorted(values, key=str.casefold)


def _canonical_team_for_data_name(name):
    """Map a source team name to its canonical alias group, if known."""
    normalized = _normalize(name)
    for canonical, aliases in TEAM_ALIASES.items():
        candidates = {_normalize(canonical), *(_normalize(alias) for alias in aliases)}
        if normalized in candidates:
            return canonical
    return name


def _distinct_season_teams(data):
    """Deduplicate historical spelling variants into one franchise per season."""
    result = {}
    for raw_name in _teams_in_data(data):
        canonical = _canonical_team_for_data_name(raw_name)
        # For historic franchises, prefer the name present in the source data
        # so season-specific results (e.g. Kings XI Punjab in 2020) stay accurate.
        result.setdefault(canonical, raw_name)
    return sorted(result.values(), key=str.casefold)


def _teams_question_answer(data, season, text):
    """Answer season-specific team count/list questions from CSV rows."""
    if not {"batting_team", "bowling_team"}.intersection(data.columns):
        return "The CSV is missing the batting_team and bowling_team columns needed to list teams."
    teams = _distinct_season_teams(data)
    if not teams:
        return f"No team records were found {_season_description(season)} in the local dataset."
    count_intent = bool(re.search(r"\b(how many|number of|count|total)\b", text))
    list_intent = bool(re.search(r"\b(list|name|names|which|what|give|show|tell me|identify)\b", text))
    asks_team_count = bool(re.search(r"\b(team|teams|franchises)\b", text)) and (
        count_intent or re.search(r"\bhow many\b", text)
    )
    asks_team_list = bool(re.search(r"\b(team|teams|franchises)\b", text)) and list_intent
    if asks_team_count:
        return f"There were {len(teams)} teams participating {_season_description(season)}, according to the local IPL dataset."
    if asks_team_list:
        return f"Teams participating {_season_description(season)} ({len(teams)}):\n" + "\n".join(
            f"{i}. {name}" for i, name in enumerate(teams, 1)
        )
    return None



def _team_participation_answer(question, master):
    """Answer whether a named franchise participated in a requested IPL season."""
    text = _normalize(question)
    team = _find_team(text)

    # Season-specific squad and head-to-head score questions must be handled
    # before broad team-run totals, otherwise they collapse into season totals.
    # These helpers need the ball-by-ball data, so load it here.
    if team:
        try:
            bb_df = load_ipl_data()
            bb_data, bb_season, _bb_err = _season_filtered_data(text, bb_df)
        except Exception:
            bb_data, bb_season = None, None
        if bb_data is not None:
            squad_answer = _team_squad_answer(text, bb_data, bb_season, team)
            if squad_answer is not None:
                return squad_answer
            h2h_answer = _head_to_head_score_answer(text, bb_data, bb_season, team)
            if h2h_answer is not None:
                return h2h_answer
    if not team:
        return None

    participation_intent = bool(re.search(
        r"\b(participat(?:e|ed|ing|ion)|play(?:ed)?|take part|involved)\b", text
    ))
    if not participation_intent:
        return None

    data, season = _master_season_data(text, master)
    if season is None:
        return "Please specify an IPL season so I can check the match master CSV."
    if str(season).startswith("__NOT_FOUND__:"):
        return f"No match records were found for IPL season {season} in the match master CSV."

    # Franchise history takes precedence over a missing local CSV row.
    # Gujarat Titans first competed in IPL 2022; Gujarat Lions was a different franchise.
    if team == "Gujarat Titans":
        try:
            season_year = int(str(season)[:4])
        except ValueError:
            season_year = None
        if season_year is not None and season_year < 2022:
            return f"No. Gujarat Titans did not participate in IPL season {season}; the franchise began playing in 2022. Gujarat Lions was a separate franchise."

    count = int(_master_team_mask(data, team).sum())
    if count:
        return (
            f"Yes. {team} appears in the local match master for IPL season {season}, "
            f"with {count} match records. This is a dataset count, not a league-stage-only count."
        )
    return (
        f"No match records involving {team} were found in the local match master for IPL season {season}. "
        "This means the local file does not record the team for that season; it is not, by itself, proof of official non-participation."
    )


def _league_stage_match_count_answer(question, master, team):
    """Count league-stage matches using explicit stage metadata in the master CSV."""
    text = _normalize(question)
    league_only = bool(re.search(
        r"\b(league[- ]stage|league matches only|league stage only|regular season|excluding playoffs?|without playoffs?|league[- ]stage only)\b",
        text,
    ))
    if not league_only or not team:
        return None

    data, season = _master_season_data(text, master)
    if season is None:
        return "Please specify an IPL season for a league-stage-only match count."
    if str(season).startswith("__NOT_FOUND__:"):
        return f"No match records were found for IPL season {season} in the match master CSV."
    if "_stage_norm" not in data.columns or not data["_stage_norm"].eq("league").any():
        return (
            f"The match master does not contain usable stage labels for IPL season {season}. "
            "Update match_results.csv with the staged master file before asking for league-stage-only counts."
        )

    league_data = data[data["_stage_norm"] == "league"]
    count = int(_master_team_mask(league_data, team).sum())
    return f"{team} played {count} league-stage matches in IPL season {season}, according to the staged local match master."



def _team_squad_answer(question, data, season, team):
    """List players recorded for a franchise in the requested season."""
    if not team or not re.search(r"\b(squad|players?|playing\s+xi|line[- ]?up|roster)\b", question):
        return None
    mask = _team_row_mask(data, team)
    rows = data.loc[mask]
    if rows.empty:
        return f"No player records for {team} were found {_season_description(season)} in the local ball-by-ball dataset."
    players = set()
    team_aliases = {_normalize(team), *(_normalize(x) for x in TEAM_ALIASES.get(team, []))}
    batting_rows = rows[rows["_batting_team_norm"].isin(team_aliases)] if "_batting_team_norm" in rows.columns else rows.iloc[0:0]
    bowling_rows = rows[rows["_bowling_team_norm"].isin(team_aliases)] if "_bowling_team_norm" in rows.columns else rows.iloc[0:0]
    for col in ("striker", "non_striker", "player_dismissed"):
        if col in batting_rows.columns:
            players.update(str(v).strip() for v in batting_rows[col].dropna().unique() if str(v).strip())
    if "bowler" in bowling_rows.columns:
        players.update(str(v).strip() for v in bowling_rows["bowler"].dropna().unique() if str(v).strip())
    if not players:
        return f"No player names were found for {team} {_season_description(season)}."
    return (f"Players recorded for {team} {_season_description(season)} ({len(players)} unique names). "
            "This is the list of players appearing in the local ball-by-ball data, not necessarily the full registered squad:\n"
            + "\n".join(f"- {p}" for p in sorted(players, key=str.casefold)))


def _head_to_head_score_answer(question, data, season, team):
    """Return match-by-match innings totals for a named team versus a named opponent."""
    score_intent = bool(re.search(r"\b(score|scores|total|runs|result|results|how many runs)\b", question))
    opponent = _find_team_opponent(question, team)
    if not team or not opponent or team == opponent or not score_intent:
        return None
    if not {"match_id", "batting_team", "runs_off_bat"}.issubset(data.columns):
        return None
    rows = data.copy()
    rows["_team_norm_local"] = rows["batting_team"].fillna("").map(_normalize)
    team_aliases = {_normalize(team), *(_normalize(x) for x in TEAM_ALIASES.get(team, []))}
    opp_aliases = {_normalize(opponent), *(_normalize(x) for x in TEAM_ALIASES.get(opponent, []))}
    # Ball-by-ball batting totals include batter runs plus extras.
    rows["_bat_runs"] = pd.to_numeric(rows["runs_off_bat"], errors="coerce").fillna(0)
    if "extras" in rows.columns:
        rows["_bat_runs"] += pd.to_numeric(rows["extras"], errors="coerce").fillna(0)
    relevant = rows[rows["_team_norm_local"].isin(team_aliases | opp_aliases)]
    if relevant.empty:
        return f"No head-to-head innings records were found for {team} versus {opponent} {_season_description(season)}."
    totals = relevant.groupby(["match_id", "_team_norm_local"], dropna=True)["_bat_runs"].sum().reset_index()
    selected = totals[totals["_team_norm_local"].isin(team_aliases | opp_aliases)]
    # Need only matches in which both teams appear as batting sides.
    present = selected.groupby("match_id")["_team_norm_local"].nunique()
    valid_ids = set(present[present >= 2].index)
    selected = selected[selected["match_id"].isin(valid_ids)]
    if selected.empty:
        return f"No complete head-to-head innings pairs were found for {team} versus {opponent} {_season_description(season)}."
    output = []
    for match_id, group in selected.groupby("match_id"):
        score_map = dict(zip(group["_team_norm_local"], group["_bat_runs"].astype(int)))
        tscore = sum(v for k, v in score_map.items() if k in team_aliases)
        oscore = sum(v for k, v in score_map.items() if k in opp_aliases)
        output.append((match_id, tscore, oscore))
    lines = [f"Recorded match innings totals: {team} versus {opponent} {_season_description(season)} "
             f"({len(output)} matches; local ball-by-ball data)."]
    for i, (match_id, a, b) in enumerate(sorted(output, key=lambda x: str(x[0])), 1):
        lines.append(f"{i}. Match {match_id}: {team} {a}; {opponent} {b}")
    return "\n".join(lines)


def _find_team_opponent(question, team):
    found = []
    q = _normalize(question)
    for canonical, aliases in TEAM_ALIASES.items():
        if canonical == team:
            continue
        if any(re.search(r"(?<![a-z0-9])" + re.escape(_normalize(alias)) + r"(?![a-z0-9])", q)
               for alias in [canonical, *aliases]):
            found.append(canonical)
    return found[0] if len(set(found)) == 1 else None

def get_ipl_data_answer(question):
    """Return a data-backed answer for supported IPL stats; otherwise None."""
    if not isinstance(question, str) or not question.strip():
        return None
    text = _normalize(question)
    df = load_ipl_data()
    data, season, season_error = _season_filtered_data(text, df)

    stats_terms = re.search(
        r"\b(ipl|runs?|scorers?|score|wickets?|bowler|bowlers|batter|batsman|matches?|games?|season|player|players|team|teams|wins?|won|venue|venues|economy|strike rate|average|final|innings)\b",
        text,
    )
    if season_error and stats_terms:
        return season_error

    # List seasons in the actual CSV.
    if re.search(r"\b(which|what|list|show|available)\b.*\bseasons?\b|\bseasons?\b.*\b(dataset|available|csv)\b", text):
        seasons = [str(x) for x in df["_season_normalized"].dropna().unique()]
        seasons.sort(key=lambda s: (int(re.match(r"\d{4}", s).group()) if re.match(r"\d{4}", s) else 0, s))
        return "Seasons in the dataset: " + ", ".join(seasons)

    # Squad / head-to-head score queries for a named team (direct path without
    # needing a "participat" keyword).
    early_team = _find_team(text)
    if early_team:
        squad_answer = _team_squad_answer(text, data, season, early_team)
        if squad_answer is not None:
            return squad_answer
        h2h_answer = _head_to_head_score_answer(text, data, season, early_team)
        if h2h_answer is not None:
            return h2h_answer

    # Answer historical team-participation questions from the match master CSV
    # before allowing the local LLM to answer from general knowledge.
    if re.search(r"\b(participat(?:e|ed|ing|ion)|take part|involved)\b", text):
        participation_answer = _team_participation_answer(text, load_match_results())
        if participation_answer is not None:
            return participation_answer

    # Season-specific team count/list must come from the selected CSV season.
    team_question = bool(re.search(r"\b(team|teams|franchises)\b", text))
    if team_question and (
        re.search(r"\b(how many|number of|count|total)\b", text)
        or re.search(r"\b(list|name|names|which|what|give|show|tell me|identify)\b", text)
    ):
        team_answer = _teams_question_answer(data, season, text)
        if team_answer is not None:
            return team_answer

    # Handle two-team comparisons BEFORE the single-team match-count handler.
    # Otherwise the first recognized team would cause an early return.
    comparison_requested = bool(re.search(r"\b(compare|versus|vs)\b", text))
    match_or_game_question = bool(re.search(r"\b(matches?|games?|appearances?)\b", text))
    if comparison_requested and match_or_game_question:
        found = []
        for canonical, aliases in TEAM_ALIASES.items():
            if any(
                re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", text)
                for alias in sorted(aliases, key=len, reverse=True)
            ):
                if canonical not in found:
                    found.append(canonical)
        if len(found) >= 2:
            master = load_match_results()
            master_data, master_season = _master_season_data(text, master, season)
            outputs = []
            for name in found[:2]:
                count = int(_master_team_mask(master_data, name).sum())
                outputs.append(f"{name}: {count} matches")
            return f"Match comparison {_season_description(master_season)} (match master CSV):\n" + "\n".join(outputs)

    team = _find_team(text)

    # Handle league-stage-only intent before the generic all-match counter.
    # The user may omit words like "matches" (e.g. "RCB in 2015, league stage only?").
    league_stage_intent = bool(re.search(
        r"\b(league[- ]stage|league matches only|league stage only|regular season|excluding playoffs?|without playoffs?|league[- ]stage only)\b",
        text,
    ))
    if team and league_stage_intent:
        league_answer = _league_stage_match_count_answer(text, load_match_results(), team)
        if league_answer is not None:
            return league_answer

    has_match_term = bool(re.search(r"\b(match|matches|game|games|appearance|appearances)\b", text))
    has_count_wording = bool(re.search(r"\b(how many|number of|count|total|played|play|appearances?)\b", text))
    asks_record_count = bool(re.search(r"\b(records?|fixtures?)\b", text)) and bool(
        re.search(r"\b(total|count|how many|number of|records?)\b", text)
    )
    # Recognize "RCB total records 2015" as a match-record query, not a run-total query.
    asks_match_count = (has_match_term and (has_count_wording or team is not None)) or (
        asks_record_count and team is not None
    )
    if asks_match_count:
        master = load_match_results()
        return _master_match_count_answer(text, master, team)

    # Team run totals or team comparison.
    team_run_question = bool(team) and bool(re.search(r"\b(runs?|scor(?:e|ed|ing)|batting|total)\b", text)) and bool(re.search(r"\b(how many|most|highest|total|scored|score|compare|runs?)\b", text))
    if team_run_question and {"batting_team", "runs_off_bat"}.issubset(data.columns):
        team_rows = data[data["_batting_team_norm"].isin(
            {_normalize(a) for a in TEAM_ALIASES.get(team, [])} | {_normalize(team)}
        )]
        total = pd.to_numeric(team_rows["runs_off_bat"], errors="coerce").fillna(0)
        if "extras" in team_rows.columns:
            total = total + pd.to_numeric(team_rows["extras"], errors="coerce").fillna(0)
        return f"{team} scored {int(total.sum())} total runs {_season_description(season)} in the local dataset (batter runs plus extras)."

    # Individual player totals.
    player = _find_player(text, data)
    if player:
        player_norm = _normalize(player)
        asks_runs = bool(re.search(r"\b(runs?|scored|batting|batter|batsman)\b", text))
        asks_wickets = bool(re.search(r"\b(wickets?|bowling|bowler|dismissals?)\b", text))
        asks_total = bool(re.search(r"\b(how many|total|number|stats?|statistics|runs?|wickets?|scored|took|taken|got|made|performance)\b", text))
        if asks_runs and asks_total and "striker" in data.columns:
            mask = data["_striker_norm"] == player_norm
            total = int(data.loc[mask, "runs_off_bat"].sum())
            return f"{player} scored {total} batter runs {_season_description(season)}."
        if asks_wickets and asks_total:
            credited = _credited_wickets_data(data)
            if credited is None:
                return "The CSV is missing the bowler or dismissal columns needed for this query."
            total = int((credited["_bowler_norm"] == player_norm).sum())
            return f"{player} took {total} credited wickets {_season_description(season)}."


    # Top wicket takers, including casual wording such as 'who got the most wickets'.
    wicket_intent = bool(re.search(r"\b(wickets?|wicket takers?|bowler|bowlers)\b", text)) and bool(re.search(r"\b(most|highest|top|more|max|maximum|taken|takes|took|got|best|leading|leader|who)\b", text))
    if wicket_intent:
        return _top_wickets(data, season, _requested_limit(text))



    # Top run scorers, with flexible phrasing.
    run_intent = bool(re.search(r"\b(runs?|run getter|run scorers?|scorer|batter|batsman|batting)\b", text)) and bool(re.search(r"\b(most|highest|top|maximum|max|leading|leader|who|scored|score|made|more|best)\b", text))
    if run_intent and not re.search(r"\b(compare|versus|\bvs\b)\b", text):
        return _top_runs(data, season, _requested_limit(text))

    # Batting average query: "batting average of [player]" / "best batting average".
    if re.search(r"\b(batting average|avg)\b", text):
        avg_player = _find_player(text, data)
        if avg_player and "striker" in data.columns:
            p_norm = _normalize(avg_player)
            bat_rows = data[data["_striker_norm"] == p_norm]
            total_runs = int(bat_rows["runs_off_bat"].sum())
            # Count dismissals for the player (as the batter).
            dismissed_col = data.get("player_dismissed", pd.Series(dtype="object"))
            if "player_dismissed" in data.columns:
                dismissals = int(
                    data["player_dismissed"].astype("string").fillna("").str.strip().map(_normalize).eq(p_norm).sum()
                )
            else:
                dismissals = None
            if dismissals is not None and dismissals > 0:
                avg = round(total_runs / dismissals, 2)
                return (
                    f"{avg_player} batting average {_season_description(season)}: "
                    f"{avg} ({total_runs} runs / {dismissals} dismissals)."
                )
            elif dismissals == 0:
                return f"{avg_player} batting average {_season_description(season)}: not out (never dismissed); {total_runs} runs."

    # Economy rate query: "economy rate of [player]".
    if re.search(r"\b(economy rate|economy)\b", text):
        eco_player = _find_player(text, data)
        if eco_player and "bowler" in data.columns:
            p_norm = _normalize(eco_player)
            bowl_rows = data[data["_bowler_norm"] == p_norm]
            runs_conceded = int(pd.to_numeric(bowl_rows["runs_off_bat"], errors="coerce").fillna(0).sum())
            if "extras" in bowl_rows.columns:
                runs_conceded += int(pd.to_numeric(bowl_rows["extras"], errors="coerce").fillna(0).sum())
            balls_bowled = len(bowl_rows)
            if balls_bowled > 0:
                economy = round(runs_conceded / (balls_bowled / 6), 2)
                return (
                    f"{eco_player} economy rate {_season_description(season)}: "
                    f"{economy} ({runs_conceded} runs in {balls_bowled} balls = {balls_bowled // 6}.{balls_bowled % 6} overs)."
                )

    # Strike rate query: "strike rate of [player]".
    if re.search(r"\b(strike rate|strike-rate|sr)\b", text):
        sr_player = _find_player(text, data)
        if sr_player and "striker" in data.columns:
            p_norm = _normalize(sr_player)
            bat_rows = data[data["_striker_norm"] == p_norm]
            runs_scored = int(pd.to_numeric(bat_rows["runs_off_bat"], errors="coerce").fillna(0).sum())
            balls_faced = len(bat_rows)
            if balls_faced > 0:
                sr = round((runs_scored / balls_faced) * 100, 2)
                return (
                    f"{sr_player} batting strike rate {_season_description(season)}: "
                    f"{sr} ({runs_scored} runs off {balls_faced} balls)."
                )

    # Sixes or fours query: "how many sixes/fours did [player] hit".
    sixes_fours_match = re.search(r"\b(six(?:es)?|four(?:s)?|6s?|4s?)\b", text)
    if sixes_fours_match:
        boundary_player = _find_player(text, data)
        if boundary_player and "striker" in data.columns and "runs_off_bat" in data.columns:
            p_norm = _normalize(boundary_player)
            bat_rows = data[data["_striker_norm"] == p_norm]
            asking_sixes = bool(re.search(r"\b(six(?:es)?|6s?)\b", text))
            asking_fours = bool(re.search(r"\b(four(?:s)?|4s?)\b", text))
            answers = []
            if asking_sixes:
                sixes = int((pd.to_numeric(bat_rows["runs_off_bat"], errors="coerce") == 6).sum())
                answers.append(f"{sixes} sixes")
            if asking_fours:
                fours = int((pd.to_numeric(bat_rows["runs_off_bat"], errors="coerce") == 4).sum())
                answers.append(f"{fours} fours")
            if answers:
                return f"{boundary_player} hit {' and '.join(answers)} {_season_description(season)}."

    # Player vs Team query: "[player] vs [team]" or "how many runs did [player] score against [team]".
    pvt_player = _find_player(text, data)
    pvt_team = _find_team(text) if pvt_player else None
    if pvt_player and pvt_team:
        if re.search(r"\b(vs|versus|against)\b", text) or re.search(r"\b(runs?|scored|wickets?)\b", text):
            p_norm = _normalize(pvt_player)
            # Opponent bowling rows: bowling_team is pvt_team.
            if "bowling_team" in data.columns and "striker" in data.columns:
                opp_aliases = {_normalize(a) for a in TEAM_ALIASES.get(pvt_team, [])}
                opp_aliases.add(_normalize(pvt_team))
                opp_bowling_rows = data[
                    data["_bowling_team_norm"].isin(opp_aliases) & (data["_striker_norm"] == p_norm)
                ]
                if not opp_bowling_rows.empty:
                    total_vs = int(pd.to_numeric(opp_bowling_rows["runs_off_bat"], errors="coerce").fillna(0).sum())
                    return (
                        f"{pvt_player} scored {total_vs} batter runs against {pvt_team} "
                        f"{_season_description(season)}."
                    )

    # Player profile / stats card query.
    if player and re.search(r"\b(profile|stats?|statistics|card|overview|summary|career)\b", text):
        profile = get_player_profile(player)
        if profile["found"]:
            return (
                f"{profile['name']} IPL Career Stats (all seasons in dataset):\n"
                f"• Batting: {profile['runs']} runs in {profile['matches']} matches\n"
                f"• Bowling: {profile['wickets']} credited wickets"
            )

    return None


# ---------------------------------------------------------------------------
# Player Profile Summary
# ---------------------------------------------------------------------------

def get_player_profile(player_name, season=None):
    """Return a summary dict for a named player.

    Parameters
    ----------
    player_name : str
        Display name or query string containing the player's name.
    season : str or None
        If provided, restrict stats to that season label (e.g. "2023").

    Returns
    -------
    dict with keys: name, runs, wickets, matches, season, found
    """
    result = {
        "name": player_name,
        "runs": 0,
        "wickets": 0,
        "matches": 0,
        "season": season or "all",
        "found": False,
    }
    try:
        df = load_ipl_data()
    except Exception:
        return result

    if season is not None:
        data, _s, _err = _season_filtered_data(_normalize(str(season)), df)
    else:
        data = df

    canonical = _find_player(player_name, data)
    if not canonical:
        return result

    result["name"] = canonical
    result["found"] = True
    p_norm = _normalize(canonical)

    # Runs scored as batter.
    if "striker" in data.columns and "_striker_norm" in data.columns and "runs_off_bat" in data.columns:
        bat_rows = data[data["_striker_norm"] == p_norm]
        result["runs"] = int(pd.to_numeric(bat_rows["runs_off_bat"], errors="coerce").fillna(0).sum())

    # Credited wickets as bowler.
    credited = _credited_wickets_data(data)
    if credited is not None and "_bowler_norm" in credited.columns:
        result["wickets"] = int((credited["_bowler_norm"] == p_norm).sum())

    # Unique matches appeared in (any role).
    if "match_id" in data.columns:
        match_ids: set = set()
        for col, norm_col in [("striker", "_striker_norm"), ("bowler", "_bowler_norm"),
                               ("non_striker", "_non_striker_norm"), ("player_dismissed", "_player_dismissed_norm")]:
            if col in data.columns and norm_col in data.columns:
                match_ids.update(data.loc[data[norm_col] == p_norm, "match_id"].dropna().unique())
        result["matches"] = len(match_ids)

    return result


# ---------------------------------------------------------------------------
# Context-Aware Query Resolution
# ---------------------------------------------------------------------------

_PRONOUN_PLAYER = re.compile(
    r"\b(him|he|his|that player|this player|the player)\b", re.IGNORECASE
)
_PRONOUN_TEAM = re.compile(
    r"\b(them|that team|this team)\b", re.IGNORECASE
)
_PRONOUN_SEASON = re.compile(
    r"\b(that season|this season|that year)\b", re.IGNORECASE
)
_SHORT_QUERY = re.compile(
    r"^(total score|how many runs|how many wickets|score|runs|wickets)\??\s*$", re.IGNORECASE
)


def get_ipl_data_answer_with_context(question, context):
    """Resolve contextual pronoun/shorthand references then call get_ipl_data_answer.

    Parameters
    ----------
    question : str
        The user's raw question, possibly containing pronouns or incomplete references.
    context : dict
        {
            'last_player': str or None,
            'last_team': str or None,
            'last_season': str or None,
            'last_stat_topic': str or None   # 'runs' or 'wickets'
        }

    Returns
    -------
    (answer, resolved_question) tuple.
        answer          – result of get_ipl_data_answer on the enriched query.
        resolved_question – the enriched query string (for transparency).
    """
    if not isinstance(question, str):
        return None, question

    resolved = question
    ctx_player = (context or {}).get("last_player")
    ctx_team = (context or {}).get("last_team")
    ctx_season = (context or {}).get("last_season")

    # Resolve player pronouns.
    if ctx_player and _PRONOUN_PLAYER.search(resolved):
        resolved = _PRONOUN_PLAYER.sub(ctx_player, resolved)

    # Resolve team pronouns.
    if ctx_team and _PRONOUN_TEAM.search(resolved):
        resolved = _PRONOUN_TEAM.sub(ctx_team, resolved)

    # Resolve season pronouns.
    if ctx_season and _PRONOUN_SEASON.search(resolved):
        resolved = _PRONOUN_SEASON.sub(ctx_season, resolved)

    # If the question is very short and there's a last_player in context, prepend it.
    if ctx_player and _SHORT_QUERY.match(resolved.strip()):
        resolved = f"{ctx_player} {resolved}"

    # If the question mentions runs/wickets/total/score without an identified
    # player or team and context has one, inject it.
    has_stat_word = bool(re.search(r"\b(total|score|runs?|wickets?)\b", resolved, re.IGNORECASE))
    if has_stat_word and ctx_player:
        # Only inject if no player name already present in the resolved text.
        try:
            df = load_ipl_data()
            existing = _find_player(_normalize(resolved), df)
        except Exception:
            existing = None
        if not existing:
            resolved = f"{ctx_player} {resolved}"

    answer = get_ipl_data_answer(resolved)
    return answer, resolved


# ---------------------------------------------------------------------------
# Extract Last Mentioned Entities
# ---------------------------------------------------------------------------

def extract_last_mentioned_entities(question, answer):
    """Scan question+answer text to find the most recently mentioned entities.

    Parameters
    ----------
    question : str
    answer : str or None

    Returns
    -------
    dict with keys: last_player, last_team, last_season
    """
    combined = question + " " + (answer or "")
    result = {"last_player": None, "last_team": None, "last_season": None}

    # Find season (most recent mention wins via findall[-1]).
    season_matches = re.findall(r"\b(20\d{2})\b", combined)
    if season_matches:
        result["last_season"] = season_matches[-1]

    # Find team (last alias matched in combined text).
    combined_lower = combined.lower()
    last_team_pos = -1
    for canonical, aliases in TEAM_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            for m in re.finditer(pattern, combined_lower):
                if m.start() > last_team_pos:
                    last_team_pos = m.start()
                    result["last_team"] = canonical

    # Find player – first scan answer for formatted lines like "1. V Kohli: 973 runs".
    player_line = re.search(r"\d\.\s+([A-Z][a-z]+ [A-Za-z ']+?):\s+\d+", answer or "")
    if player_line:
        result["last_player"] = player_line.group(1).strip()
    else:
        # Fall back: try to find a player name in the combined text using the dataset.
        try:
            df = load_ipl_data()
            found_player = _find_player(_normalize(combined), df)
            if found_player:
                result["last_player"] = found_player
        except Exception:
            pass

    return result

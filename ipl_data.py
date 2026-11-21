"""Dataset-backed IPL query and Natural Language Analytics Engine.

Provides Google-style intelligence, multi-turn conversational reasoning,
and accurate factual queries against Cricsheet ball-by-ball and match records.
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

# Comprehensive player alias dictionary mapping common forms, full names,
# and nicknames to official Cricsheet dataset names.
MASTER_PLAYER_ALIASES = {
    # Virat Kohli
    "virat kohli": "V Kohli", "virat": "V Kohli", "kohli": "V Kohli", "king kohli": "V Kohli", "vk": "V Kohli",
    # Rohit Sharma
    "rohit sharma": "RG Sharma", "rohit": "RG Sharma", "hitman": "RG Sharma",
    # MS Dhoni
    "ms dhoni": "MS Dhoni", "dhoni": "MS Dhoni", "msd": "MS Dhoni", "thala": "MS Dhoni", "mahi": "MS Dhoni", "mahendra singh dhoni": "MS Dhoni",
    # Jasprit Bumrah
    "jasprit bumrah": "JJ Bumrah", "bumrah": "JJ Bumrah", "jassi": "JJ Bumrah", "boom boom": "JJ Bumrah",
    # Suryakumar Yadav
    "suryakumar yadav": "SA Yadav", "suryakumar": "SA Yadav", "surya": "SA Yadav", "sky": "SA Yadav",
    # Hardik Pandya
    "hardik pandya": "HH Pandya", "hardik": "HH Pandya",
    # Krunal Pandya
    "krunal pandya": "KH Pandya", "krunal": "KH Pandya",
    # KL Rahul
    "kl rahul": "KL Rahul", "k l rahul": "KL Rahul", "rahul": "KL Rahul",
    # Shubman Gill
    "shubman gill": "Shubman Gill", "shubman": "Shubman Gill", "gill": "Shubman Gill",
    # Rishabh Pant
    "rishabh pant": "RR Pant", "pant": "RR Pant",
    # AB de Villiers
    "ab de villiers": "AB de Villiers", "de villiers": "AB de Villiers", "abd": "AB de Villiers", "mr 360": "AB de Villiers",
    # Chris Gayle
    "chris gayle": "CH Gayle", "gayle": "CH Gayle", "universe boss": "CH Gayle",
    # David Warner
    "david warner": "DA Warner", "warner": "DA Warner",
    # Andre Russell
    "andre russell": "AD Russell", "russell": "AD Russell", "dre russ": "AD Russell",
    # Sunil Narine
    "sunil narine": "SP Narine", "narine": "SP Narine",
    # Glenn Maxwell
    "glenn maxwell": "GJ Maxwell", "maxwell": "GJ Maxwell", "maxi": "GJ Maxwell",
    # Ravindra Jadeja
    "ravindra jadeja": "RA Jadeja", "jadeja": "RA Jadeja", "jaddu": "RA Jadeja", "sir jadeja": "RA Jadeja",
    # Ravichandran Ashwin
    "ravichandran ashwin": "R Ashwin", "ashwin": "R Ashwin",
    # Yuzvendra Chahal
    "yuzvendra chahal": "YS Chahal", "chahal": "YS Chahal", "yuzi": "YS Chahal",
    # Mohammed Shami
    "mohammed shami": "Mohammed Shami", "shami": "Mohammed Shami",
    # Mohammed Siraj
    "mohammed siraj": "Mohammed Siraj", "siraj": "Mohammed Siraj", "miya bhai": "Mohammed Siraj",
    # Rashid Khan
    "rashid khan": "Rashid Khan", "rashid": "Rashid Khan",
    # Bhuvneshwar Kumar
    "bhuvneshwar kumar": "B Kumar", "bhuvneshwar": "B Kumar", "bhuvi": "B Kumar",
    # Shikhar Dhawan
    "shikhar dhawan": "S Dhawan", "dhawan": "S Dhawan", "gabbar": "S Dhawan",
    # Suresh Raina
    "suresh raina": "SK Raina", "raina": "SK Raina", "chinna thala": "SK Raina",
    # Lasith Malinga
    "lasith malinga": "SL Malinga", "malinga": "SL Malinga", "slinga malinga": "SL Malinga",
    # Dwayne Bravo
    "dwayne bravo": "DJ Bravo", "bravo": "DJ Bravo",
    # Kieron Pollard
    "kieron pollard": "KA Pollard", "pollard": "KA Pollard",
    # Shane Watson
    "shane watson": "SR Watson", "watson": "SR Watson",
    # Faf du Plessis
    "faf du plessis": "F du Plessis", "faf": "F du Plessis",
    # Jos Buttler
    "jos buttler": "JC Buttler", "buttler": "JC Buttler", "jos the boss": "JC Buttler",
    # Travis Head
    "travis head": "TM Head", "head": "TM Head",
    # Heinrich Klaasen
    "heinrich klaasen": "H Klaasen", "klaasen": "H Klaasen",
    # Nicholas Pooran
    "nicholas pooran": "N Pooran", "pooran": "N Pooran",
    # Yashasvi Jaiswal
    "yashasvi jaiswal": "YBK Jaiswal", "jaiswal": "YBK Jaiswal",
    # Rinku Singh
    "rinku singh": "RK Singh", "rinku": "RK Singh",
    # Ruturaj Gaikwad
    "ruturaj gaikwad": "RD Gaikwad", "gaikwad": "RD Gaikwad", "ruturaj": "RD Gaikwad",
    # Sanju Samson
    "sanju samson": "SV Samson", "samson": "SV Samson", "sanju": "SV Samson",
    # Shreyas Iyer
    "shreyas iyer": "SS Iyer", "iyer": "SS Iyer", "shreyas": "SS Iyer",
    # Venkatesh Iyer
    "venkatesh iyer": "VR Iyer",
    # Shivam Dube
    "shivam dube": "S Dube", "dube": "S Dube",
    # Axar Patel
    "axar patel": "AR Patel", "akshar patel": "AR Patel", "axar": "AR Patel",
    # Kuldeep Yadav
    "kuldeep yadav": "Kuldeep Yadav", "kuldeep": "Kuldeep Yadav",
    # Harshal Patel
    "harshal patel": "HV Patel", "harshal": "HV Patel", "purple patel": "HV Patel",
    # Arshdeep Singh
    "arshdeep singh": "Arshdeep Singh", "arshdeep": "Arshdeep Singh",
    # Trent Boult
    "trent boult": "TA Boult", "boult": "TA Boult",
    # Mitchell Starc
    "mitchell starc": "MA Starc", "starc": "MA Starc",
    # Pat Cummins
    "pat cummins": "PJ Cummins", "cummins": "PJ Cummins",
    # Dinesh Karthik
    "dinesh karthik": "KD Karthik", "dk": "KD Karthik",
    # Ishan Kishan
    "ishan kishan": "Ishan Kishan", "ishan": "Ishan Kishan",
    # Quinton de Kock
    "quinton de kock": "Q de Kock", "de kock": "Q de Kock", "qdk": "Q de Kock",
    # Marcus Stoinis
    "marcus stoinis": "MP Stoinis", "stoinis": "MP Stoinis", "the hulk": "MP Stoinis",
    # Sam Curran
    "sam curran": "SM Curran", "curran": "SM Curran",
    # Matheesha Pathirana
    "matheesha pathirana": "M Pathirana", "pathirana": "M Pathirana", "baby malinga": "M Pathirana",
    # Maheesh Theekshana
    "maheesh theekshana": "M Theekshana", "theekshana": "M Theekshana",
    # Varun Chakravarthy
    "varun chakravarthy": "CV Varun", "chakravarthy": "CV Varun", "varun cv": "CV Varun",
    # Tushar Deshpande
    "tushar deshpande": "TU Deshpande",
    # Mukesh Kumar
    "mukesh kumar": "Mukesh Kumar",
    # Harshit Rana
    "harshit rana": "Harshit Rana",
    # Nitish Rana
    "nitish rana": "N Rana",
    # Tilak Varma
    "tilak varma": "Tilak Varma", "tilak": "Tilak Varma",
    # Mayank Agarwal
    "mayank agarwal": "MA Agarwal", "mayank": "MA Agarwal",
    # Prithvi Shaw
    "prithvi shaw": "PP Shaw", "prithvi": "PP Shaw",
    # Washington Sundar
    "washington sundar": "Washington Sundar", "sundar": "Washington Sundar",
    # Shardul Thakur
    "shardul thakur": "SN Thakur", "shardul": "SN Thakur", "lord shardul": "SN Thakur",
    # Deepak Chahar
    "deepak chahar": "DL Chahar",
    # Rahul Chahar
    "rahul chahar": "RD Chahar",
    # Sandeep Sharma
    "sandeep sharma": "Sandeep Sharma",
    # Mohit Sharma
    "mohit sharma": "MM Sharma",
    # Umesh Yadav
    "umesh yadav": "UT Yadav", "umesh": "UT Yadav",
    # Ishant Sharma
    "ishant sharma": "I Sharma", "ishant": "I Sharma",
    # Virender Sehwag
    "virender sehwag": "V Sehwag", "sehwag": "V Sehwag", "viru": "V Sehwag",
    # Sachin Tendulkar
    "sachin tendulkar": "SR Tendulkar", "tendulkar": "SR Tendulkar", "sachin": "SR Tendulkar", "master blaster": "SR Tendulkar",
    # Gautam Gambhir
    "gautam gambhir": "G Gambhir", "gambhir": "G Gambhir", "gg": "G Gambhir",
    # Yuvraj Singh
    "yuvraj singh": "Yuvraj Singh", "yuvraj": "Yuvraj Singh", "yuvi": "Yuvraj Singh",
    # Harbhajan Singh
    "harbhajan singh": "Harbhajan Singh", "harbhajan": "Harbhajan Singh", "bhajji": "Harbhajan Singh",
    # Zaheer Khan
    "zaheer khan": "Z Khan", "zaheer": "Z Khan", "zak": "Z Khan",
    # Anil Kumble
    "anil kumble": "A Kumble", "kumble": "A Kumble", "jumbo": "A Kumble",
    # Shane Warne
    "shane warne": "SK Warne", "warne": "SK Warne",
    # Brendon McCullum
    "brendon mccullum": "BB McCullum", "mccullum": "BB McCullum", "baz": "BB McCullum",
    # Kane Williamson
    "kane williamson": "KS Williamson", "williamson": "KS Williamson",
    # Steve Smith
    "steve smith": "SPD Smith", "smith": "SPD Smith",
    # Mitchell Marsh
    "mitchell marsh": "MR Marsh", "mitch marsh": "MR Marsh",
}

PLAYER_ALIASES = MASTER_PLAYER_ALIASES

EXCLUDED_BOWLER_DISMISSALS = {
    "run out", "retired hurt", "retired out", "obstructing the field"
}

_PHONETIC_CORRECTIONS = {
    "kohly": "kohli", "bumra": "bumrah", "bumraah": "bumrah",
    "dhavhan": "dhawan", "dhawaan": "dhawan", "dhawhan": "dhawan",
    "tendulkr": "tendulkar", "tendulkkar": "tendulkar", "yuvraj": "yuvraj",
    "yuvi": "yuvraj", "dhoney": "dhoni", "gayle": "gayle",
    "rohitt": "rohit", "pandiya": "pandya", "pandyaa": "pandya",
    "pollard": "pollard", "malinga": "malinga", "shubham": "shubman",
    "subhman": "shubman", "subham": "shubman",
}


def _normalize(value):
    value = unicodedata.normalize("NFKC", str(value)).casefold()
    value = value.replace("’", "'")
    value = re.sub(r"[^\w/.' -]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


@lru_cache(maxsize=1)
def load_ipl_data():
    """Load and normalize the ball-by-ball CSV once per process."""
    if not IPL_CSV.exists():
        raise FileNotFoundError(f"IPL dataset not found: {IPL_CSV}")
    df = pd.read_csv(IPL_CSV, low_memory=False)
    for column in ("runs_off_bat", "extras", "match_id", "innings"):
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
        raise ValueError(f"{MATCHES_CSV.name} is missing required columns {missing}.")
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
    return matches


@lru_cache(maxsize=1)
def _get_master_players():
    """Return a set of all unique player names across the entire ball-by-ball archive."""
    try:
        df = load_ipl_data()
        names = set()
        for col in ("striker", "bowler", "non_striker", "player_dismissed"):
            if col in df.columns:
                names.update(str(x).strip() for x in df[col].dropna().unique() if str(x).strip())
        return names
    except Exception:
        return set()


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
    q = _normalize(text)
    candidates = []
    for canonical, aliases in TEAM_ALIASES.items():
        for alias in aliases:
            candidates.append((alias, canonical))
    for alias, canonical in sorted(candidates, key=lambda item: len(item[0]), reverse=True):
        if re.search(r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])", q):
            return canonical
    return None


def _find_player(text, data=None):
    """Robust multi-layer entity extractor for player names."""
    q = _normalize(text)

    # 1. Fast match against master alias dictionary
    for alias, canonical in sorted(MASTER_PLAYER_ALIASES.items(), key=lambda x: len(x[0]), reverse=True):
        pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
        if re.search(pattern, q):
            return canonical

    # 2. Collect names from provided data or global dataset
    if data is not None and len(data) > 0:
        names = set()
        for col in ("striker", "bowler", "non_striker", "player_dismissed"):
            if col in data.columns:
                names.update(str(x).strip() for x in data[col].dropna().unique() if str(x).strip())
    else:
        names = _get_master_players()

    if not names:
        names = _get_master_players()

    normalized = {_normalize(name): name for name in names}

    # Exact source label match (longest names first)
    for norm_name in sorted(normalized, key=len, reverse=True):
        if norm_name and re.search(r"(?<![a-z0-9])" + re.escape(norm_name) + r"(?![a-z0-9])", q):
            return normalized[norm_name]

    # 3. Match full name to source label initials (e.g., "Devdutt Padikkal" -> "D Padikkal")
    ignored = {
        "how", "many", "runs", "run", "wickets", "wicket", "did", "does", "do",
        "take", "took", "score", "scores", "scored", "make", "made", "get", "got", "in",
        "ipl", "season", "during", "for", "the", "player", "players", "stats", "statistics",
        "total", "most", "top", "who", "what", "is", "was", "are", "of", "by",
        "bowling", "batting", "against", "vs", "versus", "team", "match", "matches",
        "this", "that", "these", "those", "their", "there", "which", "where", "with",
        "he", "him", "his", "she", "her", "tell", "show", "give", "please", "can",
        "about", "any", "all", "batter", "batters", "batsman", "bowler", "bowlers",
    }
    q_tokens = [x for x in re.findall(r"[a-z]+", q) if x not in ignored]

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
            return name

    # 4. Match unambiguous single surnames (e.g. "Padikkal", "Tewatia", "Badoni")
    surname_to_names = {}
    for name in names:
        tokens = re.findall(r"[a-z]+", _normalize(name))
        if len(tokens) >= 2:
            sn = tokens[-1]
            surname_to_names.setdefault(sn, []).append(name)

    corrected_tokens = [_PHONETIC_CORRECTIONS.get(tok, tok) for tok in q_tokens if tok not in ignored and len(tok) >= 3]
    for tok in corrected_tokens:
        if tok in surname_to_names and len(surname_to_names[tok]) == 1:
            return surname_to_names[tok][0]

    # 5. Partial / fuzzy prefix match (min 4 chars) - prefix only, not arbitrary substring!
    for tok in corrected_tokens:
        if len(tok) >= 4:
            matches = [sn for sn in surname_to_names if sn.startswith(tok)]
            if len(matches) == 1 and len(surname_to_names[matches[0]]) == 1:
                return surname_to_names[matches[0]][0]

    return None


def _credited_wickets_data(data):
    """Filter rows for dismissals credited to the bowler."""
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


def _tournament_winner_answer(text):
    """Answer who won the IPL championship in a requested season."""
    winner_intent = bool(re.search(
        r"\b(who won|winner|champions?|champion|won the (?:final|title|cup|trophy)|final winner|title winner|ipl winner)\b",
        text, re.IGNORECASE
    ))
    if not winner_intent and not re.search(r"\b(?:winner\s+of|won\s+ipl)\b", text, re.IGNORECASE):
        return None
    try:
        master = load_match_results()
        season = _season_label_for_question(text, master)
        if not season or str(season).startswith("__NOT_FOUND__:"):
            return None

        season_matches = master[master["_season_normalized"] == str(season)]
        if season_matches.empty:
            return f"No match records found for IPL season {season} in the match master."
        playoffs = season_matches[season_matches["_stage_norm"] == "playoff"]
        final_match = playoffs.iloc[-1] if not playoffs.empty else season_matches.iloc[-1]

        result_text = str(final_match.get("result", "")).strip()
        team1 = final_match.get("team1", "")
        team2 = final_match.get("team2", "")
        venue = final_match.get("venue", "")

        m_win = re.match(r"^(.*?)\s+won by\b", result_text, re.IGNORECASE)
        winning_team = m_win.group(1).strip() if m_win else result_text

        return (
            f"🏆 **IPL {season} Champions: {winning_team}**\n"
            f"• **Final Result:** {result_text}\n"
            f"• **Matchup:** {team1} vs {team2}\n"
            + (f"• **Venue:** {venue}\n" if venue else "")
            + f"(Source: Official IPL Match Master Records)"
        )
    except Exception as exc:
        print(f"Tournament winner check error: {exc}")
        return None


def _season_leaderboard_answer(text, data, season):
    """Answer season-level superlatives: Orange Cap, Purple Cap, Most Sixes, Highest Totals."""
    # 1. Orange Cap / Leading run scorer
    orange_cap = bool(re.search(
        r"\b(orange cap|leading run|most runs?|top run|highest run|best batsman|who scored most runs?|highest scorer|top scorer)\b",
        text, re.IGNORECASE
    ))
    if orange_cap:
        if "striker" not in data.columns or "runs_off_bat" not in data.columns:
            return None
        stats = data.groupby("striker", dropna=True)["runs_off_bat"].sum().sort_values(ascending=False).head(5)
        if stats.empty:
            return f"No batter-run records were found {_season_description(season)}."
        lines = [f"🏏 **IPL {season or 'All-Time'} Leading Run Scorers (Orange Cap Race):**"]
        for i, (player, runs) in enumerate(stats.items(), 1):
            badge = " 👑 (Orange Cap Winner)" if i == 1 and season else ""
            lines.append(f"{i}. **{player}**: {int(runs)} runs{badge}")
        return "\n".join(lines)

    # 2. Purple Cap / Leading wicket taker
    purple_cap = bool(re.search(
        r"\b(purple cap|leading wicket|most wickets?|top wicket|highest wicket|best bowler|who took most wickets?|top bowler)\b",
        text, re.IGNORECASE
    ))
    if purple_cap:
        credited = _credited_wickets_data(data)
        if credited is None or credited.empty:
            return f"No credited-wicket records were found {_season_description(season)}."
        stats = credited.groupby("bowler")["wicket_type"].count().sort_values(ascending=False).head(5)
        lines = [f"🎯 **IPL {season or 'All-Time'} Leading Wicket Takers (Purple Cap Race):**"]
        for i, (player, wkts) in enumerate(stats.items(), 1):
            badge = " 💜 (Purple Cap Winner)" if i == 1 and season else ""
            lines.append(f"{i}. **{player}**: {int(wkts)} wickets{badge}")
        return "\n".join(lines)

    # 3. Most Sixes in a season
    most_sixes = bool(re.search(
        r"\b(most sixes|top sixes|highest sixes|maximum sixes|who hit most sixes)\b",
        text, re.IGNORECASE
    ))
    if most_sixes and "striker" in data.columns and "runs_off_bat" in data.columns:
        six_data = data[data["runs_off_bat"] == 6]
        if not six_data.empty:
            stats = six_data.groupby("striker")["runs_off_bat"].count().sort_values(ascending=False).head(5)
            lines = [f"💥 **Most Sixes in IPL {season or 'All-Time'}:**"]
            for i, (player, cnt) in enumerate(stats.items(), 1):
                lines.append(f"{i}. **{player}**: {int(cnt)} sixes")
            return "\n".join(lines)

    # 4. Highest Team Totals
    highest_team = bool(re.search(
        r"\b(highest (?:team )?scores?|highest (?:team )?totals?|biggest totals?)\b",
        text, re.IGNORECASE
    ))
    if highest_team and {"match_id", "batting_team", "runs_off_bat"}.issubset(data.columns):
        t_data = data.copy()
        t_data["_tot"] = pd.to_numeric(t_data["runs_off_bat"], errors="coerce").fillna(0)
        if "extras" in t_data.columns:
            t_data["_tot"] += pd.to_numeric(t_data["extras"], errors="coerce").fillna(0)
        scores = t_data.groupby(["match_id", "batting_team"])["_tot"].sum().reset_index()
        scores.rename(columns={"_tot": "innings_total"}, inplace=True)
        scores = scores.sort_values("innings_total", ascending=False).head(5)
        lines = [f"🔥 **Highest Team Innings Totals {_season_description(season)}:**"]
        for i, row in enumerate(scores.itertuples(), 1):
            lines.append(f"{i}. **{row.batting_team}**: {int(row.innings_total)} runs (Match ID {row.match_id})")
        return "\n".join(lines)

    return None


def _player_season_stats(player, data, season, text):
    """Google-style rich statistics card for an individual player in a season or career."""
    p_norm = _normalize(player)

    # Batting statistics
    bat_rows = data[data["_striker_norm"] == p_norm] if "_striker_norm" in data.columns else pd.DataFrame()
    runs = int(pd.to_numeric(bat_rows["runs_off_bat"], errors="coerce").fillna(0).sum()) if not bat_rows.empty else 0
    balls = len(bat_rows)
    fours = int((bat_rows["runs_off_bat"] == 4).sum()) if not bat_rows.empty else 0
    sixes = int((bat_rows["runs_off_bat"] == 6).sum()) if not bat_rows.empty else 0
    bat_matches = bat_rows["match_id"].nunique() if not bat_rows.empty else 0

    if not bat_rows.empty:
        match_scores = bat_rows.groupby("match_id")["runs_off_bat"].sum()
        fifties = int(((match_scores >= 50) & (match_scores < 100)).sum())
        hundreds = int((match_scores >= 100).sum())
        high_score = int(match_scores.max()) if len(match_scores) > 0 else 0
    else:
        fifties = hundreds = high_score = 0

    dismissals = 0
    if "player_dismissed" in data.columns:
        dismissals = int(
            data["player_dismissed"].astype("string").fillna("").str.strip().map(_normalize).eq(p_norm).sum()
        )
    bat_avg = round(runs / dismissals, 2) if dismissals > 0 else ("Not out (never dismissed)" if runs > 0 else "N/A")
    strike_rate = round((runs / balls) * 100, 2) if balls > 0 else 0.0

    # Bowling statistics
    credited = _credited_wickets_data(data)
    wickets = int((credited["_bowler_norm"] == p_norm).sum()) if (credited is not None and "_bowler_norm" in credited.columns) else 0

    bowl_rows = data[data["_bowler_norm"] == p_norm] if "_bowler_norm" in data.columns else pd.DataFrame()
    balls_bowled = len(bowl_rows)
    runs_conceded = 0
    if not bowl_rows.empty:
        runs_conceded = int(pd.to_numeric(bowl_rows["runs_off_bat"], errors="coerce").fillna(0).sum())
        if "extras" in bowl_rows.columns:
            runs_conceded += int(pd.to_numeric(bowl_rows["extras"], errors="coerce").fillna(0).sum())
    overs_str = f"{balls_bowled // 6}.{balls_bowled % 6}"
    economy = round(runs_conceded / (balls_bowled / 6), 2) if balls_bowled > 0 else 0.0
    bowl_avg = round(runs_conceded / wickets, 2) if wickets > 0 else "N/A"
    bowl_matches = bowl_rows["match_id"].nunique() if not bowl_rows.empty else 0

    total_matches = max(bat_matches, bowl_matches)
    if total_matches == 0 and season:
        profile = get_player_profile(player)
        return (
            f"ℹ️ **{player}** did not participate in any matches in IPL season {season} (did not play or was absent that year).\n"
            f"• **Career Total in Dataset:** {profile.get('runs', 0)} runs, {profile.get('wickets', 0)} credited wickets in {profile.get('matches', 0)} matches."
        )

    # Specific sub-metric checks
    asks_wickets = bool(re.search(r"\b(wickets?|wkts?|bowling|bowler|bowled|scalps|dismissals?|spell)\b", text, re.IGNORECASE))
    asks_boundary = bool(re.search(r"\b(six(?:es)?|four(?:s)?|6s?|4s?|boundaries|boundary|maximums?)\b", text, re.IGNORECASE))
    asks_sr = bool(re.search(r"\b(strike\s*rate|sr|scoring\s*rate|scoring\s*speed)\b", text, re.IGNORECASE))
    asks_avg = bool(re.search(r"\b(batting average|bowling average|average|avg)\b", text, re.IGNORECASE))
    asks_eco = bool(re.search(r"\b(economy\s*rate|economy|econ)\b", text, re.IGNORECASE))

    season_hdr = f"IPL {season} Season" if season else "IPL Career"

    # User specifically asked for bowling wickets
    if asks_wickets and not re.search(r"\b(runs?|score|batting)\b", text, re.IGNORECASE):
        return (
            f"🎳 **{player} — Bowling Figures ({season_hdr}):**\n"
            f"• **Wickets:** **{wickets} credited wickets** in {bowl_matches} matches\n"
            f"• **Overs Bowled:** {overs_str} overs ({balls_bowled} legal deliveries)\n"
            f"• **Runs Conceded:** {runs_conceded} runs\n"
            f"• **Economy Rate:** {economy} RPO\n"
            + (f"• **Bowling Average:** {bowl_avg}\n" if bowl_avg != 'N/A' else "")
        )

    # User specifically asked for strike rate
    if asks_sr:
        return (
            f"⚡ **{player} — Strike Rate ({season_hdr}):**\n"
            f"• **Batting Strike Rate:** **{strike_rate}**\n"
            f"• **Runs / Balls:** {runs} runs scored off {balls} balls faced\n"
            f"• **Innings Played:** {bat_matches} matches"
        )

    # User specifically asked for boundaries
    if asks_boundary and not re.search(r"\b(total|score|profile|career)\b", text, re.IGNORECASE):
        pct = (fours * 4 + sixes * 6) / max(1, runs) * 100
        return (
            f"🚀 **{player} — Boundary Stats ({season_hdr}):**\n"
            f"• **Sixes (6s):** **{sixes} sixes**\n"
            f"• **Fours (4s):** **{fours} fours**\n"
            f"• **Boundary Runs:** {fours * 4 + sixes * 6} runs ({pct:.1f}% of total {runs} runs)"
        )

    # User specifically asked for average
    if asks_avg:
        return (
            f"📊 **{player} — Batting Average ({season_hdr}):**\n"
            f"• **Batting Average:** **{bat_avg}**\n"
            f"• **Total Runs:** {runs} runs ({dismissals} dismissals in {bat_matches} innings)"
        )

    # User specifically asked for economy
    if asks_eco:
        return (
            f"📉 **{player} — Economy Rate ({season_hdr}):**\n"
            f"• **Economy:** **{economy} RPO** ({runs_conceded} runs in {overs_str} overs)\n"
            f"• **Wickets:** {wickets} wickets in {bowl_matches} matches"
        )

    # Primary bowler check
    is_bowler = (wickets >= 5 and runs < 50)
    if is_bowler and not re.search(r"\b(batting|score|runs?)\b", text, re.IGNORECASE):
        return (
            f"🎯 **{player} — {season_hdr} Performance:**\n"
            f"• 🎳 **Wickets:** **{wickets} credited wickets** in {total_matches} matches\n"
            f"• 📉 **Economy Rate:** {economy} RPO ({runs_conceded} runs off {overs_str} overs)\n"
            + (f"• 🏏 **Batting:** {runs} runs (HS: {high_score}, SR: {strike_rate})\n" if runs > 0 else "")
        )

    # Batting summary card
    milestone_str = []
    if hundreds > 0: milestone_str.append(f"{hundreds}x 100s")
    if fifties > 0: milestone_str.append(f"{fifties}x 50s")
    milestones = " & ".join(milestone_str) if milestone_str else "0 fifties / centuries"

    out = [
        f"🏏 **{player} — {season_hdr} Record:**",
        f"• 💥 **Total Score:** **{runs} runs** in {total_matches} matches ({balls} balls faced)",
        f"• 🎯 **Highest Score:** {high_score}",
        f"• ⚡ **Strike Rate:** {strike_rate}",
        f"• 📊 **Batting Average:** {bat_avg}",
        f"• 🚀 **Boundaries:** {fours} Fours & {sixes} Sixes",
        f"• 💯 **Milestones:** {milestones}"
    ]
    if wickets > 0:
        out.append(f"• 🎳 **Bowling:** {wickets} credited wickets (Econ: {economy} RPO)")

    return "\n".join(out)


def _team_squad_answer(question, data, season, team):
    """List players recorded for a franchise in the requested season."""
    if not team or not re.search(r"\b(squad|players?|playing\s+xi|line[- ]?up|roster)\b", question, re.IGNORECASE):
        return None
    aliases = {_normalize(team), *(_normalize(x) for x in TEAM_ALIASES.get(team, []))}
    batting_rows = data[data["_batting_team_norm"].isin(aliases)] if "_batting_team_norm" in data.columns else pd.DataFrame()
    bowling_rows = data[data["_bowling_team_norm"].isin(aliases)] if "_bowling_team_norm" in data.columns else pd.DataFrame()
    if batting_rows.empty and bowling_rows.empty:
        return f"No player records for {team} were found {_season_description(season)} in the local dataset."
    players = set()
    for col in ("striker", "non_striker", "player_dismissed"):
        if col in batting_rows.columns:
            players.update(str(v).strip() for v in batting_rows[col].dropna().unique() if str(v).strip())
    if "bowler" in bowling_rows.columns:
        players.update(str(v).strip() for v in bowling_rows["bowler"].dropna().unique() if str(v).strip())
    if not players:
        return f"No player names were found for {team} {_season_description(season)}."
    return (
        f"📋 **Players recorded for {team} {_season_description(season)} ({len(players)} unique names):**\n"
        + "\n".join(f"- {p}" for p in sorted(players, key=str.casefold))
    )


def _head_to_head_score_answer(question, data, season, team):
    """Return match-by-match innings totals for a named team versus a named opponent."""
    score_intent = bool(re.search(r"\b(score|scores|total|runs|result|results|how many runs)\b", question, re.IGNORECASE))
    opponent = _find_team_opponent(question, team)
    if not team or not opponent or team == opponent or not score_intent:
        return None
    if not {"match_id", "batting_team", "runs_off_bat"}.issubset(data.columns):
        return None
    rows = data.copy()
    rows["_team_norm_local"] = rows["batting_team"].fillna("").map(_normalize)
    team_aliases = {_normalize(team), *(_normalize(x) for x in TEAM_ALIASES.get(team, []))}
    opp_aliases = {_normalize(opponent), *(_normalize(x) for x in TEAM_ALIASES.get(opponent, []))}
    rows["_bat_runs"] = pd.to_numeric(rows["runs_off_bat"], errors="coerce").fillna(0)
    if "extras" in rows.columns:
        rows["_bat_runs"] += pd.to_numeric(rows["extras"], errors="coerce").fillna(0)
    relevant = rows[rows["_team_norm_local"].isin(team_aliases | opp_aliases)]
    if relevant.empty:
        return f"No head-to-head innings records were found for {team} versus {opponent} {_season_description(season)}."
    totals = relevant.groupby(["match_id", "_team_norm_local"], dropna=True)["_bat_runs"].sum().reset_index()
    selected = totals[totals["_team_norm_local"].isin(team_aliases | opp_aliases)]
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
    lines = [f"⚔️ **Match innings totals: {team} vs {opponent} {_season_description(season)} ({len(output)} matches):**"]
    for i, (match_id, a, b) in enumerate(sorted(output, key=lambda x: str(x[0])), 1):
        lines.append(f"{i}. Match {match_id}: {team} {a}; {opponent} {b}")
    return "\n".join(lines)


def _find_team_opponent(question, team):
    q = _normalize(question)
    for canonical, aliases in TEAM_ALIASES.items():
        if canonical == team:
            continue
        if any(re.search(r"(?<![a-z0-9])" + re.escape(_normalize(alias)) + r"(?![a-z0-9])", q)
               for alias in [canonical, *aliases]):
            return canonical
    return None


def _team_participation_answer(question, master):
    """Answer whether a franchise participated in an IPL season."""
    text = _normalize(question)
    team = _find_team(text)
    if not team:
        return None
    participation_intent = bool(re.search(
        r"\b(participat(?:e|ed|ing|ion)|play(?:ed)?|take part|involved)\b", text, re.IGNORECASE
    ))
    if not participation_intent:
        return None
    data, season = _master_season_data(text, master)
    if season is None:
        return "Please specify an IPL season so I can check the match records."
    if str(season).startswith("__NOT_FOUND__:"):
        return f"No match records were found for IPL season {season} in the match master."
    if team == "Gujarat Titans":
        try:
            season_year = int(str(season)[:4])
        except ValueError:
            season_year = None
        if season_year is not None and season_year < 2022:
            return f"No. Gujarat Titans did not participate in IPL season {season}; the franchise was founded and began playing in 2022."
    count = int(_master_team_mask(data, team).sum())
    if count:
        return f"Yes. {team} participated in IPL season {season}, playing {count} recorded matches in the local dataset."
    return f"No match records involving {team} were found in the local match master for IPL season {season}."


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
        return f"No match records were found for IPL season {season} in the match master."
    if team:
        count = int(_master_team_mask(data, team).sum())
        if count == 0:
            return f"No matches involving {team} were found {_season_description(season)} in the match master."
        return f"The local match master contains {count} match records involving {team} {_season_description(season)}."
    return f"The local match master contains {len(data)} match records {_season_description(season)}."


def _league_stage_match_count_answer(question, master, team):
    text = _normalize(question)
    league_only = bool(re.search(
        r"\b(league[- ]stage|league matches only|regular season|excluding playoffs?|without playoffs?)\b",
        text, re.IGNORECASE
    ))
    if not league_only or not team:
        return None
    data, season = _master_season_data(text, master)
    if season is None or str(season).startswith("__NOT_FOUND__:"):
        return None
    if "_stage_norm" in data.columns and data["_stage_norm"].eq("league").any():
        league_data = data[data["_stage_norm"] == "league"]
        count = int(_master_team_mask(league_data, team).sum())
        return f"{team} played {count} league-stage matches in IPL season {season}."
    return None



def _team_championships_answer(text, master):
    """Return how many IPL titles a team has won, with the years."""
    champ_intent = bool(re.search(
        r"\b(trophies|trophys|titles?|championships?|cups?|won(?:\s+how\s+many)?\s+ipl|ipl\s+titles?|ipl\s+trophies?|how\s+many\s+(?:ipl\s+)?(?:titles?|trophies?|cups?|championships?))\b",
        text, re.IGNORECASE
    ))
    if not champ_intent:
        return None
    team = _find_team(text)
    if not team:
        return None
    aliases = {_normalize(team), *(_normalize(a) for a in TEAM_ALIASES.get(team, []))}
    seasons_won = []
    for s in sorted(master["season"].unique()):
        s_df = master[master["season"] == s]
        playoffs = s_df[s_df["_stage_norm"] == "playoff"]
        final = playoffs.iloc[-1] if not playoffs.empty else s_df.iloc[-1]
        res = str(final.get("result", "")).lower()
        if any(a in res for a in aliases) and "won" in res:
            seasons_won.append(str(s).split("/")[0])
    count = len(seasons_won)
    if count == 0:
        return f"🏆 **{team} — IPL Championships:**\n• {team} has **not won an IPL title** in the dataset records."
    year_list = ", ".join(seasons_won)
    return (
        f"🏆 **{team} — IPL Championships:**\n"
        f"• **Total Titles:** **{count} IPL {'title' if count == 1 else 'titles'}** 🏆\n"
        f"• **Winning Year{'s' if count > 1 else ''}:** {year_list}"
    )


def _team_win_record_answer(text, master):
    """Return win-loss record for a team across all or a specific season."""
    win_intent = bool(re.search(
        r"\b(win record|wins?|losses?|won|lost|results?|how\s+many\s+(?:match(?:es)?\s+)?(?:did|does)\s+\w+\s+win|win.?loss|won how many|how many wins?)\b",
        text, re.IGNORECASE
    ))
    if not win_intent:
        return None
    team = _find_team(text)
    if not team:
        return None
    aliases = {_normalize(team), *(_normalize(a) for a in TEAM_ALIASES.get(team, []))}
    season = _season_label_for_question(text, master)
    if season and not str(season).startswith("__NOT_FOUND__:"):
        team_matches = master[
            (master["_season_normalized"] == str(season)) &
            (master["_team1_norm"].isin(aliases) | master["_team2_norm"].isin(aliases))
        ]
        season_desc = f"in IPL {season}"
    else:
        team_matches = master[master["_team1_norm"].isin(aliases) | master["_team2_norm"].isin(aliases)]
        season_desc = "across all IPL seasons"
        season = None

    total = len(team_matches)
    wins = 0
    for _, row in team_matches.iterrows():
        res = str(row.get("result", "")).lower()
        if any(a in res for a in aliases) and "won" in res:
            wins += 1
    losses = total - wins
    win_pct = round(wins / total * 100, 1) if total > 0 else 0.0

    return (
        f"📊 **{team} — Match Record {season_desc}:**\n"
        f"• **Total Matches:** {total}\n"
        f"• ✅ **Wins:** {wins}\n"
        f"• ❌ **Losses / No Result:** {losses}\n"
        f"• 📈 **Win %:** {win_pct}%"
    )


def _head_to_head_win_record_answer(text, master):
    """Return head-to-head WIN record for two named teams."""
    h2h_intent = bool(re.search(
        r"\b(head.?to.?head|h2h|vs|versus|against|rivalry|record against|record vs|win record|wins? against|who leads?|dominate)\b",
        text, re.IGNORECASE
    ))
    if not h2h_intent:
        return None
    team = _find_team(text)
    if not team:
        return None
    opponent = _find_team_opponent(text, team)
    if not opponent or opponent == team:
        return None

    a1 = {_normalize(team), *(_normalize(a) for a in TEAM_ALIASES.get(team, []))}
    a2 = {_normalize(opponent), *(_normalize(a) for a in TEAM_ALIASES.get(opponent, []))}

    season = _season_label_for_question(text, master)
    if season and not str(season).startswith("__NOT_FOUND__:"):
        h2h = master[
            (master["_season_normalized"] == str(season)) &
            ((master["_team1_norm"].isin(a1) & master["_team2_norm"].isin(a2)) |
             (master["_team1_norm"].isin(a2) & master["_team2_norm"].isin(a1)))
        ]
        season_desc = f"in IPL {season}"
    else:
        h2h = master[
            (master["_team1_norm"].isin(a1) & master["_team2_norm"].isin(a2)) |
            (master["_team1_norm"].isin(a2) & master["_team2_norm"].isin(a1))
        ]
        season_desc = "all-time"
        season = None

    total = len(h2h)
    t1_wins = 0
    t2_wins = 0
    for _, row in h2h.iterrows():
        res = str(row.get("result", "")).lower()
        if any(a in res for a in a1) and "won" in res:
            t1_wins += 1
        elif any(a in res for a in a2) and "won" in res:
            t2_wins += 1
    no_result = total - t1_wins - t2_wins

    leader = team if t1_wins > t2_wins else (opponent if t2_wins > t1_wins else None)
    lead_text = f"**{leader} leads the rivalry** 🔥" if leader else "**Series is tied** ⚖️"

    return (
        f"⚔️ **{team} vs {opponent} — Head-to-Head Record ({season_desc}):**\n"
        f"• **Total Matches:** {total}\n"
        f"• 🏏 **{team} Wins:** {t1_wins}\n"
        f"• 🏏 **{opponent} Wins:** {t2_wins}\n"
        + (f"• ⚪ **No Result:** {no_result}\n" if no_result > 0 else "")
        + f"• {lead_text}"
    )


def _individual_highest_score_answer(text, data, season):
    """Return the highest individual innings score in a season or overall."""
    highest_intent = bool(re.search(
        r"\\b(highest\\s+individual\\s+(?:innings?\\s+)?scores?|highest\\s+innings?\\s+scores?|most\\s+runs?\\s+in\\s+(?:a|one|single)\\s+(?:innings?|match)|biggest\\s+individual\\s+(?:innings?|score)|highest\\s+batter|top\\s+scorer\\s+in\\s+a\\s+(?:match|innings)|record\\s+individual\\s+score)\\b",
        text, re.IGNORECASE
    ))
    if not highest_intent:
        return None
    if "striker" not in data.columns or "runs_off_bat" not in data.columns:
        return None

    innings_scores = data.groupby(["match_id", "striker"])["runs_off_bat"].sum().reset_index()
    innings_scores.columns = ["match_id", "striker", "score"]
    innings_scores = innings_scores.sort_values("score", ascending=False).head(5)
    season_desc = f"IPL {season}" if season else "IPL All-Time"
    lines = [f"🏏 **Highest Individual Innings Scores — {season_desc}:**"]
    for i, row in enumerate(innings_scores.itertuples(), 1):
        lines.append(f"{i}. **{row.striker}**: {int(row.score)} runs (Match {row.match_id})")
    return "\n".join(lines)


def get_ipl_data_answer(question):
    """Primary entry point: returns a verified, Google-style answer for any IPL query."""
    if not isinstance(question, str) or not question.strip():
        return None
    text = _normalize(question)

    # 1. Tournament Champions / Final Winners check
    winner_ans = _tournament_winner_answer(text)
    if winner_ans is not None:
        return winner_ans

    # 1b. Team championships / title count ("how many trophies has CSK won")
    champ_master = load_match_results()
    champ_ans = _team_championships_answer(text, champ_master)
    if champ_ans is not None:
        return champ_ans

    # 1c. Head-to-head win record ("CSK vs MI head to head")
    h2h_win_ans = _head_to_head_win_record_answer(text, champ_master)
    if h2h_win_ans is not None:
        return h2h_win_ans

    # 1d. Team win/loss record ("how many matches did CSK win")
    win_rec_ans = _team_win_record_answer(text, champ_master)
    if win_rec_ans is not None:
        return win_rec_ans

    df = load_ipl_data()
    data, season, season_error = _season_filtered_data(text, df)

    # Season list query
    if re.search(r"\b(which|what|list|show|available)\b.*\bseasons?\b|\bseasons?\b.*\b(dataset|available|csv)\b", text):
        seasons = [str(x) for x in df["_season_normalized"].dropna().unique()]
        seasons.sort(key=lambda s: (int(re.match(r"\d{4}", s).group()) if re.match(r"\d{4}", s) else 0, s))
        return "Seasons in the dataset: " + ", ".join(seasons)

    # Season leaderboards (Orange Cap, Purple Cap, Most 6s, Highest Totals)
    leaderboard_ans = _season_leaderboard_answer(text, data, season)
    if leaderboard_ans is not None:
        return leaderboard_ans

    # Individual highest innings score query
    hi_score_ans = _individual_highest_score_answer(text, data, season)
    if hi_score_ans is not None:
        return hi_score_ans

    # Squad / Head-to-head score queries for named teams
    team = _find_team(text)
    if team:
        squad_answer = _team_squad_answer(text, data, season, team)
        if squad_answer is not None:
            return squad_answer
        h2h_answer = _head_to_head_score_answer(text, data, season, team)
        if h2h_answer is not None:
            return h2h_answer

    # Historical team participation check
    if re.search(r"\b(participat(?:e|ed|ing|ion)|take part|involved)\b", text):
        participation_answer = _team_participation_answer(text, load_match_results())
        if participation_answer is not None:
            return participation_answer

    # League-stage match count
    if team:
        league_answer = _league_stage_match_count_answer(text, load_match_results(), team)
        if league_answer is not None:
            return league_answer

    # Match count check
    asks_match_count = bool(re.search(r"\b(match|matches|game|games|appearance|appearances)\b", text)) and (
        bool(re.search(r"\b(how many|number of|count|total|played|play)\b", text)) or team is not None
    )
    if asks_match_count and team:
        return _master_match_count_answer(text, load_match_results(), team)

    # Team run totals
    team_run_question = bool(team) and bool(re.search(r"\b(runs?|scor(?:e|ed|ing)|batting|total)\b", text)) and bool(re.search(r"\b(how many|total|scored|score|runs?)\b", text))
    if team_run_question and {"batting_team", "runs_off_bat"}.issubset(data.columns):
        team_rows = data[data["_batting_team_norm"].isin(
            {_normalize(a) for a in TEAM_ALIASES.get(team, [])} | {_normalize(team)}
        )]
        total = pd.to_numeric(team_rows["runs_off_bat"], errors="coerce").fillna(0)
        if "extras" in team_rows.columns:
            total = total + pd.to_numeric(team_rows["extras"], errors="coerce").fillna(0)
        return f"{team} scored {int(total.sum())} total runs {_season_description(season)} in the local dataset."

    # 2. Individual player queries (Natural Google-style Q&A)
    player = _find_player(text, data)
    if not player:
        # Check against full dataset if player was not in filtered season
        player = _find_player(text, df)

    if player:
        # Player vs Opponent Team
        pvt_team = _find_team(text)
        if pvt_team and (re.search(r"\b(vs|versus|against)\b", text) or re.search(r"\b(runs?|scored|wickets?)\b", text)):
            p_norm = _normalize(player)
            if "bowling_team" in data.columns and "striker" in data.columns:
                opp_aliases = {_normalize(a) for a in TEAM_ALIASES.get(pvt_team, [])} | {_normalize(pvt_team)}
                opp_rows = data[data["_bowling_team_norm"].isin(opp_aliases) & (data["_striker_norm"] == p_norm)]
                total_vs = int(pd.to_numeric(opp_rows["runs_off_bat"], errors="coerce").fillna(0).sum())
                return f"{player} scored {total_vs} batter runs against {pvt_team} {_season_description(season)}."

        # Player profile / career overview check
        if re.search(r"\b(profile|career|overview|all[- ]?time|summary)\b", text) and not season:
            profile = get_player_profile(player)
            if profile["found"]:
                return (
                    f"🌟 **{profile['name']} — IPL Career Overview:**\n"
                    f"• **Matches:** {profile['matches']} matches\n"
                    f"• **Batting:** {profile['runs']} total runs\n"
                    f"• **Bowling:** {profile['wickets']} credited wickets"
                )

        # Compute rich Google-style player stats card
        return _player_season_stats(player, data, season, text)

    return None


def get_player_profile(player_name, season=None):
    """Return summary dictionary for a named player."""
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

    canonical = _find_player(player_name, df)
    if not canonical:
        return result

    result["name"] = canonical
    result["found"] = True
    p_norm = _normalize(canonical)

    if season is not None:
        data, _s, _err = _season_filtered_data(_normalize(str(season)), df)
    else:
        data = df

    if "striker" in data.columns and "_striker_norm" in data.columns and "runs_off_bat" in data.columns:
        bat_rows = data[data["_striker_norm"] == p_norm]
        result["runs"] = int(pd.to_numeric(bat_rows["runs_off_bat"], errors="coerce").fillna(0).sum())

    credited = _credited_wickets_data(data)
    if credited is not None and "_bowler_norm" in credited.columns:
        result["wickets"] = int((credited["_bowler_norm"] == p_norm).sum())

    if "match_id" in data.columns:
        match_ids = set()
        for col, norm_col in [("striker", "_striker_norm"), ("bowler", "_bowler_norm"),
                               ("non_striker", "_non_striker_norm"), ("player_dismissed", "_player_dismissed_norm")]:
            if col in data.columns and norm_col in data.columns:
                match_ids.update(data.loc[data[norm_col] == p_norm, "match_id"].dropna().unique())
        result["matches"] = len(match_ids)

    return result


_PRONOUN_PLAYER = re.compile(
    r"\b(him|he|his|that player|this player|the player|the batsman|the batter|the bowler)\b", re.IGNORECASE
)
_PRONOUN_TEAM = re.compile(
    r"\b(them|that team|this team|their team)\b", re.IGNORECASE
)
_PRONOUN_SEASON = re.compile(
    r"\b(that season|this season|that year|this year|in this ipl|in that ipl|this ipl|that ipl)\b", re.IGNORECASE
)


def get_ipl_data_answer_with_context(question, context):
    """Resolve conversational context and return data-backed IPL response."""
    if not isinstance(question, str):
        return None, question

    resolved = question
    ctx_player = (context or {}).get("last_player")
    ctx_team = (context or {}).get("last_team")
    ctx_season = (context or {}).get("last_season")

    if ctx_player and _PRONOUN_PLAYER.search(resolved):
        resolved = _PRONOUN_PLAYER.sub(ctx_player, resolved)

    if ctx_team and _PRONOUN_TEAM.search(resolved):
        resolved = _PRONOUN_TEAM.sub(ctx_team, resolved)

    if ctx_season and _PRONOUN_SEASON.search(resolved):
        resolved = _PRONOUN_SEASON.sub(ctx_season, resolved)

    # Incomplete shorthand follow-up questions with player in context
    # Only inject previous player when: query has stat word, no explicit player or team mentioned,
    # and no leaderboard/tournament intent (which would be polluted by player prefix)
    has_stat_word = bool(re.search(r"\b(total|score|runs?|wickets?|strike\s*rate|average|sixes?|4s|6s)\b", resolved, re.IGNORECASE))
    is_leaderboard = bool(re.search(
        r"\b(orange cap|purple cap|most runs?|most wickets?|most sixes?|highest score|top run|top wicket|leading run|leading wicket|who has the most|all.?time)\b",
        resolved, re.IGNORECASE
    ))
    is_winner_query = bool(re.search(r"\b(who won|winner|champions?|won the|title|trophy|trophies)\b", resolved, re.IGNORECASE))
    has_explicit_team = bool(_find_team(_normalize(resolved)))
    if has_stat_word and ctx_player and not is_leaderboard and not is_winner_query and not has_explicit_team:
        df = load_ipl_data()
        existing = _find_player(_normalize(resolved), df)
        if not existing:
            resolved = f"{ctx_player} {resolved}"

    # If context has a season and user did not specify a new year, propagate season for follow-ups
    has_year = bool(re.search(r"\b(20\d{2})\b", resolved))
    if not has_year and ctx_season and not re.search(r"\b(all[- ]?time|career|overall)\b", resolved, re.IGNORECASE):
        resolved = f"{resolved} in {ctx_season}"

    answer = get_ipl_data_answer(resolved)
    return answer, resolved


def extract_last_mentioned_entities(question, answer):
    """Scan dialogue to persist last mentioned entities in session context."""
    combined = question + " " + (answer or "")
    result = {"last_player": None, "last_team": None, "last_season": None}

    season_matches = re.findall(r"\b(20\d{2})\b", combined)
    if season_matches:
        result["last_season"] = season_matches[-1]

    combined_lower = combined.lower()
    last_team_pos = -1
    for canonical, aliases in TEAM_ALIASES.items():
        for alias in aliases:
            pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
            for m in re.finditer(pattern, combined_lower):
                if m.start() > last_team_pos:
                    last_team_pos = m.start()
                    result["last_team"] = canonical

    # Extract player from header: e.g. "🏏 **V Kohli —"
    m_player = re.search(r"\*\*(.+?)\s*—", answer or "")
    if m_player:
        result["last_player"] = m_player.group(1).strip()
    else:
        try:
            df = load_ipl_data()
            found = _find_player(_normalize(combined), df)
            if found:
                result["last_player"] = found
        except Exception:
            pass

    return result

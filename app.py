import os
from pathlib import Path
import json
import re
import secrets
import urllib.request
import urllib.error
from datetime import datetime, timezone

import joblib
import pandas as pd
from flask import Flask, request, render_template, jsonify, session
from flask_cors import CORS

from ipl_data import get_ipl_data_answer

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
)
CORS(app, supports_credentials=True, resources={r"/*": {"origins": "*"}})

# Secret key for session-based conversation memory
app.secret_key = secrets.token_hex(32)

# --------------------------------------------------
# 1. LOAD TRAINED MODEL AND OPTIONAL CALIBRATOR
# --------------------------------------------------

MODEL_PATH = Path("models/win_probability_model.joblib")

if not MODEL_PATH.exists():
    alt_path = Path(__file__).parent / "models" / "win_probability_model.joblib"
    if alt_path.exists():
        MODEL_PATH = alt_path
    else:
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH.resolve()}. "
            "Run train_model.py first."
        )

artifact = joblib.load(MODEL_PATH)

model = artifact["model"]
calibrator = artifact.get("calibrator")
FEATURES = artifact["features"]

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_URL = os.environ.get("OLLAMA_URL", f"{OLLAMA_BASE_URL}/api/generate")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:latest")
FORCE_OLLAMA_ACTIVE = os.environ.get("FORCE_OLLAMA_ACTIVE", "true").lower() in ("true", "1", "yes")

# Load the IPL player list from the project folder.
PROJECT_DIR = Path(__file__).resolve().parent
PLAYER_LIST_PATH = PROJECT_DIR / "data_out" / "players.csv"

# In-memory cache for player search data (loaded once on first use)
_player_search_cache = None


def load_ipl_player_names():
    """Return unique player names extracted from the local IPL CSV files."""
    if not PLAYER_LIST_PATH.exists():
        return []
    try:
        player_frame = pd.read_csv(PLAYER_LIST_PATH)
        if "player_name" not in player_frame.columns:
            return []
        names = {
            str(value).strip()
            for value in player_frame["player_name"].dropna()
            if str(value).strip()
        }
        return sorted(names, key=str.casefold)
    except Exception as exc:
        print(f"Could not load IPL player list: {exc}")
        return []


def load_player_search_data():
    """Load player data with stats for autocomplete search, cached after first call."""
    global _player_search_cache
    if _player_search_cache is not None:
        return _player_search_cache

    if not PLAYER_LIST_PATH.exists():
        _player_search_cache = []
        return _player_search_cache

    try:
        player_frame = pd.read_csv(PLAYER_LIST_PATH)
        if "player_name" not in player_frame.columns:
            _player_search_cache = []
            return _player_search_cache

        records = []
        for _, row in player_frame.iterrows():
            p_name = str(row.get("player_name", "")).strip()
            if not p_name:
                continue
            full_name = str(row.get("full_name", p_name)).strip()
            display = str(row.get("display_name", f"{full_name} ({p_name})" if full_name != p_name else p_name)).strip()
            
            try:
                runs = int(row.get("total_runs", 0))
            except (ValueError, TypeError):
                runs = 0
            try:
                wickets = int(row.get("total_wickets", 0))
            except (ValueError, TypeError):
                wickets = 0
            try:
                matches = int(row.get("matches", 0))
            except (ValueError, TypeError):
                matches = 0

            records.append({
                "name": p_name,
                "full_name": full_name,
                "display_name": display,
                "total_runs": runs,
                "total_wickets": wickets,
                "matches": matches
            })

        _player_search_cache = records
        return _player_search_cache

    except Exception as exc:
        print(f"Could not load player search data: {exc}")
        _player_search_cache = []
        return _player_search_cache


def is_player_list_question(message):
    text = re.sub(r"[^a-z0-9 ]+", " ", message.lower())
    text = re.sub(r"\s+", " ", text).strip()

    patterns = [
        r"\b(all|every|complete|full)\b.{0,35}\b(players?|player names|names)\b",
        r"\b(list|show|give|display|print)\b.{0,45}\b(players?|player names)\b",
        r"\b(players?|player names)\b.{0,35}\b(list|names|dataset|csv|available|all)\b",
        r"\bwho are (the )?(players|all players)\b",
    ]
    return any(re.search(pattern, text) for pattern in patterns)


# --------------------------------------------------
# 2. LOCAL OLLAMA LLM HELPER
# --------------------------------------------------

def ask_local_llm(prompt, timeout=90):
    """Call the smaller local Ollama model with concise generation settings."""
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {
            "num_predict": 300,
            "temperature": 0.3,
        },
    }

    request_object = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(request_object, timeout=timeout) as response:
            result = json.loads(response.read().decode("utf-8"))
            return result.get("response", "No explanation returned.")

    except urllib.error.URLError:
        return (
            "The probability was calculated, but Ollama is unavailable. "
            f"Start Ollama and make sure {OLLAMA_MODEL} is installed."
        )

    except Exception as exc:
        return f"Local LLM explanation unavailable: {exc}"


def _ollama_available():
    """Return True if Ollama is forced active via env or responds locally/remotely."""
    if FORCE_OLLAMA_ACTIVE:
        return True
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/tags",
            method="GET",
        )
        with urllib.request.urlopen(req, timeout=3):
            return True
    except Exception:
        return False


# --------------------------------------------------
# LOCAL LLM QUERY INTERPRETER FOR IPL STATISTICS
# --------------------------------------------------

def interpret_ipl_statistics_question(message, timeout=45):
    """Use local Qwen to rewrite varied wording into a query ipl_data.py supports.

    Qwen only interprets intent here. It does not provide statistical answers;
    all returned figures must still be calculated by get_ipl_data_answer().
    """
    prompt = f"""You are a query parser for a local IPL cricket statistics database.
Return ONLY one valid JSON object with exactly these keys:
{{"is_ipl_stats_question": true, "canonical_query": "..."}}
OR
{{"is_ipl_stats_question": false, "canonical_query": ""}}

Set true when the user asks a question answerable from the local IPL ball-by-ball
or match-master CSV, including:
- match counts, team participation, team lists, season lists
- one team's player names recorded in a season / squad-like list
- scores or innings totals for one team against another, optionally by season
- team total runs, player batter runs, player credited wickets
- top run scorers or top credited wicket takers
- compare teams by match appearances
- venues and basic match/innings facts only when present in the CSV

The user may ask in ANY language or mix languages. Understand the question, translate
its intent into a short conventional English database question, and output ONLY JSON.
Preserve all entities, aliases, seasons, metrics, opponent/team pairs and requested limits.
Never answer the statistic yourself. Do not convert an uncertain player name to another player.
Expand obvious team abbreviations only when unambiguous (MI=Mumbai Indians,
RCB=Royal Challengers Bengaluru, CSK=Chennai Super Kings, etc.). Do not invent
missing seasons or entities. If the request is general cricket knowledge, live
information, a match prediction, or a statistic outside the supported list, use false.
Do not answer the question and do not include markdown fences or extra text.

User question: {message}
JSON:"""
    raw = ask_local_llm(prompt, timeout=timeout)
    if not isinstance(raw, str) or raw.startswith((
        "The probability was calculated, but Ollama is unavailable.",
        "Local LLM explanation unavailable:",
    )):
        return None
    # Accept clean JSON and tolerate accidental surrounding prose/fences.
    try:
        parsed = json.loads(raw.strip())
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
        if not match:
            return None
        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    if not isinstance(parsed, dict):
        return None
    if parsed.get("is_ipl_stats_question") is not True:
        return None
    canonical = parsed.get("canonical_query")
    if not isinstance(canonical, str) or not canonical.strip() or len(canonical) > 1000:
        return None
    return canonical.strip()


# --------------------------------------------------
# 3. MODEL PROBABILITY CALCULATION
# --------------------------------------------------

def get_win_probability(row):
    """
    Return batting-team win probability as a percentage.
    Applies the calibrator when the saved model contains one.
    """
    probabilities = model.predict_proba(row)[0]
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("The trained model does not contain the win class (1).")

    win_probability = float(probabilities[classes.index(1)])

    if calibrator is not None:
        calibrated = calibrator.predict_proba([[win_probability]])[0]
        calibrated_classes = list(calibrator.classes_)

        if 1 not in calibrated_classes:
            raise ValueError("The calibration model does not contain win class (1).")

        win_probability = float(calibrated[calibrated_classes.index(1)])

    return max(0.0, min(100.0, win_probability * 100.0))


# --------------------------------------------------
# 4. SENSITIVITY WHAT-IF GRAPH GENERATION
# --------------------------------------------------

def build_probability_graph(score, wickets, target, current_balls):
    """
    Recalculate the model for hypothetical states across the innings,
    keeping current score and wickets fixed.
    """
    standard_points = [120, 108, 96, 84, 72, 60, 48, 36, 24, 12, 6, 1]

    balls_values = sorted(
        {
            balls
            for balls in standard_points + [current_balls]
            if current_balls <= balls <= 120 and balls > 0
        },
        reverse=True,
    )

    if not balls_values:
        balls_values = [current_balls]

    points = []
    runs_required = max(1, target - score)

    for balls_remaining in balls_values:
        legal_balls = 120 - balls_remaining
        overs_bowled = legal_balls / 6.0

        current_run_rate = score / overs_bowled if overs_bowled > 0 else 0.0
        required_run_rate = runs_required / (balls_remaining / 6.0) if balls_remaining > 0 else 0.0

        feature_values = {
            "score": score,
            "wickets": wickets,
            "balls_remaining": balls_remaining,
            "runs_required": runs_required,
            "target": target,
            "current_run_rate": current_run_rate,
            "required_run_rate": required_run_rate,
        }

        row = pd.DataFrame(
            [[feature_values[name] for name in FEATURES]],
            columns=FEATURES,
        )

        probability = get_win_probability(row)
        points.append({
            "balls": balls_remaining,
            "probability": probability,
        })

    width = 720
    height = 240
    left = 55
    right = 15
    top = 25
    bottom = 35

    plot_width = width - left - right
    plot_height = height - top - bottom

    def x_pos(index):
        if len(points) <= 1:
            return left + plot_width / 2
        return left + index * plot_width / (len(points) - 1)

    def y_pos(prob):
        return top + (100.0 - prob) / 100.0 * plot_height

    svg_points = " ".join(
        f"{x_pos(i):.1f},{y_pos(point['probability']):.1f}"
        for i, point in enumerate(points)
    )

    circles = "".join(
        (
            f'<circle cx="{x_pos(i):.1f}" '
            f'cy="{y_pos(point["probability"]):.1f}" '
            f'r="4" fill="#10b981" '
            f'data-balls="{point["balls"]}" '
            f'data-prob="{point["probability"]:.1f}"/>'
        )
        for i, point in enumerate(points)
    )

    current_point = next(
        (i for i, point in enumerate(points) if point["balls"] == current_balls),
        None,
    )

    current_x = x_pos(current_point) if current_point is not None else None
    current_y = y_pos(points[current_point]["probability"]) if current_point is not None else None
    current_probability = (
        points[current_point]["probability"] if current_point is not None else None
    )

    return {
        "points": svg_points,
        "circles": circles,
        "width": width,
        "height": height,
        "first_balls": points[0]["balls"],
        "last_balls": points[-1]["balls"],
        "current_x": current_x,
        "current_y": current_y,
        "current_probability": current_probability,
        "current_balls": current_balls,
        "raw_points": points,
    }


# --------------------------------------------------
# 5. CORE PREDICTION CONTROLLER
# --------------------------------------------------

def compute_match_prediction(score, wickets, balls_remaining, runs_required, target):
    """Validate inputs and compute all match probabilities, rates, and graph."""
    if not (0 <= score <= 1000):
        raise ValueError("Score must be between 0 and 1000.")
    if not (0 <= wickets <= 9):
        raise ValueError("Wickets lost must be between 0 and 9.")
    if not (1 <= balls_remaining <= 120):
        raise ValueError("Balls remaining must be between 1 and 120.")
    if not (1 <= runs_required <= 1000):
        raise ValueError("Runs required must be between 1 and 1000.")
    if not (1 <= target <= 1000):
        raise ValueError("Target must be between 1 and 1000.")
    if score + runs_required != target:
        raise ValueError("Score + runs required must equal target.")

    legal_balls = 120 - balls_remaining
    overs_bowled = legal_balls / 6.0
    current_rr = score / overs_bowled if overs_bowled > 0 else 0.0
    required_rr = runs_required / (balls_remaining / 6.0) if balls_remaining > 0 else 0.0

    feature_values = {
        "score": score,
        "wickets": wickets,
        "balls_remaining": balls_remaining,
        "runs_required": runs_required,
        "target": target,
        "current_run_rate": current_rr,
        "required_run_rate": required_rr,
    }

    row = pd.DataFrame(
        [[feature_values[name] for name in FEATURES]],
        columns=FEATURES,
    )

    probability = get_win_probability(row)
    graph = build_probability_graph(score, wickets, target, balls_remaining)

    return {
        "probability": probability,
        "current_rr": current_rr,
        "required_rr": required_rr,
        "graph": graph,
    }


# --------------------------------------------------
# NEW: SESSION CONTEXT AND CONVERSATION MEMORY
# --------------------------------------------------

# Known IPL teams for context extraction
_IPL_TEAMS = [
    "Mumbai Indians", "Chennai Super Kings", "Royal Challengers Bengaluru",
    "Royal Challengers Bangalore", "Kolkata Knight Riders", "Sunrisers Hyderabad",
    "Delhi Capitals", "Delhi Daredevils", "Rajasthan Royals", "Punjab Kings",
    "Kings XI Punjab", "Lucknow Super Giants", "Gujarat Titans",
    "Rising Pune Supergiant", "Rising Pune Supergiants", "Gujarat Lions",
    "Pune Warriors", "Kochi Tuskers Kerala", "Deccan Chargers",
    "MI", "CSK", "RCB", "KKR", "SRH", "DC", "RR", "PBKS", "LSG", "GT",
]


def extract_context_from_history(history):
    """
    Scan the last few turns of conversation to extract contextual entities.

    Returns a dict with keys:
        last_player   – last player name mentioned in AI responses
        last_team     – last team mentioned
        last_season   – last season/year mentioned (e.g. "2023")
        last_stat_topic – "runs", "wickets", or "matches"
    """
    context = {
        "last_player": None,
        "last_team": None,
        "last_season": None,
        "last_stat_topic": None,
    }

    if not isinstance(history, list):
        return context

    # Load known player names for matching
    player_names = load_ipl_player_names()
    # Build a sorted list by length desc so longer names match first
    player_names_sorted = sorted(player_names, key=len, reverse=True)

    # Scan last 6 turns (most recent wins)
    recent = history[-6:] if len(history) > 6 else history
    for item in reversed(recent):
        if not isinstance(item, dict):
            continue
        content = item.get("content", "")
        if not isinstance(content, str):
            continue

        # Season/year detection
        if context["last_season"] is None:
            season_match = re.search(r"\b(201[0-9]|202[0-5])\b", content)
            if season_match:
                context["last_season"] = season_match.group(1)

        # Stat topic detection
        if context["last_stat_topic"] is None:
            if re.search(r"\bwickets?\b", content, re.IGNORECASE):
                context["last_stat_topic"] = "wickets"
            elif re.search(r"\bruns?\b", content, re.IGNORECASE):
                context["last_stat_topic"] = "runs"
            elif re.search(r"\bmatches?\b", content, re.IGNORECASE):
                context["last_stat_topic"] = "matches"

        # Team detection
        if context["last_team"] is None:
            for team in _IPL_TEAMS:
                if re.search(r"\b" + re.escape(team) + r"\b", content, re.IGNORECASE):
                    context["last_team"] = team
                    break

        # Player detection (only in assistant turns to prefer verified facts)
        if context["last_player"] is None and item.get("role") == "assistant":
            for pname in player_names_sorted:
                if re.search(r"\b" + re.escape(pname) + r"\b", content, re.IGNORECASE):
                    context["last_player"] = pname
                    break

        # Stop early if all fields are filled
        if all(context.values()):
            break

    return context


def resolve_query_references(message, context):
    """
    Replace pronouns and vague references in the user message using
    the extracted conversation context.

    Returns the enriched query string (may be identical to message if
    no references were resolved).
    """
    resolved = message
    changes = []

    # --- Player pronoun resolution ---
    player_pronouns = r"\b(him|he|his|that player|this player|the player|the batsman|the batter|the bowler)\b"
    if context.get("last_player") and re.search(player_pronouns, resolved, re.IGNORECASE):
        resolved = re.sub(player_pronouns, context["last_player"], resolved, flags=re.IGNORECASE)
        changes.append(f"player pronoun → {context['last_player']}")

    # --- Team pronoun resolution ---
    team_pronouns = r"\b(them|that team|this team|the team|their team)\b"
    if context.get("last_team") and re.search(team_pronouns, resolved, re.IGNORECASE):
        resolved = re.sub(team_pronouns, context["last_team"], resolved, flags=re.IGNORECASE)
        changes.append(f"team pronoun → {context['last_team']}")

    # --- Season pronoun resolution ---
    season_pronouns = r"\b(that season|this season|the season|that year|this year|the year|in this ipl|in that ipl|this ipl|that ipl)\b"
    if context.get("last_season") and re.search(season_pronouns, resolved, re.IGNORECASE):
        resolved = re.sub(season_pronouns, context["last_season"], resolved, flags=re.IGNORECASE)
        changes.append(f"season pronoun → {context['last_season']}")

    # Check if an entity is already explicitly named in the message
    from ipl_data import _find_player, _find_team
    existing_player = _find_player(resolved)
    has_explicit_team = bool(_find_team(resolved))

    is_general_query = bool(re.search(
        r"\b(trophies|trophy|titles?|championships?|cups?|who won|winner|champions?|orange cap|purple cap|most runs?|most wickets?|most sixes?|highest team|lowest team|highest score|head.?to.?head|h2h|vs|versus|against|record|squad|lineup|all.?time|career)\b",
        resolved, re.IGNORECASE
    ))

    # --- Prepend last player only for direct personal follow-ups ---
    # NEVER prepend if user mentioned a team or asked a tournament/match/leaderboard question!
    if context.get("last_player") and not existing_player and not has_explicit_team and not is_general_query:
        personal_followup = re.search(
            r"\b(what\s+about\s+his|how\s+many\s+did\s+he|his\s+stats|his\s+strike\s*rate|his\s+wickets|his\s+sixes|his\s+fours|how\s+about\s+his)\b",
            resolved, re.IGNORECASE
        )
        if personal_followup:
            resolved = f"{context['last_player']}: {resolved}"
            changes.append(f"prepended player name {context['last_player']}")

    # --- Follow-up without year → inherit last season only if specifically relevant ---
    # NEVER append season to all-time, trophy, head-to-head, or general queries!
    if context.get("last_season") and not is_general_query:
        has_year = bool(re.search(r"\b(20\d{2})\b", resolved))
        if not has_year:
            # Only append season if query is clearly about a specific seasonal stat
            if re.search(r"\b(score|runs?|wickets?|stats|match|played|lineup|squad|performance)\b", resolved, re.IGNORECASE):
                resolved = f"{resolved} in {context['last_season']}"
                changes.append(f"appended season {context['last_season']}")

    if changes:
        print(f"[resolve_query_references] resolved changes: {'; '.join(changes)}")
        print(f"  original: {message!r}")
        print(f"  resolved: {resolved!r}")

    # Optionally use Ollama for more sophisticated rewriting when available
    if changes and _ollama_available():
        try:
            rewrite_prompt = (
                f"You are a query rewriter for a cricket statistics chatbot.\n"
                f"The user said: {message!r}\n"
                f"Based on the conversation context, the references were resolved as: {resolved!r}\n"
                f"If this resolved query makes clear sense as a cricket question, return it unchanged.\n"
                f"If you can improve the phrasing slightly for clarity, do so—but preserve all\n"
                f"entity names and numbers exactly. Return ONLY the final query string, no extra text."
            )
            llm_rewrite = ask_local_llm(rewrite_prompt, timeout=15)
            if (
                isinstance(llm_rewrite, str)
                and llm_rewrite.strip()
                and not llm_rewrite.startswith((
                    "The probability was calculated, but Ollama is unavailable.",
                    "Local LLM explanation unavailable:",
                ))
                and len(llm_rewrite.strip()) < 500
            ):
                resolved = llm_rewrite.strip()
                print(f"[resolve_query_references] LLM further refined: {resolved!r}")
        except Exception as exc:
            print(f"[resolve_query_references] LLM rewrite skipped: {exc}")

    return resolved


def _update_session_context(reply_text, user_message):
    """
    After generating an AI reply, extract any player/team/season mentioned
    and persist them in the Flask session context dict.
    """
    ctx = session.get("chat_context", {})

    # Season (2008 - 2026)
    season_match = re.search(r"\b(200[89]|201[0-9]|202[0-6])\b", reply_text) or re.search(r"\b(200[89]|201[0-9]|202[0-6])\b", user_message)
    if season_match:
        ctx["last_season"] = season_match.group(1)

    # Stat topic
    if re.search(r"\bwickets?\b", reply_text, re.IGNORECASE):
        ctx["last_stat_topic"] = "wickets"
    elif re.search(r"\bruns?\b", reply_text, re.IGNORECASE):
        ctx["last_stat_topic"] = "runs"
    elif re.search(r"\bmatches?\b", reply_text, re.IGNORECASE):
        ctx["last_stat_topic"] = "matches"

    # Team extraction
    for team in _IPL_TEAMS:
        if re.search(r"\b" + re.escape(team) + r"\b", reply_text, re.IGNORECASE) or re.search(r"\b" + re.escape(team) + r"\b", user_message, re.IGNORECASE):
            ctx["last_team"] = team
            break

    # Player extraction - ONLY extract when the reply is genuinely a player card!
    # Player cards start with 🏏, 🎳, 🌟, ⚡, 🔥
    is_player_card = bool(re.search(r"^[🏏🎳🌟⚡🔥🎯]\s*\*\*", reply_text.strip()))
    is_team_or_tourney_card = bool(re.search(r"^[🏆📊⚔️📋📉]\s*\*\*", reply_text.strip()))

    if is_player_card:
        m_card = re.search(r"\*\*(.+?)\s*—", reply_text)
        if m_card:
            candidate = m_card.group(1).strip()
            # Ensure candidate is not a franchise name
            if not any(candidate.lower() in t.lower() for t in _IPL_TEAMS):
                ctx["last_player"] = candidate
    elif is_team_or_tourney_card:
        # Team, Match, or Tournament card: explicitly clear last_player to avoid context pollution!
        ctx["last_player"] = None
    else:
        # For general messages, check user question first for an explicit player
        from ipl_data import _find_player
        user_p = _find_player(user_message)
        if user_p:
            ctx["last_player"] = user_p

    session["chat_context"] = ctx


# --------------------------------------------------
# 6. FLASK WEB ROUTES
# --------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    values = {
        "score": "120",
        "wickets": "3",
        "balls_remaining": "48",
        "runs_required": "65",
        "target": "185",
    }

    error = ""
    explanation = ""

    # Check for POST form submission
    if request.method == "POST":
        for key in values:
            values[key] = request.form.get(key, values[key]).strip()

    try:
        score = int(values["score"])
        wickets = int(values["wickets"])
        balls_remaining = int(values["balls_remaining"])
        runs_required = int(values["runs_required"])
        target = int(values["target"])

        pred = compute_match_prediction(
            score, wickets, balls_remaining, runs_required, target
        )
        probability = pred["probability"]
        current_rr = pred["current_rr"]
        required_rr = pred["required_rr"]
        graph = pred["graph"]

        # Fast default explanation for immediate display
        explanation = (
            f"The batting team has an estimated {probability:.1f}% win probability. "
            f"Requiring {runs_required} runs from {balls_remaining} balls (RRR: {required_rr:.2f}) "
            f"with {10 - wickets} wickets in hand, steady strike rotation and boundary management "
            "will be decisive."
        )

    except Exception as exc:
        error = str(exc)
        probability = 73.3
        current_rr = 10.0
        required_rr = 8.13
        graph = build_probability_graph(120, 3, 185, 48)

    return render_template(
        "index.html",
        values=values,
        probability=probability,
        explanation=explanation,
        current_rr=current_rr,
        required_rr=required_rr,
        graph=graph,
        error=error,
    )


# --------------------------------------------------
# 7. ASYNC PREDICTION API ROUTE (NO FULL-PAGE RELOAD)
# --------------------------------------------------

@app.route("/api/predict", methods=["POST"])
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        score = int(data.get("score", 120))
        wickets = int(data.get("wickets", 3))
        balls_remaining = int(data.get("balls_remaining", 48))
        runs_required = int(data.get("runs_required", 65))
        target = int(data.get("target", 185))

        pred = compute_match_prediction(
            score, wickets, balls_remaining, runs_required, target
        )

        return jsonify({
            "success": True,
            "probability": pred["probability"],
            "current_rr": pred["current_rr"],
            "required_rr": pred["required_rr"],
            "graph": pred["graph"],
        })

    except Exception as exc:
        return jsonify({"success": False, "error": str(exc)}), 400


# --------------------------------------------------
# 8. ASYNC AI EXPLANATION ROUTE (PARALLEL TO UI)
# --------------------------------------------------

@app.route("/api/explain", methods=["POST"])
def api_explain():
    data = request.get_json(silent=True) or {}
    match_state = data.get("match_state", {})
    probability = float(data.get("probability", 73.3))

    score = int(match_state.get("score", 120))
    wickets = int(match_state.get("wickets", 3))
    balls_remaining = int(match_state.get("balls_remaining", 48))
    runs_required = int(match_state.get("runs_required", 65))
    target = int(match_state.get("target", 185))

    legal_balls = 120 - balls_remaining
    overs_bowled = legal_balls / 6.0
    current_rr = score / overs_bowled if overs_bowled > 0 else 0.0
    required_rr = runs_required / (balls_remaining / 6.0) if balls_remaining > 0 else 0.0

    prompt = f"""
You are a senior cricket analyst explaining a machine-learning win probability estimate.

Current match state:
Score: {score}/{wickets}
Target: {target}
Runs required: {runs_required}
Balls remaining: {balls_remaining} ({(balls_remaining/6.0):.1f} overs)
Current run rate: {current_rr:.2f} runs/over
Required run rate: {required_rr:.2f} runs/over
Model-estimated batting-team win probability: {probability:.1f}%

Explain the chase in simple English in fewer than 100 words.
Use the supplied probability exactly; do not recalculate it.
Mention the required run rate, wickets in hand, and balls remaining.
Do not invent teams, players or match events.
State that the probability is a model estimate, not a certainty.
"""
    explanation = ask_local_llm(prompt, timeout=15)
    if not explanation or "unavailable" in explanation.lower() or "error" in explanation.lower():
        explanation = (
            f"The batting team has an estimated {probability:.1f}% win probability. "
            f"Requiring {runs_required} runs from {balls_remaining} balls (RRR: {required_rr:.2f}) "
            f"with {10 - wickets} wickets in hand, disciplined strike rotation and preserving wickets "
            "will be decisive for the chase."
        )
    return jsonify({"explanation": explanation})


# --------------------------------------------------
# NEW: HEALTH CHECK API
# --------------------------------------------------

@app.route("/api/health", methods=["GET"])
def api_health():
    """Return system health status for frontend display."""
    ollama_ok = _ollama_available()

    # Count players
    player_names = load_ipl_player_names()
    player_count = len(player_names)

    # Get seasons from IPL data if available
    seasons = []
    try:
        ipl_ball_path = PROJECT_DIR / "data" / "ipl" / "all_matches.csv"
        if ipl_ball_path.exists():
            df = pd.read_csv(ipl_ball_path, usecols=["season"])
            seasons = sorted(df["season"].dropna().unique().tolist())
            seasons = [str(s) for s in seasons]
    except Exception:
        pass

    return jsonify({
        "ollama": ollama_ok,
        "model_loaded": True,
        "player_count": player_count,
        "seasons": seasons,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


# --------------------------------------------------
# NEW: PLAYER SEARCH AUTOCOMPLETE API
# --------------------------------------------------

@app.route("/api/players/search", methods=["GET"])
def api_players_search():
    """
    Fuzzy player name autocomplete.
    GET /api/players/search?q=<query>
    Returns top 10 matches sorted by career impact (runs + wickets).
    """
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify([])

    players = load_player_search_data()
    if not players:
        return jsonify([])

    query_lower = query.lower()

    exact_or_prefix = []
    substring_matches = []

    for p in players:
        name_l = p["name"].lower()
        full_l = p.get("full_name", "").lower()
        disp_l = p.get("display_name", "").lower()

        score = p.get("total_runs", 0) + p.get("total_wickets", 0) * 20

        if name_l.startswith(query_lower) or full_l.startswith(query_lower):
            exact_or_prefix.append((score, p))
        elif query_lower in name_l or query_lower in full_l or query_lower in disp_l:
            substring_matches.append((score, p))

    # Sort each group by career prominence
    exact_or_prefix.sort(key=lambda x: x[0], reverse=True)
    substring_matches.sort(key=lambda x: x[0], reverse=True)

    results = [item[1] for item in exact_or_prefix] + [item[1] for item in substring_matches]
    return jsonify(results[:10])


# --------------------------------------------------
# NEW: QUICK STATS API
# --------------------------------------------------

@app.route("/api/stats/quick", methods=["POST"])
def api_stats_quick():
    """
    Quick stats endpoint bypassing the full chat pipeline.
    POST body: {"type": "top_batters", "season": "2023", "limit": 5}
    Types: top_batters, top_bowlers, team_wins, player_summary
    """
    data = request.get_json(silent=True) or {}
    stat_type = data.get("type", "").strip()
    season = data.get("season", "")
    limit = int(data.get("limit", 5))
    limit = max(1, min(limit, 50))  # clamp 1–50
    player_name = data.get("player", "").strip()

    if stat_type not in ("top_batters", "top_bowlers", "team_wins", "player_summary"):
        return jsonify({
            "error": "type must be one of: top_batters, top_bowlers, team_wins, player_summary"
        }), 400

    # Build a canonical query and delegate to get_ipl_data_answer
    if stat_type == "top_batters":
        query = f"top {limit} run scorers"
        if season:
            query += f" in {season}"

    elif stat_type == "top_bowlers":
        query = f"top {limit} wicket takers"
        if season:
            query += f" in {season}"

    elif stat_type == "team_wins":
        query = "team win counts"
        if season:
            query += f" in {season}"

    elif stat_type == "player_summary":
        if not player_name:
            return jsonify({"error": "player name required for player_summary"}), 400
        query = f"total runs and wickets for {player_name}"
        if season:
            query += f" in {season}"

    try:
        answer = get_ipl_data_answer(query)
        if answer is None:
            return jsonify({
                "type": stat_type,
                "season": season or "all",
                "result": None,
                "message": "No data found for this query.",
            })
        return jsonify({
            "type": stat_type,
            "season": season or "all",
            "result": answer,
        })
    except Exception as exc:
        return jsonify({"error": f"Stats query failed: {exc}"}), 503


# --------------------------------------------------
# 9. CRICKET AI CHATBOT ROUTE (ENHANCED WITH CONTEXT)
# --------------------------------------------------

def translate_answer_to_question_language(answer, original_question, timeout=45):
    """Translate a verified answer to the user's language without changing facts."""
    if not isinstance(original_question, str) or not original_question.strip():
        return answer
    # Instant response for English queries without Ollama round-trip
    is_ascii = all(ord(c) < 128 for c in original_question)
    if is_ascii:
        return answer
    if not _ollama_available():
        return answer
    prompt = f"""Translate the answer below into the same language as the user's question.
If the question is in English, return the answer in English.
Preserve every number, player/team name, season, match ID, statistic, and uncertainty exactly.
Do not add facts, omit lines, calculate anything, or answer a different question.
Return only the translated answer.

User question:
{original_question}

Verified answer:
{answer}
"""
    translated = ask_local_llm(prompt, timeout=timeout)
    if not isinstance(translated, str) or not translated.strip():
        return answer
    if translated.startswith(("The probability was calculated, but Ollama is unavailable.",
                              "Local LLM explanation unavailable:")):
        return answer
    return translated.strip()


@app.route("/chat", methods=["POST"])
def cricket_chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Please enter a question."}), 400
    message = message.strip()
    if len(message) > 1000:
        return jsonify({"error": "Please keep your question under 1000 characters."}), 400

    # --- Context-aware query enhancement ---
    supplied_history = data.get("history", [])
    history_context = extract_context_from_history(supplied_history)

    # Merge history-extracted context with persisted session context
    session_ctx = session.get("chat_context", {})
    merged_context = {
        "last_player": session_ctx.get("last_player") or history_context.get("last_player"),
        "last_team": session_ctx.get("last_team") or history_context.get("last_team"),
        "last_season": session_ctx.get("last_season") or history_context.get("last_season"),
        "last_stat_topic": session_ctx.get("last_stat_topic") or history_context.get("last_stat_topic"),
    }

    # Resolve pronouns / vague references in the user's message
    resolved_message = resolve_query_references(message, merged_context)

    # Answer full-player-list requests directly from the local CSV instead
    # of asking the LLM to recall names. The model and prediction logic stay intact.
    if is_player_list_question(resolved_message):
        player_names = load_ipl_player_names()
        if not player_names:
            return jsonify({
                "error": (
                    "I could not load data_out/players.csv. "
                    "Run scripts\\extract_ipl_players.py first and check that "
                    "data_out/players.csv exists beside app.py."
                )
            }), 503
        return jsonify({
            "reply": (
                f"Found {len(player_names)} unique player names in your IPL CSV dataset:\n"
                + "\n".join(f"- {name}" for name in player_names)
            ),
            "source": "data_out/players.csv",
            "player_count": len(player_names),
        })

    # Step 2: retrieve relevant IPL statistics from the local CSV.
    # Unsupported questions return None and continue to the general Qwen chatbot.
    ipl_query_error = None
    try:
        ipl_data_context = get_ipl_data_answer(resolved_message)
    except Exception as exc:
        print(f"IPL data query failed: {exc}")
        ipl_data_context = None
        ipl_query_error = str(exc)

    # Do not let the LLM invent a statistic if the local IPL database itself failed.
    likely_ipl_data_question = bool(re.search(
        r"(?i)\b(ipl|team|teams|player|players|score|scores|runs?|wickets?|matches?|"
        r"played|versus|\bvs\b|squad|roster|season|venue|record|statistics|stats)\b",
        resolved_message,
    ))
    if ipl_query_error and likely_ipl_data_question:
        return jsonify({
            "error": (
                "I could not query the local IPL data, so I will not guess a statistic. "
                f"Check data/ipl/all_matches.csv and data/ipl/match_results.csv. Details: {ipl_query_error}"
            )
        }), 503

    # Return supported IPL statistics directly from the local dataset.
    # This prevents unrelated match-state details from being added by Qwen.
    if ipl_data_context is not None:
        localized_answer = translate_answer_to_question_language(ipl_data_context, message)
        _update_session_context(localized_answer, message)
        # Persist last 20 messages in session
        _append_to_session_history(message, localized_answer)
        return jsonify({
            "reply": localized_answer,
            "source": "data/ipl/all_matches.csv",
            "resolved_query": resolved_message if resolved_message != message else None,
        })

    # If exact wording was not recognized, ask local Qwen to classify and rewrite
    # the question. Qwen never supplies the statistic itself; Python re-runs the
    # normalized query against the CSV and only returns a verified result.
    canonical_query = interpret_ipl_statistics_question(resolved_message)
    if canonical_query:
        try:
            interpreted_answer = get_ipl_data_answer(canonical_query)
        except Exception as exc:
            print(f"Interpreted IPL data query failed: {exc}")
            interpreted_answer = None
        if interpreted_answer is not None:
            localized_answer = translate_answer_to_question_language(interpreted_answer, message)
            _update_session_context(localized_answer, message)
            _append_to_session_history(message, localized_answer)
            return jsonify({
                "reply": localized_answer,
                "source": "data/ipl/all_matches.csv",
                "interpreted_query": canonical_query,
                "resolved_query": resolved_message if resolved_message != message else None,
            })

    raw_state = data.get("match_state", {})
    scenario = re.search(
        r"(?i)\b(\d{1,3})\s*/\s*(\d{1,2})\b.{0,100}?"
        r"\b(?:needs?|need|requires?|require)\s+(\d{1,3})\s+runs?\s+"
        r"(?:from|off|in)\s+(\d{1,3})\s+balls?\b",
        resolved_message,
    )
    if scenario:
        scenario_score, scenario_wickets, scenario_required, scenario_balls = map(
            int, scenario.groups()
        )
        raw_state = {
            "score": scenario_score,
            "wickets": scenario_wickets,
            "runs_required": scenario_required,
            "balls_remaining": scenario_balls,
            "target": scenario_score + scenario_required,
        }

    state_lines = "No match state supplied. Answer general cricket questions."
    current_probability = None

    if isinstance(raw_state, dict) and raw_state:
        try:
            score = int(raw_state.get("score", 0))
            wickets = int(raw_state.get("wickets", 0))
            balls = int(raw_state.get("balls_remaining", 0))
            required = int(raw_state.get("runs_required", 0))
            target = int(raw_state.get("target", 0))

            if not (0 <= score <= 1000 and 0 <= wickets <= 10
                    and 0 <= balls <= 120 and 0 <= required <= 1000
                    and 0 <= target <= 1000):
                raise ValueError("Match values are outside the allowed range.")
            if score + required != target:
                raise ValueError("Score plus runs required does not equal target.")

            current_run_rate = score / ((120 - balls) / 6) if balls < 120 else 0.0
            required_run_rate = required / (balls / 6) if balls > 0 else None
            runs_per_ball = required / balls if balls > 0 else None

            state_lines = (
                f"Current score: {score}/{wickets}. Target: {target}. "
                f"Runs required: {required}. Balls remaining: {balls}. "
                f"Current run rate: {current_run_rate:.2f} runs per over. "
            )
            if required_run_rate is not None:
                state_lines += (
                    f"Required run rate: {required_run_rate:.2f} runs per over. "
                    f"Required average: {runs_per_ball:.2f} runs per ball. "
                )
            else:
                state_lines += "No balls remain; the chase cannot continue under normal rules. "

            if balls > 0 and required > 0 and wickets < 10:
                feature_values = {
                    "score": score,
                    "wickets": min(wickets, 9),
                    "balls_remaining": balls,
                    "runs_required": required,
                    "target": target,
                    "current_run_rate": current_run_rate,
                    "required_run_rate": required_run_rate or 0.0,
                }
                if all(name in feature_values for name in FEATURES):
                    prediction_row = pd.DataFrame(
                        [[feature_values[name] for name in FEATURES]],
                        columns=FEATURES,
                    )
                    current_probability = get_win_probability(prediction_row)
                    state_lines += (
                        f"Model-estimated batting-team win probability: "
                        f"{current_probability:.1f}%. "
                    )

        except (TypeError, ValueError) as exc:
            state_lines = f"Match state was invalid ({exc}). Answer without relying on its calculations."

    history_lines = []
    if isinstance(supplied_history, list):
        for item in supplied_history[-8:]:
            if not isinstance(item, dict):
                continue
            role = item.get("role")
            content = item.get("content")
            if role in ("user", "assistant") and isinstance(content, str):
                history_lines.append(f"{role.capitalize()}: {content[:1500]}")
    history_text = "\n".join(history_lines) or "No previous conversation."

    accuracy_rules = """
CRICKET ACCURACY RULES — FOLLOW THESE STRICTLY:
1. A standard over contains 6 legal balls.
2. Run rates are expressed in runs per OVER, never runs per ball.
3. Required run rate = runs required / (balls remaining / 6).
4. Required runs per ball = runs required / balls remaining.
5. Use the verified calculations supplied below; do not recalculate them differently.
6. Never suggest 5–6 runs per over is enough when the required rate is higher.
7. If asked for a strategy, explain that boundaries and strike rotation may help, but do not guarantee a win.
8. Do not invent live scores, teams, players, or match events.
9. The Random Forest probability is an estimate, not a guarantee. Do not change it.
10. If the chase needs more than 6 runs per ball, explain that it is an extremely difficult requirement; do not say this is the required runs per over.
11. Answer in the same language as the user's latest question. If the user mixes languages, use the dominant language.
12. Always copy calculated values exactly from the verified match data.
13. Round run rates to 2 decimal places using standard rounding.
14. Never say a target is achievable or guaranteed; describe the difficulty based on the match state.
15. Do not recommend 8 runs per over when the required run rate is 8.13.
16. Never recommend a scoring rate lower than the required run rate.
17. If the required run rate is 17.00, explicitly state that 8 runs per over is insufficient.
18. Recommend a scoring rate at or above the required run rate, while explaining that the target is difficult and not guaranteed.
19. Never recommend a scoring rate below the required run rate.
20. When giving strategy, explicitly compare the suggested scoring rate with the verified required run rate.
21. Explain extremely low model probabilities clearly, without changing the probability calculated by Python.
22. DLS stands for Duckworth-Lewis-Stern, never "Desmond Lynam Smith".
23. For general cricket knowledge questions, answer accurately and directly.
24. Finish every sentence and example before ending the response.
25. If an exact official DLS target cannot be calculated from the available information, explain what additional information is needed.
26. Never invent official DLS resource percentages or revised targets.
22. Answer a wide range of cricket questions, including rules,
    history, players, teams, tactics, formats, and statistics.
23. Answer directly using your existing knowledge. Do not require
    the user to provide predefined questions or examples.
24. If the user asks a follow-up question, use the supplied
    conversation history to understand the context.
25. Never invent statistics, records, match results, or player facts.
26. If you are uncertain or lack current information, clearly say so.
27. Give complete answers with finished sentences and examples.
28. Keep simple questions concise and explain complex topics clearly.
29. Do not claim to have accessed the IPL dataset unless data was
    actually provided or retrieved by the application.
30. Do not change Python-calculated win probabilities.
"""

    prompt = f"""
You are Cricket AI, a friendly cricket expert and tutor.
{accuracy_rules}

VERIFIED MATCH DATA CALCULATED BY PYTHON:
{state_lines}

IPL STATISTICS RETRIEVED FROM THE LOCAL CSV:
{ipl_data_context or "No matching IPL statistic was retrieved from the CSV."}

Use the retrieved IPL statistics when they directly answer the user's question.
Do not invent IPL dataset statistics or claim that the CSV was queried when no
matching statistics were retrieved. For general cricket questions, answer from
your existing knowledge and clearly state when current or unsupported data is needed.

Previous conversation:
{history_text}

Latest user question:
{resolved_message}

RESPONSE FORMAT AND FINAL CHECK:
- If match data is present, state the number of balls remaining and convert it
  to overs correctly (balls / 6). For 30 balls, say 5 overs, never 30 overs.
- State required run rate in runs per over and runs per ball as separate values.
- Check every number and unit before responding.
Answer the latest question directly in the same language the user used. For mixed-language questions, use the dominant language.
"""

    reply = ask_local_llm(prompt, timeout=90)
    if reply.startswith("The probability was calculated, but Ollama is unavailable."):
        return jsonify({"error": f"Ollama is unavailable. Start Ollama and check that {OLLAMA_MODEL} is installed."}), 503
    if reply.startswith("Local LLM explanation unavailable:"):
        return jsonify({"error": reply}), 503
    if reply == "No explanation returned.":
        return jsonify({"error": "Ollama returned an empty response. Please try again."}), 503

    # Safety guard against unit mix-up
    if isinstance(raw_state, dict) and raw_state and 'score' in locals():
        answer_lower = reply.lower()
        unit_error = False

        if balls > 0 and re.search(rf"\b{balls}\s+overs?\b", answer_lower):
            unit_error = True

        if required_run_rate is not None and runs_per_ball is not None:
            rr_text = f"{required_run_rate:.2f}"
            rpb_text = f"{runs_per_ball:.2f}"
            if re.search(rf"{re.escape(rr_text)}\s+runs?\s+per\s+ball", answer_lower):
                unit_error = True
            if re.search(rf"{re.escape(rpb_text)}\s+runs?\s+per\s+over", answer_lower):
                unit_error = True

            rr_mentions = re.findall(
                r"(?:required\s+run\s+rate|run\s+rate)\s*(?:is|of|:|=)?\s*([0-9]+(?:\.[0-9]+)?)\s+runs?\s+per\s+over",
                answer_lower,
            )
            if any(abs(float(value) - required_run_rate) > 0.011 for value in rr_mentions):
                unit_error = True

            remaining_mentions = re.findall(r"(\d+)\s+wickets?\s+(?:remain|remaining|left)", answer_lower)
            if any(int(value) != 10 - wickets for value in remaining_mentions):
                unit_error = True

        if unit_error:
            overs_remaining = balls / 6.0
            if balls == 0:
                reply = (
                    f"The chase has no balls remaining. The batting team needs "
                    f"{required} more runs, so it cannot complete the chase "
                    f"through normal play. The model probability is only an estimate."
                )
            else:
                wicket_text = f"{10 - wickets} wickets remain" if wickets < 10 else "all 10 wickets have fallen"
                probability_text = (
                    f" The model-estimated batting-team win probability is {current_probability:.1f}%."
                    if current_probability is not None else ""
                )
                reply = (
                    f"Here are the verified calculations: the batting team has "
                    f"{score} runs and has lost {wickets} wickets. It needs "
                    f"{required} runs from {balls} balls, which is {overs_remaining:.1f} overs. "
                    f"The required run rate is {required_run_rate:.2f} runs per over, "
                    f"and the required average is {runs_per_ball:.2f} runs per ball. "
                    f"{wicket_text.capitalize()}. Frequent boundaries and smart strike rotation "
                    f"are essential.{probability_text}"
                )

    # Update session context with entities found in the reply
    _update_session_context(reply, message)
    _append_to_session_history(message, reply)

    return jsonify({
        "reply": reply,
        "resolved_query": resolved_message if resolved_message != message else None,
    })


def _append_to_session_history(user_msg, assistant_reply):
    """Persist last 20 messages (10 turns) to the Flask session."""
    history = session.get("chat_history", [])
    history.append({"role": "user", "content": user_msg})
    history.append({"role": "assistant", "content": assistant_reply})
    # Keep last 20 entries (10 user+assistant pairs)
    session["chat_history"] = history[-20:]


# --------------------------------------------------
# 10. ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(
        debug=False,
        host="0.0.0.0",
        port=port,
    )

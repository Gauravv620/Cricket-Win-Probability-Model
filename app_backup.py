from pathlib import Path
import json
import re
import urllib.request
import urllib.error

import joblib
import pandas as pd
from flask import Flask, request, render_template, jsonify

from ipl_data import get_ipl_data_answer

app = Flask(
    __name__,
    template_folder=str(Path(__file__).parent / "templates"),
)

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

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:latest"

# Load the IPL player list from the project folder. This does not modify
# the Random Forest model or require Ollama for player-list questions.
PROJECT_DIR = Path(__file__).resolve().parent
PLAYER_LIST_PATH = PROJECT_DIR / "data_out" / "players.csv"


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
    explanation = ask_local_llm(prompt, timeout=90)
    return jsonify({"explanation": explanation})


# --------------------------------------------------
# 9. CRICKET AI CHATBOT ROUTE
# --------------------------------------------------

@app.route("/chat", methods=["POST"])
def cricket_chat():
    data = request.get_json(silent=True) or {}
    message = data.get("message", "")

    if not isinstance(message, str) or not message.strip():
        return jsonify({"error": "Please enter a question."}), 400
    message = message.strip()
    if len(message) > 1000:
        return jsonify({"error": "Please keep your question under 1000 characters."}), 400

    # Answer full-player-list requests directly from the local CSV instead
    # of asking the LLM to recall names. The model and prediction logic stay intact.
    if is_player_list_question(message):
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
    try:
        ipl_data_context = get_ipl_data_answer(message)
    except Exception as exc:
        print(f"IPL data query failed: {exc}")
        ipl_data_context = None

    # Return supported IPL statistics directly from the local dataset.
    # This prevents unrelated match-state details from being added by Qwen.
    if ipl_data_context is not None:
        return jsonify({
            "reply": ipl_data_context,
            "source": "data/ipl/all_matches.csv",
        })

    raw_state = data.get("match_state", {})
    scenario = re.search(
        r"(?i)\b(\d{1,3})\s*/\s*(\d{1,2})\b.{0,100}?"
        r"\b(?:needs?|need|requires?|require)\s+(\d{1,3})\s+runs?\s+"
        r"(?:from|off|in)\s+(\d{1,3})\s+balls?\b",
        message,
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

    supplied_history = data.get("history", [])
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
11. Keep the answer in simple English and reasonably concise.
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
{message}

RESPONSE FORMAT AND FINAL CHECK:
- If match data is present, state the number of balls remaining and convert it
  to overs correctly (balls / 6). For 30 balls, say 5 overs, never 30 overs.
- State required run rate in runs per over and runs per ball as separate values.
- Check every number and unit before responding.
Answer the latest question directly in simple English.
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

    return jsonify({"reply": reply})





# --------------------------------------------------
# 10. ENTRY POINT
# --------------------------------------------------

if __name__ == "__main__":
    app.run(
        debug=False,
        host="127.0.0.1",
        port=5000,
    )

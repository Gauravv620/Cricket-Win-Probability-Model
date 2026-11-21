import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import app
import json

client = app.test_client()

print("--- 1. Testing Health Endpoint ---")
res = client.get("/api/health")
print("Health:", res.status_code, res.get_json())

print("\n--- 2. Testing Player Autocomplete ---")
res = client.get("/api/players/search?q=vir")
print("Search 'vir':", res.status_code, res.get_json()[:3])

print("\n--- 3. Testing Predict Endpoint ---")
payload = {
    "score": 140,
    "wickets": 3,
    "balls_remaining": 42,
    "runs_required": 45,
    "target": 185
}
res = client.post("/api/predict", json=payload)
data = res.get_json()
print("Predict:", res.status_code, "Probability:", data.get("probability"), "CRR:", data.get("current_rr"), "RRR:", data.get("required_rr"))

print("\n--- 4. Testing Chat Endpoint (Natural Language) ---")
chat_tests = [
    "what is the score of virat kohli in 2016 ipl",
    "score of rohit sharma in 2023 ipl",
    "who won in 2022",
    "bumrah wickets in 2022",
    "orange cap in 2016"
]

for q in chat_tests:
    res = client.post("/chat", json={"message": q})
    d = res.get_json()
    reply = d.get("reply", d.get("error", "No reply"))
    print(f"\nUser: {q}")
    print(f"Chatbot: {reply[:130]}...")

print("\n--- 5. Testing Multi-Turn Context Memory ---")
# Turn 1
res1 = client.post("/chat", json={"message": "what is the score of virat kohli in 2016 ipl"})
print("Turn 1 (Virat 2016):", res1.get_json().get("reply")[:90])

# Turn 2 with pronoun 'this player' and 'this ipl'
res2 = client.post("/chat", json={"message": "what is the score of this player in this ipl"})
print("Turn 2 (this player, this ipl):", res2.get_json().get("reply")[:90])

# Turn 3 with 'what about his sixes?'
res3 = client.post("/chat", json={"message": "what about his sixes?"})
print("Turn 3 (his sixes):", res3.get_json().get("reply")[:90])


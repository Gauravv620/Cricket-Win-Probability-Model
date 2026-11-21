from pathlib import Path
import csv
import json

players_file = Path("data_out/players.csv")
output_file = Path("data_out/cricket_sft.jsonl")

with players_file.open("r", encoding="utf-8-sig", newline="") as f:
    players = sorted({
        row["player_name"].strip()
        for row in csv.DictReader(f)
        if row.get("player_name") and row["player_name"].strip()
    }, key=str.casefold)

if not players:
    raise SystemExit("No player names found in data_out/players.csv")

player_list = "\n".join(f"- {name}" for name in players)

questions = [
    "Give me all player names.",
    "List every player in the IPL dataset.",
    "Who are the players in my data?",
    "Show all available player names.",
    "Can you list all IPL players found in my CSV files?",
]

examples = []

for question in questions:
    examples.append({
        "messages": [
            {"role": "user", "content": question},
            {
                "role": "assistant",
                "content": (
                    f"I found {len(players)} unique player names in your IPL CSV files:\n"
                    + player_list
                )
            }
        ]
    })

output_file.parent.mkdir(exist_ok=True)

with output_file.open("w", encoding="utf-8") as f:
    for example in examples:
        f.write(json.dumps(example, ensure_ascii=False) + "\n")

print(f"Player names: {len(players)}")
print(f"Training examples created: {len(examples)}")
print(f"Saved to: {output_file}")

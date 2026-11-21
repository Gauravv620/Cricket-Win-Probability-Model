import sys
import re
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ipl_data import get_ipl_data_answer, _normalize

queries = [
    'what is the score of virat kohli in 2016 ipl',
    'score of rohit sharma in 2023 ipl',
    'how many runs did kl rahul score in 2020',
    'virat kohli stats',
    'bumrah wickets in 2022',
    'who won in 2022',
    'who won ipl 2016',
    'orange cap in 2016',
    'purple cap in 2020',
    'most sixes in 2016',
    'CSK squad in 2023',
    'did Mumbai Indians participate in 2020',
    'MI vs RCB scores in 2019',
    'strike rate of andre russell in 2019',
    'how many sixes did gayle hit in 2011'
]

print("Testing queries with current ipl_data:")
for q in queries:
    res = get_ipl_data_answer(q)
    print(f"Query: {q}")
    print(f"  Result: {str(res)[:100] if res else 'None'}\n")


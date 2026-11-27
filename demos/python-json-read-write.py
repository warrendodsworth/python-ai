"""Tutorial: write JSON, then read it back.

Run: ``uv run python demos/python-json-read-write.py``

This overwrites data.json in the current working directory.
"""

import json
OUTPUT_FILE = "data.json"
person = {"name": "Warren Dodsworth"}

# `with` closes the file even if an error occurs.
with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
    json.dump(person, file, indent=2)

with open(OUTPUT_FILE, encoding="utf-8") as file:
    saved_person = json.load(file)

print(saved_person)

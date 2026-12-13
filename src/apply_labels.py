import json
import sys

which = sys.argv[1] if len(sys.argv) > 1 else "dev"

with open(f"results/{which}_answers.json", encoding="utf-8") as f:
    records = json.load(f)
with open(f"results/{which}_labels.json", encoding="utf-8") as f:
    labels = json.load(f)

counts = {"yes": 0, "partial": 0, "no": 0}
for r in records:
    label = labels[r["question_id"]]
    r["supported"] = label["supported"]
    r["label_reason"] = label["reason"]
    if label["supported"] in counts:
        counts[label["supported"]] += 1

with open(f"results/{which}_answers.json", "w", encoding="utf-8") as f:
    json.dump(records, f, indent=2)

answered = counts["yes"] + counts["partial"] + counts["no"]
print(f"Labeled answers ({which} set): {answered}")
print(f"   supported (yes):     {counts['yes']}/{answered}")
print(f"   partly supported:    {counts['partial']}/{answered}")
print(f"   not supported (no):  {counts['no']}/{answered}")
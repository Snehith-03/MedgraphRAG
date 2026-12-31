"""Compare two label files on the rows both filled in (e.g. a human's first pass vs Claude's labels).
  python scripts/compare_label_sets.py data/labels/sheet_human_pass1.csv data/labels/sheet_claude.csv
Prints agreement, Cohen's kappa and every disagreement with its text. It never reads the checker's answers (key.json).
"""
import csv
import sys

a_path, b_path = sys.argv[1], sys.argv[2]
read = lambda p: {r["id"]: r for r in csv.DictReader(open(p, encoding="utf-8-sig")) if r["label"].strip() in ("0", "1")}
A, B = read(a_path), read(b_path)
text = {r["id"]: r for r in csv.DictReader(open("data/labels/sheet.csv", encoding="utf-8-sig"))}
ids = sorted(set(A) & set(B), key=int)
n = len(ids)
agree = [i for i in ids if A[i]["label"].strip() == B[i]["label"].strip()]
dis = [i for i in ids if i not in agree]
ones_a = sum(A[i]["label"].strip() == "1" for i in ids)
ones_b = sum(B[i]["label"].strip() == "1" for i in ids)
po = len(agree) / n
pe = (ones_a / n) * (ones_b / n) + (1 - ones_a / n) * (1 - ones_b / n)
kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
print(f"rows both labelled: {n} | agree {len(agree)} | disagree {len(dis)} | agreement {po:.2f} | Cohen's kappa {kappa:.2f}")
print(f"A ({a_path}): {ones_a} ones, {n - ones_a} zeros | B ({b_path}): {ones_b} ones, {n - ones_b} zeros")
print("disagreement ids:", dis)
for i in dis:
    print(f"\n[{i}] A={A[i]['label'].strip()}  B={B[i]['label'].strip()}")
    print("  CLAIM  :", text[i]["claim"])
    print("  PASSAGE:", " ".join(text[i]["passage"].split()))

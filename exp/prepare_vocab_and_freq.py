# prepare_vocab_and_freq.py
import json
from collections import Counter
import matplotlib.pyplot as plt

TRAIN_JSON = "json/train.json"
VOCAB_OUT  = "vocab_39.txt"
PLOT_OUT   = "phone_freq_train.png"
COUNT_OUT  = "phone_freq_train.json"

data = json.load(open(TRAIN_JSON))

# 1) vocab from unique phones in train transcriptions (39 phones)
phones = []
for ex in data.values():
    phones.extend(ex["phn"].strip().split())

uniq = sorted(set(phones))
print("Unique phones in train:", len(uniq))

# 2) write vocab_39.txt: first line is blank, total 40 lines
with open(VOCAB_OUT, "w") as f:
    f.write("\n")  # blank token line
    for p in uniq:
        f.write(p + "\n")
print("Wrote", VOCAB_OUT)

# 3) frequency distribution
cnt = Counter(phones)
with open(COUNT_OUT, "w") as f:
    json.dump(cnt, f, indent=2)
print("Wrote", COUNT_OUT)

# bar plot
items = cnt.most_common()
labels = [k for k, _ in items]
values = [v for _, v in items]

plt.figure(figsize=(14, 5))
plt.bar(range(len(labels)), values)
plt.xticks(range(len(labels)), labels, rotation=90)
plt.ylabel("Count in train transcripts")
plt.tight_layout()
plt.savefig(PLOT_OUT, dpi=200)
print("Saved", PLOT_OUT)

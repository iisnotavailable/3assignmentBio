import argparse, itertools, re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.neighbors import KNeighborsClassifier

SEED = 42
N_SPECIES, MIN_SEQ, MAX_SEQ = 10, 15, 30
MIN_BASES, MAX_AMBIGUOUS = 500, 0.01  # quality filter
KMER = range(1, 7)                    # k-mer lengths
N_NEIGHBORS = 3                       # k for k-NN (distinct from k for k-mers)
N_FOLDS, N_REPEATS = 5, 10


def read_fasta(path):
    records, header, chunks = [], None, []
    for line in itertools.chain(open(path, encoding="utf-8"), [">"]):
        line = line.strip()
        if line.startswith(">"):
            if header:
                pid, species, sid = header.split("|")
                # leading/trailing gaps are removed; internal gaps are kept
                seq = "".join(chunks).upper().strip("-")
                records.append((pid, species.strip(), sid, seq))
            header, chunks = line[1:], []
        else:
            chunks.append(line)
    return records


def eligible_species(records):
    groups = defaultdict(list)
    for r in records:
        species, seq = r[1], r[3]
        bases = sum(seq.count(b) for b in "ACGT")
        ambiguous = len(seq) - bases - seq.count("-")
        if (re.fullmatch(r"[A-Z][a-z]+ [a-z]+", species)
                and bases >= MIN_BASES and ambiguous / len(seq) <= MAX_AMBIGUOUS):
            groups[species].append(r)
    return {s: v for s, v in groups.items() if len(v) >= MIN_SEQ}


def select_species(groups):
    genera = defaultdict(list)
    for s in sorted(groups):
        genera[s.split()[0]].append(s)
    order = sorted(genera, key=lambda g: (-len(genera[g]), g))
    return [s for g in order for s in genera[g]][:N_SPECIES]


def sample_sequences(groups, species):
    rng = np.random.default_rng(SEED)
    selected = []
    for s in species:
        v = sorted(groups[s])
        selected += [v[i] for i in rng.choice(len(v), min(MAX_SEQ, len(v)), replace=False)]
    return selected


def reduce_ry(seq):
    return seq.translate(str.maketrans("AGCTKMSWBDHVN-", "RRYYNNNNNNNNNN"))


def kmer_frequencies(seqs, alphabet, k):
    index = {"".join(p): i for i, p in enumerate(itertools.product(alphabet, repeat=k))}
    X = np.zeros((len(seqs), len(index)))
    for r, seq in enumerate(seqs):
        for i in range(len(seq) - k + 1):
            j = index.get(seq[i:i + k])
            if j is not None:
                X[r, j] += 1
    return X / X.sum(axis=1, keepdims=True)


def evaluate(X, y, splits):
    scores = []
    for tr, te in splits:
        knn = KNeighborsClassifier(n_neighbors=N_NEIGHBORS, metric="euclidean")
        pred = knn.fit(X[tr], y[tr]).predict(X[te])
        scores.append(f1_score(y[te], pred, average="macro"))
    return np.array(scores)


def experiment(data):
    y = np.array([r[1] for r in data])
    dna = [r[3] for r in data]
    ry = [reduce_ry(s) for s in dna]

    cv = RepeatedStratifiedKFold(n_splits=N_FOLDS, n_repeats=N_REPEATS, random_state=SEED)
    splits = list(cv.split(np.zeros(len(y)), y))

    f_dna = {k: evaluate(kmer_frequencies(dna, "ACGT", k), y, splits) for k in KMER}
    kmer_ry = sorted(set(KMER) | {2 * k for k in KMER})
    f_ry = {k: evaluate(kmer_frequencies(ry, "RY", k), y, splits) for k in kmer_ry}

    def row(comparison, kd, kr):
        a, b = f_dna[kd], f_ry[kr]
        return {
            "comparison": comparison, "k_DNA": kd, "k_RY": kr,
            "dim_DNA": 4 ** kd, "dim_RY": 2 ** kr,
            "F1_DNA": a.mean(), "sd_DNA": a.std(ddof=1),
            "F1_RY": b.mean(), "sd_RY": b.std(ddof=1),
            "abs_diff": a.mean() - b.mean(),
            "rel_loss_%": 100 * (a.mean() - b.mean()) / a.mean(),
        }

    return pd.DataFrame(
        [row("same k", k, k) for k in KMER] +
        [row("same dimension", k, 2 * k) for k in KMER])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fasta")
    p.add_argument("--out", default="results")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(exist_ok=True)

    records = read_fasta(args.fasta)
    groups = eligible_species(records)
    print(f"Sequences read: {len(records)} | eligible species: {len(groups)}")

    species = select_species(groups)
    data = sample_sequences(groups, species)
    tab = experiment(data)
    tab.to_csv(out / "F1_table.csv", index=False, float_format="%.4f")
    pd.DataFrame([r[:3] for r in data], columns=["ProcessID", "species", "SampleID"]) \
      .to_csv(out / "sample.csv", index=False)
    unique = len({r[3] for r in data})
    print(f"\n=== Sample: {len(data)} sequences ({unique} unique) ===")
    print(", ".join(species))
    print(tab.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
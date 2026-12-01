"""
Sequence tokenization and feature representation module for genomic variants.
Supports:
1. k-mer extraction and mutation-delta vectors for Gradient Boosted Trees (HistGB).
2. Spatial 8-channel one-hot tensor encoding for 1D CNNs.
"""

import itertools
import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def sequence_to_kmers(seq, k=3):
    """
    Decomposes a DNA sequence string into overlapping k-mers.
    Example: 'ACGTG', k=3 -> ['ACG', 'CGT', 'GTG']
    """
    seq = str(seq).upper()
    return [seq[i : i + k] for i in range(len(seq) - k + 1)]


def build_kmer_vocabulary(k=3):
    """
    Generates all 4^k possible nucleotide permutations (e.g., 64 for 3-mers).
    """
    bases = ["A", "C", "G", "T"]
    return sorted(["".join(p) for p in itertools.product(bases, repeat=k)])


class KMerFeatureExtractor:
    """
    Extracts k-mer frequency profiles for reference and mutant sequences,
    and computes the mutation delta: Delta = Count(Alt) - Count(Ref).
    """

    def __init__(self, k=3):
        self.k = k
        self.vocab = build_kmer_vocabulary(k)
        self.vectorizer = CountVectorizer(
            vocabulary=self.vocab,
            token_pattern=r"\b[A-Za-z]+\b",
            lowercase=False,
        )

    def fit_transform(self, ref_sequences, alt_sequences):
        """
        Transforms lists of reference and alternate sequence strings into
        a concatenated feature matrix: [Ref_counts, Alt_counts, Delta_counts].
        Output shape: (n_samples, len(vocab) * 3)
        """
        ref_sentences = [" ".join(sequence_to_kmers(s, self.k)) for s in ref_sequences]
        alt_sentences = [" ".join(sequence_to_kmers(s, self.k)) for s in alt_sequences]

        X_ref = self.vectorizer.fit_transform(ref_sentences).toarray()
        X_alt = self.vectorizer.transform(alt_sentences).toarray()

        # Mutation Delta: isolates the exact biochemical change
        X_delta = X_alt - X_ref

        return np.hstack([X_ref, X_alt, X_delta])


# Base to one-hot dictionary for 1D CNN
BASE_MAP = {
    "A": [1, 0, 0, 0],
    "C": [0, 1, 0, 0],
    "G": [0, 0, 1, 0],
    "T": [0, 0, 0, 1],
}


def encode_sequences_for_cnn(ref_sequences, alt_sequences, length=101):
    """
    Creates an 8-channel spatial tensor for 1D CNN:
    Channels 0-3: One-hot encoded Reference sequence
    Channels 4-7: One-hot encoded Mutated (Alternate) sequence
    Output shape: (n_samples, length, 8)
    """
    n = len(ref_sequences)
    X = np.zeros((n, length, 8), dtype=np.float32)

    for i in range(n):
        r_seq = ref_sequences[i][:length]
        a_seq = alt_sequences[i][:length]

        for pos, (r_base, a_base) in enumerate(zip(r_seq, a_seq)):
            if r_base in BASE_MAP:
                X[i, pos, 0:4] = BASE_MAP[r_base]
            if a_base in BASE_MAP:
                X[i, pos, 4:8] = BASE_MAP[a_base]

    return X

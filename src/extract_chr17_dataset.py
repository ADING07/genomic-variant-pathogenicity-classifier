"""
Extracts a clean, balanced dataset of 20,000 variants (10k Pathogenic, 10k Benign)
from Chromosome 17 in NCBI ClinVar, mapping each to its 101 bp genomic context.
"""

import gzip
import os
import pandas as pd
import numpy as np
from pyfaidx import Fasta


def build_chr17_dataset(
    clinvar_path="data/raw/variant_summary.txt.gz",
    fasta_path="data/raw/chr17.fa",
    output_path="data/processed/chr17_balanced_20k.csv",
    n_per_class=10000,
    flank_len=50,
    random_state=42,
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    print(f"[Step 1/3] Filtering Chromosome 17 SNVs from ClinVar...")

    cols = [
        "Assembly",
        "Chromosome",
        "PositionVCF",
        "ReferenceAlleleVCF",
        "AlternateAlleleVCF",
        "Type",
        "ClinicalSignificance",
        "GeneSymbol",
    ]

    valid_bases = {"A", "C", "G", "T"}
    pathogenic_chunks = []
    benign_chunks = []

    with gzip.open(clinvar_path, "rt") as f:
        for chunk in pd.read_csv(f, sep="\t", usecols=cols, chunksize=100000, low_memory=False, dtype=str):
            # Assembly & Chr 17 filter
            m = (chunk["Assembly"] == "GRCh38") & (chunk["Chromosome"] == "17")
            c = chunk[m]
            if c.empty:
                continue

            # SNV filter: exactly 1 base ref and alt
            snv = (
                (c["ReferenceAlleleVCF"].isin(valid_bases))
                & (c["AlternateAlleleVCF"].isin(valid_bases))
                & (c["ReferenceAlleleVCF"] != c["AlternateAlleleVCF"])
            )
            c = c[snv]

            # Label filter
            sig = c["ClinicalSignificance"].str.lower()
            is_path = sig.str.contains("pathogenic") & ~sig.str.contains("conflict") & ~sig.str.contains("uncertain")
            is_ben = sig.str.contains("benign") & ~sig.str.contains("conflict") & ~sig.str.contains("uncertain")

            path_df = c[is_path].copy()
            ben_df = c[is_ben].copy()

            if not path_df.empty:
                path_df["label"] = 1
                pathogenic_chunks.append(path_df)
            if not ben_df.empty:
                ben_df["label"] = 0
                benign_chunks.append(ben_df)

    all_path = pd.concat(pathogenic_chunks, ignore_index=True)
    all_ben = pd.concat(benign_chunks, ignore_index=True)

    print(f"  Found {len(all_path):,} Pathogenic and {len(all_ben):,} Benign SNVs.")

    # Deduplicate by coordinates (keep unique genomic loci)
    all_path = all_path.drop_duplicates(subset=["PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"])
    all_ben = all_ben.drop_duplicates(subset=["PositionVCF", "ReferenceAlleleVCF", "AlternateAlleleVCF"])

    print(f"  After deduplication: {len(all_path):,} Pathogenic, {len(all_ben):,} Benign.")

    sample_n = min(n_per_class, len(all_path), len(all_ben))
    sampled_path = all_path.sample(n=sample_n, random_state=random_state)
    sampled_ben = all_ben.sample(n=sample_n, random_state=random_state)

    df_combined = pd.concat([sampled_path, sampled_ben]).sample(frac=1.0, random_state=random_state).reset_index(drop=True)
    df_combined["PositionVCF"] = pd.to_numeric(df_combined["PositionVCF"], errors="coerce").astype(int)

    print(f"[Step 2/3] Extracting 101 bp sequence contexts using {fasta_path} ...")
    genome = Fasta(fasta_path, as_raw=True, sequence_always_upper=True)
    chrom_key = list(genome.keys())[0]  # 'chr17'

    ref_sequences = []
    alt_sequences = []
    keep_indices = []

    for idx, row in df_combined.iterrows():
        pos = row["PositionVCF"]
        ref_base = row["ReferenceAlleleVCF"]
        alt_base = row["AlternateAlleleVCF"]

        # pyfaidx 0-based slice
        start_0 = pos - 1 - flank_len
        end_0 = pos - 1 + flank_len + 1

        if start_0 < 0 or end_0 > len(genome[chrom_key]):
            continue

        window_seq = genome[chrom_key][start_0:end_0]

        # Verify that reference base in genome matches ClinVar record
        center_base = window_seq[flank_len]
        if center_base != ref_base:
            # Skip if reference mismatch
            continue

        # Check for unknown bases (N) in assembly gaps
        if "N" in window_seq:
            continue

        # Formulate mutated alternate sequence
        alt_seq = window_seq[:flank_len] + alt_base + window_seq[flank_len + 1:]

        ref_sequences.append(window_seq)
        alt_sequences.append(alt_seq)
        keep_indices.append(idx)

    df_final = df_combined.loc[keep_indices].copy().reset_index(drop=True)
    df_final["ref_sequence"] = ref_sequences
    df_final["alt_sequence"] = alt_sequences

    print(f"[Step 3/3] Saving cleaned dataset to {output_path} ...")
    cols_to_save = [
        "Chromosome",
        "PositionVCF",
        "ReferenceAlleleVCF",
        "AlternateAlleleVCF",
        "GeneSymbol",
        "ClinicalSignificance",
        "label",
        "ref_sequence",
        "alt_sequence",
    ]
    df_final[cols_to_save].to_csv(output_path, index=False)

    print(f"Saved dataset: {len(df_final):,} variants ({sum(df_final['label']==1):,} Pathogenic, {sum(df_final['label']==0):,} Benign)")
    print(f"  Ref sequence length: {len(df_final['ref_sequence'].iloc[0])} bp")
    print(f"  File size: {os.path.getsize(output_path) / (1024*1024):.2f} MB")
    return df_final


if __name__ == "__main__":
    build_chr17_dataset()

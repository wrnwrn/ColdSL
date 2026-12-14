#!/usr/bin/env python3
"""
Annotation-density (KG degree) diagnostic, degree-quintile stratified AUROC,
fold-wise paired DeLong statistics, matched-FPR positive recovery audit, and
SLKG 2.0 compound-binding (BINDS_CbG) enrichment diagnostic.

Reproduces every supplementary diagnostic reported in Sections 2.3, 2.5, and 2.6:
  1. Per-fold pair log-degree sum medians (test positives, all test negatives,
     and pooled curated non-SL/SR negatives) + non-target KG degree LR baseline:
     LR([log1p(deg_A) + log1p(deg_B), |log1p(deg_A) - log1p(deg_B)|]).
  2. Within-fold pair-degree quintile stratified AUROC (sample-size-weighted mean
     over quintiles of log1p(deg_A) + log1p(deg_B) per fold, then five-fold mean ± SD).
  3. Per-fold AUROCs, paired AUROC/AUPR differences, and two-sided paired DeLong
     p-values comparing ColdSL (UME) against all baselines.
  4. Matched-FPR (retrospective nominal 10% per-fold negative FPR) positive recall
     across all 3,859 source-filtered non-self cold-start positives.
  5. Compound-binding (BINDS_CbG) vs. all Compound-Gene relation counts on high-scoring
     sampled unlabeled test pairs (p_UME >= 0.80, n = 106) relative to all 5,915
     sampled unlabeled test pairs.

Usage (from the ColdSL repository root):
  python revision/check_degree_and_stats.py \
      --data_dir data/pan \
      --results_dir result
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


def paired_delong_test(y_true, score_a, score_b):
    """Two-sided fast DeLong test for correlated ROC areas on the same test set."""
    y = np.asarray(y_true).astype(int)
    pos = y == 1
    neg = ~pos

    def structural_components(s):
        x = s[pos]
        z = s[neg]
        m, n = len(x), len(z)
        all_v = np.concatenate([x, z])
        r_all = stats.rankdata(all_v)
        r_x = stats.rankdata(x)
        r_z = stats.rankdata(z)
        auc = (r_all[:m].sum() - m * (m + 1) / 2.0) / (m * n)
        v10 = (r_all[:m] - r_x) / n
        v01 = 1.0 - (r_all[m:] - r_z) / m
        return float(auc), v10, v01

    auc_a, v10_a, v01_a = structural_components(np.asarray(score_a, dtype=float))
    auc_b, v10_b, v01_b = structural_components(np.asarray(score_b, dtype=float))
    m, n = int(pos.sum()), int(neg.sum())
    s10 = np.cov(np.vstack([v10_a, v10_b]))
    s01 = np.cov(np.vstack([v01_a, v01_b]))
    cov = s10 / m + s01 / n
    var = float(cov[0, 0] + cov[1, 1] - 2.0 * cov[0, 1])
    if var <= 0.0:
        return auc_a, auc_b, 0.0, 1.0
    z_stat = (auc_a - auc_b) / np.sqrt(var)
    p_val = float(2.0 * stats.norm.sf(abs(z_stat)))
    return auc_a, auc_b, float(z_stat), p_val


def load_kg_degrees_and_compounds(data_dir):
    """Compute per-gene 48-relation non-target log1p degree and Compound-Gene counts."""
    kg = torch.load(os.path.join(data_dir, "kg.pt"), weights_only=False)
    kg_graph = kg["kg_graph"]
    gene_name_to_entity_idx = kg["gene_name_to_entity_idx"]
    gene_idx_to_name = torch.load(os.path.join(data_dir, "gene.pt"), weights_only=False)

    max_gene_id = int(kg_graph["Gene"].node_id.max().item()) + 1
    deg = np.zeros(max_gene_id, dtype=float)
    binds_cnt = {}
    all_comp_cnt = {}

    for src_t, rel_name, dst_t in kg_graph.edge_types:
        ei = kg_graph[(src_t, rel_name, dst_t)].edge_index.numpy()
        if src_t == "Gene":
            np.add.at(deg, ei[0], 1.0)
        if dst_t == "Gene":
            np.add.at(deg, ei[1], 1.0)
        if not str(rel_name).endswith("_reversed"):
            if (src_t == "Compound" and dst_t == "Gene") or (src_t == "Gene" and dst_t == "Compound"):
                g_arr = ei[1] if dst_t == "Gene" else ei[0]
                for g in g_arr:
                    gid = int(g)
                    all_comp_cnt[gid] = all_comp_cnt.get(gid, 0) + 1
                    if "BINDS" in str(rel_name):
                        binds_cnt[gid] = binds_cnt.get(gid, 0) + 1

    def get_log_deg(gene_idx):
        name = gene_idx_to_name[int(gene_idx)]
        eid = int(gene_name_to_entity_idx[name])
        return float(np.log1p(deg[eid]))

    return get_log_deg, gene_name_to_entity_idx, binds_cnt, all_comp_cnt


def load_gene_degrees(data_dir):
    """Backward-compatible helper returning get_log_deg."""
    get_log_deg, _, _, _ = load_kg_degrees_and_compounds(data_dir)
    return get_log_deg


def resolve_method_dirs(results_dir):
    """Locate available fold_*_preds.npz prediction directories inside results_dir."""
    candidates = {
        "ColdSL (UME)": ["case_studies/preds_ume", "mandatory6_case_studies/preds_ume"],
        "KG expert": ["case_studies/preds_kg", "mandatory6_case_studies/preds_kg"],
        "Seq expert": ["case_studies/preds_seq", "mandatory6_case_studies/preds_seq"],
        "SynLeaF": ["baselines/SynLeaF", "optionB_synleaf/SynLeaF"],
        "SLMGAE": ["baselines/SLMGAE", "mandatory5_baselines/SLMGAE"],
        "LukePi": ["baselines/LukePi", "mandatory5_baselines/LukePi"],
        "SLGNN": ["baselines/SLGNN", "mandatory1_baselines/SLGNN"],
        "MPASL": ["baselines/MPASL", "mandatory1_baselines/MPASL"],
        "PTGNN": ["baselines/PTGNN", "mandatory1_baselines/PTGNN"],
    }
    resolved = {}
    for name, rel_paths in candidates.items():
        for rel in rel_paths:
            full = os.path.join(results_dir, rel)
            if os.path.isfile(os.path.join(full, "fold_1_preds.npz")):
                resolved[name] = full
                break
    return resolved


def main():
    parser = argparse.ArgumentParser(description="Run KG degree diagnostic, paired DeLong tests, matched-FPR, and BINDS audit.")
    parser.add_argument("--data_dir", type=str, default="data/pan")
    parser.add_argument("--results_dir", type=str, default="result")
    parser.add_argument("--out_json", type=str, default="")
    args = parser.parse_args()

    get_log_deg, g2e, binds_cnt, all_comp_cnt = load_kg_degrees_and_compounds(args.data_dir)
    method_dirs = resolve_method_dirs(args.results_dir)

    lr_deg_aucs, lr_deg_aps, raw_deg_aucs = [], [], []
    pos_fold_medians, neg_fold_medians = [], []
    pooled_pos_pops = []
    stratified_aucs = {m: [] for m in method_dirs}
    fold_aucs = {m: [] for m in method_dirs}
    fold_aps = {m: [] for m in method_dirs}
    delong_vs_coldsl = {m: [] for m in method_dirs if m != "ColdSL (UME)"}

    for fold in range(1, 6):
        tr = np.load(os.path.join(args.data_dir, f"cv_3_fold_{fold}", "train_sl.npy"), allow_pickle=True)
        te = np.load(os.path.join(args.data_dir, f"cv_3_fold_{fold}", "test_sl.npy"), allow_pickle=True)
        y_tr, y_te = tr[:, 2].astype(int), te[:, 2].astype(int)

        a_tr = np.array([get_log_deg(i) for i in tr[:, 0]])
        b_tr = np.array([get_log_deg(i) for i in tr[:, 1]])
        a_te = np.array([get_log_deg(i) for i in te[:, 0]])
        b_te = np.array([get_log_deg(i) for i in te[:, 1]])

        pair_pop = a_te + b_te
        pos_fold_medians.append(float(np.median(pair_pop[y_te == 1])))
        neg_fold_medians.append(float(np.median(pair_pop[y_te == 0])))
        pooled_pos_pops.append(pair_pop[y_te == 1])
        raw_deg_aucs.append(float(roc_auc_score(y_te, pair_pop)))

        x_tr = np.c_[a_tr + b_tr, np.abs(a_tr - b_tr)]
        x_te = np.c_[a_te + b_te, np.abs(a_te - b_te)]
        lr_clf = LogisticRegression(max_iter=1000).fit(x_tr, y_tr)
        p_deg = lr_clf.predict_proba(x_te)[:, 1]
        lr_deg_aucs.append(float(roc_auc_score(y_te, p_deg)))
        lr_deg_aps.append(float(average_precision_score(y_te, p_deg)))

        quantiles = np.quantile(pair_pop, [0.2, 0.4, 0.6, 0.8])
        bins = np.digitize(pair_pop, quantiles)

        fold_scores = {}
        for name, mdir in method_dirs.items():
            npz = np.load(os.path.join(mdir, f"fold_{fold}_preds.npz"))
            if not np.array_equal(npz["y_true"].astype(int), y_te):
                raise ValueError(f"Label mismatch in {name} fold {fold}")
            s = npz["y_score"].astype(float)
            fold_scores[name] = s
            fold_aucs[name].append(float(roc_auc_score(y_te, s)))
            fold_aps[name].append(float(average_precision_score(y_te, s)))

            q_aucs, q_weights = [], []
            for b_idx in range(5):
                mask = bins == b_idx
                if len(np.unique(y_te[mask])) == 2:
                    q_aucs.append(float(roc_auc_score(y_te[mask], s[mask])))
                    q_weights.append(int(mask.sum()))
            stratified_aucs[name].append(float(np.average(q_aucs, weights=q_weights)))

        if "ColdSL (UME)" in fold_scores:
            for name, s in fold_scores.items():
                if name == "ColdSL (UME)":
                    continue
                a1, a2, z_val, p_val = paired_delong_test(y_te, fold_scores["ColdSL (UME)"], s)
                delong_vs_coldsl[name].append({
                    "fold": fold,
                    "ColdSL_AUROC": a1,
                    "other_AUROC": a2,
                    "delta_AUROC": a1 - a2,
                    "delta_AUPR": fold_aps["ColdSL (UME)"][-1] - fold_aps[name][-1],
                    "z": z_val,
                    "p_two_sided": p_val,
                })

    print("========== 1. Non-Target KG Degree Medians & Baseline (5-Fold CV3) ==========")
    print(f"Per-fold median log-degree sum (positives): {[round(x, 2) for x in pos_fold_medians]} (range {min(pos_fold_medians):.2f}–{max(pos_fold_medians):.2f})")
    print(f"Per-fold median log-degree sum (negatives): {[round(x, 2) for x in neg_fold_medians]} (range {min(neg_fold_medians):.2f}–{max(neg_fold_medians):.2f})")
    print(f"Untrained log-degree sum alone      : AUROC {np.mean(raw_deg_aucs):.4f} ± {np.std(raw_deg_aucs):.4f}")
    print(f"LR([log_deg_sum, |log_deg_diff|])   : AUROC {np.mean(lr_deg_aucs):.4f} ± {np.std(lr_deg_aucs):.4f} | AUPR {np.mean(lr_deg_aps):.4f} ± {np.std(lr_deg_aps):.4f}")

    print("\n========== 2. Degree-Quintile Stratified AUROC & Per-Fold AUROCs ==========")
    for name, vals in stratified_aucs.items():
        f_str = ", ".join(f"{x:.4f}" for x in fold_aucs[name])
        print(f"{name:14s} | Stratified {np.mean(vals):.4f} ± {np.std(vals):.4f} | Overall {np.mean(fold_aucs[name]):.4f} ± {np.std(fold_aucs[name]):.4f} | Folds [{f_str}]")

    print("\n========== 3. Fold-Wise Paired DeLong vs. ColdSL (UME) ==========")
    for bname in ["SynLeaF", "SLMGAE", "LukePi", "SLGNN", "MPASL", "PTGNN"]:
        if bname in delong_vs_coldsl:
            recs = delong_vs_coldsl[bname]
            p_str = ", ".join(f"F{r['fold']}:{r['p_two_sided']:.2e}" for r in recs)
            d_auc = ", ".join(f"{r['delta_AUROC']:+.4f}" for r in recs)
            d_ap = ", ".join(f"{r['delta_AUPR']:+.4f}" for r in recs)
            print(f"vs. {bname:8s} | dAUC [{d_auc}] | dAUPR [{d_ap}] | DeLong p [{p_str}]")

    matched_fpr_summary = {}
    druggability_summary = {}
    csv_candidates = [
        os.path.join(args.results_dir, "case_studies", "cv3_all_test_predictions.csv"),
        os.path.join(args.results_dir, "mandatory6_case_studies", "cv3_all_test_predictions.csv"),
    ]
    csv_path = next((p for p in csv_candidates if os.path.isfile(p)), "")
    if csv_path:
        df = pd.read_csv(csv_path)
        # Pooled curated negative vs positive log-degree sum median
        cur_pops = []
        for fold in range(1, 6):
            te = np.load(os.path.join(args.data_dir, f"cv_3_fold_{fold}", "test_sl.npy"), allow_pickle=True)
            pop = np.array([get_log_deg(i) + get_log_deg(j) for i, j in zip(te[:, 0], te[:, 1])])
            sub = df[df["fold"] == fold].sort_values("sample_idx")
            cur_mask = sub["neg_origin"].isin(["source_nonSL", "source_SR"]).values
            cur_pops.append(pop[cur_mask])
        pooled_pos_med = float(np.median(np.concatenate(pooled_pos_pops)))
        pooled_cur_med = float(np.median(np.concatenate(cur_pops)))
        print(f"\nPooled median log-degree sum: positives (n=6622) = {pooled_pos_med:.2f} vs. curated non-SL/SR negatives (n=707) = {pooled_cur_med:.2f}")

        exp_src = df["experimental_sources"].fillna("").astype(str)
        pos_mask = (df["label"] == 1) & (~df["is_self_pair"].astype(bool)) & (exp_src.str.len() > 0) & (exp_src.str.lower() != "nan")
        neg_mask = df["label"] == 0
        print(f"\n========== 4. Source-Filtered Positives (n={int(pos_mask.sum())}) Recall at Nominal 10% Negative FPR ==========")
        for name, mdir in method_dirs.items():
            scores = np.zeros(len(df), dtype=float)
            for fold in range(1, 6):
                s = np.load(os.path.join(mdir, f"fold_{fold}_preds.npz"))["y_score"]
                f_mask = (df["fold"] == fold).values
                scores[f_mask] = s[df.loc[f_mask, "sample_idx"].values]
            hit_05 = int((scores[pos_mask] >= 0.5).sum())
            rec_05 = float(hit_05 / pos_mask.sum())
            fpr_05 = float((scores[neg_mask] >= 0.5).mean())
            hits_10 = 0
            for fold in range(1, 6):
                f_mask = (df["fold"] == fold).values
                thr = float(np.quantile(scores[f_mask & neg_mask.values], 0.90))
                hits_10 += int((scores[f_mask & pos_mask.values] > thr).sum())
            rec_10 = float(hits_10 / pos_mask.sum())
            matched_fpr_summary[name] = {
                "hits_at_0.5": hit_05,
                "recall_at_0.5": rec_05,
                "negative_fpr_at_0.5": fpr_05,
                "hits_at_10pct_fpr": hits_10,
                "recall_at_10pct_fpr": rec_10,
            }
            print(f"{name:14s} | recall@FPR10% = {hits_10:4d}/{int(pos_mask.sum())} ({100*rec_10:5.1f}%) | recall@0.5 = {hit_05:4d} ({100*rec_05:5.1f}%, FPR@0.5={100*fpr_05:4.1f}%)")

        print("\n========== 5. SLKG 2.0 Compound-Binding (BINDS_CbG) Enrichment on Unlabeled Test Pairs ==========")
        unl_all = df[(df["label"] == 0) & (df["neg_origin"] == "sampled_unlabeled")]
        unl_hi = df[(df["label"] == 0) & (df["neg_origin"] == "sampled_unlabeled") & (~df["is_self_pair"].astype(bool)) & (df["p_ume"] >= 0.80)]
        for label_tag, sub in [("High-score unlabeled (p_UME >= 0.80)", unl_hi), ("All sampled unlabeled negatives", unl_all)]:
            n_sub = int(len(sub))
            b1 = sum((binds_cnt.get(int(g2e[r.gene1]), 0) > 0) or (binds_cnt.get(int(g2e[r.gene2]), 0) > 0) for _, r in sub.iterrows())
            b2 = sum((binds_cnt.get(int(g2e[r.gene1]), 0) > 0) and (binds_cnt.get(int(g2e[r.gene2]), 0) > 0) for _, r in sub.iterrows())
            a1 = sum((all_comp_cnt.get(int(g2e[r.gene1]), 0) > 0) or (all_comp_cnt.get(int(g2e[r.gene2]), 0) > 0) for _, r in sub.iterrows())
            a2 = sum((all_comp_cnt.get(int(g2e[r.gene1]), 0) > 0) and (all_comp_cnt.get(int(g2e[r.gene2]), 0) > 0) for _, r in sub.iterrows())
            druggability_summary[label_tag] = {
                "n": n_sub,
                "BINDS_at_least_one": b1,
                "BINDS_both": b2,
                "ALL_compound_at_least_one": a1,
                "ALL_compound_both": a2,
            }
            print(
                f"{label_tag:36s} (n={n_sub:4d}) | BINDS >=1: {b1:4d} ({100*b1/n_sub:5.1f}%), both: {b2:3d} ({100*b2/n_sub:5.1f}%) "
                f"| Any Compound >=1: {a1:4d} ({100*a1/n_sub:5.1f}%), both: {a2:4d} ({100*a2/n_sub:5.1f}%)"
            )
        for gsym in ["LCK", "CRKL", "MAPK3", "XRCC1"]:
            if gsym in g2e:
                eid = int(g2e[gsym])
                print(f"  Example gene {gsym:5s}: BINDS={binds_cnt.get(eid, 0):2d}, all_Compound_rels={all_comp_cnt.get(eid, 0):2d}")

    if args.out_json:
        report = {
            "degree_medians": {
                "per_fold_positives": pos_fold_medians,
                "per_fold_negatives": neg_fold_medians,
            },
            "lr_kg_degree_baseline": {
                "AUROC_mean": float(np.mean(lr_deg_aucs)),
                "AUROC_std": float(np.std(lr_deg_aucs)),
                "AUPR_mean": float(np.mean(lr_deg_aps)),
                "AUPR_std": float(np.std(lr_deg_aps)),
                "per_fold_AUROC": lr_deg_aucs,
            },
            "degree_quintile_stratified_AUROC": {
                m: {"mean": float(np.mean(v)), "std": float(np.std(v)), "per_fold": v}
                for m, v in stratified_aucs.items()
            },
            "paired_delong_vs_coldsl": delong_vs_coldsl,
            "matched_10pct_fpr_recovery": matched_fpr_summary,
            "compound_binding_enrichment": druggability_summary,
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)


if __name__ == "__main__":
    main()

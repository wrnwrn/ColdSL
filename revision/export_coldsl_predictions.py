#!/usr/bin/env python3
"""
ColdSL five-fold CV3 prediction exporter, residual-gate inspector, and biological case-study analyzer.

Loads trained only_kg and only_seq checkpoints across all five CV3 folds, runs
deterministic eval() inference, verifies five-fold KG / Seq / UME metrics, extracts
node-level KG residual gate weights alpha_i^k, and annotates held-out test pairs with
SynLethDB 2.0 screening sources, one-hop non-target KG context, and Compound-Gene
(BINDS_CbG) binding annotations.

Usage (from the ColdSL repository root):
  python revision/export_coldsl_predictions.py \
      --kg_dir_pattern "result/coldsl_only_kg_pan_cv3_fold{fold}" \
      --seq_dir_pattern "result/coldsl_only_seq_pan_cv3_fold{fold}" \
      --out_dir "result/case_studies"
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import numpy as np
import pandas as pd
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "revision"))

from model import KGEncoder, SequenceEncoder, SingleModalClassifier
from unified_metrics import aggregate_five_folds, save_fold_predictions


def load_kg_graph_light(kg_pt_path):
    """Load kg.pt directly without requiring TCGA omics matrices."""
    kg_dict = torch.load(kg_pt_path, weights_only=False)
    kg_graph = kg_dict["kg_graph"]

    all_edge_indices = []
    all_edge_types = []
    for type_index, edge_type in enumerate(kg_graph.edge_types):
        edge_index = kg_graph[edge_type].edge_index
        all_edge_indices.append(edge_index)
        all_edge_types.append(torch.full((edge_index.size(1),), type_index, dtype=torch.long))
    kg_graph.concatenated_edge_index = torch.cat(all_edge_indices, dim=1)
    kg_graph.concatenated_edge_type = torch.cat(all_edge_types)

    max_global_id = 0
    for node_type in kg_graph.node_types:
        if hasattr(kg_graph[node_type], "node_id"):
            ids = kg_graph[node_type].node_id
            if ids.numel() > 0:
                max_global_id = max(max_global_id, int(ids.max().item()))
    global_type_tensor = torch.zeros(max_global_id + 1, dtype=torch.long)
    for i, node_type in enumerate(kg_graph.node_types):
        ids = kg_graph[node_type].node_id.long()
        global_type_tensor[ids] = i + 1
    kg_graph.node_type = global_type_tensor
    return kg_dict, kg_graph


def build_kg_neighbor_index(kg_dict, kg_graph):
    """Build 1-hop entity adjacency and Compound-Gene links from target-removed kg.pt."""
    index_to_entity = kg_dict["index_to_entity"]
    neighbors = defaultdict(set)
    direct_gene_rels = defaultdict(set)
    gene_compounds_all = defaultdict(set)
    gene_compounds_binds = defaultdict(set)

    for head_t, rel_name, tail_t in kg_graph.edge_types:
        if str(rel_name).endswith("_reversed"):
            continue
        ei = kg_graph[(head_t, rel_name, tail_t)].edge_index
        for s, d in zip(ei[0].tolist(), ei[1].tolist()):
            neighbors[s].add((rel_name, d, tail_t))
            neighbors[d].add((rel_name, s, head_t))
            if head_t == "Gene" and tail_t == "Gene":
                direct_gene_rels[frozenset((s, d))].add(rel_name)
            if head_t == "Compound" and tail_t == "Gene":
                cname = str(index_to_entity.get(s, s))
                gene_compounds_all[d].add(cname)
                if "BINDS" in str(rel_name):
                    gene_compounds_binds[d].add(cname)
            elif head_t == "Gene" and tail_t == "Compound":
                cname = str(index_to_entity.get(d, d))
                gene_compounds_all[s].add(cname)
                if "BINDS" in str(rel_name):
                    gene_compounds_binds[s].add(cname)
    return index_to_entity, neighbors, direct_gene_rels, gene_compounds_all, gene_compounds_binds


def load_synlethdb_annotations(slkg2_dir):
    """Load SynLethDB 2.0 Human_SL, Human_nonSL, Human_SR, and node_info metadata if available."""
    sl_meta = {}
    nonsl_pairs = set()
    sr_pairs = set()
    gene_desc = {}

    if not slkg2_dir or not os.path.isdir(slkg2_dir):
        print(f"[INFO] SLKG2 metadata dir not found ({slkg2_dir}); skipping PubMed/description join.")
        return sl_meta, nonsl_pairs, sr_pairs, gene_desc

    sl_csv = os.path.join(slkg2_dir, "Human_SL.csv")
    if os.path.isfile(sl_csv):
        df_sl = pd.read_csv(sl_csv, dtype=str).fillna("")
        for _, r in df_sl.iterrows():
            g1, g2 = r.get("n1.name", "").strip(), r.get("n2.name", "").strip()
            if not g1 or not g2:
                continue
            key = tuple(sorted((g1, g2)))
            rec = sl_meta.setdefault(
                key,
                {
                    "sources": set(),
                    "pubmed_ids": set(),
                    "cell_lines": set(),
                    "exp_pubmed_ids": set(),
                    "exp_cell_lines": set(),
                    "max_score": 0.0,
                },
            )
            src = r.get("r.source", "").strip()
            pmid = r.get("r.pubmed_id", "").strip()
            cl = r.get("r.cell_line", "").strip()
            is_non_comp = bool(
                src and src.lower() != "null"
                and "computational" not in src.lower()
                and "text mining" not in src.lower()
            )
            if src and src.lower() != "null":
                rec["sources"].add(src)
            if pmid and pmid.lower() != "null":
                rec["pubmed_ids"].add(pmid)
                if is_non_comp:
                    rec["exp_pubmed_ids"].add(pmid)
            if cl and cl.lower() != "null":
                rec["cell_lines"].add(cl)
                if is_non_comp:
                    rec["exp_cell_lines"].add(cl)
            try:
                rec["max_score"] = max(rec["max_score"], float(r.get("r.statistic_score", 0.0)))
            except ValueError:
                pass

    for fname, target_set in [("Human_nonSL.csv", nonsl_pairs), ("Human_SR.csv", sr_pairs)]:
        fpath = os.path.join(slkg2_dir, fname)
        if os.path.isfile(fpath):
            df_n = pd.read_csv(fpath, dtype=str).fillna("")
            for _, r in df_n.iterrows():
                g1, g2 = r.get("n1.name", "").strip(), r.get("n2.name", "").strip()
                if g1 and g2:
                    target_set.add(tuple(sorted((g1, g2))))

    node_info = os.path.join(slkg2_dir, "node_info.tsv")
    if os.path.isfile(node_info):
        df_ni = pd.read_csv(node_info, sep="\t", dtype=str).fillna("")
        for _, r in df_ni.iterrows():
            name = r.get("name", "").strip()
            label = r.get("_labels", "").strip()
            desc = r.get("description", "").strip()
            if label == "Gene" and name and desc and name not in gene_desc:
                gene_desc[name] = desc

    return sl_meta, nonsl_pairs, sr_pairs, gene_desc


def summarize_shared_kg_context(e1, e2, index_to_entity, neighbors, direct_gene_rels, max_items=6):
    """Summarize direct Gene-Gene edges and shared 1-hop KG entities between two genes."""
    direct = sorted(direct_gene_rels.get(frozenset((e1, e2)), set()))
    n1 = {nbr: nt for (_, nbr, nt) in neighbors.get(e1, set())}
    n2 = {nbr: nt for (_, nbr, nt) in neighbors.get(e2, set())}
    shared_ids = set(n1.keys()).intersection(n2.keys()) - {e1, e2}

    by_type = defaultdict(list)
    for sid in sorted(shared_ids):
        nt = n1[sid]
        by_type[nt].append(str(index_to_entity.get(sid, sid)))

    parts = []
    if direct:
        parts.append(f"Direct({','.join(direct)})")
    priority_types = [
        "Pathway", "BiologicalProcess", "MolecularFunction",
        "CellularComponent", "Disease", "Compound", "Gene",
    ]
    for nt in priority_types + [k for k in sorted(by_type) if k not in priority_types]:
        if nt in by_type:
            items = by_type[nt]
            shown = ", ".join(items[:max_items])
            extra = f" (+{len(items) - max_items} more)" if len(items) > max_items else ""
            parts.append(f"{nt}[{len(items)}]: {shown}{extra}")
    return "; ".join(parts), len(shared_ids), ",".join(direct)


def compute_node_gate_alpha(kg_encoder, entity_ids_tensor, kg_graph, device):
    """Compute deterministic KG residual gate weight alpha_i^k = sigma(MLP([h_i^(0); t_i]))."""
    with torch.no_grad():
        eids = entity_ids_tensor.to(device).long()
        x0 = kg_encoder._lookup_entity_embeddings(eids)
        x0p = kg_encoder.skip_proj(x0)
        if kg_encoder.kg_node_type_emb_switch and kg_encoder.type_emb is not None:
            t_ids = kg_graph.node_type.to(device)[eids].long()
            t_feat = kg_encoder.type_emb(t_ids)
            gate_in = torch.cat([x0p, t_feat], dim=1)
        else:
            gate_in = x0p
        alpha = torch.sigmoid(kg_encoder.gate_mlp(gate_in)).squeeze(-1)
    return alpha.cpu().numpy()


def recall_at_matched_fpr(df, pos_mask, score_col, target_fpr=0.10):
    """Compute positive recall at a per-fold negative false-positive rate (default 10%)."""
    neg_mask = df["label"] == 0
    hits = 0
    total = 0
    for fold in range(1, 6):
        f_mask = df["fold"] == fold
        thr = float(np.quantile(df.loc[f_mask & neg_mask, score_col], 1.0 - target_fpr))
        hits += int((df.loc[f_mask & pos_mask, score_col] > thr).sum())
        total += int((f_mask & pos_mask).sum())
    return hits, total, (hits / total if total > 0 else 0.0)


def main():
    parser = argparse.ArgumentParser(description="Export ColdSL 5-fold CV3 predictions and biological case studies.")
    parser.add_argument("--data_dir", type=str, default=os.path.join(REPO_ROOT, "data", "pan"))
    parser.add_argument("--slkg2_dir", type=str, default=os.path.join(REPO_ROOT, "data_raw", "SLKG2"))
    parser.add_argument("--kg_dir_pattern", type=str, required=True, help='e.g. "result/coldsl_only_kg_pan_cv3_fold{fold}"')
    parser.add_argument("--seq_dir_pattern", type=str, required=True, help='e.g. "result/coldsl_only_seq_pan_cv3_fold{fold}"')
    parser.add_argument("--out_dir", type=str, default=os.path.join(REPO_ROOT, "result", "case_studies"))
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device(args.device)

    gene_idx_to_name = torch.load(os.path.join(args.data_dir, "gene.pt"), weights_only=False)
    biobert_emb = torch.from_numpy(np.load(os.path.join(args.data_dir, "E_biobert.npy"))).float()
    seq_emb = torch.from_numpy(np.load(os.path.join(args.data_dir, "E_esm2_600.npy"))).float()
    kg_dict, kg_graph = load_kg_graph_light(os.path.join(args.data_dir, "kg.pt"))
    gene_name_to_entity_idx = kg_dict["gene_name_to_entity_idx"]
    entity_vocab_size = len(kg_dict["entity_to_index"])
    num_relations = len(kg_graph.edge_types)
    num_node_types = int(kg_graph.node_type.max().item() + 1)

    index_to_entity, kg_neighbors, direct_gene_rels, gene_compounds_all, gene_compounds_binds = build_kg_neighbor_index(kg_dict, kg_graph)
    sl_meta, nonsl_pairs, sr_pairs, gene_desc = load_synlethdb_annotations(args.slkg2_dir)

    kg_fold_metrics, seq_fold_metrics, ume_fold_metrics = [], [], []
    all_rows = []
    all_alphas = []

    for fold in range(1, 6):
        kg_dir = args.kg_dir_pattern.format(fold=fold)
        seq_dir = args.seq_dir_pattern.format(fold=fold)
        with open(os.path.join(kg_dir, "hyper_parameters.json"), "r", encoding="utf-8") as f:
            kg_hp = json.load(f)
        with open(os.path.join(seq_dir, "hyper_parameters.json"), "r", encoding="utf-8") as f:
            seq_hp = json.load(f)

        kg_encoder = KGEncoder({
            "entity_vocab_size": entity_vocab_size,
            "hid_dim": kg_hp.get("hid_dim", 128),
            "in_channels": kg_hp.get("in_channels", 128),
            "hidden_channels": kg_hp.get("hidden_channels", 256),
            "gcn_layers": kg_hp.get("gcn_layers", 2),
            "graph_dropout": kg_hp.get("graph_dropout", 0.5),
            "num_relations": num_relations,
            "entity_init": "biobert",
            "use_graph": True,
            "biobert_embeddings": biobert_emb,
            "num_node_types": num_node_types,
            "p_rel": kg_hp.get("p_rel", 0.3),
            "kg_biobert_fusion_type": kg_hp.get("kg_biobert_fusion_type", 3),
            "kg_node_type_emb_switch": bool(kg_hp.get("kg_node_type_emb_switch", True)),
            "kg_node_type_emb_dim": kg_hp.get("kg_node_type_emb_dim", 32),
        }).to(device)
        kg_clf = SingleModalClassifier(kg_hp.get("gene_final_dim", 128), kg_hp.get("final_mlp_dropout", 0.5)).to(device)

        seq_encoder = SequenceEncoder({
            "seq_embeddings": seq_emb,
            "gene_final_dim": seq_hp.get("gene_final_dim", 128),
            "seq_encoder_mlp_dropout": seq_hp.get("seq_encoder_mlp_dropout", 0.3),
        }).to(device)
        seq_clf = SingleModalClassifier(seq_hp.get("gene_final_dim", 128), seq_hp.get("final_mlp_dropout", 0.5)).to(device)

        kg_ckpt = torch.load(os.path.join(kg_dir, "checkpoint.pth"), weights_only=True, map_location=device)
        kg_encoder.load_state_dict(kg_ckpt["model"]["pretrain_kg_encoder"])
        kg_clf.load_state_dict(kg_ckpt["model"]["kg_classifier"])
        kg_encoder.eval()
        kg_clf.eval()

        seq_ckpt = torch.load(os.path.join(seq_dir, "checkpoint.pth"), weights_only=True, map_location=device)
        seq_encoder.load_state_dict(seq_ckpt["model"]["seq_encoder"])
        seq_clf.load_state_dict(seq_ckpt["model"]["seq_classifier"])
        seq_encoder.eval()
        seq_clf.eval()

        test_sl = np.load(os.path.join(args.data_dir, f"cv_3_fold_{fold}", "test_sl.npy"))
        g1_idx = test_sl[:, 0].astype(int)
        g2_idx = test_sl[:, 1].astype(int)
        labels = test_sl[:, 2].astype(int)
        g1_names = [gene_idx_to_name[i] for i in g1_idx]
        g2_names = [gene_idx_to_name[i] for i in g2_idx]
        e1_idx = np.array([gene_name_to_entity_idx[n] for n in g1_names], dtype=np.int64)
        e2_idx = np.array([gene_name_to_entity_idx[n] for n in g2_names], dtype=np.int64)

        logits_kg_all, logits_seq_all = [], []
        n = len(test_sl)
        with torch.no_grad():
            for start in range(0, n, args.batch_size):
                end = min(n, start + args.batch_size)
                e1_b = torch.from_numpy(e1_idx[start:end]).to(device)
                e2_b = torch.from_numpy(e2_idx[start:end]).to(device)
                g1_b = torch.from_numpy(g1_idx[start:end]).to(device)
                g2_b = torch.from_numpy(g2_idx[start:end]).to(device)

                h1_k = kg_encoder({"gene_entity": e1_b, "kg_graph": kg_graph})
                h2_k = kg_encoder({"gene_entity": e2_b, "kg_graph": kg_graph})
                logits_kg_all.append(kg_clf(h1_k, h2_k).view(-1).cpu().numpy())

                h1_s = seq_encoder({"gene_idx": g1_b})
                h2_s = seq_encoder({"gene_idx": g2_b})
                logits_seq_all.append(seq_clf(h1_s, h2_s).view(-1).cpu().numpy())

        p_kg = 1.0 / (1.0 + np.exp(-np.concatenate(logits_kg_all)))
        p_seq = 1.0 / (1.0 + np.exp(-np.concatenate(logits_seq_all)))
        p_ume = 0.5 * (p_kg + p_seq)

        alpha_g1 = compute_node_gate_alpha(kg_encoder, torch.from_numpy(e1_idx), kg_graph, device)
        alpha_g2 = compute_node_gate_alpha(kg_encoder, torch.from_numpy(e2_idx), kg_graph, device)
        all_alphas.extend([alpha_g1, alpha_g2])

        mk = save_fold_predictions(os.path.join(args.out_dir, "preds_kg"), fold, labels, p_kg, {"ckpt_epoch": int(kg_ckpt.get("epoch", -1))})
        ms = save_fold_predictions(os.path.join(args.out_dir, "preds_seq"), fold, labels, p_seq, {"ckpt_epoch": int(seq_ckpt.get("epoch", -1))})
        mu = save_fold_predictions(os.path.join(args.out_dir, "preds_ume"), fold, labels, p_ume)
        kg_fold_metrics.append(mk)
        seq_fold_metrics.append(ms)
        ume_fold_metrics.append(mu)

        for i in range(n):
            g1, g2 = g1_names[i], g2_names[i]
            pair_key = tuple(sorted((g1, g2)))
            meta = sl_meta.get(pair_key, None)
            if meta is not None:
                srcs = sorted(meta["sources"])
                exp_srcs = [s for s in srcs if "computational" not in s.lower() and "text mining" not in s.lower()]
                is_exp_sl = len(exp_srcs) > 0
                src_str = "; ".join(srcs)
                exp_src_str = "; ".join(exp_srcs)
                pmid_pool = meta["exp_pubmed_ids"] if meta["exp_pubmed_ids"] else meta["pubmed_ids"]
                cl_pool = meta["exp_cell_lines"] if meta["exp_cell_lines"] else meta["cell_lines"]
                pmid_str = "; ".join(sorted(pmid_pool)[:8])
                cl_str = "; ".join(sorted(cl_pool)[:8])
                sldb_score = meta["max_score"]
            else:
                is_exp_sl = False
                src_str = exp_src_str = pmid_str = cl_str = ""
                sldb_score = np.nan

            neg_origin = ""
            if labels[i] == 0:
                if pair_key in nonsl_pairs:
                    neg_origin = "source_nonSL"
                elif pair_key in sr_pairs:
                    neg_origin = "source_SR"
                else:
                    neg_origin = "sampled_unlabeled"

            all_rows.append({
                "fold": fold,
                "sample_idx": i,
                "gene1": g1,
                "gene2": g2,
                "is_self_pair": bool(g1 == g2),
                "label": int(labels[i]),
                "neg_origin": neg_origin,
                "p_ume": float(p_ume[i]),
                "p_kg": float(p_kg[i]),
                "p_seq": float(p_seq[i]),
                "abs_diff_kg_seq": float(abs(p_kg[i] - p_seq[i])),
                "alpha_kg_g1": float(alpha_g1[i]),
                "alpha_kg_g2": float(alpha_g2[i]),
                "n_binds_compounds_g1": len(gene_compounds_binds.get(int(e1_idx[i]), set())),
                "n_binds_compounds_g2": len(gene_compounds_binds.get(int(e2_idx[i]), set())),
                "n_all_compounds_g1": len(gene_compounds_all.get(int(e1_idx[i]), set())),
                "n_all_compounds_g2": len(gene_compounds_all.get(int(e2_idx[i]), set())),
                "is_experimental_sl": is_exp_sl,
                "sl_sources": src_str,
                "experimental_sources": exp_src_str,
                "pubmed_ids": pmid_str,
                "cell_lines": cl_str,
                "sldb_score": sldb_score,
                "e1_idx": int(e1_idx[i]),
                "e2_idx": int(e2_idx[i]),
            })

    df_all = pd.DataFrame(all_rows)
    df_all.drop(columns=["e1_idx", "e2_idx"]).to_csv(
        os.path.join(args.out_dir, "cv3_all_test_predictions.csv"), index=False
    )

    def annotate_kg_subset(sub_df):
        sub_df = sub_df.copy()
        ctx_list, n_shared_list, direct_list, d1_list, d2_list = [], [], [], [], []
        for _, r in sub_df.iterrows():
            ctx, n_sh, d_rel = summarize_shared_kg_context(
                int(r["e1_idx"]), int(r["e2_idx"]), index_to_entity, kg_neighbors, direct_gene_rels
            )
            ctx_list.append(ctx)
            n_shared_list.append(n_sh)
            direct_list.append(d_rel)
            d1_list.append(gene_desc.get(r["gene1"], ""))
            d2_list.append(gene_desc.get(r["gene2"], ""))
        sub_df["shared_kg_count"] = n_shared_list
        sub_df["direct_gene_kg_rels"] = direct_list
        sub_df["shared_kg_context"] = ctx_list
        sub_df["gene1_desc"] = d1_list
        sub_df["gene2_desc"] = d2_list
        return sub_df.drop(columns=["e1_idx", "e2_idx"])

    pos_mask = (df_all["label"] == 1) & (df_all["is_experimental_sl"]) & (~df_all["is_self_pair"])
    df_source_pos = df_all[pos_mask]
    annotate_kg_subset(df_source_pos[df_source_pos["p_ume"] >= 0.5].sort_values("p_ume", ascending=False).head(50)).to_csv(
        os.path.join(args.out_dir, "top50_source_filtered_tp.csv"), index=False
    )

    df_comp = df_source_pos[
        ((df_source_pos["p_kg"] >= 0.5) != (df_source_pos["p_seq"] >= 0.5))
        & (df_source_pos["p_ume"] >= 0.5)
        & (df_source_pos["abs_diff_kg_seq"] >= 0.25)
    ].sort_values("p_ume", ascending=False).head(30)
    annotate_kg_subset(df_comp).to_csv(
        os.path.join(args.out_dir, "top30_modality_complementarity.csv"), index=False
    )

    df_unlabeled = df_all[
        (df_all["label"] == 0) & (df_all["neg_origin"] == "sampled_unlabeled") & (~df_all["is_self_pair"])
    ]
    annotate_kg_subset(df_unlabeled.sort_values("p_ume", ascending=False).head(30)).to_csv(
        os.path.join(args.out_dir, "top30_unlabeled_candidates.csv"), index=False
    )

    df_unlabeled_all = df_all[(df_all["label"] == 0) & (df_all["neg_origin"] == "sampled_unlabeled")]
    df_unlabeled_hi = df_unlabeled[df_unlabeled["p_ume"] >= 0.80]
    alphas_flat = np.concatenate(all_alphas)
    matched_fpr = {}
    for name, col in [("UME", "p_ume"), ("KG", "p_kg"), ("Seq", "p_seq")]:
        hits, tot, rec = recall_at_matched_fpr(df_all, pos_mask, col, target_fpr=0.10)
        matched_fpr[name] = {"hits": hits, "total": tot, "recall": rec}

    summary = {
        "KG_expert": aggregate_five_folds(kg_fold_metrics, "KG expert"),
        "Seq_expert": aggregate_five_folds(seq_fold_metrics, "Seq expert"),
        "ColdSL_UME": aggregate_five_folds(ume_fold_metrics, "ColdSL (UME)"),
        "total_test_pairs": int(len(df_all)),
        "source_filtered_nonself_positives": int(len(df_source_pos)),
        "recall_at_10pct_negative_fpr": matched_fpr,
        "recovered_at_0.5": {
            "UME": int((df_source_pos["p_ume"] >= 0.5).sum()),
            "KG": int((df_source_pos["p_kg"] >= 0.5).sum()),
            "Seq": int((df_source_pos["p_seq"] >= 0.5).sum()),
            "both_KG_and_Seq": int(((df_source_pos["p_kg"] >= 0.5) & (df_source_pos["p_seq"] >= 0.5)).sum()),
        },
        "unlabeled_compound_binding_BINDS": {
            "high_confidence_p_ume_ge_0.80_n": int(len(df_unlabeled_hi)),
            "high_confidence_at_least_one_BINDS": int(((df_unlabeled_hi["n_binds_compounds_g1"] > 0) | (df_unlabeled_hi["n_binds_compounds_g2"] > 0)).sum()),
            "high_confidence_both_BINDS": int(((df_unlabeled_hi["n_binds_compounds_g1"] > 0) & (df_unlabeled_hi["n_binds_compounds_g2"] > 0)).sum()),
            "all_unlabeled_n": int(len(df_unlabeled_all)),
            "all_unlabeled_at_least_one_BINDS": int(((df_unlabeled_all["n_binds_compounds_g1"] > 0) | (df_unlabeled_all["n_binds_compounds_g2"] > 0)).sum()),
            "all_unlabeled_both_BINDS": int(((df_unlabeled_all["n_binds_compounds_g1"] > 0) & (df_unlabeled_all["n_binds_compounds_g2"] > 0)).sum()),
        },
        "alpha_kg_stats": {
            "mean": float(np.mean(alphas_flat)),
            "std": float(np.std(alphas_flat)),
            "q10": float(np.quantile(alphas_flat, 0.10)),
            "q50": float(np.quantile(alphas_flat, 0.50)),
            "q90": float(np.quantile(alphas_flat, 0.90)),
        },
    }
    with open(os.path.join(args.out_dir, "case_study_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"[DONE] Outputs saved in: {args.out_dir}")


if __name__ == "__main__":
    main()

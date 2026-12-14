#!/usr/bin/env python3
"""
Post-hoc gene-pair input-order invariance diagnostic for ColdSL (five-fold pan-cancer CV3).

Evaluates frozen five-fold only_kg and only_seq checkpoints across all 13,244 held-out
CV3 test pairs without retraining under:
  1. Original test order:          (A, B)
  2. Reversed test order:          (B, A)
  3. Canonical alphabetical order: (min(A, B), max(A, B))
  4. Bidirectional averaging:      [P(A, B) + P(B, A)] / 2  (exact permutation invariance)

Usage (from the ColdSL repository root):
  python revision/check_order_invariance.py \
      --kg_dir_pattern "result/coldsl_only_kg_pan_cv3_fold{fold}" \
      --seq_dir_pattern "result/coldsl_only_seq_pan_cv3_fold{fold}" \
      --out_json "result/order_invariance_audit.json"
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, os.path.join(REPO_ROOT, "revision"))

from export_coldsl_predictions import load_kg_graph_light
from model import KGEncoder, SequenceEncoder, SingleModalClassifier
from unified_metrics import aggregate_five_folds, evaluate_performance


def main():
    parser = argparse.ArgumentParser(description="Evaluate ColdSL gene-pair order invariance across 5 CV3 folds.")
    parser.add_argument("--data_dir", type=str, default=os.path.join(REPO_ROOT, "data", "pan"))
    parser.add_argument("--kg_dir_pattern", type=str, required=True)
    parser.add_argument("--seq_dir_pattern", type=str, required=True)
    parser.add_argument("--out_json", type=str, default=os.path.join(REPO_ROOT, "result", "order_invariance_audit.json"))
    parser.add_argument("--batch_size", type=int, default=2048)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    gene_idx_to_name = torch.load(os.path.join(args.data_dir, "gene.pt"), weights_only=False)
    biobert_emb = torch.from_numpy(np.load(os.path.join(args.data_dir, "E_biobert.npy"))).float()
    seq_emb = torch.from_numpy(np.load(os.path.join(args.data_dir, "E_esm2_600.npy"))).float()
    kg_dict, kg_graph = load_kg_graph_light(os.path.join(args.data_dir, "kg.pt"))
    gene_name_to_entity_idx = kg_dict["gene_name_to_entity_idx"]
    entity_vocab_size = len(kg_dict["entity_to_index"])
    num_relations = len(kg_graph.edge_types)
    num_node_types = int(kg_graph.node_type.max().item() + 1)

    schemes = [
        "KG_orig", "KG_rev", "KG_sym", "KG_canon",
        "Seq_orig", "Seq_rev", "Seq_sym", "Seq_canon",
        "UME_orig", "UME_rev", "UME_sym", "UME_canon",
    ]
    per_fold = {k: [] for k in schemes}
    diffs_ume, diffs_kg, diffs_seq, pearson_rs = [], [], [], []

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
        is_alpha = np.array([a <= b for a, b in zip(g1_names, g2_names)], dtype=bool)

        def score_pairs(ea, eb, ga, gb):
            lk, ls = [], []
            with torch.no_grad():
                for start in range(0, len(labels), args.batch_size):
                    end = min(len(labels), start + args.batch_size)
                    h1k = kg_encoder({"gene_entity": torch.from_numpy(ea[start:end]).to(device), "kg_graph": kg_graph})
                    h2k = kg_encoder({"gene_entity": torch.from_numpy(eb[start:end]).to(device), "kg_graph": kg_graph})
                    lk.append(kg_clf(h1k, h2k).view(-1).cpu().numpy())
                    h1s = seq_encoder({"gene_idx": torch.from_numpy(ga[start:end]).to(device)})
                    h2s = seq_encoder({"gene_idx": torch.from_numpy(gb[start:end]).to(device)})
                    ls.append(seq_clf(h1s, h2s).view(-1).cpu().numpy())
            pk = 1.0 / (1.0 + np.exp(-np.concatenate(lk)))
            ps = 1.0 / (1.0 + np.exp(-np.concatenate(ls)))
            return pk, ps, 0.5 * (pk + ps)

        pk_ab, ps_ab, pu_ab = score_pairs(e1_idx, e2_idx, g1_idx, g2_idx)
        pk_ba, ps_ba, pu_ba = score_pairs(e2_idx, e1_idx, g2_idx, g1_idx)

        pk_sym, ps_sym, pu_sym = 0.5 * (pk_ab + pk_ba), 0.5 * (ps_ab + ps_ba), 0.5 * (pu_ab + pu_ba)
        pk_can = np.where(is_alpha, pk_ab, pk_ba)
        ps_can = np.where(is_alpha, ps_ab, ps_ba)
        pu_can = np.where(is_alpha, pu_ab, pu_ba)

        for name, arr in [
            ("KG_orig", pk_ab), ("KG_rev", pk_ba), ("KG_sym", pk_sym), ("KG_canon", pk_can),
            ("Seq_orig", ps_ab), ("Seq_rev", ps_ba), ("Seq_sym", ps_sym), ("Seq_canon", ps_can),
            ("UME_orig", pu_ab), ("UME_rev", pu_ba), ("UME_sym", pu_sym), ("UME_canon", pu_can),
        ]:
            per_fold[name].append(evaluate_performance(labels, arr))

        diffs_ume.append(np.abs(pu_ab - pu_ba))
        diffs_kg.append(np.abs(pk_ab - pk_ba))
        diffs_seq.append(np.abs(ps_ab - ps_ba))
        pearson_rs.append(float(np.corrcoef(pu_ab, pu_ba)[0, 1]))

    du = np.concatenate(diffs_ume)
    dk = np.concatenate(diffs_kg)
    ds = np.concatenate(diffs_seq)
    out = {
        "summary": {k: aggregate_five_folds(per_fold[k], k) for k in schemes},
        "pairwise_abs_diff": {
            "n_test_pairs": int(len(du)),
            "UME_mean": float(np.mean(du)),
            "UME_median": float(np.median(du)),
            "KG_mean": float(np.mean(dk)),
            "Seq_mean": float(np.mean(ds)),
            "mean_5fold_pearson_r_UME": float(np.mean(pearson_rs)),
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("========== ColdSL Gene-Order Audit (5-Fold Pan-Cancer CV3) ==========")
    for k in schemes:
        s = out["summary"][k]
        print(f"{k:10s} | AUROC {s['AUC_fmt']} | AUPR {s['AUPR_fmt']} | MaxF1 {s['F1_fmt']} | F1@0.5 {s['F1_at_0.5_fmt']}")
    print(
        f"Pairwise |P(A,B)-P(B,A)| (n={len(du)}): "
        f"UME mean={np.mean(du):.4f} median={np.median(du):.4f} | "
        f"KG mean={np.mean(dk):.4f} | Seq mean={np.mean(ds):.4f}"
    )
    print(f"Five-fold mean Pearson r(P_UME(A,B), P_UME(B,A)) = {np.mean(pearson_rs):.4f}")


if __name__ == "__main__":
    main()

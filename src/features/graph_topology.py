import numpy as np
import pandas as pd
import networkx as nx
from collections import defaultdict
import logging
from sklearn.model_selection import train_test_split
import config as cfg

logger = logging.getLogger("pipeline")

def build_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Constructs an identity graph using a star-topology for shared attributes
    (same logic as the archived level3_gat.py) and computes NetworkX-based
    topological features.

    Graph construction (full dataset)
    ------------------------------------
    The graph itself — nodes and edges — is built from the full dataset.
    Edges represent *shared attributes* (card / address / email / device),
    not labels or split membership.  This mirrors real deployment: a new
    applicant's shared attributes with existing accounts are genuinely
    knowable at application time.

    Training-only neighbourhood correction (val / test nodes)
    ----------------------------------------------------------
    To remove transductive leakage the following four features are computed
    so that, for each val/test node, **only edges to training-set nodes are
    counted**.  This makes the features mean "connectivity to the known /
    training population", not "connectivity to everyone including other
    held-out records":

    * graph_degree
        Counts only edges to training-set neighbours.
    * graph_component_size
        Counts only training-set nodes reachable in the same connected
        component (i.e. the training-population size of the identity cluster).
    * graph_clustering_coefficient
        Fraction of training-set-neighbour pairs that are themselves
        connected; val/test-to-val/test triangles are excluded.
    * graph_fraud_neighbour_ratio
        Uses training-set labels only; recomputed consistently against
        this same training-only-neighbourhood definition for all nodes.

    Training-node values are computed from the full graph without restriction,
    which is legitimate: at fit time all training records are simultaneously
    available by definition.

    Diagnostic logging
    ------------------
    Mean / std of all four features are logged separately for train / val /
    test, both BEFORE and AFTER the training-only correction, so the shift
    caused by the fix is directly visible and documented in the pipeline log.

    Returns the original dataframe with 6 new features appended.
    """
    n = len(df)
    logger.info("Building identity graph for topology features (%d records)...", n)

    # Identify which columns to use for edge creation
    present_cols = [c for c in cfg.GRAPH_EDGE_COLS if c in df.columns]

    # ── Edge construction (star/hub topology) ─────────────────────────────────
    G = nx.Graph()
    G.add_nodes_from(range(n))

    max_group_frac = getattr(cfg, 'GAT_MAX_GROUP_FRAC', 0.05)
    max_group_size = max(int(n * max_group_frac), 2)

    skipped_values  = 0
    skipped_records = 0
    total_star_edges = 0

    for col in present_cols:
        col_vals = df[col].fillna("__MISSING__").astype(str)
        groups = defaultdict(list)
        for idx, val in enumerate(col_vals):
            groups[val].append(idx)

        for val, indices in groups.items():
            if val == "__MISSING__" or len(indices) < 2:
                continue
            if len(indices) > max_group_size:
                skipped_values  += 1
                skipped_records += len(indices)
                continue
            # Star topology: connect every member to a single hub
            hub = indices[0]
            edges = [(hub, other) for other in indices[1:]]
            G.add_edges_from(edges)
            total_star_edges += len(edges)

    if skipped_values:
        logger.warning(
            "Skipped %d oversized attribute groups (%d records) exceeding "
            "max_group_size=%d — treated as uninformative/near-ubiquitous.",
            skipped_values, skipped_records, max_group_size
        )

    logger.info("NetworkX Graph built: %d nodes, %d edges", G.number_of_nodes(), G.number_of_edges())

    # ── Full-graph (raw) structural features ──────────────────────────────────
    # Computed without any split restriction; will be used as-is for training
    # nodes and replaced for val/test nodes in the correction step below.

    # 1. Degree
    degrees = dict(G.degree())
    degree_array = np.array([degrees.get(i, 0) for i in range(n)], dtype=float)

    # 2. Connected Component Size
    component_sizes = np.zeros(n, dtype=float)
    for component in nx.connected_components(G):
        size = len(component)
        for node in component:
            component_sizes[node] = float(size)

    # 3. Clustering Coefficient
    # In a star graph, clustering is typically 0, but this graph is a union of stars across
    # multiple attributes, so clustering coefficients can be non-zero.
    clustering = nx.clustering(G)
    clustering_array = np.array([clustering.get(i, 0.0) for i in range(n)], dtype=float)

    # ── Reconstruct train / val / test masks ──────────────────────────────────
    # Reproduces the two-step stratified split from stage_data_preparation so
    # per-split diagnostic logging is unambiguous and consistent.
    labels = df["is_fraud"].fillna(0).astype(int).values
    idx_array = np.arange(n)

    try:
        idx_train, _, _, _ = train_test_split(
            idx_array, labels,
            test_size=cfg.TEST_SIZE + cfg.VAL_SIZE,
            stratify=labels,
            random_state=cfg.RANDOM_STATE,
        )
        train_mask = np.zeros(n, dtype=bool)
        train_mask[idx_train] = True
    except Exception as e:
        logger.warning("Could not recreate train split for mask. Falling back to all records (unsafe): %s", e)
        train_mask = np.ones(n, dtype=bool)

    # Reconstruct val / test masks for per-split diagnostics.
    non_train_idx    = np.where(~train_mask)[0]
    non_train_labels = labels[non_train_idx]
    val_mask  = np.zeros(n, dtype=bool)
    test_mask = np.zeros(n, dtype=bool)
    try:
        val_frac_of_temp = cfg.VAL_SIZE / (cfg.TEST_SIZE + cfg.VAL_SIZE)
        idx_val_local, idx_test_local, _, _ = train_test_split(
            non_train_idx, non_train_labels,
            test_size    = 1.0 - val_frac_of_temp,
            stratify     = non_train_labels,
            random_state = cfg.RANDOM_STATE,
        )
        val_mask[idx_val_local]   = True
        test_mask[idx_test_local] = True
    except Exception as e:
        logger.warning(
            "Could not reconstruct val/test masks for diagnostics: %s. "
            "Diagnostics will apply non-train mask to both splits.", e
        )
        val_mask[non_train_idx]  = True
        test_mask[non_train_idx] = True

    # ── Raw fraud_neighbour_ratio (pre-correction baseline) ───────────────────
    # This computes the ratio using ALL neighbours (including val/test nodes)
    # and their labels, representing the original leaky implementation before
    # the transductive fix.
    fnr_raw = np.zeros(n, dtype=float)
    for i in range(n):
        all_nbs = list(G.neighbors(i))
        if not all_nbs:
            continue
        fnr_raw[i] = sum(1 for nb in all_nbs if labels[nb] == 1) / len(all_nbs)

    # ── BEFORE-correction diagnostic log ──────────────────────────────────────
    # Documents the baseline (leaky) values so the shift from the correction is
    # directly visible in the pipeline log.
    logger.info("─── Graph feature diagnostics  [BEFORE training-only correction] ───")
    _split_log("BEFORE", train_mask, val_mask, test_mask, {
        "graph_degree":                 degree_array.copy(),
        "graph_component_size":         component_sizes.copy(),
        "graph_clustering_coefficient": clustering_array.copy(),
        "graph_fraud_neighbour_ratio":  fnr_raw.copy(),
    })

    # ── Override structural features for val/test nodes ───────────────────────
    # Precompute per-component training-node count (one pass, O(n)).
    comp_train_count = {}  # node_id -> # training nodes in its component
    for _comp in nx.connected_components(G):
        _train_in_comp = sum(1 for _nd in _comp if train_mask[_nd])
        for _nd in _comp:
            comp_train_count[_nd] = _train_in_comp

    for i in range(n):
        if train_mask[i]:
            continue  # training nodes: all three features remain as computed above

        nbs_tr = [nb for nb in G.neighbors(i) if train_mask[nb]]

        # Degree — training-set neighbours only
        degree_array[i] = float(len(nbs_tr))

        # Component size — training nodes reachable in the same component
        component_sizes[i] = float(comp_train_count.get(i, 0))

        # Clustering coefficient — fraction of training-neighbour pairs connected;
        # val/test-to-val/test triangles are excluded.
        if len(nbs_tr) < 2:
            clustering_array[i] = 0.0
        else:
            _tri = sum(
                1 for _j, _u in enumerate(nbs_tr)
                for _v in nbs_tr[_j + 1:] if G.has_edge(_u, _v)
            )
            _possible = len(nbs_tr) * (len(nbs_tr) - 1) // 2
            clustering_array[i] = float(_tri) / float(_possible)

    logger.info(
        "Structural leakage correction applied: val/test node features recomputed "
        "using training-set neighbours only (degree/component_size/clustering)."
    )

    # ── Fraud-neighbour ratio — consistent with corrected neighbourhood ────────
    # Recomputed for ALL nodes so the denominator is always the count of
    # training-set neighbours, exactly matching the corrected degree definition.
    fraud_neighbour_ratio = np.zeros(n, dtype=float)
    for i in range(n):
        all_nbs   = list(G.neighbors(i))
        train_nbs = [nb for nb in all_nbs if train_mask[nb]]
        if not train_nbs:
            continue
        fraud_neighbour_ratio[i] = sum(1 for nb in train_nbs if labels[nb] == 1) / len(train_nbs)

    # ── AFTER-correction diagnostic log ───────────────────────────────────────
    logger.info("─── Graph feature diagnostics  [AFTER  training-only correction] ───")
    _split_log("AFTER", train_mask, val_mask, test_mask, {
        "graph_degree":                 degree_array,
        "graph_component_size":         component_sizes,
        "graph_clustering_coefficient": clustering_array,
        "graph_fraud_neighbour_ratio":  fraud_neighbour_ratio,
    })

    # ── Assemble output dataframe ─────────────────────────────────────────────
    df_out = df.copy()

    df_out["graph_degree"]                 = degree_array
    df_out["graph_degree_log"]             = np.log1p(degree_array)
    df_out["graph_component_size"]         = component_sizes
    df_out["graph_component_size_log"]     = np.log1p(component_sizes)
    df_out["graph_clustering_coefficient"] = clustering_array
    df_out["graph_fraud_neighbour_ratio"]  = fraud_neighbour_ratio

    graph_feature_cols = [
        "graph_degree", "graph_degree_log",
        "graph_component_size", "graph_component_size_log",
        "graph_clustering_coefficient", "graph_fraud_neighbour_ratio",
    ]
    for col in graph_feature_cols:
        s = df_out[col]
        logger.info(
            f"{col:36s}  min={s.min():.4f}  max={s.max():.4f}  "
            f"mean={s.mean():.4f}  std={s.std():.4f}  nunique={s.nunique()}"
        )

    logger.info("Added 6 graph topology features.")
    return df_out


# ─── Private diagnostic helper ────────────────────────────────────────────────

def _split_log(
    tag: str,
    train_mask: np.ndarray,
    val_mask: np.ndarray,
    test_mask: np.ndarray,
    arrays: dict,
) -> None:
    """Log mean ± std of each feature array, broken down by train / val / test."""
    split_masks = [("train", train_mask), ("val", val_mask), ("test", test_mask)]
    for feat_name, arr in arrays.items():
        parts = []
        for split_label, mask in split_masks:
            sub = arr[mask]
            if len(sub) == 0:
                parts.append(f"{split_label}: n=0")
            else:
                parts.append(
                    f"{split_label}(n={mask.sum()}): mean={sub.mean():.4f}  std={sub.std():.4f}"
                )
        logger.info("[%s]  %-36s  |  %s", tag, feat_name, "  |  ".join(parts))

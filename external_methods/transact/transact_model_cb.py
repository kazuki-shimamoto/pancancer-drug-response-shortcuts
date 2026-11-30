"""TRANSACT: Tumor Response Assessment by Nonlinear Subspace Alignment of Cell lines and Tumors, with class-imbalance handling
"""

import numpy as np
import pandas as pd
from scipy import linalg
from scipy.stats import ks_2samp, spearmanr, pearsonr
# The study scores a fixed set of (drug, cohort) pairs; GEO_for_test holds more.
import os as _os_es, sys as _sys_es
_sys_es.path.insert(0, _os_es.path.dirname(_os_es.path.dirname(
    _os_es.path.abspath(__file__))))
from evaluation_set import cohorts_for as _cohorts_for  # noqa: E402

from sklearn.linear_model import ElasticNetCV, ElasticNet
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, r2_score
import os
import pickle
import warnings
warnings.filterwarnings('ignore')


HEMATOLOGICAL_DISEASES = [
    'Acute Myeloid Leukemia',
    'Myeloproliferative Neoplasms',
    'Acute Leukemias of Ambiguous Lineage',
    'B-Cell Acute Lymphoblastic Leukemia',
    'T-Lymphoblastic Leukemia/Lymphoma',
    'Hodgkin Lymphoma',
    'Non-Hodgkin Lymphoma',
    'Mature B-Cell Neoplasms',
    'Mature T and NK Neoplasms',
]


def is_hematological(disease_name):
    """Check if a disease name corresponds to a hematological cancer."""
    if pd.isna(disease_name):
        return False
    return disease_name.strip() in HEMATOLOGICAL_DISEASES


def get_hematological_sample_ids(drug_df, sample_col='ModelID',
                                  disease_col='OncotreePrimaryDisease'):
    """
    Get sample IDs for hematological cancer cell lines from drug data.

    Args:
        drug_df: drug response DataFrame
        sample_col: column with sample identifiers
        disease_col: column with disease annotation

    Returns:
        set of sample IDs that are hematological cancers
    """
    if disease_col not in drug_df.columns:
        print(f"  WARNING: '{disease_col}' column not found in drug data. "
              f"Available columns: {drug_df.columns.tolist()}")
        return set()

    hemo_mask = drug_df[disease_col].apply(is_hematological)
    hemo_ids = set(drug_df.loc[hemo_mask, sample_col].values)
    return hemo_ids


def select_genes_by_variance(df, n_genes=1000):
    """Select top genes by variance."""
    variances = df.var(axis=0)
    selected_genes = variances.nlargest(n_genes).index.tolist()
    return set(selected_genes)


def select_genes_by_mad(df, n_genes=1000):
    """Select top genes by median absolute deviation (more robust than variance)."""
    medians = df.median(axis=0)
    mad = (df - medians).abs().median(axis=0)
    selected_genes = mad.nlargest(n_genes).index.tolist()
    return set(selected_genes)


def select_genes_union(ccle_df, tcga_df, n_genes_each=1000, method='variance'):
    """
    Select top genes from both datasets and take union.
    
    Args:
        method: 'variance' or 'mad'
    """
    selector = select_genes_by_variance if method == 'variance' else select_genes_by_mad
    ccle_genes = selector(ccle_df, n_genes_each)
    tcga_genes = selector(tcga_df, n_genes_each)
    union_genes = list(ccle_genes.union(tcga_genes))
    
    print(f"  Source top {n_genes_each} genes: {len(ccle_genes)}")
    print(f"  Target top {n_genes_each} genes: {len(tcga_genes)}")
    print(f"  Overlap: {len(ccle_genes & tcga_genes)}")
    print(f"  Union: {len(union_genes)} genes")
    
    return union_genes


def gaussian_kernel(X, Y=None, gamma=5e-4):
    """
    Compute Gaussian (RBF) kernel matrix.
    K(x, y) = exp(-gamma * ||x - y||^2)
    """
    if Y is None:
        Y = X
    
    X_norm = np.sum(X ** 2, axis=1).reshape(-1, 1)
    Y_norm = np.sum(Y ** 2, axis=1).reshape(1, -1)
    distances = X_norm + Y_norm - 2 * np.dot(X, Y.T)
    distances = np.maximum(distances, 0)
    
    K = np.exp(-gamma * distances)
    return K


def center_kernel_matrix(K):
    """
    Center kernel matrix in feature space using centering matrix C_n.
    K_centered = C_n @ K @ C_n, where C_n = I_n - (1/n) * 1_n * 1_n^T
    """
    n = K.shape[0]
    one_n = np.ones((n, n)) / n
    K_centered = K - one_n @ K - K @ one_n + one_n @ K @ one_n
    return K_centered


def center_cross_kernel(K_st, K_s, K_t):
    """
    Center cross-kernel matrix K_st using centering matrices from source and target.
    K_st_centered = C_ns @ K_st @ C_nt
    """
    n_s = K_st.shape[0]
    n_t = K_st.shape[1]
    
    col_mean = np.mean(K_st, axis=0, keepdims=True)   # (1, n_t)
    row_mean = np.mean(K_st, axis=1, keepdims=True)   # (n_s, 1)
    grand_mean = np.mean(K_st)
    
    K_st_centered = K_st - row_mean - col_mean + grand_mean
    return K_st_centered


def center_test_kernel(K_new_train, K_train):
    """
    Center test kernel matrix using training statistics.
    """
    K_train_col_mean = np.mean(K_train, axis=0, keepdims=True)    # (1, n_train)
    K_train_grand_mean = np.mean(K_train)
    K_new_row_mean = np.mean(K_new_train, axis=1, keepdims=True)  # (n_new, 1)
    
    K_centered = K_new_train - K_new_row_mean - K_train_col_mean + K_train_grand_mean
    return K_centered


def kernel_pca(K_centered, n_components=30):
    """
    Perform Kernel PCA by eigendecomposition of centered kernel matrix.
    
    Returns:
        alpha: normalized eigenvectors (n_components, n_samples)
               alpha = V / sqrt(lambda) so that projections have unit variance
        eigenvalues: positive eigenvalues in decreasing order
    """
    eigenvalues, eigenvectors = linalg.eigh(K_centered)
    
    # Sort by decreasing eigenvalue
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    
    # Keep only positive eigenvalues
    pos_idx = eigenvalues > 1e-10
    eigenvalues = eigenvalues[pos_idx]
    eigenvectors = eigenvectors[:, pos_idx]
    
    # Limit to n_components
    n_components = min(n_components, len(eigenvalues))
    eigenvalues = eigenvalues[:n_components]
    eigenvectors = eigenvectors[:, :n_components]
    
    # Normalize: alpha = V / sqrt(lambda)
    alpha = eigenvectors / np.sqrt(eigenvalues)
    
    return alpha.T, eigenvalues  # (n_components, n_samples)


def select_n_components_auto(eigenvalues, variance_threshold=0.90):
    """
    Automatically select number of components based on cumulative variance.
    """
    cumsum = np.cumsum(eigenvalues) / np.sum(eigenvalues)
    n_auto = np.searchsorted(cumsum, variance_threshold) + 1
    return min(n_auto, len(eigenvalues))


def compute_principal_vectors(alpha_s, alpha_t, K_st_centered):
    """
    Compute Principal Vectors to align source and target NLPCs.
    
    M^K = alpha_s @ K_st_centered @ alpha_t^T  (cosine similarity matrix)
    SVD(M^K) = beta_s @ Sigma @ beta_t^T
    
    Returns:
        beta_s: (n_components, n_components)
        beta_t: (n_components, n_components) 
        similarities: singular values (cosine similarities between PV pairs)
    """
    M = alpha_s @ K_st_centered @ alpha_t.T
    U, S, Vt = linalg.svd(M, full_matrices=False)
    
    beta_s = U.T   # (n_pv, n_components_s)
    beta_t = Vt    # (n_pv, n_components_t)
    similarities = S
    
    return beta_s, beta_t, similarities


def compute_pv_loadings(beta_s, beta_t, alpha_s, alpha_t):
    """
    Compute sample importance loadings for Principal Vectors.
    rho_s = beta_s @ alpha_s  (n_pv, n_source)
    rho_t = beta_t @ alpha_t  (n_pv, n_target)
    """
    rho_s = beta_s @ alpha_s
    rho_t = beta_t @ alpha_t
    return rho_s, rho_t


def angular_interpolation_coefficients(similarity, tau):
    """
    Compute geodesic (SLERP) interpolation coefficients Gamma and Xi.
    
    For PV pair with cosine similarity = cos(theta):
        Gamma(tau) = sin((1-tau)*theta) / sin(theta)
        Xi(tau)    = sin(tau*theta) / sin(theta)
    """
    theta = np.arccos(np.clip(similarity, -1.0, 1.0))
    
    if np.abs(theta) < 1e-10:
        return 1.0 - tau, tau
    
    sin_theta = np.sin(theta)
    if np.abs(sin_theta) < 1e-10:
        return 1.0 - tau, tau
    
    gamma_coeff = np.sin((1.0 - tau) * theta) / sin_theta
    xi_coeff = np.sin(tau * theta) / sin_theta
    
    return gamma_coeff, xi_coeff


def find_optimal_tau(proj_s_k, proj_t_k, similarity_k, n_tau=50):
    """
    Find optimal interpolation coefficient that minimizes KS statistic
    between source and target projections, using proper geodesic interpolation.
    """
    taus = np.linspace(0, 1, n_tau)
    ks_stats = []
    
    for tau in taus:
        gamma_coeff, xi_coeff = angular_interpolation_coefficients(similarity_k, tau)
        
        proj_interp_s = gamma_coeff * proj_s_k
        proj_interp_t = xi_coeff * proj_t_k
        
        ks_stat, _ = ks_2samp(proj_interp_s, proj_interp_t)
        ks_stats.append(ks_stat)
    
    optimal_idx = np.argmin(ks_stats)
    return taus[optimal_idx], ks_stats[optimal_idx]


def estimate_gamma_heuristic(X_source, X_target=None):
    """
    Estimate gamma using the median heuristic.
    gamma = 1 / median(||x_i - x_j||^2) for all pairs.
    """
    from sklearn.metrics import pairwise_distances
    
    n_sub = min(500, X_source.shape[0])
    idx = np.random.RandomState(42).choice(X_source.shape[0], n_sub, replace=False)
    X_sub = X_source[idx]
    
    if X_target is not None:
        n_sub_t = min(500, X_target.shape[0])
        idx_t = np.random.RandomState(42).choice(X_target.shape[0], n_sub_t, replace=False)
        X_sub = np.vstack([X_sub, X_target[idx_t]])
    
    dists = pairwise_distances(X_sub, metric='sqeuclidean')
    triu_idx = np.triu_indices_from(dists, k=1)
    median_dist = np.median(dists[triu_idx])
    
    if median_dist > 0:
        gamma_est = 1.0 / median_dist
    else:
        gamma_est = 5e-4
    
    return gamma_est


class WeightedElasticNet:
    """
    ElasticNet with sample weights, implemented via sample replication in
    the loss function. sklearn ElasticNet doesn't natively support sample_weight,
    so we use a trick: replicate samples proportional to their weight.
    
    For class-imbalance weighting, we scale each sample's contribution by
    the inverse class frequency of its hematological cancer class.
    """

    def __init__(self, l1_ratio=0.5, alpha=1.0, max_iter=10000, random_state=42):
        self.l1_ratio = l1_ratio
        self.alpha = alpha
        self.max_iter = max_iter
        self.random_state = random_state
        self.model_ = None

    def fit(self, X, y, sample_weight=None):
        """Fit with sample weights by replicating samples."""
        if sample_weight is not None:
            # Normalize weights so that mean = 1
            w = sample_weight / np.mean(sample_weight)
            # Replicate samples proportionally
            # Use integer repetitions (round to nearest int, minimum 1)
            reps = np.maximum(np.round(w * 10).astype(int), 1)
            X_rep = np.repeat(X, reps, axis=0)
            y_rep = np.repeat(y, reps)
        else:
            X_rep, y_rep = X, y

        self.model_ = ElasticNet(
            alpha=self.alpha, l1_ratio=self.l1_ratio,
            max_iter=self.max_iter, random_state=self.random_state
        )
        self.model_.fit(X_rep, y_rep)
        return self

    def predict(self, X):
        return self.model_.predict(X)

    @property
    def coef_(self):
        return self.model_.coef_

    @property
    def intercept_(self):
        return self.model_.intercept_


def compute_class_weights_for_hemo(drug_df, sample_ids, sample_col='ModelID',
                                    response_col='AUC', disease_col='OncotreePrimaryDisease',
                                    auc_median=None):
    """
    Compute sample weights that upweight non-responders in hematological cancers.
    
    Weights:
    - Non-hematological samples: weight = 1.0
    - Hematological responders: weight = n_hemo / (2 * n_hemo_resp)
    - Hematological non-responders: weight = n_hemo / (2 * n_hemo_nonresp)
    
    This ensures hematological responders and non-responders contribute equally.
    
    For regression (AUC is continuous), we define responder as AUC < median(AUC)
    among hematological samples.

    Args:
        drug_df: original drug DataFrame (must contain disease_col)
        sample_ids: list of sample IDs in the training set (ordered)
        auc_median: threshold for resp/non-resp. If None, uses median of hemo AUC.
    
    Returns:
        weights: np.array of shape (len(sample_ids),)
    """
    weights = np.ones(len(sample_ids))

    if disease_col not in drug_df.columns:
        print("  WARNING: disease column not found, returning uniform weights")
        return weights

    # Build lookup
    drug_lookup = drug_df.set_index(sample_col) if sample_col in drug_df.columns else drug_df
    if drug_lookup.index.duplicated().any():
        drug_lookup = drug_lookup[~drug_lookup.index.duplicated(keep='first')]

    hemo_ids = get_hematological_sample_ids(drug_df, sample_col, disease_col)

    # Identify hemo samples in training set
    hemo_mask = np.array([sid in hemo_ids for sid in sample_ids])
    n_hemo = np.sum(hemo_mask)

    if n_hemo == 0:
        return weights

    # Get AUC values for hemo samples to split resp/non-resp
    hemo_sample_ids = [sample_ids[i] for i in range(len(sample_ids)) if hemo_mask[i]]
    hemo_aucs = []
    for sid in hemo_sample_ids:
        if sid in drug_lookup.index and response_col in drug_lookup.columns:
            hemo_aucs.append(drug_lookup.loc[sid, response_col])
        else:
            hemo_aucs.append(np.nan)
    hemo_aucs = np.array(hemo_aucs)

    if auc_median is None:
        # Use global median from all training samples if possible
        all_aucs = []
        for sid in sample_ids:
            # strip _dup* or SMOTE_ suffixes for lookup
            clean_sid = sid.split('_dup')[0] if '_dup' in sid else sid
            if clean_sid.startswith('SMOTE_'):
                continue
            if clean_sid in drug_lookup.index and response_col in drug_lookup.columns:
                val = drug_lookup.loc[clean_sid, response_col]
                if not np.isnan(val):
                    all_aucs.append(val)
        if len(all_aucs) > 0:
            auc_median = np.median(all_aucs)
        else:
            auc_median = np.nanmedian(hemo_aucs)

    # AUC < median => responder (lower AUC = more sensitive)
    hemo_resp_mask = hemo_aucs < auc_median
    n_hemo_resp = np.sum(hemo_resp_mask)
    n_hemo_nonresp = n_hemo - n_hemo_resp

    if n_hemo_resp == 0 or n_hemo_nonresp == 0:
        print(f"  WARNING: all hemo samples are in one class "
              f"(resp={n_hemo_resp}, nonresp={n_hemo_nonresp})")
        return weights

    # Compute weights: inverse class frequency within hemo
    w_resp = n_hemo / (2.0 * n_hemo_resp)
    w_nonresp = n_hemo / (2.0 * n_hemo_nonresp)

    hemo_idx = 0
    for i in range(len(sample_ids)):
        if hemo_mask[i]:
            if hemo_resp_mask[hemo_idx]:
                weights[i] = w_resp
            else:
                weights[i] = w_nonresp
            hemo_idx += 1

    print(f"  Class weights: hemo_resp={w_resp:.3f} (n={n_hemo_resp}), "
          f"hemo_nonresp={w_nonresp:.3f} (n={n_hemo_nonresp}), "
          f"non-hemo=1.000 (n={np.sum(~hemo_mask)})")

    return weights


def oversample_hemo_nonresponders(X, y, sample_ids, drug_df,
                                   target_nonresp_ratio=0.5,
                                   sample_col='ModelID',
                                   response_col='AUC',
                                   disease_col='OncotreePrimaryDisease'):
    """
    Oversample non-responders in hematological cancers by duplicating them
    until they make up target_nonresp_ratio of all hemo samples.
    
    Non-responder definition: AUC >= global median(AUC) across all samples.
    (Hematological cancers tend to cluster at low AUC = responsive)
    
    Args:
        X: feature matrix (n_samples, n_features)
        y: response values (n_samples,)
        sample_ids: sample ID list (ordered, same as X/y)
        drug_df: original drug DataFrame with disease annotation
        target_nonresp_ratio: target fraction of non-responders within hemo
        
    Returns:
        X_new, y_new, sample_ids_new (with duplicated samples appended)
    """
    hemo_ids = get_hematological_sample_ids(drug_df, sample_col, disease_col)
    hemo_mask = np.array([sid in hemo_ids for sid in sample_ids])
    n_hemo = np.sum(hemo_mask)

    if n_hemo == 0:
        print("  No hematological samples found, skipping oversampling")
        return X, y, sample_ids

    # Split hemo by resp/nonresp using GLOBAL median
    hemo_indices = np.where(hemo_mask)[0]
    hemo_aucs = y[hemo_indices]
    auc_median = np.median(y)  # Global median across ALL samples
    print(f"  Global AUC median (threshold): {auc_median:.3f}")

    hemo_resp_idx = hemo_indices[hemo_aucs < auc_median]
    hemo_nonresp_idx = hemo_indices[hemo_aucs >= auc_median]

    n_resp = len(hemo_resp_idx)
    n_nonresp = len(hemo_nonresp_idx)

    print(f"  Hemo before oversampling: resp={n_resp}, nonresp={n_nonresp} "
          f"(ratio={n_nonresp / n_hemo:.2%})")

    if n_nonresp == 0:
        print("  No non-responders to oversample")
        return X, y, sample_ids

    current_ratio = n_nonresp / n_hemo
    if current_ratio >= target_nonresp_ratio:
        print(f"  Non-responder ratio already >= {target_nonresp_ratio:.0%}, no oversampling needed")
        return X, y, sample_ids

    # How many non-resp copies needed?
    # After oversampling: n_nonresp_new / (n_resp + n_nonresp_new) = target_ratio
    # => n_nonresp_new = target_ratio * n_resp / (1 - target_ratio)
    n_nonresp_target = int(np.ceil(
        target_nonresp_ratio * n_resp / (1.0 - target_nonresp_ratio)
    ))
    n_copies_needed = n_nonresp_target - n_nonresp

    if n_copies_needed <= 0:
        return X, y, sample_ids

    # Duplicate non-responder samples
    dup_indices = np.random.RandomState(42).choice(
        hemo_nonresp_idx, size=n_copies_needed, replace=True
    )

    X_dup = X[dup_indices]
    y_dup = y[dup_indices]
    ids_dup = [sample_ids[i] + f'_dup{j}' for j, i in enumerate(dup_indices)]

    X_new = np.vstack([X, X_dup])
    y_new = np.concatenate([y, y_dup])
    sample_ids_new = list(sample_ids) + ids_dup

    n_nonresp_new = n_nonresp + n_copies_needed
    n_hemo_new = n_resp + n_nonresp_new
    print(f"  Hemo after oversampling: resp={n_resp}, nonresp={n_nonresp_new} "
          f"(ratio={n_nonresp_new / n_hemo_new:.2%})")
    print(f"  Total samples: {len(X)} -> {len(X_new)} (+{n_copies_needed} duplicates)")

    return X_new, y_new, sample_ids_new


def smote_hemo_nonresponders(X, y, sample_ids, drug_df,
                              target_nonresp_ratio=0.5,
                              sample_col='ModelID',
                              response_col='AUC',
                              disease_col='OncotreePrimaryDisease',
                              k_neighbors=5):
    """
    Apply SMOTE-like synthetic oversampling for non-responders in
    hematological cancers. Generates synthetic samples by interpolating
    between non-responder samples and their nearest neighbors.
    
    Args:
        X: feature matrix (n_samples, n_features)
        y: response values (n_samples,)
        sample_ids: sample ID list
        drug_df: drug DataFrame with disease annotation
        target_nonresp_ratio: target fraction of non-responders in hemo
        k_neighbors: number of neighbors for SMOTE
        
    Returns:
        X_new, y_new, sample_ids_new
    """
    hemo_ids = get_hematological_sample_ids(drug_df, sample_col, disease_col)
    hemo_mask = np.array([sid in hemo_ids for sid in sample_ids])
    n_hemo = np.sum(hemo_mask)

    if n_hemo == 0:
        print("  No hematological samples found, skipping SMOTE")
        return X, y, sample_ids

    hemo_indices = np.where(hemo_mask)[0]
    hemo_aucs = y[hemo_indices]
    auc_median = np.median(y)  # Global median across ALL samples
    print(f"  Global AUC median (threshold): {auc_median:.3f}")

    hemo_resp_idx = hemo_indices[hemo_aucs < auc_median]
    hemo_nonresp_idx = hemo_indices[hemo_aucs >= auc_median]

    n_resp = len(hemo_resp_idx)
    n_nonresp = len(hemo_nonresp_idx)

    print(f"  Hemo before SMOTE: resp={n_resp}, nonresp={n_nonresp} "
          f"(ratio={n_nonresp / max(n_hemo, 1):.2%})")

    if n_nonresp < 2:
        print("  Too few non-responders for SMOTE, skipping")
        return X, y, sample_ids

    current_ratio = n_nonresp / n_hemo
    if current_ratio >= target_nonresp_ratio:
        print(f"  Non-responder ratio already >= {target_nonresp_ratio:.0%}")
        return X, y, sample_ids

    n_nonresp_target = int(np.ceil(
        target_nonresp_ratio * n_resp / (1.0 - target_nonresp_ratio)
    ))
    n_synthetic = n_nonresp_target - n_nonresp

    if n_synthetic <= 0:
        return X, y, sample_ids

    # SMOTE: generate synthetic samples
    X_minority = X[hemo_nonresp_idx]
    y_minority = y[hemo_nonresp_idx]

    # Compute pairwise distances within minority class
    from sklearn.neighbors import NearestNeighbors
    k = min(k_neighbors, len(X_minority) - 1)
    if k < 1:
        print("  Not enough minority samples for SMOTE neighbors")
        return X, y, sample_ids

    nn = NearestNeighbors(n_neighbors=k + 1)
    nn.fit(X_minority)
    distances, indices = nn.kneighbors(X_minority)

    rng = np.random.RandomState(42)
    X_synthetic = np.zeros((n_synthetic, X.shape[1]))
    y_synthetic = np.zeros(n_synthetic)

    for i in range(n_synthetic):
        # Pick a random minority sample
        base_idx = rng.randint(0, len(X_minority))
        # Pick a random neighbor (skip self at index 0)
        nn_idx = rng.randint(1, k + 1)
        neighbor_idx = indices[base_idx, nn_idx]
        # Interpolate
        lam = rng.random()
        X_synthetic[i] = X_minority[base_idx] + lam * (
            X_minority[neighbor_idx] - X_minority[base_idx]
        )
        # Interpolate response value too
        y_synthetic[i] = y_minority[base_idx] + lam * (
            y_minority[neighbor_idx] - y_minority[base_idx]
        )

    ids_synthetic = [f'SMOTE_{j}' for j in range(n_synthetic)]

    X_new = np.vstack([X, X_synthetic])
    y_new = np.concatenate([y, y_synthetic])
    sample_ids_new = list(sample_ids) + ids_synthetic

    n_nonresp_new = n_nonresp + n_synthetic
    n_hemo_new = n_resp + n_nonresp_new
    print(f"  Hemo after SMOTE: resp={n_resp}, nonresp={n_nonresp_new} "
          f"(ratio={n_nonresp_new / n_hemo_new:.2%})")
    print(f"  Total samples: {len(X)} -> {len(X_new)} (+{n_synthetic} synthetic)")

    return X_new, y_new, sample_ids_new


class TRANSACT:
    """
    TRANSACT with proper geodesic interpolation and improved centering.
    """
    
    def __init__(self, n_components=30, gamma=5e-4, similarity_threshold=0.5,
                 n_components_auto=False, variance_threshold=0.90):
        self.n_components = n_components
        self.gamma = gamma
        self.similarity_threshold = similarity_threshold
        self.n_components_auto = n_components_auto
        self.variance_threshold = variance_threshold
        
        # Fitted attributes
        self.alpha_s = None
        self.alpha_t = None
        self.eigenvalues_s = None
        self.eigenvalues_t = None
        self.K_s = None
        self.K_t = None
        self.K_st = None
        self.K_s_centered = None
        self.K_t_centered = None
        self.K_st_centered = None
        self.beta_s = None
        self.beta_t = None
        self.similarities = None
        self.rho_s = None
        self.rho_t = None
        self.optimal_taus = None
        self.interpolation_coeffs = None
        self.n_consensus_features = None
        self.min_ks_stats = None
        
        # Data for transform
        self.X_s_scaled = None
        self.X_t_scaled = None
        self.X_s_mean = None
        self.X_s_std = None
        
    def fit(self, X_source, X_target, verbose=1):
        """
        Fit TRANSACT model.
        """
        if verbose:
            print("\n=== Fitting TRANSACT ===")
            print(f"  Source: {X_source.shape[0]} samples, {X_source.shape[1]} features")
            print(f"  Target: {X_target.shape[0]} samples, {X_target.shape[1]} features")
            print(f"  Gamma: {self.gamma:.2e}")
            print(f"  Max components: {self.n_components}")
        
        # Standardize using source statistics
        X_s = X_source.astype(np.float64)
        X_t = X_target.astype(np.float64)
        
        self.X_s_mean = np.mean(X_s, axis=0)
        self.X_s_std = np.std(X_s, axis=0) + 1e-10
        
        self.X_s_scaled = (X_s - self.X_s_mean) / self.X_s_std
        self.X_t_scaled = (X_t - self.X_s_mean) / self.X_s_std
        
        # Step 1: Kernel matrices
        if verbose:
            print("  Step 1: Computing kernel matrices...")
        
        self.K_s = gaussian_kernel(self.X_s_scaled, gamma=self.gamma)
        self.K_t = gaussian_kernel(self.X_t_scaled, gamma=self.gamma)
        self.K_st = gaussian_kernel(self.X_s_scaled, self.X_t_scaled, gamma=self.gamma)
        
        self.K_s_centered = center_kernel_matrix(self.K_s)
        self.K_t_centered = center_kernel_matrix(self.K_t)
        self.K_st_centered = center_cross_kernel(self.K_st, self.K_s, self.K_t)
        
        # Step 2: Kernel PCA
        if verbose:
            print("  Step 2: Performing Kernel PCA...")
        
        max_comp = self.n_components
        self.alpha_s, self.eigenvalues_s = kernel_pca(self.K_s_centered, max_comp)
        self.alpha_t, self.eigenvalues_t = kernel_pca(self.K_t_centered, max_comp)
        
        if self.n_components_auto:
            n_s = select_n_components_auto(self.eigenvalues_s, self.variance_threshold)
            n_t = select_n_components_auto(self.eigenvalues_t, self.variance_threshold)
            n_use = min(n_s, n_t)
            if verbose:
                print(f"    Auto-selected: source={n_s}, target={n_t}, using={n_use}")
            self.alpha_s = self.alpha_s[:n_use]
            self.eigenvalues_s = self.eigenvalues_s[:n_use]
            self.alpha_t = self.alpha_t[:n_use]
            self.eigenvalues_t = self.eigenvalues_t[:n_use]
        
        n_s_comp = self.alpha_s.shape[0]
        n_t_comp = self.alpha_t.shape[0]
        if verbose:
            print(f"    Source components: {n_s_comp}")
            print(f"    Target components: {n_t_comp}")
            cum_var_s = np.sum(self.eigenvalues_s) / np.trace(self.K_s_centered)
            cum_var_t = np.sum(self.eigenvalues_t) / np.trace(self.K_t_centered)
            print(f"    Source cumulative variance: {cum_var_s:.2%}")
            print(f"    Target cumulative variance: {cum_var_t:.2%}")
        
        # Step 3: Principal Vectors
        if verbose:
            print("  Step 3: Computing Principal Vectors...")
        
        self.beta_s, self.beta_t, self.similarities = compute_principal_vectors(
            self.alpha_s, self.alpha_t, self.K_st_centered
        )
        
        if verbose:
            print(f"    Top 10 similarities: {self.similarities[:10].round(3)}")
        
        # Step 4: Filter PVs
        valid_mask = self.similarities >= self.similarity_threshold
        self.n_consensus_features = int(np.sum(valid_mask))
        
        if verbose:
            print(f"    PVs above threshold ({self.similarity_threshold}): "
                  f"{self.n_consensus_features} / {len(self.similarities)}")
        
        if self.n_consensus_features == 0:
            print("  WARNING: No PVs above threshold! Lowering to 0.3...")
            valid_mask = self.similarities >= 0.3
            self.n_consensus_features = int(np.sum(valid_mask))
            if self.n_consensus_features == 0:
                self.n_consensus_features = min(5, len(self.similarities))
                print(f"  WARNING: Using top {self.n_consensus_features} PVs regardless of similarity")
        
        # Step 5: PV loadings
        self.rho_s, self.rho_t = compute_pv_loadings(
            self.beta_s, self.beta_t, self.alpha_s, self.alpha_t
        )
        
        # Step 6: Find optimal interpolation with PROPER geodesic interpolation
        if verbose:
            print("  Step 4: Finding optimal interpolation coefficients (geodesic)...")
        
        proj_s = self.K_s_centered @ self.rho_s.T  # (n_source, n_pv)
        proj_t = self.K_t_centered @ self.rho_t.T  # (n_target, n_pv)
        
        self.optimal_taus = []
        self.min_ks_stats = []
        self.interpolation_coeffs = []
        
        for k in range(self.n_consensus_features):
            tau, min_ks = find_optimal_tau(
                proj_s[:, k], proj_t[:, k], self.similarities[k], n_tau=50
            )
            gamma_coeff, xi_coeff = angular_interpolation_coefficients(
                self.similarities[k], tau
            )
            self.optimal_taus.append(tau)
            self.min_ks_stats.append(min_ks)
            self.interpolation_coeffs.append((gamma_coeff, xi_coeff))
        
        self.optimal_taus = np.array(self.optimal_taus)
        self.min_ks_stats = np.array(self.min_ks_stats)
        
        if verbose:
            print(f"    Mean optimal tau: {np.mean(self.optimal_taus):.3f}")
            print(f"    Mean min KS stat: {np.mean(self.min_ks_stats):.3f}")
            print("  TRANSACT fitting complete!")
        
        return self
    
    def transform(self, X, domain='source'):
        """
        Transform data to consensus feature space using geodesic interpolation.
        """
        X = X.astype(np.float64)
        X_scaled = (X - self.X_s_mean) / self.X_s_std
        
        if domain == 'source':
            K_new = gaussian_kernel(X_scaled, self.X_s_scaled, gamma=self.gamma)
            K_new_centered = center_test_kernel(K_new, self.K_s)
            
            consensus_scores = np.zeros((X.shape[0], self.n_consensus_features))
            for k in range(self.n_consensus_features):
                gamma_coeff = self.interpolation_coeffs[k][0]
                proj_k = K_new_centered @ self.rho_s[k, :]
                consensus_scores[:, k] = gamma_coeff * proj_k
                
        else:  # target
            K_new = gaussian_kernel(X_scaled, self.X_t_scaled, gamma=self.gamma)
            K_new_centered = center_test_kernel(K_new, self.K_t)
            
            consensus_scores = np.zeros((X.shape[0], self.n_consensus_features))
            for k in range(self.n_consensus_features):
                xi_coeff = self.interpolation_coeffs[k][1]
                proj_k = K_new_centered @ self.rho_t[k, :]
                consensus_scores[:, k] = xi_coeff * proj_k
        
        return consensus_scores
    
    def transform_source(self, X):
        return self.transform(X, domain='source')
    
    def transform_target(self, X):
        return self.transform(X, domain='target')
    
    def get_diagnostics(self):
        """Return diagnostic info about the fitted model."""
        return {
            'n_consensus_features': self.n_consensus_features,
            'gamma': self.gamma,
            'similarities': self.similarities,
            'optimal_taus': self.optimal_taus,
            'min_ks_stats': self.min_ks_stats,
            'eigenvalues_source': self.eigenvalues_s,
            'eigenvalues_target': self.eigenvalues_t,
            'interpolation_coeffs': self.interpolation_coeffs,
        }


class TRANSACTPipeline:
    """
    Complete pipeline with gamma tuning, improved gene selection, diagnostics,
    and class imbalance handling for hematological cancers.
    
    Class imbalance approaches (controlled via `imbalance_strategy`):
        'none'       : No correction (original behavior)
        'exclude'    : Approach 1 - Remove hematological cancer cell lines entirely
        'oversample' : Approach 2 - Duplicate non-responders in hemo cancers
        'weight'     : Approach 3 - Weight samples by inverse class frequency
        'oversample_weight' : Approach 4 - Combine oversampling + weighting
        'smote'      : Approach 5 - SMOTE for hemo non-responders
        'smote_weight'      : Approach 6 - SMOTE + weighting
    """
    
    def __init__(self, output_dir='./transact_output', n_components=30, gamma=5e-4,
                 similarity_threshold=0.5, n_components_auto=False,
                 imbalance_strategy='none', oversample_ratio=0.5):
        """
        Args:
            output_dir: output directory
            n_components: kernel PCA components
            gamma: Gaussian kernel bandwidth
            similarity_threshold: PV similarity threshold
            n_components_auto: auto-select n_components
            imbalance_strategy: one of 'none', 'exclude', 'oversample',
                                'weight', 'oversample_weight', 'smote', 'smote_weight'
            oversample_ratio: target non-responder ratio for oversampling/SMOTE
                              (e.g., 0.3, 0.4, 0.5)
        """
        self.output_dir = output_dir
        self.n_components = n_components
        self.gamma = gamma
        self.similarity_threshold = similarity_threshold
        self.n_components_auto = n_components_auto
        self.selected_genes = None
        self.transact_model = None
        self.drug_models = {}
        
        # Class imbalance settings
        self.imbalance_strategy = imbalance_strategy
        self.oversample_ratio = oversample_ratio
        
        os.makedirs(output_dir, exist_ok=True)
    
    def load_and_preprocess_data(self, combined_expr_path):
        """Load and preprocess combined expression data."""
        print("\n=== Loading Data ===")
        df = pd.read_csv(combined_expr_path, index_col=0)
        print(f"  Total samples: {df.shape[0]}, Total genes: {df.shape[1]}")
        
        source_col = None
        for col in ['source', 'Source']:
            if col in df.columns:
                source_col = col
                break
        if source_col is None:
            raise ValueError("No 'source' column found in data")
        
        ccle_df = df[df[source_col] == 'CCLE'].drop(columns=[source_col])
        tcga_df = df[df[source_col] == 'TCGA'].drop(columns=[source_col])
        
        print(f"  CCLE samples: {ccle_df.shape[0]}")
        print(f"  TCGA samples: {tcga_df.shape[0]}")
        
        ccle_df = ccle_df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)
        tcga_df = tcga_df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)
        
        common_genes = sorted(set(ccle_df.columns) & set(tcga_df.columns))
        ccle_df = ccle_df[common_genes]
        tcga_df = tcga_df[common_genes]
        
        print(f"  Common genes: {len(common_genes)}")
        print(f"  CCLE expression range: [{ccle_df.values.min():.2f}, {ccle_df.values.max():.2f}]")
        print(f"  CCLE expression mean: {ccle_df.values.mean():.2f}")
        print(f"  TCGA expression range: [{tcga_df.values.min():.2f}, {tcga_df.values.max():.2f}]")
        print(f"  TCGA expression mean: {tcga_df.values.mean():.2f}")
        
        return ccle_df, tcga_df
    
    def _remove_hemo_from_expression(self, ccle_df, drug_dfs_for_annotation=None,
                                      annotation_df=None):
        """
        Remove hematological cancer cell lines from CCLE expression data.
        Used for Approach 1 ('exclude') in the pretraining step.
        
        Needs either:
        - annotation_df: DataFrame with ModelID index and OncotreePrimaryDisease column
        - drug_dfs_for_annotation: dict of drug DataFrames to collect hemo IDs from
        """
        hemo_ids = set()
        
        if annotation_df is not None:
            if 'OncotreePrimaryDisease' in annotation_df.columns:
                mask = annotation_df['OncotreePrimaryDisease'].apply(is_hematological)
                hemo_ids.update(annotation_df.index[mask].tolist())
                if 'ModelID' in annotation_df.columns:
                    hemo_ids.update(
                        annotation_df.loc[mask, 'ModelID'].tolist()
                    )
        
        if drug_dfs_for_annotation is not None:
            for drug_name, ddf in drug_dfs_for_annotation.items():
                hids = get_hematological_sample_ids(ddf)
                hemo_ids.update(hids)
        
        # Remove from CCLE
        hemo_in_ccle = set(ccle_df.index) & hemo_ids
        n_removed = len(hemo_in_ccle)
        ccle_filtered = ccle_df.drop(index=list(hemo_in_ccle), errors='ignore')
        
        print(f"  Removed {n_removed} hematological cancer cell lines from CCLE "
              f"({ccle_df.shape[0]} -> {ccle_filtered.shape[0]})")
        
        return ccle_filtered
    
    def select_genes(self, ccle_df, tcga_df, n_genes_each=1000, method='variance',
                     gene_list_path=None):
        """Select genes using various methods."""
        print("\n=== Selecting Genes ===")
        
        if method == 'list' and gene_list_path is not None:
            with open(gene_list_path, 'r') as f:
                gene_list = [line.strip() for line in f if line.strip()]
            available = [g for g in gene_list
                         if g in ccle_df.columns and g in tcga_df.columns]
            self.selected_genes = available
            print(f"  Gene list: {len(gene_list)} genes, available: {len(available)}")
        else:
            self.selected_genes = select_genes_union(
                ccle_df, tcga_df, n_genes_each, method=method
            )
            available = [g for g in self.selected_genes
                         if g in ccle_df.columns and g in tcga_df.columns]
            self.selected_genes = available
        
        print(f"  Final selected genes: {len(self.selected_genes)}")
        
        with open(os.path.join(self.output_dir, 'selected_genes.txt'), 'w') as f:
            for gene in self.selected_genes:
                f.write(f"{gene}\n")
        
        return ccle_df[self.selected_genes], tcga_df[self.selected_genes]
    
    def estimate_gamma(self, ccle_df, tcga_df):
        """Estimate gamma using median heuristic."""
        gamma_est = estimate_gamma_heuristic(ccle_df.values, tcga_df.values)
        print(f"  Estimated gamma (median heuristic): {gamma_est:.2e}")
        return gamma_est
    
    def fit_transact(self, ccle_df, tcga_df, verbose=1):
        """Fit TRANSACT model."""
        print("\n=== Fitting TRANSACT Model ===")
        
        X_source = ccle_df.values
        X_target = tcga_df.values
        
        self.transact_model = TRANSACT(
            n_components=self.n_components,
            gamma=self.gamma,
            similarity_threshold=self.similarity_threshold,
            n_components_auto=self.n_components_auto,
        )
        
        self.transact_model.fit(X_source, X_target, verbose=verbose)
        
        with open(os.path.join(self.output_dir, 'transact_model.pkl'), 'wb') as f:
            pickle.dump(self.transact_model, f)
        
        diag = self.transact_model.get_diagnostics()
        diag_df = pd.DataFrame({
            'pv_index': range(len(diag['similarities'])),
            'similarity': diag['similarities'],
        })
        diag_df.to_csv(os.path.join(self.output_dir, 'pv_similarities.csv'), index=False)
        
        return self.transact_model
    
    def tune_gamma(self, ccle_df, tcga_df, drug_df_dict, ccle_expr_df,
                   gammas=None, n_components=30, n_folds=5,
                   sample_col='ModelID', response_col='AUC',
                   tune_drug='Gemcitabine', verbose=1):
        """Tune gamma by grid search on source domain CV performance."""
        if gammas is None:
            gamma_est = estimate_gamma_heuristic(ccle_df.values, tcga_df.values)
            gammas = [
                gamma_est * 0.01,
                gamma_est * 0.1,
                gamma_est * 0.3,
                gamma_est,
                gamma_est * 3,
                gamma_est * 10,
                gamma_est * 100,
            ]
            if 5e-4 not in gammas:
                gammas.append(5e-4)
            gammas = sorted(set(gammas))
        
        print("\n" + "=" * 60)
        print(f"Tuning gamma on {tune_drug}")
        print(f"  Gamma candidates: {[f'{g:.2e}' for g in gammas]}")
        print("=" * 60)
        
        drug_df = drug_df_dict[tune_drug]
        
        drug_data = drug_df[[sample_col, response_col]].dropna()
        common_samples = list(set(ccle_expr_df.index) & set(drug_data[sample_col]))
        if len(common_samples) < 30:
            print(f"  Not enough samples ({len(common_samples)}), skipping tuning")
            return self.gamma
        
        drug_data_f = drug_data[drug_data[sample_col].isin(common_samples)].set_index(sample_col)
        expr_f = ccle_expr_df.loc[common_samples]
        y = drug_data_f.loc[expr_f.index, response_col].values
        
        results = []
        
        for gamma_val in gammas:
            if verbose:
                print(f"\n  Testing gamma = {gamma_val:.2e}...")
            
            try:
                model = TRANSACT(
                    n_components=n_components,
                    gamma=gamma_val,
                    similarity_threshold=self.similarity_threshold,
                )
                model.fit(ccle_df.values, tcga_df.values, verbose=0)
                
                available_genes = [g for g in self.selected_genes if g in expr_f.columns]
                X_expr = expr_f[available_genes].values
                
                X_consensus = model.transform_source(X_expr)
                n_cf = X_consensus.shape[1]
                
                if n_cf < 2:
                    print(f"    Only {n_cf} consensus features, skipping")
                    continue
                
                cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
                en = ElasticNetCV(
                    l1_ratio=[0.1, 0.5, 0.9, 0.99],
                    alphas=np.logspace(-4, 1, 30),
                    cv=cv, max_iter=10000, random_state=42
                )
                en.fit(X_consensus, y)
                y_pred = cross_val_predict(en, X_consensus, y, cv=cv)
                
                sp_corr, _ = spearmanr(y, y_pred)
                pe_corr, _ = pearsonr(y, y_pred)
                
                results.append({
                    'gamma': gamma_val,
                    'spearman': sp_corr,
                    'pearson': pe_corr,
                    'n_consensus': n_cf,
                })
                
                if verbose:
                    print(f"    Spearman={sp_corr:.4f}, Pearson={pe_corr:.4f}, "
                          f"n_consensus={n_cf}")
                    
            except Exception as e:
                print(f"    Error with gamma={gamma_val:.2e}: {e}")
                continue
        
        if not results:
            print("  No valid results, keeping default gamma")
            return self.gamma
        
        results_df = pd.DataFrame(results)
        results_df.to_csv(os.path.join(self.output_dir, 'gamma_tuning_results.csv'),
                          index=False)
        
        best_idx = results_df['spearman'].idxmax()
        best_gamma = results_df.loc[best_idx, 'gamma']
        best_sp = results_df.loc[best_idx, 'spearman']
        
        print(f"\n  Best gamma: {best_gamma:.2e} (Spearman={best_sp:.4f})")
        self.gamma = best_gamma
        return best_gamma
    
    def load_ccle_expression(self, ccle_expr_path):
        """Load CCLE expression data for training."""
        print("\n=== Loading CCLE Expression Data ===")
        df = pd.read_csv(ccle_expr_path, index_col=0)
        
        for col in ['source', 'Source']:
            if col in df.columns:
                df = df.drop(columns=[col])
        
        df = df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)
        
        available_genes = [g for g in self.selected_genes if g in df.columns]
        df = df[available_genes]
        
        print(f"  CCLE samples: {df.shape[0]}, Genes: {df.shape[1]}")
        
        missing = len(self.selected_genes) - len(available_genes)
        if missing > 0:
            print(f"  WARNING: {missing} selected genes not found in CCLE expression data")
        
        return df
    
    def train_drug_model(self, ccle_expr_df, drug_df, drug_name,
                         sample_col='ModelID', response_col='AUC',
                         disease_col='OncotreePrimaryDisease',
                         n_folds=5):
        """
        Train ElasticNet drug response model using cross-validation.
        
        Applies class imbalance correction based on self.imbalance_strategy:
        - 'none': original behavior
        - 'exclude': remove hemo samples from training
        - 'oversample': duplicate hemo non-responders
        - 'weight': weight loss by inverse class frequency in hemo
        - 'oversample_weight': combine oversample + weight
        - 'smote': SMOTE for hemo non-responders
        - 'smote_weight': SMOTE + weight
        """
        print(f"\n--- Training model for {drug_name} "
              f"[strategy={self.imbalance_strategy}] ---")
        
        drug_df_clean = drug_df[[sample_col, response_col]].dropna()
        
        # Keep disease column available for imbalance handling
        if disease_col in drug_df.columns:
            drug_df_with_disease = drug_df[[sample_col, response_col, disease_col]].dropna(
                subset=[sample_col, response_col]
            )
        else:
            drug_df_with_disease = drug_df_clean.copy()
        
        common_samples = list(set(ccle_expr_df.index) & set(drug_df_clean[sample_col]))
        if len(common_samples) < 20:
            print(f"  Not enough samples ({len(common_samples)}), skipping")
            return None
        
        drug_df_f = drug_df_clean[drug_df_clean[sample_col].isin(common_samples)].set_index(sample_col)
        if drug_df_f.index.duplicated().any():
            drug_df_f = drug_df_f.groupby(level=0).mean()
            common_samples = list(set(common_samples) & set(drug_df_f.index))
        
        if self.imbalance_strategy == 'exclude':
            hemo_ids = get_hematological_sample_ids(
                drug_df, sample_col, disease_col
            )
            n_before = len(common_samples)
            common_samples = [s for s in common_samples if s not in hemo_ids]
            n_removed = n_before - len(common_samples)
            print(f"  [exclude] Removed {n_removed} hematological samples "
                  f"({n_before} -> {len(common_samples)})")
            
            if len(common_samples) < 20:
                print(f"  Not enough samples after exclusion ({len(common_samples)}), skipping")
                return None
            
            drug_df_f = drug_df_f.loc[[s for s in common_samples if s in drug_df_f.index]]
        
        expr_f = ccle_expr_df.loc[common_samples]
        y = drug_df_f.loc[expr_f.index, response_col].values
        X = expr_f.values
        sample_ids_list = list(expr_f.index)
        
        print(f"  Samples: {len(common_samples)}")
        print(f"  AUC range: [{y.min():.3f}, {y.max():.3f}], "
              f"mean: {y.mean():.3f}, std: {y.std():.3f}")
        
        # Report hemo stats
        if disease_col in drug_df.columns and self.imbalance_strategy != 'exclude':
            hemo_ids = get_hematological_sample_ids(drug_df, sample_col, disease_col)
            n_hemo = sum(1 for s in sample_ids_list if s in hemo_ids)
            if n_hemo > 0:
                hemo_mask_local = np.array([s in hemo_ids for s in sample_ids_list])
                hemo_aucs = y[hemo_mask_local]
                auc_med = np.median(hemo_aucs)
                n_hemo_resp = np.sum(hemo_aucs < auc_med)
                n_hemo_nonresp = n_hemo - n_hemo_resp
                print(f"  Hemo samples: {n_hemo} (resp={n_hemo_resp}, "
                      f"nonresp={n_hemo_nonresp}, AUC_median={auc_med:.3f})")
        
        # Transform to consensus feature space
        X_consensus = self.transact_model.transform_source(X)
        print(f"  Consensus features: {X_consensus.shape[1]}")
        
        if np.any(~np.isfinite(X_consensus)):
            print(f"  WARNING: Non-finite values in consensus features, cleaning...")
            X_consensus = np.nan_to_num(X_consensus, nan=0.0, posinf=0.0, neginf=0.0)
        
        sample_weight = None
        X_train = X_consensus
        y_train = y
        ids_train = sample_ids_list
        
        if self.imbalance_strategy == 'oversample':
            X_train, y_train, ids_train = oversample_hemo_nonresponders(
                X_consensus, y, sample_ids_list, drug_df,
                target_nonresp_ratio=self.oversample_ratio,
                sample_col=sample_col, response_col=response_col,
                disease_col=disease_col
            )
        
        elif self.imbalance_strategy == 'weight':
            sample_weight = compute_class_weights_for_hemo(
                drug_df, sample_ids_list,
                sample_col=sample_col, response_col=response_col,
                disease_col=disease_col
            )
        
        elif self.imbalance_strategy == 'oversample_weight':
            # First oversample
            X_train, y_train, ids_train = oversample_hemo_nonresponders(
                X_consensus, y, sample_ids_list, drug_df,
                target_nonresp_ratio=self.oversample_ratio,
                sample_col=sample_col, response_col=response_col,
                disease_col=disease_col
            )
            # Then compute weights on the oversampled data
            # For oversampled data, recompute weights
            sample_weight = compute_class_weights_for_hemo(
                drug_df, ids_train,
                sample_col=sample_col, response_col=response_col,
                disease_col=disease_col
            )
        
        elif self.imbalance_strategy == 'smote':
            X_train, y_train, ids_train = smote_hemo_nonresponders(
                X_consensus, y, sample_ids_list, drug_df,
                target_nonresp_ratio=self.oversample_ratio,
                sample_col=sample_col, response_col=response_col,
                disease_col=disease_col
            )
        
        elif self.imbalance_strategy == 'smote_weight':
            # First SMOTE
            X_train, y_train, ids_train = smote_hemo_nonresponders(
                X_consensus, y, sample_ids_list, drug_df,
                target_nonresp_ratio=self.oversample_ratio,
                sample_col=sample_col, response_col=response_col,
                disease_col=disease_col
            )
            # Then weights on the SMOTE-augmented data
            sample_weight = compute_class_weights_for_hemo(
                drug_df, ids_train,
                sample_col=sample_col, response_col=response_col,
                disease_col=disease_col
            )
        
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        if sample_weight is not None:
            # Use weighted training approach
            print(f"  Training with sample weights (strategy={self.imbalance_strategy})")
            
            # For CV evaluation, use unweighted X_consensus/y (original data)
            # But for final model, train on weighted data
            
            # First do CV on original data for evaluation metrics
            model_cv = ElasticNetCV(
                l1_ratio=[0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0],
                alphas=np.logspace(-6, 2, 80),
                cv=cv,
                max_iter=10000,
                random_state=42,
            )
            
            # Fit on weighted data to select hyperparameters
            # Weight implementation: replicate samples for ElasticNetCV
            w = sample_weight / np.mean(sample_weight)
            reps = np.maximum(np.round(w * 10).astype(int), 1)
            X_rep = np.repeat(X_train, reps, axis=0)
            y_rep = np.repeat(y_train, reps)
            
            model_cv.fit(X_rep, y_rep)
            
            # CV prediction on original (unaugmented) data for metrics
            y_pred_cv = cross_val_predict(
                ElasticNet(alpha=model_cv.alpha_, l1_ratio=model_cv.l1_ratio_,
                           max_iter=10000, random_state=42),
                X_consensus, y, cv=cv
            )
            
            best_alpha = model_cv.alpha_
            best_l1 = model_cv.l1_ratio_
            
            # Final model: train on weighted data
            final_model = WeightedElasticNet(
                alpha=best_alpha, l1_ratio=best_l1,
                max_iter=10000, random_state=42
            )
            final_model.fit(X_train, y_train, sample_weight=sample_weight)
            
        else:
            # Standard (unweighted) training with possible oversampled/SMOTE data
            model_cv = ElasticNetCV(
                l1_ratio=[0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0],
                alphas=np.logspace(-6, 2, 80),
                cv=cv,
                max_iter=10000,
                random_state=42,
            )
            model_cv.fit(X_train, y_train)
            
            # CV prediction on original data for consistent evaluation
            y_pred_cv = cross_val_predict(
                ElasticNet(alpha=model_cv.alpha_, l1_ratio=model_cv.l1_ratio_,
                           max_iter=10000, random_state=42),
                X_consensus, y, cv=cv
            )
            
            best_alpha = model_cv.alpha_
            best_l1 = model_cv.l1_ratio_
            
            # Final model on augmented data
            final_model = ElasticNet(
                alpha=best_alpha,
                l1_ratio=best_l1,
                max_iter=10000,
                random_state=42,
            )
            final_model.fit(X_train, y_train)
        
        # Compute metrics on original data
        sp_corr, sp_p = spearmanr(y, y_pred_cv)
        pe_corr, pe_p = pearsonr(y, y_pred_cv)
        r2 = r2_score(y, y_pred_cv)
        
        print(f"  CV Spearman: {sp_corr:.4f} (p={sp_p:.2e})")
        print(f"  CV Pearson:  {pe_corr:.4f} (p={pe_p:.2e})")
        print(f"  CV R2:       {r2:.4f}")
        print(f"  Best alpha={best_alpha:.4e}, l1_ratio={best_l1:.3f}")
        
        # Get the actual sklearn model for prediction
        if isinstance(final_model, WeightedElasticNet):
            predict_model = final_model.model_
            n_nonzero = int(np.sum(final_model.coef_ != 0))
        else:
            predict_model = final_model
            n_nonzero = int(np.sum(final_model.coef_ != 0))
        
        self.drug_models[drug_name] = {
            'model': predict_model,
            'spearman_corr': sp_corr,
            'pearson_corr': pe_corr,
            'r2': r2,
            'n_samples': len(common_samples),
            'alpha': best_alpha,
            'l1_ratio': best_l1,
            'n_nonzero_coefs': n_nonzero,
            'imbalance_strategy': self.imbalance_strategy,
            'oversample_ratio': self.oversample_ratio if self.imbalance_strategy in [
                'oversample', 'oversample_weight', 'smote', 'smote_weight'] else None,
        }
        
        model_path = os.path.join(self.output_dir, f'{drug_name}_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.drug_models[drug_name], f)
        
        return sp_corr
    
    def evaluate_on_geo(self, geo_dir, drug_name, output_path=None):
            """
            Evaluate model on GEO test data with full compatibility.
            """
            print(f"\n--- Evaluating {drug_name} on GEO data ---")
            
            if drug_name not in self.drug_models:
                print(f"  No model trained for {drug_name}")
                return pd.DataFrame()
            
            model_info = self.drug_models[drug_name]
            model = model_info['model']
            
            results = []
            drug_geo_dir = os.path.join(geo_dir, drug_name)
            
            if not os.path.exists(drug_geo_dir):
                print(f"  No GEO data found at {drug_geo_dir}")
                return pd.DataFrame()
            
            cohort_dirs = [d for d in os.listdir(drug_geo_dir)
                        if os.path.isdir(os.path.join(drug_geo_dir, d))]
            wanted = _cohorts_for(drug_name)
            if wanted is not None:
                skipped = sorted(set(cohort_dirs) - wanted)
                cohort_dirs = [d for d in cohort_dirs if d in wanted]
                if skipped:
                    print(f"  not part of the evaluated set, skipping: "
                          f"{', '.join(skipped)}")
            
            for cohort in cohort_dirs:
                cohort_dir = os.path.join(drug_geo_dir, cohort)
                cli_path = os.path.join(cohort_dir, 'cli.inf_.csv')
                expr_path = os.path.join(cohort_dir, 'matrix_corrected.csv')
                
                if not (os.path.exists(cli_path) and os.path.exists(expr_path)):
                    continue
                
                try:
                    cli_df = pd.read_csv(cli_path, encoding='latin1')
                    if 'Sample_id' not in cli_df.columns:
                        print(f"    {cohort}: 'Sample_id' column missing.")
                        continue
                    cli_df = cli_df.set_index('Sample_id')
                    
                    expr_df_raw = pd.read_csv(expr_path, index_col=0)
                    expr_df = expr_df_raw.T 
                    
                    resp_col = None
                    for rc in ['response', 'Response', 'RESPONSE']:
                        if rc in cli_df.columns:
                            resp_col = rc
                            break
                    
                    if resp_col is None:
                        continue
                    
                    y_map = {'Response': 1, 'Non_response': 0}
                    cli_df = cli_df[cli_df[resp_col].isin(y_map.keys())]
                    
                    common_samples = list(set(cli_df.index) & set(expr_df.index))
                    if len(common_samples) < 5:
                        print(f"    {cohort}: Too few samples ({len(common_samples)})")
                        continue
                    
                    cli_df = cli_df.loc[common_samples]
                    expr_df = expr_df.loc[common_samples]
                    
                    X = np.zeros((len(common_samples), len(self.selected_genes)))
                    for i, gene in enumerate(self.selected_genes):
                        if gene in expr_df.columns:
                            X[:, i] = expr_df[gene].values
                    
                    y_true = cli_df[resp_col].map(y_map).values
                    X_consensus = self.transact_model.transform_target(X)
                    X_consensus = np.nan_to_num(X_consensus)
                    
                    y_pred = model.predict(X_consensus)
                    y_pred_for_auc = -y_pred
                    
                    if len(np.unique(y_true)) < 2:
                        continue
                    
                    auc_roc = roc_auc_score(y_true, y_pred_for_auc)
                    auc_pr = average_precision_score(y_true, y_pred_for_auc)
                    
                    results.append({
                        'drug': drug_name,
                        'cohort': cohort,
                        'n_samples': len(common_samples),
                        'auc_roc': auc_roc,
                        'auc_pr': auc_pr,
                        'imbalance_strategy': self.imbalance_strategy,
                        'oversample_ratio': self.oversample_ratio,
                    })
                    print(f"    {cohort}: Success (n={len(common_samples)}, AUC-ROC={auc_roc:.4f})")
                    
                except Exception as e:
                    print(f"    {cohort}: Error - {str(e)}")
                    continue
            
            results_df = pd.DataFrame(results)
            if output_path and len(results_df) > 0:
                results_df.to_csv(output_path, index=False)
                
            return results_df

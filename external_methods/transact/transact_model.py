"""TRANSACT: Tumor Response Assessment by Nonlinear Subspace Alignment of Cell lines and Tumors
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
    
    This is equivalent to:
    K_st - (1/n_s)*1_{n_s}*1_{n_s}^T @ K_st - K_st @ (1/n_t)*1_{n_t}*1_{n_t}^T 
    + (1/n_s*n_t)*1_{n_s}*1_{n_s}^T @ K_st @ 1_{n_t}*1_{n_t}^T
    
    Args:
        K_st: (n_source, n_target) cross-kernel matrix
        K_s: (n_source, n_source) source kernel (for centering stats only)
        K_t: (n_target, n_target) target kernel (for centering stats only)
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
    
    For projecting new source data: K_new_train is kernel(X_new, X_source_train)
    K_centered = K_new_train - mean_col(K_new_train) - mean_col(K_train) + mean(K_train)
    
    Args:
        K_new_train: (n_new, n_train) kernel between new and training data
        K_train: (n_train, n_train) training kernel matrix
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
    
    Args:
        similarity: cosine similarity of the PV pair (singular value)
        tau: interpolation coefficient in [0, 1]
    
    Returns:
        gamma_coeff: weight for source PV
        xi_coeff: weight for target PV
    """
    # theta = arccos(similarity)
    theta = np.arccos(np.clip(similarity, -1.0, 1.0))
    
    if np.abs(theta) < 1e-10:
        # Vectors are nearly identical, no interpolation needed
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
    
    Args:
        proj_s_k: source projections on k-th PV (n_source,)
        proj_t_k: target projections on k-th PV (n_target,)
        similarity_k: cosine similarity of k-th PV pair
        n_tau: number of tau values to test
    
    Returns:
        optimal_tau: value that minimizes distribution difference
        min_ks: minimum KS statistic achieved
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
    
    # Use a subsample for efficiency
    n_sub = min(500, X_source.shape[0])
    idx = np.random.RandomState(42).choice(X_source.shape[0], n_sub, replace=False)
    X_sub = X_source[idx]
    
    if X_target is not None:
        n_sub_t = min(500, X_target.shape[0])
        idx_t = np.random.RandomState(42).choice(X_target.shape[0], n_sub_t, replace=False)
        X_sub = np.vstack([X_sub, X_target[idx_t]])
    
    dists = pairwise_distances(X_sub, metric='sqeuclidean')
    # Only upper triangle (no self-distances)
    triu_idx = np.triu_indices_from(dists, k=1)
    median_dist = np.median(dists[triu_idx])
    
    if median_dist > 0:
        gamma_est = 1.0 / median_dist
    else:
        gamma_est = 5e-4  # fallback
    
    return gamma_est


class TRANSACT:
    """
    TRANSACT with proper geodesic interpolation and improved centering.
    """
    
    def __init__(self, n_components=30, gamma=5e-4, similarity_threshold=0.5,
                 n_components_auto=False, variance_threshold=0.90):
        """
        Args:
            n_components: number of kernel PCA components (or max if auto)
            gamma: Gaussian kernel bandwidth
            similarity_threshold: minimum PV similarity to retain
            n_components_auto: if True, auto-select n_components
            variance_threshold: cumulative variance threshold for auto selection
        """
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
        self.interpolation_coeffs = None  # Store (gamma, xi) pairs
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
        
        # Center kernel matrices
        self.K_s_centered = center_kernel_matrix(self.K_s)
        self.K_t_centered = center_kernel_matrix(self.K_t)
        self.K_st_centered = center_cross_kernel(self.K_st, self.K_s, self.K_t)
        
        # Step 2: Kernel PCA
        if verbose:
            print("  Step 2: Performing Kernel PCA...")
        
        max_comp = self.n_components
        self.alpha_s, self.eigenvalues_s = kernel_pca(self.K_s_centered, max_comp)
        self.alpha_t, self.eigenvalues_t = kernel_pca(self.K_t_centered, max_comp)
        
        # Auto-select components if requested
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
        
        For source domain:  score_k = Gamma_k * (K_new_centered @ rho_s_k)
        For target domain:  score_k = Xi_k * (K_new_centered @ rho_t_k)
        
        Where Gamma_k, Xi_k are the geodesic interpolation coefficients.
        """
        X = X.astype(np.float64)
        X_scaled = (X - self.X_s_mean) / self.X_s_std
        
        if domain == 'source':
            # Kernel between new data and source training data
            K_new = gaussian_kernel(X_scaled, self.X_s_scaled, gamma=self.gamma)
            # Center using source training kernel
            K_new_centered = center_test_kernel(K_new, self.K_s)
            
            # Project onto source PV loadings with geodesic weights
            consensus_scores = np.zeros((X.shape[0], self.n_consensus_features))
            for k in range(self.n_consensus_features):
                gamma_coeff = self.interpolation_coeffs[k][0]
                proj_k = K_new_centered @ self.rho_s[k, :]
                consensus_scores[:, k] = gamma_coeff * proj_k
                
        else:  # target
            # Kernel between new data and target training data
            K_new = gaussian_kernel(X_scaled, self.X_t_scaled, gamma=self.gamma)
            # Center using target training kernel
            K_new_centered = center_test_kernel(K_new, self.K_t)
            
            # Project onto target PV loadings with geodesic weights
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
    Complete pipeline with gamma tuning, improved gene selection, and diagnostics.
    """
    
    def __init__(self, output_dir='./transact_output', n_components=30, gamma=5e-4,
                 similarity_threshold=0.5, n_components_auto=False):
        self.output_dir = output_dir
        self.n_components = n_components
        self.gamma = gamma
        self.similarity_threshold = similarity_threshold
        self.n_components_auto = n_components_auto
        self.selected_genes = None
        self.transact_model = None
        self.drug_models = {}
        
        os.makedirs(output_dir, exist_ok=True)
    
    def load_and_preprocess_data(self, combined_expr_path):
        """Load and preprocess combined expression data."""
        print("\n=== Loading Data ===")
        df = pd.read_csv(combined_expr_path, index_col=0)
        print(f"  Total samples: {df.shape[0]}, Total genes: {df.shape[1]}")
        
        # Separate by source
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
        
        # Convert to numeric
        ccle_df = ccle_df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)
        tcga_df = tcga_df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)
        
        # Common genes
        common_genes = sorted(set(ccle_df.columns) & set(tcga_df.columns))
        ccle_df = ccle_df[common_genes]
        tcga_df = tcga_df[common_genes]
        
        print(f"  Common genes: {len(common_genes)}")
        
        # Diagnostics
        print(f"  CCLE expression range: [{ccle_df.values.min():.2f}, {ccle_df.values.max():.2f}]")
        print(f"  CCLE expression mean: {ccle_df.values.mean():.2f}")
        print(f"  TCGA expression range: [{tcga_df.values.min():.2f}, {tcga_df.values.max():.2f}]")
        print(f"  TCGA expression mean: {tcga_df.values.mean():.2f}")
        
        return ccle_df, tcga_df
    
    def select_genes(self, ccle_df, tcga_df, n_genes_each=1000, method='variance',
                     gene_list_path=None):
        """
        Select genes using various methods.
        
        Args:
            method: 'variance', 'mad', or 'list'
            gene_list_path: path to a file with gene names (one per line) if method='list'
        """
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
        
        # Save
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
        
        # Save
        with open(os.path.join(self.output_dir, 'transact_model.pkl'), 'wb') as f:
            pickle.dump(self.transact_model, f)
        
        # Save diagnostics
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
        """
        Tune gamma by grid search on source domain CV performance.
        
        Args:
            ccle_df: CCLE expression (selected genes, for TRANSACT fit)
            tcga_df: TCGA expression (selected genes, for TRANSACT fit)
            drug_df_dict: dict of drug_name -> drug_df
            ccle_expr_df: full CCLE expression for drug model training
            gammas: list of gamma values to try
            tune_drug: drug to use for tuning (pick one with most samples)
        """
        if gammas is None:
            # Centered around median heuristic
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
            # Also include the paper default
            if 5e-4 not in gammas:
                gammas.append(5e-4)
            gammas = sorted(set(gammas))
        
        print("\n" + "=" * 60)
        print(f"Tuning gamma on {tune_drug}")
        print(f"  Gamma candidates: {[f'{g:.2e}' for g in gammas]}")
        print("=" * 60)
        
        drug_df = drug_df_dict[tune_drug]
        
        # Prepare drug data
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
                
                # Get available genes for expression
                available_genes = [g for g in self.selected_genes if g in expr_f.columns]
                X_expr = expr_f[available_genes].values
                
                X_consensus = model.transform_source(X_expr)
                n_cf = X_consensus.shape[1]
                
                if n_cf < 2:
                    print(f"    Only {n_cf} consensus features, skipping")
                    continue
                
                # Quick CV with ElasticNet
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
        print(f"  Tuning results saved to {self.output_dir}/gamma_tuning_results.csv")
        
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
        
        # Warn if many genes missing
        missing = len(self.selected_genes) - len(available_genes)
        if missing > 0:
            print(f"  WARNING: {missing} selected genes not found in CCLE expression data")
        
        return df
    
    def train_drug_model(self, ccle_expr_df, drug_df, drug_name,
                         sample_col='ModelID', response_col='AUC',
                         n_folds=5):
        """
        Train ElasticNet drug response model using cross-validation.
        """
        print(f"\n--- Training model for {drug_name} ---")
        
        drug_df = drug_df[[sample_col, response_col]].dropna()
        
        common_samples = list(set(ccle_expr_df.index) & set(drug_df[sample_col]))
        if len(common_samples) < 20:
            print(f"  Not enough samples ({len(common_samples)}), skipping")
            return None
        
        drug_df_f = drug_df[drug_df[sample_col].isin(common_samples)].set_index(sample_col)
        # Handle duplicates by taking mean
        if drug_df_f.index.duplicated().any():
            drug_df_f = drug_df_f.groupby(level=0).mean()
            common_samples = list(set(common_samples) & set(drug_df_f.index))
        
        expr_f = ccle_expr_df.loc[common_samples]
        y = drug_df_f.loc[expr_f.index, response_col].values
        X = expr_f.values
        
        print(f"  Samples: {len(common_samples)}")
        print(f"  AUC range: [{y.min():.3f}, {y.max():.3f}], "
              f"mean: {y.mean():.3f}, std: {y.std():.3f}")
        
        # Transform to consensus feature space
        X_consensus = self.transact_model.transform_source(X)
        print(f"  Consensus features: {X_consensus.shape[1]}")
        
        # Check for NaN/Inf
        if np.any(~np.isfinite(X_consensus)):
            print(f"  WARNING: Non-finite values in consensus features, cleaning...")
            X_consensus = np.nan_to_num(X_consensus, nan=0.0, posinf=0.0, neginf=0.0)
        
        # CV with ElasticNet
        cv = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        
        model = ElasticNetCV(
            l1_ratio=[0.01, 0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 0.99, 1.0],
            alphas=np.logspace(-6, 2, 80),
            cv=cv,
            max_iter=10000,
            random_state=42,
        )
        
        model.fit(X_consensus, y)
        y_pred_cv = cross_val_predict(model, X_consensus, y, cv=cv)
        
        sp_corr, sp_p = spearmanr(y, y_pred_cv)
        pe_corr, pe_p = pearsonr(y, y_pred_cv)
        r2 = r2_score(y, y_pred_cv)
        
        print(f"  CV Spearman: {sp_corr:.4f} (p={sp_p:.2e})")
        print(f"  CV Pearson:  {pe_corr:.4f} (p={pe_p:.2e})")
        print(f"  CV R2:       {r2:.4f}")
        print(f"  Best alpha={model.alpha_:.4e}, l1_ratio={model.l1_ratio_:.3f}")
        
        # Final model on all data
        final_model = ElasticNet(
            alpha=model.alpha_,
            l1_ratio=model.l1_ratio_,
            max_iter=10000,
            random_state=42,
        )
        final_model.fit(X_consensus, y)
        
        self.drug_models[drug_name] = {
            'model': final_model,
            'spearman_corr': sp_corr,
            'pearson_corr': pe_corr,
            'r2': r2,
            'n_samples': len(common_samples),
            'alpha': model.alpha_,
            'l1_ratio': model.l1_ratio_,
            'n_nonzero_coefs': int(np.sum(final_model.coef_ != 0)),
        }
        
        model_path = os.path.join(self.output_dir, f'{drug_name}_model.pkl')
        with open(model_path, 'wb') as f:
            pickle.dump(self.drug_models[drug_name], f)
        
        return sp_corr
    
    def evaluate_on_geo(self, geo_dir, drug_name, output_path=None):
            """
            Evaluate model on GEO test data with full compatibility.
            - Expression: matrix_corrected.csv (Rows=Genes, Cols=Samples)
            - Clinical: cli.inf_.csv (ID column = 'Sample_id', Labels = 'Response'/'Non_response')
            - Metrics: AUC-ROC and AUC-PR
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
                    # 1. clinical data, keyed on Sample_id
                    cli_df = pd.read_csv(cli_path, encoding='latin1')
                    if 'Sample_id' not in cli_df.columns:
                        print(f"    {cohort}: 'Sample_id' column missing.")
                        continue
                    cli_df = cli_df.set_index('Sample_id')
                    
                    # 2. expression, transposed so rows are samples
                    expr_df_raw = pd.read_csv(expr_path, index_col=0)
                    expr_df = expr_df_raw.T 
                    
                    # 3. map the response labels (Response / Non_response)
                    resp_col = None
                    for rc in ['response', 'Response', 'RESPONSE']:
                        if rc in cli_df.columns:
                            resp_col = rc
                            break
                    
                    if resp_col is None:
                        continue
                    
                    y_map = {'Response': 1, 'Non_response': 0}
                    cli_df = cli_df[cli_df[resp_col].isin(y_map.keys())]
                    
                    # 4. join on sample ID
                    common_samples = list(set(cli_df.index) & set(expr_df.index))
                    if len(common_samples) < 5:
                        print(f"    {cohort}: Too few samples ({len(common_samples)})")
                        continue
                    
                    cli_df = cli_df.loc[common_samples]
                    expr_df = expr_df.loc[common_samples]
                    
                    # 5. build the feature matrix
                    X = np.zeros((len(common_samples), len(self.selected_genes)))
                    for i, gene in enumerate(self.selected_genes):
                        if gene in expr_df.columns:
                            X[:, i] = expr_df[gene].values
                    
                    # 6. predict and score
                    y_true = cli_df[resp_col].map(y_map).values
                    X_consensus = self.transact_model.transform_target(X)
                    X_consensus = np.nan_to_num(X_consensus)
                    
                    y_pred = model.predict(X_consensus)
                    y_pred_for_auc = -y_pred # flip, so higher means more likely to respond
                    
                    if len(np.unique(y_true)) < 2:
                        continue
                    
                    # metrics
                    auc_roc = roc_auc_score(y_true, y_pred_for_auc)
                    auc_pr = average_precision_score(y_true, y_pred_for_auc)
                    
                    results.append({
                        'drug': drug_name,
                        'cohort': cohort,
                        'n_samples': len(common_samples),
                        'auc_roc': auc_roc,
                        'auc_pr': auc_pr # included so the aggregation step does not fail
                    })
                    print(f"    {cohort}: Success (n={len(common_samples)}, AUC-ROC={auc_roc:.4f})")
                    
                except Exception as e:
                    print(f"    {cohort}: Error - {str(e)}")
                    continue
            
            results_df = pd.DataFrame(results)
            if output_path and len(results_df) > 0:
                results_df.to_csv(output_path, index=False)
                
            return results_df
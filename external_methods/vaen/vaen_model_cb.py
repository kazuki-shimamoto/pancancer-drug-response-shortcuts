#!/usr/bin/env python3
"""VAEN (Variational Autoencoder + Elastic Net) for drug response prediction,
with class-imbalance handling.
"""

import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from sklearn.linear_model import ElasticNetCV
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, roc_auc_score
# The study scores a fixed set of (drug, cohort) pairs; GEO_for_test holds more.
import os as _os_es, sys as _sys_es
_sys_es.path.insert(0, _os_es.path.dirname(_os_es.path.dirname(
    _os_es.path.abspath(__file__))))
from evaluation_set import cohorts_for as _cohorts_for  # noqa: E402

from scipy.stats import rankdata
import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp

warnings.filterwarnings('ignore')

HEME_DISEASES = [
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


def is_heme_sample(disease_name):
    """Whether an OncotreePrimaryDisease name is a hematological cancer."""
    if pd.isna(disease_name):
        return False
    return disease_name.strip() in HEME_DISEASES


def setup_gpus(prefer_gpu_1=True):
    """Configure the visible GPUs."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"Found {len(gpus)} GPU(s)")
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            if prefer_gpu_1 and len(gpus) > 1:
                print(f"Using GPU 1 (more memory available)")
                tf.config.set_visible_devices(gpus[1], 'GPU')
                return 1
            else:
                print(f"Using {len(gpus)} GPU(s)")
                return len(gpus)
        except RuntimeError as e:
            print(f"  GPU setup failed: {e}")
            return 0
    return 0


def set_seed(seed):
    np.random.seed(seed)
    tf.random.set_seed(seed)


class Sampling(layers.Layer):
    """Reparameterization trick for VAE"""
    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VAEModel(Model):
    """Custom VAE Model class"""
    def __init__(self, encoder, decoder, **kwargs):
        super().__init__(**kwargs)
        self.encoder = encoder
        self.decoder = decoder
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def call(self, inputs):
        z_mean, z_log_var, z = self.encoder(inputs)
        reconstruction = self.decoder(z)
        return reconstruction

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            reconstruction_loss = tf.reduce_mean(
                tf.reduce_sum(tf.square(data - reconstruction), axis=1)
            )
            kl_loss = -0.5 * tf.reduce_mean(
                tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1)
            )
            total_loss = reconstruction_loss + kl_loss
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }


def build_vae(input_dim, latent_dim=100, intermediate_dim=512):
    """Build VAE model"""
    encoder_inputs = keras.Input(shape=(input_dim,), name='encoder_input')
    x = layers.Dense(intermediate_dim, activation='sigmoid', name='encoder_dense1')(encoder_inputs)
    x = layers.Dense(intermediate_dim // 2, activation='sigmoid', name='encoder_dense2')(x)
    z_mean = layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = layers.Dense(latent_dim, name='z_log_var')(x)
    z = Sampling()([z_mean, z_log_var])
    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')

    latent_inputs = keras.Input(shape=(latent_dim,), name='decoder_input')
    x = layers.Dense(intermediate_dim // 2, activation='sigmoid', name='decoder_dense1')(latent_inputs)
    x = layers.Dense(intermediate_dim, activation='sigmoid', name='decoder_dense2')(x)
    decoder_outputs = layers.Dense(input_dim, activation='sigmoid', name='decoder_output')(x)
    decoder = Model(latent_inputs, decoder_outputs, name='decoder')

    vae = VAEModel(encoder, decoder, name='vae')
    return vae, encoder


def rank_transform(df):
    """Rank-based transformation"""
    ranked = df.rank(axis=1, method='average')
    n_genes = df.shape[1]
    normalized = (ranked - 1) / (n_genes - 1)
    return normalized


def select_variable_genes(expression_df, n_genes=6163):
    """Select top variable genes"""
    variances = expression_df.var(axis=0)
    top_genes = variances.nlargest(n_genes).index.tolist()
    return top_genes


def identify_heme_samples(drug_response_df, sample_col='ModelID',
                          disease_col='OncotreePrimaryDisease'):
    """ModelIDs of the hematological samples in a drug response frame."""
    if disease_col not in drug_response_df.columns:
        print(f"  Warning: '{disease_col}' column not found. No heme filtering applied.")
        return set()
    heme_mask = drug_response_df[disease_col].apply(is_heme_sample)
    heme_ids = set(drug_response_df.loc[heme_mask, sample_col].tolist())
    return heme_ids


def get_heme_responder_stats(drug_response_df, heme_ids, sample_col='ModelID',
                             response_col='AUC'):
    """Report responder statistics within the hematological samples.
    A low AUC means sensitive, a high one resistant;
    run_vaen.py has already negated it, so after that
    a high value means responder.

    Split at the median.
    """
    df = drug_response_df[drug_response_df[sample_col].isin(heme_ids)].copy()
    if len(df) == 0:
        return None
    median_val = df[response_col].median()
    n_respond = (df[response_col] >= median_val).sum()
    n_non_respond = (df[response_col] < median_val).sum()
    print(f"    Heme samples: {len(df)}")
    print(f"    Responders (>= median): {n_respond}")
    print(f"    Non-responders (< median): {n_non_respond}")
    print(f"    Median {response_col}: {median_val:.4f}")
    return {
        'n_heme': len(df),
        'n_respond': int(n_respond),
        'n_non_respond': int(n_non_respond),
        'median': float(median_val),
    }


def oversample_heme_non_responders(drug_response_df, heme_ids,
                                    target_non_respond_ratio=0.5,
                                    sample_col='ModelID',
                                    response_col='AUC',
                                    random_state=42):
    """Duplicate hematological non-responders until they make up
    target_non_respond_ratio of the hematological samples.
    Everything else is left alone.

    Non-responder means below the median of response_col.
    """
    rng = np.random.RandomState(random_state)
    df = drug_response_df.copy()

    heme_mask = df[sample_col].isin(heme_ids)
    heme_df = df[heme_mask].copy()
    non_heme_df = df[~heme_mask].copy()

    if len(heme_df) == 0:
        return df

    median_val = heme_df[response_col].median()
    non_resp_mask = heme_df[response_col] < median_val
    heme_non_resp = heme_df[non_resp_mask]
    heme_resp = heme_df[~non_resp_mask]

    n_resp = len(heme_resp)
    n_non_resp = len(heme_non_resp)

    if n_non_resp == 0:
        print("    Warning: No non-responder heme samples found. Skipping oversample.")
        return df

    # target: non-responders at target_non_respond_ratio of the hematological samples
    # n_non_resp_new / (n_resp + n_non_resp_new) = target_ratio
    # => n_non_resp_new = target_ratio * n_resp / (1 - target_ratio)
    n_non_resp_target = int(np.ceil(
        target_non_respond_ratio * n_resp / (1.0 - target_non_respond_ratio)
    ))

    if n_non_resp_target <= n_non_resp:
        print(f"    Non-responders already >= target ratio ({n_non_resp}/{n_resp + n_non_resp}). No oversampling needed.")
        return df

    n_to_add = n_non_resp_target - n_non_resp
    # sample with replacement
    add_indices = rng.choice(heme_non_resp.index, size=n_to_add, replace=True)
    added_rows = heme_non_resp.loc[add_indices].copy()

    # suffix the ModelID to keep it unique
    added_rows[sample_col] = [
        f"{mid}_dup{i}" for i, mid in enumerate(added_rows[sample_col])
    ]

    result = pd.concat([non_heme_df, heme_resp, heme_non_resp, added_rows],
                       ignore_index=True)

    actual_ratio = (n_non_resp + n_to_add) / (n_resp + n_non_resp + n_to_add)
    print(f"    Oversampled heme non-responders: {n_non_resp} -> {n_non_resp + n_to_add}")
    print(f"    Heme non-responder ratio: {actual_ratio:.2%}")
    print(f"    Total samples: {len(drug_response_df)} -> {len(result)}")
    return result


def compute_class_weights_for_heme(drug_response_df, heme_ids,
                                    sample_col='ModelID',
                                    response_col='AUC'):
    """Inverse-frequency weights within the hematological samples.

    Non-hematological samples weigh 1.0; hematological responders
    n_heme / (2 * n_respond); hematological non-responders
    n_heme / (2 * n_non_respond).

    Returns: dict mapping sample_id -> weight
    """
    df = drug_response_df.copy()
    weights = {}

    heme_mask = df[sample_col].isin(heme_ids)
    heme_df = df[heme_mask]

    if len(heme_df) == 0:
        for sid in df[sample_col]:
            weights[sid] = 1.0
        return weights

    median_val = heme_df[response_col].median()

    for _, row in df.iterrows():
        sid = row[sample_col]
        if sid not in heme_ids:
            weights[sid] = 1.0
        else:
            n_heme = len(heme_df)
            resp_mask = heme_df[response_col] >= median_val
            n_respond = resp_mask.sum()
            n_non_respond = n_heme - n_respond
            if n_non_respond == 0 or n_respond == 0:
                weights[sid] = 1.0
            elif row[response_col] >= median_val:
                # responders
                weights[sid] = n_heme / (2.0 * n_respond)
            else:
                # non-responders
                weights[sid] = n_heme / (2.0 * n_non_respond)
    return weights


def apply_smote_to_heme(latent_vectors, response_values, heme_flags,
                        target_non_respond_ratio=0.5,
                        k_neighbors=5, random_state=42):
    """Synthesise hematological non-responders in latent space with SMOTE.

    Args:
        latent_vectors: (n_samples, latent_dim) ndarray
        response_values: (n_samples,) ndarray
        heme_flags: (n_samples,) bool array marking hematological samples
        target_non_respond_ratio: target share of non-responders among them
        k_neighbors: neighbours used by SMOTE
        random_state: seed

    Returns:
        Returns new_latent, new_response, new_weights.
    """
    rng = np.random.RandomState(random_state)

    heme_idx = np.where(heme_flags)[0]
    non_heme_idx = np.where(~heme_flags)[0]

    if len(heme_idx) == 0:
        return latent_vectors, response_values, np.ones(len(response_values))

    heme_responses = response_values[heme_idx]
    median_val = np.median(heme_responses)

    heme_non_resp_idx = heme_idx[heme_responses < median_val]
    heme_resp_idx = heme_idx[heme_responses >= median_val]

    n_resp = len(heme_resp_idx)
    n_non_resp = len(heme_non_resp_idx)

    if n_non_resp == 0 or n_non_resp < 2:
        print("    Warning: Too few non-responder heme samples for SMOTE. Skipping.")
        return latent_vectors, response_values, np.ones(len(response_values))

    # how many to add
    n_non_resp_target = int(np.ceil(
        target_non_respond_ratio * n_resp / (1.0 - target_non_respond_ratio)
    ))
    n_to_generate = max(0, n_non_resp_target - n_non_resp)

    if n_to_generate == 0:
        return latent_vectors, response_values, np.ones(len(response_values))

    # SMOTE, interpolating between k nearest neighbours
    non_resp_latent = latent_vectors[heme_non_resp_idx]
    non_resp_response = response_values[heme_non_resp_idx]

    actual_k = min(k_neighbors, len(non_resp_latent) - 1)
    if actual_k < 1:
        actual_k = 1

    # distance matrix
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=actual_k + 1, metric='euclidean')
    nn.fit(non_resp_latent)
    distances, indices = nn.kneighbors(non_resp_latent)

    synthetic_latent = []
    synthetic_response = []

    for _ in range(n_to_generate):
        # pick a non-responder at random
        i = rng.randint(0, len(non_resp_latent))
        # and one of its k neighbours (index 0 is itself)
        nn_idx = rng.randint(1, actual_k + 1)
        j = indices[i, nn_idx]

        # interpolate
        lam = rng.uniform(0, 1)
        new_latent = non_resp_latent[i] + lam * (non_resp_latent[j] - non_resp_latent[i])
        new_resp = non_resp_response[i] + lam * (non_resp_response[j] - non_resp_response[i])
        synthetic_latent.append(new_latent)
        synthetic_response.append(new_resp)

    synthetic_latent = np.array(synthetic_latent)
    synthetic_response = np.array(synthetic_response)

    # concatenate
    new_latent = np.vstack([latent_vectors, synthetic_latent])
    new_response = np.concatenate([response_values, synthetic_response])
    new_weights = np.ones(len(new_response))

    print(f"    SMOTE generated {n_to_generate} synthetic non-responder samples")
    print(f"    Total samples: {len(response_values)} -> {len(new_response)}")

    return new_latent, new_response, new_weights


def evaluate_vae_for_drug(args):
    """Score one VAE for a drug; used by the parallel map."""
    vae_idx, latent, response, n_folds = args
    assert len(latent) == len(response)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    r2_scores = []
    for train_idx, test_idx in kf.split(latent):
        X_train, X_test = latent[train_idx], latent[test_idx]
        y_train, y_test = response[train_idx], response[test_idx]
        en = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000, n_jobs=1)
        en.fit(X_train, y_train)
        y_pred = en.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        r2_scores.append(r2)
    return vae_idx, np.mean(r2_scores)


def evaluate_vae_for_drug_weighted(args):
    """Score one VAE, with sample weights.

    ElasticNetCV takes no sample_weight, so the fit resamples in proportion to
    the weights; the cross-validated evaluation still uses every sample.
    """
    vae_idx, latent, response, sample_weights, n_folds = args
    assert len(latent) == len(response) == len(sample_weights)
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
    r2_scores = []
    for train_idx, test_idx in kf.split(latent):
        X_train, X_test = latent[train_idx], latent[test_idx]
        y_train, y_test = response[train_idx], response[test_idx]
        w_train = sample_weights[train_idx]

        # resample in proportion to the weights
        rng = np.random.RandomState(42 + vae_idx)
        w_normalized = w_train / w_train.sum()
        resample_idx = rng.choice(len(X_train), size=len(X_train),
                                  replace=True, p=w_normalized)
        X_train_rs = X_train[resample_idx]
        y_train_rs = y_train[resample_idx]

        en = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000, n_jobs=1)
        en.fit(X_train_rs, y_train_rs)
        y_pred = en.predict(X_test)
        r2 = r2_score(y_test, y_pred)
        r2_scores.append(r2)
    return vae_idx, np.mean(r2_scores)


class VAENPipelineFast:
    def __init__(self, n_vae_models=100, latent_dim=100, n_genes=None,
                 intermediate_dim=512, output_dir='./vaen_output',
                 approach='baseline', oversample_ratio=0.5,
                 prediction='best'):
        """
        Args:
            approach: 'baseline' | 'exclude' | 'oversample' | 'weight' |
                      'combined' | 'smote'
            oversample_ratio: used by oversample / combined / smote --
                              target non-responder share (0.3, 0.4, 0.5)
            prediction: how the hundred VAEs become one prediction.
                'best'          as published -- keep the individual with the
                                best held-out R^2 and discard the other 99.
                'rank_ensemble' fit the regression on every individual and
                                average their within-cohort rank orders. The
                                individuals span up to 0.9 AUROC on one cohort,
                                so which one 'best' keeps moves the result more
                                than the training-set strategies do; averaging
                                them removes that step. Not the published
                                procedure.
        """
        if prediction not in ('best', 'rank_ensemble'):
            raise ValueError(f"unknown prediction mode: {prediction}")
        self.n_vae_models = n_vae_models
        self.latent_dim = latent_dim
        self.n_genes = n_genes
        self.intermediate_dim = intermediate_dim
        self.output_dir = output_dir
        self.approach = approach
        self.oversample_ratio = oversample_ratio
        self.prediction = prediction

        self.selected_genes = None
        self.encoders = []
        self.encoder_weights = []
        self.drug_models = {}
        self.input_dim = None

        os.makedirs(output_dir, exist_ok=True)
        self.n_gpus = setup_gpus()
        print(f"Using {self.n_gpus} GPU(s)")
        print(f"Approach: {self.approach}")
        print(f"Prediction: {self.prediction}")
        if self.approach in ('oversample', 'combined', 'smote', 'smote_weight'):
            print(f"Oversample ratio: {self.oversample_ratio}")

    def load_and_preprocess_expression(self, expression_path,
                                        exclude_heme=False,
                                        drug_response_df=None,
                                        sample_col='ModelID',
                                        disease_col='OncotreePrimaryDisease'):
        """Load and preprocess the expression data.

        With exclude_heme=True, hematological samples are dropped using
        drug_response_df's OncotreePrimaryDisease column.
        """
        print(f"Loading expression data from {expression_path}...")
        df = pd.read_csv(expression_path, index_col=0)

        meta_cols = ['source', 'Source', 'sample', 'Sample', 'ModelID',
                     'cell_line', 'cancer_type', 'tissue', 'Tissue',
                     'lineage', 'Lineage']
        cols_to_remove = [col for col in df.columns if col in meta_cols]
        if cols_to_remove:
            df = df.drop(columns=cols_to_remove)

        df = df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)

        # drop hematological samples
        if exclude_heme and drug_response_df is not None:
            heme_ids = identify_heme_samples(drug_response_df, sample_col, disease_col)
            if heme_ids:
                before = len(df)
                df = df[~df.index.isin(heme_ids)]
                print(f"  Excluded {before - len(df)} heme samples from expression data "
                      f"({before} -> {len(df)})")

        if self.selected_genes is None:
            print(f"  Using all available genes (n={df.shape[1]})")
            self.selected_genes = df.columns.tolist()
            self.n_genes = len(self.selected_genes)

        available_genes = [g for g in self.selected_genes if g in df.columns]
        df_filtered = df[available_genes]

        missing_genes = [g for g in self.selected_genes if g not in df.columns]
        if missing_genes:
            for g in missing_genes:
                df_filtered[g] = 0
            df_filtered = df_filtered[self.selected_genes]

        print("  Applying rank-based transformation...")
        df_transformed = rank_transform(df_filtered)
        self.input_dim = df_transformed.shape[1]

        return df_transformed

    def train_vae_models(self, expression_df, epochs=100, batch_size=32,
                         learning_rate=0.0005, verbose=0):
        """Train VAE models"""
        X = expression_df.values.astype('float32')
        print(f"\nTraining {self.n_vae_models} VAE models...")
        print(f"  Input dimension: {self.input_dim}")
        print(f"  Latent dimension: {self.latent_dim}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        print(f"  Training samples: {X.shape[0]}")

        import gc
        for i in range(self.n_vae_models):
            try:
                keras.backend.clear_session()
            except:
                pass
            gc.collect()
            try:
                tf.keras.backend.clear_session()
            except:
                pass

            set_seed(i)
            try:
                vae, encoder = build_vae(
                    input_dim=self.input_dim,
                    latent_dim=self.latent_dim,
                    intermediate_dim=self.intermediate_dim
                )
                vae.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate))
                vae.fit(X, epochs=epochs, batch_size=batch_size, verbose=verbose)
                self.encoder_weights.append(encoder.get_weights())
                del vae
                del encoder
            except Exception as e:
                print(f"  Error training VAE {i}: {e}")
                self.encoder_weights.append(None)
            gc.collect()
            if (i + 1) % 10 == 0:
                print(f"  Trained {i + 1}/{self.n_vae_models} VAE models")

        valid_weights = [(idx, w) for idx, w in enumerate(self.encoder_weights) if w is not None]
        if len(valid_weights) < self.n_vae_models:
            print(f"  Warning: Only {len(valid_weights)}/{self.n_vae_models} VAE models trained successfully")
        print("  VAE training complete!")

    def _build_encoder_from_weights(self, weights):
        """Rebuild an encoder from saved weights."""
        encoder_inputs = keras.Input(shape=(self.input_dim,))
        x = layers.Dense(self.intermediate_dim, activation='sigmoid')(encoder_inputs)
        x = layers.Dense(self.intermediate_dim // 2, activation='sigmoid')(x)
        z_mean = layers.Dense(self.latent_dim)(x)
        z_log_var = layers.Dense(self.latent_dim)(x)
        z = Sampling()([z_mean, z_log_var])
        encoder = Model(encoder_inputs, [z_mean, z_log_var, z])
        encoder.set_weights(weights)
        return encoder

    def get_latent_vectors(self, expression_df, vae_idx):
        """Get latent vectors from a specific VAE"""
        X = expression_df.values.astype('float32')
        encoder = self._build_encoder_from_weights(self.encoder_weights[vae_idx])
        z_mean, _, _ = encoder.predict(X, verbose=0)
        return z_mean

    def get_all_latent_vectors(self, expression_df):
        """Precompute latent vectors for every VAE."""
        print("  Pre-computing latent vectors for all VAE models...")
        import gc
        X = expression_df.values.astype('float32')
        all_latents = []
        for i, weights in enumerate(self.encoder_weights):
            if weights is None:
                all_latents.append(np.zeros((X.shape[0], self.latent_dim)))
                continue
            keras.backend.clear_session()
            gc.collect()
            try:
                encoder = self._build_encoder_from_weights(weights)
                z_mean, _, _ = encoder.predict(X, verbose=0, batch_size=64)
                all_latents.append(z_mean)
                del encoder
                keras.backend.clear_session()
                gc.collect()
                if (i + 1) % 10 == 0:
                    print(f"    Processed {i + 1}/{len(self.encoder_weights)} VAE models")
            except Exception as e:
                print(f"    Warning: VAE {i} failed: {e}")
                all_latents.append(np.zeros((X.shape[0], self.latent_dim)))
        print(f"  Computed latent vectors for {len(all_latents)} VAE models")
        return all_latents

    def train_drug_model(self, expression_df, drug_response_df, drug_name,
                         sample_col='ModelID', response_col='AUC',
                         disease_col='OncotreePrimaryDisease',
                         n_folds=10, n_jobs=-1):
        """Train the Elastic Net, applying whichever strategy is selected."""
        print(f"\nTraining model for {drug_name} (approach={self.approach})...")

        # --- identify the hematological samples ---
        heme_ids = identify_heme_samples(drug_response_df, sample_col, disease_col)
        if heme_ids:
            print(f"  Identified {len(heme_ids)} heme samples")
            stats = get_heme_responder_stats(drug_response_df, heme_ids,
                                              sample_col, response_col)
        else:
            print(f"  No heme samples identified (column missing or no matches)")

        # --- exclude: drop them during fine-tuning too ---
        working_drug_df = drug_response_df.copy()
        if self.approach == 'exclude':
            if heme_ids:
                before = len(working_drug_df)
                working_drug_df = working_drug_df[
                    ~working_drug_df[sample_col].isin(heme_ids)
                ].copy()
                print(f"  [exclude] Removed {before - len(working_drug_df)} heme samples "
                      f"from drug response data")

        # --- oversample: duplicate hematological non-responders ---
        if self.approach == 'oversample':
            if heme_ids:
                working_drug_df = oversample_heme_non_responders(
                    working_drug_df, heme_ids,
                    target_non_respond_ratio=self.oversample_ratio,
                    sample_col=sample_col, response_col=response_col
                )

        # --- combined: duplication plus weighting ---
        if self.approach == 'combined':
            if heme_ids:
                working_drug_df = oversample_heme_non_responders(
                    working_drug_df, heme_ids,
                    target_non_respond_ratio=self.oversample_ratio,
                    sample_col=sample_col, response_col=response_col
                )
                # refresh heme_ids so the duplicates are included
                heme_ids_updated = set()
                for sid in working_drug_df[sample_col]:
                    base_id = sid.split('_dup')[0] if '_dup' in str(sid) else sid
                    if base_id in heme_ids:
                        heme_ids_updated.add(sid)
                heme_ids = heme_ids_updated

        # --- shared samples ---
        drug_response_clean = working_drug_df[[sample_col, response_col]].dropna()

        if expression_df.index.duplicated().any():
            expression_df = expression_df[~expression_df.index.duplicated(keep='first')]

        expr_samples = set(expression_df.index.tolist())
        drug_samples = set(drug_response_clean[sample_col].tolist())

        # duplicates carry a _dupN suffix
        # strip it to look up the expression
        sample_to_base = {}
        for sid in drug_samples:
            base_id = str(sid).split('_dup')[0] if '_dup' in str(sid) else sid
            sample_to_base[sid] = base_id

        # keep only samples whose base ID is in the expression data
        common_samples = sorted([
            sid for sid in drug_samples
            if sample_to_base[sid] in expr_samples
        ])

        print(f"  Common samples: {len(common_samples)}")
        if len(common_samples) < 20:
            print(f"  Warning: Too few samples ({len(common_samples)}), skipping...")
            return None

        # align the expression, duplicates looked up by their base ID
        base_ids_ordered = [sample_to_base[sid] for sid in common_samples]
        expr_matched = expression_df.loc[base_ids_ordered].copy()
        expr_matched.index = common_samples  # index by the actual IDs

        # align the drug response data
        drug_matched = drug_response_clean.copy()
        drug_matched = drug_matched.set_index(sample_col)
        if drug_matched.index.duplicated().any():
            drug_matched = drug_matched[~drug_matched.index.duplicated(keep='first')]
        drug_matched = drug_matched.loc[common_samples]
        response_matched = drug_matched[response_col].values.astype(np.float64)

        print(f"  Expression samples: {len(expr_matched)}")
        print(f"  Response samples: {len(response_matched)}")

        if len(expr_matched) != len(response_matched):
            print(f"  Critical error: Sample count mismatch!")
            return None
        if len(expr_matched) < 20:
            print(f"  Warning: Too few samples ({len(expr_matched)}), skipping...")
            return None

        # --- weights, for weight / combined / smote_weight ---
        sample_weights = None
        if self.approach in ('weight', 'combined', 'smote_weight'):
            if heme_ids:
                weight_dict = compute_class_weights_for_heme(
                    working_drug_df[working_drug_df[sample_col].isin(common_samples)],
                    heme_ids, sample_col, response_col
                )
                sample_weights = np.array([
                    weight_dict.get(sid, 1.0) for sid in common_samples
                ])
                print(f"  [weight] Weight range: {sample_weights.min():.3f} - {sample_weights.max():.3f}")
                print(f"  [weight] Mean weight (heme): {np.mean([sample_weights[i] for i, sid in enumerate(common_samples) if sid in heme_ids]):.3f}")
                print(f"  [weight] Mean weight (non-heme): {np.mean([sample_weights[i] for i, sid in enumerate(common_samples) if sid not in heme_ids]):.3f}")

        # hematological flags, for SMOTE
        heme_flags = np.array([sid in heme_ids for sid in common_samples]) if heme_ids else np.zeros(len(common_samples), dtype=bool)

        # reset the index
        expr_matched = expr_matched.reset_index(drop=True)

        n_samples = len(expr_matched)
        print(f"  Processing {n_samples} matched samples")

        # --- latent vectors for every VAE ---
        all_latents = self.get_all_latent_vectors(expr_matched)

        if len(all_latents[0]) != len(response_matched):
            print(f"  Critical error: Latent length mismatch")
            return None

        # --- score the VAEs ---
        print(f"  Evaluating {self.n_vae_models} VAE models...")
        if n_jobs == -1:
            n_jobs = min(mp.cpu_count(), 16)

        use_weighted_eval = (self.approach in ('weight', 'combined')
                             and sample_weights is not None)

        if self.approach in ('smote', 'smote_weight'):
            # SMOTE variants: apply SMOTE to each VAE's latents, then score
            use_smote_weight = (self.approach == 'smote_weight'
                                and sample_weights is not None)
            results = []
            for vae_idx in range(self.n_vae_models):
                lat_aug, resp_aug, _ = apply_smote_to_heme(
                    all_latents[vae_idx], response_matched, heme_flags,
                    target_non_respond_ratio=self.oversample_ratio,
                    random_state=42 + vae_idx
                )
                if use_smote_weight:
                    # weights for the synthesised samples
                    # they all derive from non-responders, so take that weight
                    n_original = len(response_matched)
                    n_synthetic = len(resp_aug) - n_original
                    # keep the original weights; give the synthesised ones
                    # the hematological non-responder weight
                    heme_non_resp_weight = max(
                        sample_weights[i]
                        for i in range(n_original)
                        if heme_flags[i] and response_matched[i] < np.median(response_matched[heme_flags])
                    ) if np.any(heme_flags) else 1.0
                    aug_weights = np.concatenate([
                        sample_weights,
                        np.full(n_synthetic, heme_non_resp_weight)
                    ])
                    _, r2 = evaluate_vae_for_drug_weighted(
                        (vae_idx, lat_aug, resp_aug, aug_weights, n_folds)
                    )
                else:
                    _, r2 = evaluate_vae_for_drug(
                        (vae_idx, lat_aug, resp_aug, n_folds)
                    )
                results.append((vae_idx, r2))
                if (vae_idx + 1) % 20 == 0:
                    print(f"    Evaluated {vae_idx + 1}/{self.n_vae_models} VAEs "
                          f"({'SMOTE+weight' if use_smote_weight else 'SMOTE'})")
        elif use_weighted_eval:
            args_list = [
                (vae_idx, all_latents[vae_idx], response_matched,
                 sample_weights, n_folds)
                for vae_idx in range(self.n_vae_models)
            ]
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                results = list(executor.map(evaluate_vae_for_drug_weighted, args_list))
        else:
            args_list = [
                (vae_idx, all_latents[vae_idx], response_matched, n_folds)
                for vae_idx in range(self.n_vae_models)
            ]
            with ThreadPoolExecutor(max_workers=n_jobs) as executor:
                results = list(executor.map(evaluate_vae_for_drug, args_list))

        # report
        valid_results = [(idx, r2) for idx, r2 in results if r2 > -0.5]
        print(f"  VAE performance statistics:")
        print(f"    Valid models (R² > -0.5): {len(valid_results)}/{len(results)}")
        print(f"    Top 5 R²: {sorted([r2 for _, r2 in results], reverse=True)[:5]}")
        print(f"    Mean R²: {np.mean([r2 for _, r2 in results]):.4f}")
        print(f"    Median R²: {np.median([r2 for _, r2 in results]):.4f}")

        if not valid_results:
            print(f"  Warning: All VAE models have very poor performance")

        best_vae_idx, best_r2 = max(results, key=lambda x: x[1])

        # --- final model on the best VAE ---
        if self.approach in ('smote', 'smote_weight'):
            # the final fit uses SMOTE-augmented data as well
            best_latent_aug, best_resp_aug, _ = apply_smote_to_heme(
                all_latents[best_vae_idx], response_matched, heme_flags,
                target_non_respond_ratio=self.oversample_ratio,
                random_state=42 + best_vae_idx
            )
            if self.approach == 'smote_weight' and sample_weights is not None:
                # weight the synthesised samples too when resampling
                n_original = len(response_matched)
                n_synthetic = len(best_resp_aug) - n_original
                heme_non_resp_weight = max(
                    sample_weights[i]
                    for i in range(n_original)
                    if heme_flags[i] and response_matched[i] < np.median(response_matched[heme_flags])
                ) if np.any(heme_flags) else 1.0
                aug_weights = np.concatenate([
                    sample_weights,
                    np.full(n_synthetic, heme_non_resp_weight)
                ])
                rng = np.random.RandomState(42)
                w_normalized = aug_weights / aug_weights.sum()
                resample_idx = rng.choice(len(best_latent_aug),
                                          size=len(best_latent_aug),
                                          replace=True, p=w_normalized)
                en = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000)
                en.fit(best_latent_aug[resample_idx], best_resp_aug[resample_idx])
            else:
                en = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000)
                en.fit(best_latent_aug, best_resp_aug)
            train_pred = en.predict(all_latents[best_vae_idx])
            train_r2 = r2_score(response_matched, train_pred)
        elif use_weighted_eval:
            best_latent = all_latents[best_vae_idx]
            rng = np.random.RandomState(42)
            w_normalized = sample_weights / sample_weights.sum()
            resample_idx = rng.choice(len(best_latent), size=len(best_latent),
                                      replace=True, p=w_normalized)
            en = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000)
            en.fit(best_latent[resample_idx], response_matched[resample_idx])
            train_pred = en.predict(best_latent)
            train_r2 = r2_score(response_matched, train_pred)
        else:
            best_latent = all_latents[best_vae_idx]
            en = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000)
            en.fit(best_latent, response_matched)
            train_pred = en.predict(best_latent)
            train_r2 = r2_score(response_matched, train_pred)

        self.drug_models[drug_name] = {
            'vae_idx': best_vae_idx,
            'elastic_net': en,
            'holdout_r2': best_r2,
            'train_r2': train_r2,
            'approach': self.approach,
            'oversample_ratio': self.oversample_ratio,
            'prediction': self.prediction,
        }

        # --- rank_ensemble: keep a regression for every individual ---
        # 'best' has now fitted one; this fits the other 99 under the same rule,
        # so the only difference between the two modes is how many survive.
        if self.prediction == 'rank_ensemble':
            if self.approach in ('smote', 'smote_weight'):
                raise NotImplementedError(
                    "rank_ensemble is not implemented for the SMOTE arms; "
                    "they are not among the conditions this study reports")
            weights_for_fit = sample_weights if use_weighted_eval else None
            print(f"  Fitting the regression on all {self.n_vae_models} individuals...")
            self.drug_models[drug_name]['elastic_nets'] = [
                self._fit_regression(all_latents[idx], response_matched,
                                     weights_for_fit)
                for idx in range(self.n_vae_models)
            ]

        print(f"  Best VAE model: {best_vae_idx}")
        print(f"  Hold-out R²: {best_r2:.4f}")
        print(f"  Training R²: {train_r2:.4f}")
        return best_r2

    def _fit_regression(self, latent, response, sample_weights):
        """The Elastic Net this pipeline fits on one individual's latent space.

        The weighting arms fit on a weight-proportional resample rather than
        passing sample weights, which is what the published code does.
        """
        model = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000)
        if sample_weights is None:
            model.fit(latent, response)
            return model
        rng = np.random.RandomState(42)
        w_normalized = sample_weights / sample_weights.sum()
        resample_idx = rng.choice(len(latent), size=len(latent),
                                  replace=True, p=w_normalized)
        model.fit(latent[resample_idx], response[resample_idx])
        return model

    def predict(self, expression_df, drug_name):
        """Predict drug response.

        Under 'rank_ensemble' the returned score is a mean rank over the
        samples passed in, not a response on the AUC scale. It orders the
        samples, which is what AUROC reads, but it is not comparable between
        calls and must be computed on a whole cohort at once.
        """
        if drug_name not in self.drug_models:
            raise ValueError(f"No model trained for {drug_name}")
        model_info = self.drug_models[drug_name]

        if model_info.get('prediction', 'best') == 'rank_ensemble':
            regressions = model_info['elastic_nets']
            all_latents = self.get_all_latent_vectors(expression_df)
            ranked = np.vstack([
                rankdata(regression.predict(all_latents[idx]))
                for idx, regression in enumerate(regressions)
                if regression is not None
            ])
            return ranked.mean(axis=0)

        latent = self.get_latent_vectors(expression_df, model_info['vae_idx'])
        predictions = model_info['elastic_net'].predict(latent)
        return predictions

    def save_models(self, prefix='vaen'):
        """Save models"""
        print(f"\nSaving models to {self.output_dir}...")
        weights_path = os.path.join(self.output_dir, f'{prefix}_encoder_weights.pkl')
        with open(weights_path, 'wb') as f:
            pickle.dump(self.encoder_weights, f)
        for drug_name, model_info in self.drug_models.items():
            drug_path = os.path.join(self.output_dir, f'{prefix}_drug_{drug_name}.pkl')
            with open(drug_path, 'wb') as f:
                pickle.dump(model_info, f)
        metadata = {
            'selected_genes': self.selected_genes,
            'n_vae_models': self.n_vae_models,
            'latent_dim': self.latent_dim,
            'n_genes': self.n_genes,
            'input_dim': self.input_dim,
            'intermediate_dim': self.intermediate_dim,
            'approach': self.approach,
            'oversample_ratio': self.oversample_ratio,
            'prediction': self.prediction,
        }
        with open(os.path.join(self.output_dir, f'{prefix}_metadata.pkl'), 'wb') as f:
            pickle.dump(metadata, f)
        print("  Models saved!")

    def load_models(self, prefix='vaen'):
        """Load models"""
        print(f"\nLoading models from {self.output_dir}...")
        with open(os.path.join(self.output_dir, f'{prefix}_metadata.pkl'), 'rb') as f:
            metadata = pickle.load(f)
        self.selected_genes = metadata['selected_genes']
        self.n_vae_models = metadata['n_vae_models']
        self.latent_dim = metadata['latent_dim']
        self.n_genes = metadata['n_genes']
        self.input_dim = metadata['input_dim']
        self.intermediate_dim = metadata['intermediate_dim']
        self.approach = metadata.get('approach', 'baseline')
        self.oversample_ratio = metadata.get('oversample_ratio', 0.5)
        self.prediction = metadata.get('prediction', 'best')

        weights_path = os.path.join(self.output_dir, f'{prefix}_encoder_weights.pkl')
        with open(weights_path, 'rb') as f:
            self.encoder_weights = pickle.load(f)
        self.drug_models = {}
        for fname in os.listdir(self.output_dir):
            if fname.startswith(f'{prefix}_drug_') and fname.endswith('.pkl'):
                drug_name = fname.replace(f'{prefix}_drug_', '').replace('.pkl', '')
                with open(os.path.join(self.output_dir, fname), 'rb') as f:
                    self.drug_models[drug_name] = pickle.load(f)
        print(f"  Loaded {len(self.encoder_weights)} encoder weights")
        print(f"  Loaded {len(self.drug_models)} drug models")


def evaluate_on_geo_data(pipeline, geo_base_dir, drug_name, output_path=None):
    """Evaluate on GEO test data"""
    results = []
    if not os.path.exists(geo_base_dir):
        print(f"  GEO directory not found: {geo_base_dir}")
        return pd.DataFrame()

    cohort_dirs = [d for d in os.listdir(geo_base_dir)
                   if os.path.isdir(os.path.join(geo_base_dir, d))]
    wanted = _cohorts_for(drug_name)
    if wanted is not None:
        skipped = sorted(set(cohort_dirs) - wanted)
        cohort_dirs = [d for d in cohort_dirs if d in wanted]
        if skipped:
            print(f"  not part of the evaluated set, skipping: "
                  f"{', '.join(skipped)}")
    print(f"\nEvaluating {drug_name} on {len(cohort_dirs)} cohorts...")

    for cohort in cohort_dirs:
        cohort_path = os.path.join(geo_base_dir, cohort)
        expr_path = None
        cli_path = None
        for fname in os.listdir(cohort_path):
            if fname.startswith('matrix_corrected') and fname.endswith('.csv'):
                expr_path = os.path.join(cohort_path, fname)
            if fname.startswith('cli.inf_') and fname.endswith('.csv'):
                cli_path = os.path.join(cohort_path, fname)

        if expr_path is None or cli_path is None:
            continue

        try:
            expr_df = pd.read_csv(expr_path, index_col=0)
            if expr_df.shape[0] > expr_df.shape[1]:
                expr_df = expr_df.T

            available_genes = [g for g in pipeline.selected_genes if g in expr_df.columns]
            if len(available_genes) < 100:
                continue

            expr_filtered = expr_df[available_genes].copy()
            missing_genes = [g for g in pipeline.selected_genes if g not in expr_df.columns]
            for g in missing_genes:
                expr_filtered[g] = 0
            expr_filtered = expr_filtered[pipeline.selected_genes]
            expr_transformed = rank_transform(expr_filtered)

            cli_df = pd.read_csv(cli_path)
            common_samples = expr_transformed.index.intersection(cli_df['Sample_id'])
            if len(common_samples) < 5:
                continue

            expr_matched = expr_transformed.loc[common_samples]
            cli_matched = cli_df.set_index('Sample_id').loc[common_samples]

            predictions = pipeline.predict(expr_matched, drug_name)
            true_labels = (cli_matched['Response'] == 'Response').astype(int).values

            if len(np.unique(true_labels)) == 2:
                auc_roc = roc_auc_score(true_labels, predictions)
            else:
                auc_roc = np.nan

            results.append({
                'cohort': cohort,
                'n_samples': len(common_samples),
                'n_responders': true_labels.sum(),
                'n_non_responders': len(true_labels) - true_labels.sum(),
                'auc_roc': auc_roc
            })
            print(f"  {cohort}: n={len(common_samples)}, AUC-ROC={auc_roc:.4f}")

        except Exception as e:
            print(f"  Error processing {cohort}: {str(e)}")
            continue

    results_df = pd.DataFrame(results)
    if output_path and len(results_df) > 0:
        results_df.to_csv(output_path, index=False)
    return results_df


if __name__ == "__main__":
    print("VAEN Pipeline (Class Imbalance Version)")
    print("Use run_vaen.py for training and evaluation")

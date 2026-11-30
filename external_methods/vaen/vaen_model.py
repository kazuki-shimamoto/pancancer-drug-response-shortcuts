#!/usr/bin/env python3
"""
VAEN (Variational Autoencoder + Elastic Net) for Drug Response Prediction
Faster variant: multi-GPU, parallel evaluation

Based on: Jia et al., Nature Communications (2021)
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

import os
import pickle
import warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp

warnings.filterwarnings('ignore')

# GPU setup
def setup_gpus(prefer_gpu_1=True):
    """Configure the visible GPUs."""
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        print(f"Found {len(gpus)} GPU(s)")
        try:
            for gpu in gpus:
                # allocate memory as needed
                tf.config.experimental.set_memory_growth(gpu, True)
            
            # prefer GPU 1, which usually has more free memory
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
    # Encoder
    encoder_inputs = keras.Input(shape=(input_dim,), name='encoder_input')
    x = layers.Dense(intermediate_dim, activation='sigmoid', name='encoder_dense1')(encoder_inputs)
    x = layers.Dense(intermediate_dim // 2, activation='sigmoid', name='encoder_dense2')(x)
    
    z_mean = layers.Dense(latent_dim, name='z_mean')(x)
    z_log_var = layers.Dense(latent_dim, name='z_log_var')(x)
    z = Sampling()([z_mean, z_log_var])
    
    encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')
    
    # Decoder
    latent_inputs = keras.Input(shape=(latent_dim,), name='decoder_input')
    x = layers.Dense(intermediate_dim // 2, activation='sigmoid', name='decoder_dense1')(latent_inputs)
    x = layers.Dense(intermediate_dim, activation='sigmoid', name='decoder_dense2')(x)
    decoder_outputs = layers.Dense(input_dim, activation='sigmoid', name='decoder_output')(x)
    
    decoder = Model(latent_inputs, decoder_outputs, name='decoder')
    
    vae = VAEModel(encoder, decoder, name='vae')
    
    return vae, encoder


def build_vae_on_gpu(args):
    """Build and train one VAE on a given GPU."""
    gpu_id, seed, X, input_dim, latent_dim, intermediate_dim, epochs, batch_size, learning_rate = args
    
    # pin this process to one GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_id)
    
    # reconfigure TensorFlow
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    if gpus:
        tf.config.experimental.set_memory_growth(gpus[0], True)
    
    set_seed(seed)
    
    vae, encoder = build_vae(input_dim, latent_dim, intermediate_dim)
    vae.compile(optimizer=keras.optimizers.Adam(learning_rate=learning_rate))
    
    vae.fit(X, epochs=epochs, batch_size=batch_size, verbose=0)
    
    # return the encoder weights
    return encoder.get_weights()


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


def evaluate_vae_for_drug(args):
    """Score one VAE for a drug; used by the parallel map."""
    vae_idx, latent, response, n_folds = args
    
    # latent and response must be the same length
    assert len(latent) == len(response), f"Latent and response length mismatch: {len(latent)} vs {len(response)}"
    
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

class VAENPipelineFast:
    def __init__(self, n_vae_models=100, latent_dim=100, n_genes=None,
                 intermediate_dim=512, output_dir='./vaen_output'):
        self.n_vae_models = n_vae_models
        self.latent_dim = latent_dim
        self.n_genes = n_genes  # set at runtime
        self.intermediate_dim = intermediate_dim
        self.output_dir = output_dir
        
        self.selected_genes = None
        self.encoders = []
        self.encoder_weights = []  # keep only the weights, to save memory
        self.drug_models = {}
        self.input_dim = None
        
        os.makedirs(output_dir, exist_ok=True)
        
        # how many GPUs are visible
        self.n_gpus = setup_gpus()
        print(f"Using {self.n_gpus} GPU(s)")
    
    def load_and_preprocess_expression(self, expression_path):
        """Load and preprocess the expression data."""
        print(f"Loading expression data from {expression_path}...")
        # first column is the index
        df = pd.read_csv(expression_path, index_col=0)
        
        # drop known metadata columns, including source
        meta_cols = ['source', 'Source', 'sample', 'Sample', 'ModelID', 'cell_line', 
                    'cancer_type', 'tissue', 'Tissue', 'lineage', 'Lineage']
        cols_to_remove = [col for col in df.columns if col in meta_cols]
        if cols_to_remove:
            df = df.drop(columns=cols_to_remove)
        
        # coerce to numeric and drop empty columns
        df = df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)
        
        # on the first call, register every gene
        if self.selected_genes is None:
            print(f"  Using all available genes (n={df.shape[1]})")
            self.selected_genes = df.columns.tolist()
            self.n_genes = len(self.selected_genes)
        
        available_genes = [g for g in self.selected_genes if g in df.columns]
        df_filtered = df[available_genes]
        
        # fill missing genes with zero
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
        """Train the VAEs: one GPU, small batches, for stability."""
        X = expression_df.values.astype('float32')
        
        print(f"\nTraining {self.n_vae_models} VAE models...")
        print(f"  Input dimension: {self.input_dim}")
        print(f"  Latent dimension: {self.latent_dim}")
        print(f"  Epochs: {epochs}")
        print(f"  Batch size: {batch_size}")
        
        # a single GPU, for stability
        import gc
        
        for i in range(self.n_vae_models):
            # clear memory
            try:
                keras.backend.clear_session()
            except:
                pass
            
            gc.collect()
            
            # try to release GPU memory too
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
                
                # keep the weights only
                self.encoder_weights.append(encoder.get_weights())
                
                # delete the model explicitly
                del vae
                del encoder
                
            except Exception as e:
                print(f"  Error training VAE {i}: {e}")
                # on failure, append a placeholder and carry on
                self.encoder_weights.append(None)
            
            gc.collect()
            
            if (i + 1) % 10 == 0:
                print(f"  Trained {i + 1}/{self.n_vae_models} VAE models")
        
        # drop the placeholders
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
        """Precompute latent vectors for every VAE, a few at a time."""
        print("  Pre-computing latent vectors for all VAE models...")
        import tensorflow as tf
        import gc
        
        X = expression_df.values.astype('float32')
        all_latents = []
        
        for i, weights in enumerate(self.encoder_weights):
            if weights is None:
                # zero vector where the VAE failed
                all_latents.append(np.zeros((X.shape[0], self.latent_dim)))
                continue
            
            # clear memory
            keras.backend.clear_session()
            gc.collect()
            
            try:
                encoder = self._build_encoder_from_weights(weights)
                # smaller batches use less memory
                z_mean, _, _ = encoder.predict(X, verbose=0, batch_size=64)
                all_latents.append(z_mean)
                
                # delete the encoder explicitly
                del encoder
                keras.backend.clear_session()
                gc.collect()
                
                if (i + 1) % 10 == 0:
                    print(f"    Processed {i + 1}/{len(self.encoder_weights)} VAE models")
                    
            except Exception as e:
                print(f"    Warning: VAE {i} failed during latent computation: {e}")
                all_latents.append(np.zeros((X.shape[0], self.latent_dim)))
        
        print(f"  Computed latent vectors for {len(all_latents)} VAE models")
        return all_latents
    
    def train_drug_model(self, expression_df, drug_response_df, drug_name,
                        sample_col='ModelID', response_col='AUC', n_folds=10,
                        n_jobs=-1):
        """Train Elastic Net model with parallel VAE evaluation"""
        print(f"\nTraining model for {drug_name}...")
        
        # drop missing drug responses
        drug_response_clean = drug_response_df[[sample_col, response_col]].dropna()
        
        # check the expression index for duplicates
        if expression_df.index.duplicated().any():
            print(f"  Warning: Duplicate indices found in expression data, removing duplicates...")
            expression_df = expression_df[~expression_df.index.duplicated(keep='first')]
        
        # shared samples, via set operations so duplicates cannot survive
        expr_samples = set(expression_df.index.tolist())
        drug_samples = set(drug_response_clean[sample_col].tolist())
        common_samples = sorted(list(expr_samples & drug_samples))
        
        print(f"  Common samples: {len(common_samples)}")
        
        if len(common_samples) < 20:
            print(f"  Warning: Too few samples ({len(common_samples)}), skipping...")
            return None
        
        # align on the shared samples
        expr_matched = expression_df.loc[common_samples].copy()
        
        # keep only the shared samples, in order
        drug_matched = drug_response_clean[drug_response_clean[sample_col].isin(common_samples)].copy()
        
        # index by sample_col and reorder to match common_samples
        drug_matched = drug_matched.set_index(sample_col)
        
        # duplicate check
        if drug_matched.index.duplicated().any():
            print(f"  Warning: Duplicate indices in drug data, keeping first occurrence...")
            drug_matched = drug_matched[~drug_matched.index.duplicated(keep='first')]
        
        # reorder to the shared-sample order
        drug_matched = drug_matched.loc[common_samples]
        
        # the response vector
        response_matched = drug_matched[response_col].values.astype(np.float64)
        
        # length check
        print(f"  Expression samples: {len(expr_matched)}")
        print(f"  Response samples: {len(response_matched)}")
        
        # report a length mismatch
        if len(expr_matched) != len(response_matched):
            print(f"  Critical error: Sample count mismatch!")
            print(f"  Expression index has duplicates: {expr_matched.index.duplicated().any()}")
            print(f"  Response index has duplicates: {drug_matched.index.duplicated().any()}")
            print(f"  Expression index (first 10): {expr_matched.index[:10].tolist()}")
            print(f"  Response index (first 10): {drug_matched.index[:10].tolist()}")
            return None
        
        if len(expr_matched) < 20:
            print(f"  Warning: Too few samples ({len(expr_matched)}), skipping...")
            return None
        
        # reset the index
        expr_matched = expr_matched.reset_index(drop=True)
        
        # sample count
        n_samples = len(expr_matched)
        print(f"  Processing {n_samples} matched samples")
        
        # precompute latent vectors for every VAE
        all_latents = self.get_all_latent_vectors(expr_matched)
        
        # latent and response must agree in length
        if len(all_latents[0]) != len(response_matched):
            print(f"  Critical error: Latent length {len(all_latents[0])} != response length {len(response_matched)}")
            return None
        
        # score the VAEs in parallel
        print(f"  Evaluating {self.n_vae_models} VAE models in parallel...")
        
        if n_jobs == -1:
            n_jobs = min(mp.cpu_count(), 16)  # at most 16 workers
        
        args_list = [
            (vae_idx, all_latents[vae_idx], response_matched, n_folds)
            for vae_idx in range(self.n_vae_models)
        ]
        
        # thread pool
        with ThreadPoolExecutor(max_workers=n_jobs) as executor:
            results = list(executor.map(evaluate_vae_for_drug, args_list))
        
        # check the results
        valid_results = [(idx, r2) for idx, r2 in results if r2 > -0.5]
        print(f"  VAE performance statistics:")
        print(f"    Valid models (R² > -0.5): {len(valid_results)}/{len(results)}")
        print(f"    Top 5 R² scores: {sorted([r2 for _, r2 in results], reverse=True)[:5]}")
        print(f"    Bottom 5 R² scores: {sorted([r2 for _, r2 in results], reverse=False)[:5]}")
        print(f"    Mean R²: {np.mean([r2 for _, r2 in results]):.4f}")
        print(f"    Median R²: {np.median([r2 for _, r2 in results]):.4f}")

        if not valid_results:
            print(f"  Warning: All VAE models have very poor performance")
        
        # pick the best VAE
        best_vae_idx, best_r2 = max(results, key=lambda x: x[1])
        
        # train the final model on the best VAE
        best_latent = all_latents[best_vae_idx]
        en = ElasticNetCV(l1_ratio=0.5, cv=5, random_state=42, max_iter=10000)
        en.fit(best_latent, response_matched)

        # performance on the training data
        train_pred = en.predict(best_latent)
        train_r2 = r2_score(response_matched, train_pred)
        print(f"  Training R²: {train_r2:.4f}")

        self.drug_models[drug_name] = {
            'vae_idx': best_vae_idx,
            'elastic_net': en,
            'holdout_r2': best_r2,
            'train_r2': train_r2
        }

        print(f"  Best VAE model: {best_vae_idx}")
        print(f"  Hold-out R²: {best_r2:.4f}")
        print(f"  Training R²: {train_r2:.4f}")
        
        return best_r2
    
    def predict(self, expression_df, drug_name):
        """Predict drug response"""
        if drug_name not in self.drug_models:
            raise ValueError(f"No model trained for {drug_name}")
        
        model_info = self.drug_models[drug_name]
        latent = self.get_latent_vectors(expression_df, model_info['vae_idx'])
        predictions = model_info['elastic_net'].predict(latent)
        
        return predictions
    
    def save_models(self, prefix='vaen'):
        """Save models"""
        print(f"\nSaving models to {self.output_dir}...")
        
        # Encoder weights
        weights_path = os.path.join(self.output_dir, f'{prefix}_encoder_weights.pkl')
        with open(weights_path, 'wb') as f:
            pickle.dump(self.encoder_weights, f)
        
        # Drug models
        for drug_name, model_info in self.drug_models.items():
            drug_path = os.path.join(self.output_dir, f'{prefix}_drug_{drug_name}.pkl')
            with open(drug_path, 'wb') as f:
                pickle.dump(model_info, f)
        
        # Metadata
        metadata = {
            'selected_genes': self.selected_genes,
            'n_vae_models': self.n_vae_models,
            'latent_dim': self.latent_dim,
            'n_genes': self.n_genes,
            'input_dim': self.input_dim,
            'intermediate_dim': self.intermediate_dim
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
    print("VAEN Pipeline (Fast Version)")
    print("Use run_vaen_fast.py for training and evaluation")
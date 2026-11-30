#!/usr/bin/env python3
"""
VAEN training: all genes, trained against -AUC
"""

import argparse
import os
import sys
import subprocess
import pickle
import numpy as np
import pandas as pd
import gc

# how many VAEs per batch
VAES_PER_BATCH = 20
TOTAL_VAES = 100

# Paths resolve inside the repository, so a checkout is self-contained;
# data/external_methods/ is populated by the user (README, Data). This block is
# the only change from the original working copy.
import os as _os
_DATA = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
    "data", "external_methods")

DATA_PATHS = {
    # The gene-filtered matrix combat.py writes, not combined_expression.csv:
    # CCLE and TCGA restricted to the 6,132 symbols the cohorts share.
    'reference_expression': _os.path.join(_DATA, 'unified_expr', 'combined_expression_common_genes_with_geo.csv'),
    'ccle_expression': _os.path.join(_DATA, 'unified_expr', 'ccle_expression_common_genes_with_geo.csv'),
    'gdsc_drug_dir': _os.path.join(_DATA, 'gdsc_union'),
    'geo_test_dir': _os.path.join(_DATA, 'GEO_for_test')
}

# Pooled per drug by scripts/build_gdsc_union.py, not one GDSC drug ID; the
# per-ID names are kept beside them for reference.
LEGACY_DRUG_FILES = {
    '5-Fluorouracil': '1073_5-Fluorouracil.csv',
    'Cisplatin': '1005_Cisplatin.csv',
    'Sorafenib': '30_Sorafenib.csv',
}
DRUG_FILES = {drug: f'{drug}.csv' for drug in LEGACY_DRUG_FILES}


def train_vae_batch(batch_id, epochs, output_dir, use_cpu=False):
    """Train one batch of VAEs, using every gene."""
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers, Model
    
    if use_cpu:
        tf.config.set_visible_devices([], 'GPU')
    else:
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                if len(gpus) > 1:
                    tf.config.set_visible_devices(gpus[1], 'GPU')
            except RuntimeError as e:
                print(f"  GPU setup error: {e}")

    # VAE definition
    class Sampling(layers.Layer):
        def call(self, inputs):
            z_mean, z_log_var = inputs
            batch = tf.shape(z_mean)[0]
            dim = tf.shape(z_mean)[1]
            epsilon = tf.keras.backend.random_normal(shape=(batch, dim))
            return z_mean + tf.exp(0.5 * z_log_var) * epsilon
    
    class VAEModel(Model):
        def __init__(self, encoder, decoder, **kwargs):
            super().__init__(**kwargs)
            self.encoder = encoder
            self.decoder = decoder
            self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        @property
        def metrics(self): return [self.total_loss_tracker]
        def call(self, inputs):
            z_mean, z_log_var, z = self.encoder(inputs)
            return self.decoder(z)
        def train_step(self, data):
            with tf.GradientTape() as tape:
                z_mean, z_log_var, z = self.encoder(data)
                reconstruction = self.decoder(z)
                reconstruction_loss = tf.reduce_mean(tf.reduce_sum(tf.square(data - reconstruction), axis=1))
                kl_loss = -0.5 * tf.reduce_mean(tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1))
                total_loss = reconstruction_loss + kl_loss
            grads = tape.gradient(total_loss, self.trainable_weights)
            self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
            self.total_loss_tracker.update_state(total_loss)
            return {"loss": self.total_loss_tracker.result()}

    def build_vae(input_dim, latent_dim=100, intermediate_dim=512):
        encoder_inputs = keras.Input(shape=(input_dim,))
        x = layers.Dense(intermediate_dim, activation='sigmoid')(encoder_inputs)
        x = layers.Dense(intermediate_dim // 2, activation='sigmoid')(x)
        z_mean = layers.Dense(latent_dim)(x)
        z_log_var = layers.Dense(latent_dim)(x)
        z = Sampling()([z_mean, z_log_var])
        encoder = Model(encoder_inputs, [z_mean, z_log_var, z], name='encoder')
        latent_inputs = keras.Input(shape=(latent_dim,))
        x = layers.Dense(intermediate_dim // 2, activation='sigmoid')(latent_inputs)
        x = layers.Dense(intermediate_dim, activation='sigmoid')(x)
        decoder_outputs = layers.Dense(input_dim, activation='sigmoid')(x)
        decoder = Model(latent_inputs, decoder_outputs, name='decoder')
        return VAEModel(encoder, decoder), encoder

    def rank_transform(df):
        ranked = df.rank(axis=1, method='average')
        return (ranked - 1) / (df.shape[1] - 1)

    # load the data
    print(f"\nBatch {batch_id}: Loading data...")
    # first column is the sample name
    df = pd.read_csv(DATA_PATHS['reference_expression'], index_col=0)
    
    # drop the source column and other metadata
    meta_cols = ['source', 'Source', 'sample', 'Source']
    df = df.drop(columns=[c for c in meta_cols if c in df.columns])
    
    # keep numeric columns only
    df = df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)
    
    # no gene selection: every gene is used
    genes_path = os.path.join(output_dir, 'selected_genes.txt')
    if os.path.exists(genes_path):
        with open(genes_path, 'r') as f:
            selected_genes = [line.strip() for line in f]
    else:
        selected_genes = df.columns.tolist()
        with open(genes_path, 'w') as f:
            for gene in selected_genes:
                f.write(f"{gene}\n")
    
    df_filtered = df[selected_genes]
    df_transformed = rank_transform(df_filtered)
    X = df_transformed.values.astype('float32')
    input_dim = X.shape[1]
    
    start_idx = batch_id * VAES_PER_BATCH
    end_idx = min(start_idx + VAES_PER_BATCH, TOTAL_VAES)
    
    encoder_weights = []
    for i in range(start_idx, end_idx):
        keras.backend.clear_session()
        gc.collect()
        np.random.seed(i)
        tf.random.set_seed(i)
        try:
            vae, encoder = build_vae(input_dim, latent_dim=100, intermediate_dim=512)
            vae.compile(optimizer=keras.optimizers.Adam(learning_rate=0.0005))
            vae.fit(X, epochs=epochs, batch_size=32, verbose=0)
            encoder_weights.append((i, [w.copy() for w in encoder.get_weights()]))
            print(f"  VAE {i} trained")
        except Exception as e:
            print(f"  VAE {i} failed: {e}")
            encoder_weights.append((i, None))
    
    batch_path = os.path.join(output_dir, f'vae_batch_{batch_id}.pkl')
    with open(batch_path, 'wb') as f:
        pickle.dump({'batch_id': batch_id, 'encoder_weights': encoder_weights, 
                     'input_dim': input_dim, 'selected_genes': selected_genes}, f)
    return batch_path


def merge_batches(output_dir, epochs):
    """Merge every batch and train the drug models against -AUC."""
    from vaen_model import VAENPipelineFast, evaluate_on_geo_data, setup_gpus
    setup_gpus(prefer_gpu_1=True)
    
    n_batches = (TOTAL_VAES + VAES_PER_BATCH - 1) // VAES_PER_BATCH
    all_weights = [None] * TOTAL_VAES
    input_dim, selected_genes = None, None
    
    for batch_id in range(n_batches):
        batch_path = os.path.join(output_dir, f'vae_batch_{batch_id}.pkl')
        if not os.path.exists(batch_path): continue
        with open(batch_path, 'rb') as f:
            batch_data = pickle.load(f)
        if input_dim is None:
            input_dim = batch_data['input_dim']
            selected_genes = batch_data['selected_genes']
        for idx, weights in batch_data['encoder_weights']:
            all_weights[idx] = weights

    pipeline = VAENPipelineFast(n_vae_models=TOTAL_VAES, latent_dim=100, 
                                 n_genes=len(selected_genes), output_dir=output_dir)
    pipeline.encoder_weights = all_weights
    pipeline.selected_genes = selected_genes
    pipeline.input_dim = input_dim
    
    ccle_expr = pipeline.load_and_preprocess_expression(DATA_PATHS['ccle_expression'])
    
    drug_results = []
    for drug_name, drug_file in DRUG_FILES.items():
        drug_path = os.path.join(DATA_PATHS['gdsc_drug_dir'], drug_file)
        if not os.path.exists(drug_path): continue
        
        drug_df = pd.read_csv(drug_path)
        
        # train on -AUC, so higher means more sensitive
        if 'AUC' in drug_df.columns:
            drug_df['AUC_original'] = drug_df['AUC']
            drug_df['AUC'] = -drug_df['AUC']
            print(f"  {drug_name}: Inverted AUC for training (mean original={drug_df['AUC_original'].mean():.4f})")
        
        r2 = pipeline.train_drug_model(ccle_expr, drug_df, drug_name, 
                                       sample_col='ModelID', response_col='AUC', n_folds=10)
        if r2 is not None:
            drug_results.append({'drug': drug_name, 'holdout_r2': r2, 
                                 'vae_idx': pipeline.drug_models[drug_name]['vae_idx']})
    
    pd.DataFrame(drug_results).to_csv(os.path.join(output_dir, 'drug_training_results.csv'), index=False)
    pipeline.save_models(prefix='vaen')
    
    # evaluate on GEO
    all_eval_results = []
    for drug_name in DRUG_FILES.keys():
        if drug_name not in pipeline.drug_models: continue
        geo_drug_dir = os.path.join(DATA_PATHS['geo_test_dir'], drug_name)
        if not os.path.exists(geo_drug_dir): continue
        eval_results = evaluate_on_geo_data(pipeline, geo_drug_dir, drug_name,
                                           output_path=os.path.join(output_dir, f'eval_results_{drug_name}.csv'))
        if len(eval_results) > 0:
            eval_results['drug'] = drug_name
            all_eval_results.append(eval_results)
    
    if all_eval_results:
        combined = pd.concat(all_eval_results, ignore_index=True)
        combined.to_csv(os.path.join(output_dir, 'all_eval_results.csv'), index=False)
        print("\nFinal Evaluation Summary (AUC-ROC):")
        print(combined.groupby('drug').agg({'auc_roc': ['mean', 'count']}).round(4))

def main():
    parser = argparse.ArgumentParser(description='VAEN Training with Dynamic Output Directory')
    parser.add_argument('--epochs', type=int, default=100, 
                        help='Number of epochs for VAE training (default: 100)')
    parser.add_argument('--batch-id', type=int, default=None,
                        help='Train specific batch only (0-4)')
    parser.add_argument('--merge-only', action='store_true',
                        help='Merge existing batches without training')
    parser.add_argument('--use-cpu', action='store_true',
                        help='Force CPU-only mode')
    
    args = parser.parse_args()
    
    # the epoch count goes into the directory name
    output_dir = f'./vaen_output_epochs{args.epochs}'
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"Output directory set to: {output_dir}")
    
    if args.merge_only:
        # merge the existing batch files
        merge_batches(output_dir, args.epochs)
        return
    
    if args.batch_id is not None:
        # train one batch only
        train_vae_batch(args.batch_id, args.epochs, output_dir, use_cpu=args.use_cpu)
    else:
        # run every batch in turn, each in its own process
        n_batches = (TOTAL_VAES + VAES_PER_BATCH - 1) // VAES_PER_BATCH
        
        for batch_id in range(n_batches):
            print(f"\n--- Running batch {batch_id} with {args.epochs} epochs ---")
            cmd = [
                sys.executable, __file__,
                '--epochs', str(args.epochs),
                '--batch-id', str(batch_id)
            ]
            if args.use_cpu:
                cmd.append('--use-cpu')
            subprocess.run(cmd)
        
        # once training is done, merge and build the drug models
        merge_batches(output_dir, args.epochs)

if __name__ == "__main__":
    main()

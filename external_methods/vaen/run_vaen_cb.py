#!/usr/bin/env python3
"""

`--approach` selects the strategy and `--prediction` how the 100
autoencoders become one prediction. With more than one GPU visible the code
pins itself to gpus[1]; set `CUDA_VISIBLE_DEVICES` to choose another.
"""

import argparse
import os
import sys
import subprocess
import pickle
import numpy as np
import pandas as pd
import gc

# VAEs per batch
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

# GDSC splits a drug's screens across several drug IDs, and the per-drug tables
# under Cell-Line/gdsc_by_drug are split the same way. For Sorafenib and
# Paclitaxel the single ID the runners used to name covered only ~395 cell lines
# because each was re-screened under a new ID in GDSC2; pooling the IDs gives
# ~967, and smaller gains for the drugs that were already on a full ID. Of the
# seven drugs named at the time only the three below remain. CODE-AE never
# had this problem -- it matches the GDSC masters on drug *name*. The pooled
# tables (scripts/build_gdsc_union.py, same rule: average within a release,
# GDSC2 wins on a shared line) put the three methods on the same footing.
# The study evaluates three drugs, the ones the eight patient cohorts cover.
LEGACY_DRUG_FILES = {
    '5-Fluorouracil': '1073_5-Fluorouracil.csv',
    'Cisplatin': '1005_Cisplatin.csv',
    'Sorafenib': '30_Sorafenib.csv',
}
DRUG_FILES = {drug: f'{drug}.csv' for drug in LEGACY_DRUG_FILES}

VALID_APPROACHES = ['baseline', 'exclude', 'oversample', 'weight', 'combined', 'smote', 'smote_weight']

# settings for running every strategy
ALL_APPROACH_CONFIGS = [
    {'approach': 'baseline', 'oversample_ratio': None},
    {'approach': 'exclude',  'oversample_ratio': None},
    {'approach': 'oversample', 'oversample_ratio': 0.3},
    {'approach': 'oversample', 'oversample_ratio': 0.4},
    {'approach': 'oversample', 'oversample_ratio': 0.5},
    {'approach': 'weight',   'oversample_ratio': None},
    {'approach': 'combined', 'oversample_ratio': 0.3},
    {'approach': 'combined', 'oversample_ratio': 0.4},
    {'approach': 'combined', 'oversample_ratio': 0.5},
    {'approach': 'smote',    'oversample_ratio': 0.3},
    {'approach': 'smote',    'oversample_ratio': 0.4},
    {'approach': 'smote',    'oversample_ratio': 0.5},
    {'approach': 'smote_weight', 'oversample_ratio': 0.3},
    {'approach': 'smote_weight', 'oversample_ratio': 0.4},
    {'approach': 'smote_weight', 'oversample_ratio': 0.5},
]


def get_output_dir(epochs, approach, oversample_ratio=None,
                   pretrain_on='combined'):
    """Output directory name for a strategy and its parameters.

    A cell-lines-only run writes somewhere of its own: it is a different model
    from the same strategy trained on the merged matrix, and the two must not
    land on top of each other.
    """
    base = f'./vaen_output_epochs{epochs}_{approach}'
    if approach in ('oversample', 'combined', 'smote', 'smote_weight') and oversample_ratio is not None:
        ratio_str = str(int(oversample_ratio * 100))
        base += f'_r{ratio_str}'
    if pretrain_on == 'celllines':
        base += '_cellonly'
    return base


def train_vae_batch(batch_id, epochs, output_dir, approach='baseline',
                    pretrain_on='combined',
                    use_cpu=False):
    """Train one batch of VAEs, using every gene.

    With approach='exclude', hematological cell lines are dropped from
    pre-training as well.
    """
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
    print(f"\nBatch {batch_id}: Loading data (approach={approach})...")
    df = pd.read_csv(DATA_PATHS['reference_expression'], index_col=0)

    # [study] The published VAEN builds its VAE from cell lines alone -- "1100
    # cell lines from 19 cell lineages, which were used to build the VAE
    # models" -- and only imputes TCGA afterwards. This tree's default keeps
    # the merged matrix, where cell lines are 14% of 12,289 samples.
    source_col = next((c for c in ('source', 'Source') if c in df.columns), None)
    if pretrain_on == 'celllines':
        if source_col is None:
            raise SystemExit("--pretrain-on celllines needs a 'source' column")
        before = len(df)
        df = df[~df[source_col].astype(str).str.upper().str.contains('TCGA')]
        print(f"  [celllines] pre-training on {len(df)} cell lines "
              f"({before} -> {len(df)}; TCGA dropped)")

    meta_cols = ['source', 'Source', 'sample', 'Source']
    df = df.drop(columns=[c for c in meta_cols if c in df.columns])
    df = df.apply(pd.to_numeric, errors='coerce').dropna(axis=1)

    # --- approach='exclude': drop hematological samples from pre-training ---
    if approach == 'exclude':
        from vaen_model_cb import HEME_DISEASES, is_heme_sample
        # assumes combined_expression is indexed by ModelID
        # collect every sample carrying an OncotreePrimaryDisease column
        all_heme_ids = set()
        for drug_name, drug_file in DRUG_FILES.items():
            drug_path = os.path.join(DATA_PATHS['gdsc_drug_dir'], drug_file)
            if os.path.exists(drug_path):
                try:
                    ddf = pd.read_csv(drug_path)
                    if 'OncotreePrimaryDisease' in ddf.columns and 'ModelID' in ddf.columns:
                        heme_mask = ddf['OncotreePrimaryDisease'].apply(is_heme_sample)
                        all_heme_ids.update(ddf.loc[heme_mask, 'ModelID'].tolist())
                except Exception:
                    pass

        if all_heme_ids:
            before = len(df)
            df = df[~df.index.isin(all_heme_ids)]
            print(f"  [exclude] Removed {before - len(df)} heme samples from pretraining data "
                  f"({before} -> {len(df)})")
        else:
            print(f"  [exclude] No heme samples found in drug files, pretraining data unchanged")

    # gene selection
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

    print(f"  Training data shape: {X.shape}")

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


def merge_batches(output_dir, epochs, approach='baseline', oversample_ratio=0.5,
                  prediction='best'):
    """Merge the batches and train the drug models against -AUC."""
    from vaen_model_cb import VAENPipelineFast, evaluate_on_geo_data, setup_gpus
    from vaen_model_cb import identify_heme_samples
    setup_gpus(prefer_gpu_1=True)

    n_batches = (TOTAL_VAES + VAES_PER_BATCH - 1) // VAES_PER_BATCH
    all_weights = [None] * TOTAL_VAES
    input_dim, selected_genes = None, None

    for batch_id in range(n_batches):
        batch_path = os.path.join(output_dir, f'vae_batch_{batch_id}.pkl')
        if not os.path.exists(batch_path):
            continue
        with open(batch_path, 'rb') as f:
            batch_data = pickle.load(f)
        if input_dim is None:
            input_dim = batch_data['input_dim']
            selected_genes = batch_data['selected_genes']
        for idx, weights in batch_data['encoder_weights']:
            all_weights[idx] = weights

    pipeline = VAENPipelineFast(
        n_vae_models=TOTAL_VAES, latent_dim=100,
        n_genes=len(selected_genes), output_dir=output_dir,
        approach=approach, oversample_ratio=oversample_ratio,
        prediction=prediction
    )
    pipeline.encoder_weights = all_weights
    pipeline.selected_genes = selected_genes
    pipeline.input_dim = input_dim

    # --- load expression ---
    # Under 'exclude' the expression is normally read in full, since
    # train_drug_model excludes during fine-tuning. But pre-training has already
    # excluded, so dropping here too keeps the latent computation consistent.
    if approach == 'exclude':
        # collect heme IDs across all drugs
        all_heme_ids = set()
        for drug_name, drug_file in DRUG_FILES.items():
            drug_path = os.path.join(DATA_PATHS['gdsc_drug_dir'], drug_file)
            if os.path.exists(drug_path):
                try:
                    ddf = pd.read_csv(drug_path)
                    heme_ids = identify_heme_samples(ddf)
                    all_heme_ids.update(heme_ids)
                except Exception:
                    pass

        # pass the drug frame so exclusion can run
        # a placeholder frame
        dummy_drug_df = pd.DataFrame({
            'ModelID': list(all_heme_ids),
            'OncotreePrimaryDisease': ['dummy'] * len(all_heme_ids)
        })
        ccle_expr = pipeline.load_and_preprocess_expression(
            DATA_PATHS['ccle_expression'],
            exclude_heme=True,
            drug_response_df=None  # excluded by index directly
        )
        # exclude manually
        if all_heme_ids:
            before = len(ccle_expr)
            ccle_expr = ccle_expr[~ccle_expr.index.isin(all_heme_ids)]
            print(f"  [exclude] Removed {before - len(ccle_expr)} heme samples from CCLE expression")
    else:
        ccle_expr = pipeline.load_and_preprocess_expression(DATA_PATHS['ccle_expression'])

    # --- train the drug models ---
    drug_results = []
    for drug_name, drug_file in DRUG_FILES.items():
        drug_path = os.path.join(DATA_PATHS['gdsc_drug_dir'], drug_file)
        if not os.path.exists(drug_path):
            continue

        drug_df = pd.read_csv(drug_path)

        # negate AUC, so higher means more sensitive
        if 'AUC' in drug_df.columns:
            drug_df['AUC_original'] = drug_df['AUC']
            drug_df['AUC'] = -drug_df['AUC']
            print(f"  {drug_name}: Inverted AUC for training "
                  f"(mean original={drug_df['AUC_original'].mean():.4f})")

        r2 = pipeline.train_drug_model(
            ccle_expr, drug_df, drug_name,
            sample_col='ModelID', response_col='AUC',
            disease_col='OncotreePrimaryDisease',
            n_folds=10
        )
        if r2 is not None:
            drug_results.append({
                'drug': drug_name,
                'holdout_r2': r2,
                'vae_idx': pipeline.drug_models[drug_name]['vae_idx'],
                'approach': approach,
                'oversample_ratio': oversample_ratio if approach in ('oversample', 'combined', 'smote') else None,
                'prediction': prediction
            })

    pd.DataFrame(drug_results).to_csv(
        os.path.join(output_dir, 'drug_training_results.csv'), index=False
    )
    pipeline.save_models(prefix='vaen')

    # --- evaluate on GEO ---
    all_eval_results = []
    for drug_name in DRUG_FILES.keys():
        if drug_name not in pipeline.drug_models:
            continue
        geo_drug_dir = os.path.join(DATA_PATHS['geo_test_dir'], drug_name)
        if not os.path.exists(geo_drug_dir):
            continue
        eval_results = evaluate_on_geo_data(
            pipeline, geo_drug_dir, drug_name,
            output_path=os.path.join(output_dir, f'eval_results_{drug_name}.csv')
        )
        if len(eval_results) > 0:
            eval_results['drug'] = drug_name
            eval_results['approach'] = approach
            all_eval_results.append(eval_results)

    if all_eval_results:
        combined = pd.concat(all_eval_results, ignore_index=True)
        combined.to_csv(os.path.join(output_dir, 'all_eval_results.csv'), index=False)
        print(f"\nFinal Evaluation Summary (AUC-ROC) [{approach}]:")
        print(combined.groupby('drug').agg({'auc_roc': ['mean', 'count']}).round(4))


def run_single_approach(args, approach, oversample_ratio=None):
    """Run one strategy."""
    if oversample_ratio is None:
        oversample_ratio = args.oversample_ratio

    output_dir = get_output_dir(args.epochs, approach, oversample_ratio,
                                getattr(args, 'pretrain_on', 'combined'))
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"Running approach: {approach}")
    if approach in ('oversample', 'combined', 'smote'):
        print(f"Oversample ratio: {oversample_ratio}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*60}")

    if args.merge_only:
        merge_batches(output_dir, args.epochs, approach, oversample_ratio,
                      prediction=getattr(args, 'prediction', 'best'))
        return

    if args.batch_id is not None:
        train_vae_batch(args.batch_id, args.epochs, output_dir, approach,
                        pretrain_on=getattr(args, 'pretrain_on', 'combined'),
                        use_cpu=args.use_cpu)
    else:
        n_batches = (TOTAL_VAES + VAES_PER_BATCH - 1) // VAES_PER_BATCH
        for batch_id in range(n_batches):
            print(f"\n--- Running batch {batch_id} with {args.epochs} epochs "
                  f"[{approach}] ---")
            cmd = [
                sys.executable, __file__,
                '--epochs', str(args.epochs),
                '--batch-id', str(batch_id),
                '--approach', approach,
                '--oversample-ratio', str(oversample_ratio),
                '--pretrain-on', getattr(args, 'pretrain_on', 'combined'),
            ]
            if args.use_cpu:
                cmd.append('--use-cpu')
            subprocess.run(cmd)

        merge_batches(output_dir, args.epochs, approach, oversample_ratio,
                  prediction=getattr(args, 'prediction', 'best'))


def main():
    parser = argparse.ArgumentParser(
        description='VAEN Training - Class Imbalance Approaches',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Approaches:
  baseline     : Original code (no changes)
  exclude      : Remove all heme cancer cell lines (pretraining + fine-tuning)
  oversample   : Duplicate heme non-responders to reach target ratio
  weight       : Inverse class-ratio weighting for heme samples
  combined     : Oversample + weight (combined)
  smote        : SMOTE in latent space for heme non-responders
  smote_weight : SMOTE + inverse class-ratio weighting (combined)

Examples:
  python run_vaen.py --epochs 100 --approach baseline
  python run_vaen.py --epochs 100 --approach oversample --oversample-ratio 0.4
  python run_vaen.py --epochs 100 --approach smote_weight --oversample-ratio 0.5
  python run_vaen.py --epochs 100 --run-all
        """
    )
    parser.add_argument('--epochs', type=int, default=100,
                        help='Number of epochs for VAE training (default: 100)')
    parser.add_argument('--batch-id', type=int, default=None,
                        help='Train specific batch only (0-4)')
    parser.add_argument('--merge-only', action='store_true',
                        help='Merge existing batches without training')
    parser.add_argument('--use-cpu', action='store_true',
                        help='Force CPU-only mode')
    parser.add_argument('--approach', type=str, default='baseline',
                        choices=VALID_APPROACHES,
                        help='Class imbalance approach (default: baseline)')
    parser.add_argument('--oversample-ratio', type=float, default=0.5,
                        help='Target non-responder ratio within heme samples '
                             '(for oversample/combined/smote, default: 0.5)')
    parser.add_argument('--pretrain-on', choices=['combined', 'celllines'],
                        default='combined',
                        help="which samples the VAE is built from. 'combined' "
                             "is CCLE and TCGA merged, as this tree has always "
                             "run it; 'celllines' drops TCGA, which is what the "
                             "published VAEN does (default: combined)")
    parser.add_argument('--prediction', choices=['best', 'rank_ensemble'],
                        default='best',
                        help="How the 100 VAEs become one prediction. 'best' "
                             "keeps the individual with the highest held-out "
                             "R^2 and discards the other 99, as published. "
                             "'rank_ensemble' fits the regression on every "
                             "individual and averages their within-cohort rank "
                             "orders; which individual 'best' happens to keep "
                             "moves a cohort's AUROC by up to 0.9, more than "
                             "the training-set strategies do (default: best)")
    parser.add_argument('--run-all', action='store_true',
                        help='Run ALL approach configurations sequentially')

    args = parser.parse_args()

    if args.run_all:
        print("=" * 70)
        print("RUNNING ALL APPROACH CONFIGURATIONS")
        print("=" * 70)
        for config in ALL_APPROACH_CONFIGS:
            approach = config['approach']
            ratio = config['oversample_ratio']
            try:
                run_single_approach(args, approach, ratio)
            except Exception as e:
                print(f"\n!!! Error in {approach} (ratio={ratio}): {e}")
                import traceback
                traceback.print_exc()
                continue

        # collect every result
        print("\n" + "=" * 70)
        print("ALL APPROACHES COMPLETE - Collecting results")
        print("=" * 70)
        all_results = []
        for config in ALL_APPROACH_CONFIGS:
            approach = config['approach']
            ratio = config['oversample_ratio']
            odir = get_output_dir(args.epochs, approach, ratio)
            eval_path = os.path.join(odir, 'all_eval_results.csv')
            if os.path.exists(eval_path):
                df = pd.read_csv(eval_path)
                df['approach_config'] = f"{approach}" + (f"_r{int(ratio*100)}" if ratio else "")
                all_results.append(df)

        if all_results:
            combined = pd.concat(all_results, ignore_index=True)
            combined.to_csv(f'./vaen_all_approaches_epochs{args.epochs}_summary.csv',
                            index=False)
            print("\nOverall Summary (AUC-ROC by approach and drug):")
            summary = combined.groupby(['approach_config', 'drug'])['auc_roc'].mean()
            print(summary.unstack().round(4).to_string())
        return

    # run a single strategy
    run_single_approach(args, args.approach, args.oversample_ratio)


if __name__ == "__main__":
    main()

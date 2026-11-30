#!/usr/bin/env python3
"""TRANSACT Training and Evaluation Script (Improved + Class Imbalance Handling)

`--imbalance-strategy` selects the strategy.
"""

import argparse
import os
import sys
import pandas as pd
import numpy as np
import time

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

# Gamma is tuned on one drug before the consensus space is fitted, and that drug
# is Gemcitabine. It is a hyperparameter-tuning input, not one of the drugs the
# study evaluates, so it is kept here rather than in DRUG_FILES -- pointing the
# tuning at a different drug would change gamma and every result with it.
TUNE_DRUG_FILES = dict(DRUG_FILES, Gemcitabine='Gemcitabine.csv')


def run_single_strategy(args, strategy, oversample_ratio=None):
    """Run TRANSACT with a single imbalance strategy."""
    
    from transact_model_cb import TRANSACTPipeline, estimate_gamma_heuristic
    
    # Override strategy and ratio
    effective_ratio = oversample_ratio if oversample_ratio is not None else args.oversample_ratio
    
    # Create output directory with parameter info
    tag = f'g{args.gamma}_c{args.n_components}_n{args.n_genes}'
    if args.tune_gamma:
        tag = f'tuned_c{args.n_components}_n{args.n_genes}'
    if args.gene_selection == 'mad':
        tag += '_mad'
    if args.n_components_auto:
        tag += '_autocomp'
    
    # Add strategy info to tag
    tag += f'_{strategy}'
    if strategy in ['oversample', 'oversample_weight', 'smote', 'smote_weight']:
        tag += f'_r{int(effective_ratio * 100)}'
    
    output_dir = f'./transact_output_{tag}'
    os.makedirs(output_dir, exist_ok=True)
    
    print("\n" + "=" * 70)
    print(f"TRANSACT Training Pipeline - Strategy: {strategy}")
    print("=" * 70)
    print(f"  Gamma: {args.gamma} {'(will be tuned)' if args.tune_gamma else ''}")
    print(f"  Components: {args.n_components} {'(auto-select)' if args.n_components_auto else ''}")
    print(f"  Genes per dataset: {args.n_genes}")
    print(f"  Gene selection: {args.gene_selection}")
    print(f"  Similarity threshold: {args.similarity_threshold}")
    print(f"  Imbalance strategy: {strategy}")
    if strategy in ['oversample', 'oversample_weight', 'smote', 'smote_weight']:
        print(f"  Oversample ratio: {effective_ratio}")
    print(f"  Output directory: {output_dir}")
    print("=" * 70)
    
    start_time = time.time()
    
    # Initialize pipeline
    pipeline = TRANSACTPipeline(
        output_dir=output_dir,
        n_components=args.n_components,
        gamma=args.gamma,
        similarity_threshold=args.similarity_threshold,
        n_components_auto=args.n_components_auto,
        imbalance_strategy=strategy,
        oversample_ratio=effective_ratio,
    )
    
    ccle_df, tcga_df = pipeline.load_and_preprocess_data(
        DATA_PATHS['reference_expression']
    )
    
    if strategy == 'exclude':
        print("\n=== Removing hematological cancers from CCLE (pretraining) ===")
        # Collect hemo IDs from all drug files
        drug_dfs_for_annotation = {}
        for drug_name, drug_file in DRUG_FILES.items():
            drug_path = os.path.join(DATA_PATHS['gdsc_drug_dir'], drug_file)
            if os.path.exists(drug_path):
                drug_dfs_for_annotation[drug_name] = pd.read_csv(drug_path)
        
        ccle_df = pipeline._remove_hemo_from_expression(
            ccle_df, drug_dfs_for_annotation=drug_dfs_for_annotation
        )
    
    gene_list_path = args.gene_list if hasattr(args, 'gene_list') else None
    ccle_filtered, tcga_filtered = pipeline.select_genes(
        ccle_df, tcga_df,
        n_genes_each=args.n_genes,
        method=args.gene_selection,
        gene_list_path=gene_list_path,
    )
    
    if args.tune_gamma:
        ccle_expr = pipeline.load_ccle_expression(DATA_PATHS['ccle_expression'])
        
        tune_drug = args.tune_drug
        tune_drug_path = os.path.join(DATA_PATHS['gdsc_drug_dir'],
                                  TUNE_DRUG_FILES[tune_drug])
        
        if os.path.exists(tune_drug_path):
            tune_drug_df = pd.read_csv(tune_drug_path)
            
            gammas = None
            if args.gammas:
                gammas = [float(g) for g in args.gammas]
            
            best_gamma = pipeline.tune_gamma(
                ccle_filtered, tcga_filtered,
                {tune_drug: tune_drug_df},
                ccle_expr,
                gammas=gammas,
                n_components=args.n_components,
                tune_drug=tune_drug,
            )
            print(f"\n  Selected gamma: {best_gamma:.2e}")
        else:
            print(f"  Tuning drug file not found: {tune_drug_path}")
            print(f"  Using default gamma: {args.gamma}")
    
    pipeline.fit_transact(ccle_filtered, tcga_filtered, verbose=1)
    
    if not args.tune_gamma:
        ccle_expr = pipeline.load_ccle_expression(DATA_PATHS['ccle_expression'])
    
    print("\n" + "=" * 60)
    print(f"Training Drug Response Models [strategy={strategy}]")
    print("=" * 60)
    
    drug_results = []
    drug_dfs = {}
    
    for drug_name, drug_file in DRUG_FILES.items():
        drug_path = os.path.join(DATA_PATHS['gdsc_drug_dir'], drug_file)
        
        if not os.path.exists(drug_path):
            print(f"  Drug file not found: {drug_path}")
            continue
        
        drug_df = pd.read_csv(drug_path)
        drug_dfs[drug_name] = drug_df
        
        spearman_corr = pipeline.train_drug_model(
            ccle_expr, drug_df, drug_name,
            sample_col='ModelID', response_col='AUC',
            disease_col='OncotreePrimaryDisease',
            n_folds=5
        )
        
        if spearman_corr is not None:
            info = pipeline.drug_models[drug_name]
            drug_results.append({
                'drug': drug_name,
                'spearman_corr': info['spearman_corr'],
                'pearson_corr': info['pearson_corr'],
                'r2': info['r2'],
                'n_samples': info['n_samples'],
                'alpha': info['alpha'],
                'l1_ratio': info['l1_ratio'],
                'n_nonzero_coefs': info['n_nonzero_coefs'],
                'strategy': strategy,
                'oversample_ratio': effective_ratio,
            })
    
    # Save drug training results
    drug_results_df = pd.DataFrame(drug_results)
    drug_results_df.to_csv(os.path.join(output_dir, 'drug_training_results.csv'),
                           index=False)
    
    print("\n" + "=" * 60)
    print("Drug Training Results")
    print("=" * 60)
    print(drug_results_df.to_string(index=False))
    
    print("\n" + "=" * 60)
    print("Evaluating on GEO Test Data")
    print("=" * 60)
    
    geo_dir = DATA_PATHS['geo_test_dir']
    if os.path.exists(geo_dir):
        print(f"\n  GEO test directory: {geo_dir}")
        for item in sorted(os.listdir(geo_dir)):
            item_path = os.path.join(geo_dir, item)
            if os.path.isdir(item_path):
                cohorts = [d for d in os.listdir(item_path)
                           if os.path.isdir(os.path.join(item_path, d))]
                print(f"    {item}: {len(cohorts)} cohorts")
    else:
        print(f"  GEO test directory not found: {geo_dir}")
    
    all_eval_results = []
    
    for drug_name in DRUG_FILES.keys():
        if drug_name not in pipeline.drug_models:
            continue
        
        eval_results = pipeline.evaluate_on_geo(
            geo_dir, drug_name,
            output_path=os.path.join(output_dir, f'eval_results_{drug_name}.csv')
        )
        
        if len(eval_results) > 0:
            all_eval_results.append(eval_results)
    
    # Combine and save
    if all_eval_results:
        combined = pd.concat(all_eval_results, ignore_index=True)
        combined.to_csv(os.path.join(output_dir, 'all_eval_results.csv'), index=False)
        
        print("\n" + "=" * 60)
        print("Final Evaluation Summary")
        print("=" * 60)
        print(combined.to_string(index=False))
        
        if len(combined) > 1:
            summary = combined.groupby('drug').agg({
                'auc_roc': ['mean', 'std', 'count'],
                'auc_pr': ['mean'],
            }).round(4)
            summary.columns = ['mean_auc_roc', 'std_auc_roc', 'n_cohorts', 'mean_auc_pr']
            print("\nSummary by drug:")
            print(summary)
            
            overall_auc = combined['auc_roc'].mean()
            print(f"\nOverall Mean AUC-ROC: {overall_auc:.4f}")
    else:
        print("\n  No GEO evaluation results produced.")
    
    elapsed = time.time() - start_time
    
    print("\n" + "=" * 60)
    print(f"Run Complete [strategy={strategy}]")
    print("=" * 60)
    print(f"  Total time: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  Gamma used: {pipeline.gamma:.2e}")
    print(f"  Consensus features: {pipeline.transact_model.n_consensus_features}")
    print(f"  Results saved to: {output_dir}")
    print(f"  Files:")
    for f in sorted(os.listdir(output_dir)):
        fpath = os.path.join(output_dir, f)
        size = os.path.getsize(fpath)
        print(f"    {f} ({size:,} bytes)")
    
    # Save run config
    config = vars(args).copy()
    config['imbalance_strategy'] = strategy
    config['oversample_ratio'] = effective_ratio
    config['gamma_used'] = pipeline.gamma
    config['n_consensus_features'] = pipeline.transact_model.n_consensus_features
    config['elapsed_seconds'] = elapsed
    
    config_df = pd.DataFrame([config])
    config_df.to_csv(os.path.join(output_dir, 'run_config.csv'), index=False)
    
    return output_dir, all_eval_results


def main(args):
    """Main entry point."""
    
    if args.run_all_strategies:
        # Run all strategies systematically
        strategies_no_ratio = ['none', 'exclude', 'weight']
        strategies_with_ratio = ['oversample', 'oversample_weight', 'smote', 'smote_weight']
        
        ratios = args.oversample_ratios if args.oversample_ratios else [0.3, 0.4, 0.5]
        
        all_results = []
        
        # Strategies without ratio parameter
        for strat in strategies_no_ratio:
            print(f"\n{'#' * 80}")
            print(f"# Running strategy: {strat}")
            print(f"{'#' * 80}")
            try:
                out_dir, eval_results = run_single_strategy(args, strat)
                all_results.append({
                    'strategy': strat,
                    'ratio': None,
                    'output_dir': out_dir,
                    'status': 'success'
                })
            except Exception as e:
                print(f"  ERROR: {e}")
                all_results.append({
                    'strategy': strat,
                    'ratio': None,
                    'output_dir': None,
                    'status': f'error: {e}'
                })
        
        # Strategies with ratio parameter
        for strat in strategies_with_ratio:
            for ratio in ratios:
                print(f"\n{'#' * 80}")
                print(f"# Running strategy: {strat}, ratio: {ratio}")
                print(f"{'#' * 80}")
                try:
                    out_dir, eval_results = run_single_strategy(args, strat, ratio)
                    all_results.append({
                        'strategy': strat,
                        'ratio': ratio,
                        'output_dir': out_dir,
                        'status': 'success'
                    })
                except Exception as e:
                    print(f"  ERROR: {e}")
                    all_results.append({
                        'strategy': strat,
                        'ratio': ratio,
                        'output_dir': None,
                        'status': f'error: {e}'
                    })
        
        # Summary of all runs
        print("\n" + "=" * 80)
        print("ALL STRATEGIES COMPLETE")
        print("=" * 80)
        summary_df = pd.DataFrame(all_results)
        print(summary_df.to_string(index=False))
        summary_df.to_csv('./all_strategies_summary.csv', index=False)
        
    else:
        # Run single strategy
        run_single_strategy(args, args.imbalance_strategy, args.oversample_ratio)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='TRANSACT Training (Improved + Class Imbalance Handling)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Class imbalance strategies:
  none              Original behavior, no correction
  exclude           Remove hematological cancer cell lines (pretraining + fine-tuning)
  oversample        Duplicate non-responders in hematological cancers
  weight            Weight samples by inverse class frequency in hematological cancers
  oversample_weight Combined oversampling + weighting
  smote             SMOTE for hematological cancer non-responders
  smote_weight      Combined SMOTE + weighting

Examples:
  python run_transact.py --imbalance-strategy exclude
  python run_transact.py --imbalance-strategy oversample --oversample-ratio 0.3
  python run_transact.py --imbalance-strategy smote_weight --oversample-ratio 0.5
  python run_transact.py --run-all-strategies
  python run_transact.py --run-all-strategies --oversample-ratios 0.3 0.4 0.5
        """
    )
    
    # Core parameters
    parser.add_argument('--gamma', type=float, default=5e-4,
                        help='Gaussian kernel bandwidth (default: 5e-4)')
    parser.add_argument('--n-components', type=int, default=30,
                        help='Number of kernel PCA components (default: 30)')
    parser.add_argument('--n-genes', type=int, default=1000,
                        help='Number of top variance genes per dataset (default: 1000)')
    parser.add_argument('--similarity-threshold', type=float, default=0.5,
                        help='PV similarity threshold (default: 0.5)')
    
    # Gamma tuning
    parser.add_argument('--tune-gamma', action='store_true',
                        help='Enable gamma tuning via grid search')
    parser.add_argument('--gammas', nargs='+', type=float, default=None,
                        help='Specific gamma values to test')
    parser.add_argument('--tune-drug', type=str, default='Gemcitabine',
                        help='Drug to use for gamma tuning (default: Gemcitabine)')
    
    # Gene selection
    parser.add_argument('--gene-selection', type=str, default='variance',
                        choices=['variance', 'mad', 'list'],
                        help='Gene selection method (default: variance)')
    parser.add_argument('--gene-list', type=str, default=None,
                        help='Path to gene list file (one gene per line)')
    
    # Auto components
    parser.add_argument('--n-components-auto', action='store_true',
                        help='Auto-select n_components from cumulative variance')
    
    parser.add_argument('--imbalance-strategy', type=str, default='none',
                        choices=['none', 'exclude', 'oversample', 'weight',
                                 'oversample_weight', 'smote', 'smote_weight'],
                        help='Class imbalance handling strategy (default: none)')
    
    parser.add_argument('--oversample-ratio', type=float, default=0.5,
                        help='Target non-responder ratio within hemo cancers for '
                             'oversample/smote strategies (default: 0.5)')
    
    parser.add_argument('--run-all-strategies', action='store_true',
                        help='Run all imbalance strategies sequentially')
    
    parser.add_argument('--oversample-ratios', nargs='+', type=float, default=None,
                        help='Multiple oversample ratios to test when --run-all-strategies '
                             '(default: 0.3 0.4 0.5)')
    
    args = parser.parse_args()
    main(args)

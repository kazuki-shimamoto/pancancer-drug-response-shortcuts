"""Dataloaders for CODE-AE training, with training-data composition applied.

DERIVED FROM CODE-AE `data.py`.
"""

import gzip
import os
import random

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split, StratifiedKFold
from torch.utils.data import TensorDataset, DataLoader

from .upstream import align_feature

from . import paths as data_config
from .class_weighting import compute_sample_weights
from .data_composition import (
    exclude_hematologic_cell_lines,
    exclude_hematologic_tcga_patients,
    exclude_hematologic_tcga_samples,
    oversample_minority_class,
)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.device_count() > 0:
        torch.cuda.manual_seed_all(seed)


def get_unlabeled_dataloaders(gex_features_df, seed, batch_size, ccle_only=False,
                              exclude_hematologic=False):
    """CCLE is the source domain, Xena/TCGA the target domain.

    :param exclude_hematologic: [study] drop hematological samples from both
        domains before pre-training (Approach 1).
    """
    set_seed(seed)
    ccle_sample_info_df = pd.read_csv(data_config.ccle_sample_file, index_col=0)
    with gzip.open(data_config.xena_sample_file) as f:
        xena_sample_info_df = pd.read_csv(f, sep='\t', index_col=0)

    xena_samples = xena_sample_info_df.index.intersection(gex_features_df.index)
    ccle_samples = gex_features_df.index.difference(xena_samples)

    if exclude_hematologic:  # [study] Approach 1
        ccle_samples, dropped_ccle = exclude_hematologic_cell_lines(
            ccle_sample_info_df, ccle_samples)
        xena_samples, dropped_xena = exclude_hematologic_tcga_samples(
            xena_sample_info_df, xena_samples)
        print(f"[exclude_blood] dropped {len(dropped_ccle)} CCLE and "
              f"{len(dropped_xena)} TCGA samples from unlabeled data")

    xena_sample_info_df = xena_sample_info_df.loc[xena_samples]
    ccle_sample_info_df = ccle_sample_info_df.loc[
        ccle_samples.intersection(ccle_sample_info_df.index)]

    xena_df = gex_features_df.loc[xena_samples]
    ccle_df = gex_features_df.loc[ccle_samples]

    excluded_ccle_samples = []
    excluded_ccle_samples.extend(ccle_df.index.difference(ccle_sample_info_df.index))
    excluded_ccle_diseases = ccle_sample_info_df.primary_disease.value_counts()[
        ccle_sample_info_df.primary_disease.value_counts() < 2].index
    excluded_ccle_samples.extend(
        ccle_sample_info_df[ccle_sample_info_df.primary_disease.isin(excluded_ccle_diseases)].index)

    to_split_ccle_df = ccle_df[~ccle_df.index.isin(excluded_ccle_samples)]
    train_ccle_df, test_ccle_df = train_test_split(
        to_split_ccle_df, test_size=0.1,
        stratify=ccle_sample_info_df.loc[to_split_ccle_df.index].primary_disease)
    # upstream used DataFrame.append, removed in pandas 2.x
    test_ccle_df = pd.concat([test_ccle_df, ccle_df.loc[excluded_ccle_samples]])

    train_xena_df, test_xena_df = train_test_split(
        xena_df, test_size=len(test_ccle_df) / len(xena_df),
        stratify=xena_sample_info_df['_primary_disease'], random_state=seed)

    xena_dataset = TensorDataset(torch.from_numpy(xena_df.values.astype('float32')))
    ccle_dataset = TensorDataset(torch.from_numpy(ccle_df.values.astype('float32')))
    train_xena_dateset = TensorDataset(torch.from_numpy(train_xena_df.values.astype('float32')))
    test_xena_dateset = TensorDataset(torch.from_numpy(test_xena_df.values.astype('float32')))
    train_ccle_dateset = TensorDataset(torch.from_numpy(train_ccle_df.values.astype('float32')))
    test_ccle_dateset = TensorDataset(torch.from_numpy(test_ccle_df.values.astype('float32')))

    xena_dataloader = DataLoader(xena_dataset, batch_size=batch_size, shuffle=True)
    train_xena_dataloader = DataLoader(train_xena_dateset, batch_size=batch_size, shuffle=True)
    test_xena_dataloader = DataLoader(test_xena_dateset, batch_size=batch_size, shuffle=True)
    ccle_data_loader = DataLoader(ccle_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    train_ccle_dataloader = DataLoader(train_ccle_dateset, batch_size=batch_size,
                                       shuffle=True, drop_last=True)
    test_ccle_dataloader = DataLoader(test_ccle_dateset, batch_size=batch_size, shuffle=True)

    if ccle_only:
        return (ccle_data_loader, test_ccle_dataloader), (ccle_data_loader, test_ccle_dataloader)
    return (train_ccle_dataloader, test_ccle_dataloader), (train_xena_dataloader, test_xena_dataloader)


def get_tcga_labeled_dataloaders(gex_features_df, drug, batch_size, days_threshold=None,
                                 exclude_hematologic=False):
    """Labelled TCGA patient cohort for one drug."""
    tcga_gex_feature_df = gex_features_df.loc[gex_features_df.index.str.startswith('TCGA')]
    tcga_gex_feature_df.index = tcga_gex_feature_df.index.map(lambda x: x[:12])
    tcga_gex_feature_df = tcga_gex_feature_df.groupby(level=0).mean()

    tcga_treatment_df = pd.read_csv(data_config.tcga_first_treatment_file)
    tcga_response_df = pd.read_csv(data_config.tcga_first_response_file)

    tcga_treatment_df.drop_duplicates(subset=['bcr_patient_barcode'], keep=False, inplace=True)
    tcga_treatment_df.set_index('bcr_patient_barcode', inplace=True)

    tcga_response_df.drop_duplicates(inplace=True)
    tcga_response_df.drop_duplicates(subset=['bcr_patient_barcode'], inplace=True)
    tcga_response_df.set_index('bcr_patient_barcode', inplace=True)

    tcga_drug_barcodes = tcga_treatment_df.index[
        tcga_treatment_df['pharmaceutical_therapy_drug_name'] == drug]

    if exclude_hematologic:  # [study] Approach 1
        tcga_drug_barcodes, dropped = exclude_hematologic_tcga_patients(
            tcga_treatment_df, tcga_drug_barcodes)
        print(f"[exclude_blood] dropped {len(dropped)} hematological patients "
              f"for drug {drug}")

    drug_tcga_response_df = tcga_response_df.loc[
        tcga_drug_barcodes.intersection(tcga_response_df.index)]
    labeled_tcga_gex_feature_df = tcga_gex_feature_df.loc[
        drug_tcga_response_df.index.intersection(tcga_gex_feature_df.index)]
    labeled_df = tcga_response_df.loc[labeled_tcga_gex_feature_df.index]
    assert all(labeled_df.index == labeled_tcga_gex_feature_df.index)

    if days_threshold is None:
        days_threshold = np.median(labeled_df.days_to_new_tumor_event_after_initial_treatment)
    drug_label = np.array(
        labeled_df.days_to_new_tumor_event_after_initial_treatment > days_threshold,
        dtype='int32')

    dataset = TensorDataset(
        torch.from_numpy(labeled_tcga_gex_feature_df.values.astype('float32')),
        torch.from_numpy(drug_label))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def get_tcga_preprocessed_labeled_dataloaders(gex_features_df, drug, batch_size):
    """Pre-processed TCGA responder/non-responder cohorts (drugs `tfu`, `tgem`)."""
    if drug not in ['gem', 'fu']:
        raise NotImplementedError('Only support gem or fu!')
    non_feature_file_path = os.path.join(data_config.preprocessed_data_folder, f'{drug}_non_gex.csv')
    res_feature_file_path = os.path.join(data_config.preprocessed_data_folder, f'{drug}_res_gex.csv')

    non_feature_df = pd.read_csv(non_feature_file_path, index_col=0)
    _, non_feature_df = align_feature(gex_features_df, non_feature_df)
    res_feature_df = pd.read_csv(res_feature_file_path, index_col=0)
    _, res_feature_df = align_feature(gex_features_df, res_feature_df)

    raw_tcga_feature_df = pd.concat([non_feature_df, res_feature_df])
    tcga_label = np.ones(raw_tcga_feature_df.shape[0], dtype='int32')
    tcga_label[:len(non_feature_df)] = 0

    dataset = TensorDataset(
        torch.from_numpy(raw_tcga_feature_df.values.astype('float32')),
        torch.from_numpy(tcga_label))
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def _load_ccle_labels(gex_features_df, drug, threshold=None, measurement='AUC'):
    """CCLE feature matrix and binarised GDSC response labels for one drug.

    Upstream logic verbatim: GDSC1 and GDSC2 are merged (GDSC2 wins on overlap),
    COSMIC ids are mapped to DepMap ids, and a Z_SCORE below 0 marks a responder.
    """
    measurement = 'Z_SCORE'
    threshold = 0.0
    drugs_to_keep = [drug.lower()]

    gdsc1_response = pd.read_csv(data_config.gdsc_target_file1)
    gdsc2_response = pd.read_csv(data_config.gdsc_target_file2)
    gdsc1_sensitivity_df = gdsc1_response[['COSMIC_ID', 'DRUG_NAME', measurement]]
    gdsc2_sensitivity_df = gdsc2_response[['COSMIC_ID', 'DRUG_NAME', measurement]]
    gdsc1_sensitivity_df.loc[:, 'DRUG_NAME'] = gdsc1_sensitivity_df['DRUG_NAME'].str.lower()
    gdsc2_sensitivity_df.loc[:, 'DRUG_NAME'] = gdsc2_sensitivity_df['DRUG_NAME'].str.lower()

    gdsc1_sensitivity_df = gdsc1_sensitivity_df.loc[
        gdsc1_sensitivity_df.DRUG_NAME.isin(drugs_to_keep)]
    gdsc2_sensitivity_df = gdsc2_sensitivity_df.loc[
        gdsc2_sensitivity_df.DRUG_NAME.isin(drugs_to_keep)]

    gdsc1_target_df = gdsc1_sensitivity_df.groupby(['COSMIC_ID', 'DRUG_NAME']).mean()
    gdsc2_target_df = gdsc2_sensitivity_df.groupby(['COSMIC_ID', 'DRUG_NAME']).mean()
    gdsc1_target_df = gdsc1_target_df.loc[
        gdsc1_target_df.index.difference(gdsc2_target_df.index)]
    gdsc_target_df = pd.concat([gdsc1_target_df, gdsc2_target_df])
    target_df = gdsc_target_df.reset_index().pivot_table(
        values=measurement, index='COSMIC_ID', columns='DRUG_NAME')

    ccle_sample_info = pd.read_csv(data_config.ccle_sample_file, index_col=4)
    ccle_sample_info = ccle_sample_info.loc[ccle_sample_info.index.dropna()]
    ccle_sample_info.index = ccle_sample_info.index.astype('int')

    gdsc_sample_info = pd.read_csv(data_config.gdsc_sample_file, header=0, index_col=1)
    gdsc_sample_info = gdsc_sample_info.loc[gdsc_sample_info.index.dropna()]
    gdsc_sample_info.index = gdsc_sample_info.index.astype('int')

    gdsc_sample_mapping = gdsc_sample_info.merge(
        ccle_sample_info, left_index=True, right_index=True, how='inner')[['DepMap_ID']]
    gdsc_sample_mapping_dict = gdsc_sample_mapping.to_dict()['DepMap_ID']

    target_df.index = target_df.index.map(gdsc_sample_mapping_dict)
    target_df = target_df.loc[target_df.index.dropna()]

    ccle_target_df = target_df[drugs_to_keep[0]]
    ccle_target_df.dropna(inplace=True)
    ccle_labeled_samples = gex_features_df.index.intersection(ccle_target_df.index)

    if threshold is None:
        threshold = np.median(ccle_target_df.loc[ccle_labeled_samples])

    ccle_labels = (ccle_target_df.loc[ccle_labeled_samples] < threshold).astype('int')
    ccle_labeled_feature_df = gex_features_df.loc[ccle_labeled_samples]
    assert all(ccle_labels.index == ccle_labeled_feature_df.index)
    return ccle_labeled_feature_df, ccle_labels


def get_ccle_labeled_dataloader_generator(gex_features_df, drug, batch_size, seed,
                                          threshold=None, measurement='AUC', n_splits=5,
                                          model_config=None):
    """Yield one (train, test) dataloader pair per stratified CV fold.

    [study] Training-data composition is applied *before* the fold split, so
    every fold sees the same rebalanced pool -- matching the original
    implementations. Sample weights, when enabled, are computed on the balanced
    pool and sliced per fold, so each batch carries `(x, y, w)`.
    """
    ccle_labeled_feature_df, ccle_labels = _load_ccle_labels(
        gex_features_df, drug, threshold=threshold, measurement=measurement)

    if model_config is not None and model_config.exclude_hematologic:  # [study]
        ccle_sample_info = pd.read_csv(data_config.ccle_sample_file, index_col=0)
        kept, dropped = exclude_hematologic_cell_lines(
            ccle_sample_info, ccle_labeled_feature_df.index)
        ccle_labeled_feature_df = ccle_labeled_feature_df.loc[kept]
        ccle_labels = ccle_labels.loc[kept]
        print(f"[exclude_blood] dropped {len(dropped)} labelled cell lines "
              f"for drug {drug}")

    if model_config is not None and model_config.oversample_scope:  # [study]
        ccle_sample_info = pd.read_csv(data_config.ccle_sample_file, index_col=0)
        ccle_labeled_feature_df, ccle_labels = oversample_minority_class(
            feature_df=ccle_labeled_feature_df,
            labels=ccle_labels,
            ccle_sample_info=ccle_sample_info,
            seed=seed,
            scope=model_config.oversample_scope,
            target_minority_ratio=model_config.target_minority_ratio,
            imbalance_threshold=model_config.imbalance_threshold,
            min_samples=model_config.min_samples,
        )

    sample_weights = None
    if model_config is not None and model_config.uses_sample_weights:  # [study]
        ccle_sample_info = pd.read_csv(data_config.ccle_sample_file, index_col=0)
        sample_weights, _ = compute_sample_weights(
            labels=ccle_labels,
            ccle_sample_info=ccle_sample_info,
            sample_index=ccle_labeled_feature_df.index,
            scope=model_config.weight_scope,
        )

    features = ccle_labeled_feature_df.values
    label_values = ccle_labels.values

    s_kfold = StratifiedKFold(n_splits=n_splits, random_state=seed, shuffle=True)
    for train_index, test_index in s_kfold.split(features, label_values):
        train_tensors = [
            torch.from_numpy(features[train_index].astype('float32')),
            torch.from_numpy(label_values[train_index]),
        ]
        if sample_weights is not None:  # [study] third element consumed by fine_tuning
            train_tensors.append(
                torch.from_numpy(sample_weights[train_index].astype('float32')))

        train_dataset = TensorDataset(*train_tensors)
        test_dataset = TensorDataset(
            torch.from_numpy(features[test_index].astype('float32')),
            torch.from_numpy(label_values[test_index]))

        yield (
            DataLoader(train_dataset, batch_size=batch_size, shuffle=True),
            DataLoader(test_dataset, batch_size=batch_size, shuffle=True),
        )


def get_labeled_dataloader_generator(gex_features_df, drug, seed, batch_size,
                                     ccle_measurement='AUC', threshold=None,
                                     days_threshold=None, n_splits=5,
                                     model_config=None):
    """Cell-line CV folds plus the held-out patient dataloader.

    Label convention (upstream): responder/sensitive = 1, non-responder = 0.
    """
    drug_mapping_df = pd.read_csv(data_config.gdsc_tcga_mapping_file, index_col=0)
    # `tgem`/`tfu` are the TCGA-preprocessed cohorts for gemcitabine/5-FU, and
    # are keyed in the mapping table under the bare drug name (upstream behaviour).
    mapping_key = drug[1:] if drug in ('tgem', 'tfu') else drug
    gdsc_drug = drug_mapping_df.loc[mapping_key, 'gdsc_name']
    drug_name = drug_mapping_df.loc[mapping_key, 'drug_name']
    print(f'Drug: {drug}, TCGA: {drug_name}, GDSC: {gdsc_drug}')

    exclude = bool(model_config is not None and model_config.exclude_hematologic)

    if drug in ['tfu', 'tgem']:
        test_labeled_dataloaders = get_tcga_preprocessed_labeled_dataloaders(
            gex_features_df=gex_features_df, drug=drug[1:], batch_size=batch_size)
    else:
        test_labeled_dataloaders = get_tcga_labeled_dataloaders(
            gex_features_df=gex_features_df, drug=drug_name, batch_size=batch_size,
            days_threshold=days_threshold, exclude_hematologic=exclude)

    generator = get_ccle_labeled_dataloader_generator(
        gex_features_df=gex_features_df, seed=seed, drug=gdsc_drug,
        batch_size=batch_size, threshold=threshold, measurement=ccle_measurement,
        n_splits=n_splits, model_config=model_config)

    for train_dataloader, test_dataloader in generator:
        yield train_dataloader, test_dataloader, test_labeled_dataloaders

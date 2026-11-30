import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.metrics import roc_auc_score

output_dir = './transact_output_tuned_c100_n1000'
# Paths resolve inside the repository, so a checkout is self-contained;
# data/external_methods/ is populated by the user (README, Data). This block is
# the only change from the original working copy.
import os as _os
_DATA = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
    "data", "external_methods")

ccle_expr_path = _os.path.join(_DATA, 'unified_expr', 'ccle_expression_common_genes_with_geo.csv')
gdsc_drug_dir = _os.path.join(_DATA, 'gdsc_union')

# Pooled per drug by scripts/build_gdsc_union.py, not one GDSC drug ID; the
# per-ID names are kept beside them for reference.
LEGACY_DRUG_FILES = {
    '5-Fluorouracil': '1073_5-Fluorouracil.csv',
    'Cisplatin': '1005_Cisplatin.csv',
    'Sorafenib': '30_Sorafenib.csv',
}
DRUG_FILES = {drug: f'{drug}.csv' for drug in LEGACY_DRUG_FILES}

# mapping for the 23 categories
CANCER_TYPE_MAP = {
    'Acute Myeloid Leukemia': 'Myeloid Leukemia', 'Myeloproliferative Neoplasms': 'Myeloid Leukemia',
    'Acute Leukemias of Ambiguous Lineage': 'Lymphoid Leukemia', 'B-Cell Acute Lymphoblastic Leukemia': 'Lymphoid Leukemia', 'T-Lymphoblastic Leukemia/Lymphoma': 'Lymphoid Leukemia',
    'Hodgkin Lymphoma': 'Lymphoma', 'Non-Hodgkin Lymphoma': 'Lymphoma', 'Mature B-Cell Neoplasms': 'Lymphoma', 'Mature T and NK Neoplasms': 'Lymphoma',
    'Invasive Breast Carcinoma': 'Breast', 'Breast Ductal Carcinoma In Situ': 'Breast', 'Breast Neoplasm, NOS': 'Breast',
    'Non-Small Cell Lung Cancer': 'Lung', 'Lung Neuroendocrine Tumor': 'Lung',
    'Colorectal Adenocarcinoma': 'Colorectal',
    'Pancreatic Adenocarcinoma': 'Pancreas', 'Adenosquamous Carcinoma of the Pancreas': 'Pancreas', 'Pancreatic Neuroendocrine Tumor': 'Pancreas',
    'Hepatocellular Carcinoma': 'Liver & Biliary', 'Hepatoblastoma': 'Liver & Biliary', 'Intracholecystic Papillary Neoplasm': 'Liver & Biliary', 'Intraductal Papillary Neoplasm of the Bile Duct': 'Liver & Biliary',
    'Esophageal Squamous Cell Carcinoma': 'Esophagus & Stomach', 'Esophagogastric Adenocarcinoma': 'Esophagus & Stomach', 'Small Bowel Cancer': 'Esophagus & Stomach',
    'Renal Cell Carcinoma': 'Kidney',
    'Bladder Urothelial Carcinoma': 'Bladder & Urethra', 'Urethral Cancer': 'Bladder & Urethra',
    'Prostate Adenocarcinoma': 'Prostate', 'Prostate Small Cell Carcinoma': 'Prostate',
    'Ovarian Epithelial Tumor': 'Ovary', 'Ovarian Germ Cell Tumor': 'Ovary', 'Sex Cord Stromal Tumor': 'Ovary',
    'Endometrial Carcinoma': 'Uterus', 'Uterine Sarcoma/Mesenchymal': 'Uterus', 'Gestational Trophoblastic Disease': 'Uterus',
    'Cervical Adenocarcinoma': 'Cervix', 'Cervical Squamous Cell Carcinoma': 'Cervix', 'Mixed Cervical Carcinoma': 'Cervix', 'Small Cell Carcinoma of the Cervix': 'Cervix', 'Small Cell Neuroendocrine Carcinoma of the Cervix': 'Cervix',
    'Head and Neck Squamous Cell Carcinoma': 'Head & Neck', 'Salivary Carcinoma': 'Head & Neck', 'Head and Neck Carcinoma, Other': 'Head & Neck',
    'Diffuse Glioma': 'CNS (Brain)', 'Embryonal Tumor': 'CNS (Brain)', 'Neuroblastoma': 'CNS (Brain)', 'Chordoma': 'CNS (Brain)',
    'Melanoma': 'Skin & Melanoma', 'Cutaneous Squamous Cell Carcinoma': 'Skin & Melanoma', 'Mucosal Melanoma of the Vulva/Vagina': 'Skin & Melanoma', 'Squamous Cell Carcinoma of the Vulva/Vagina': 'Skin & Melanoma',
    'Ewing Sarcoma': 'Sarcoma', 'Synovial Sarcoma': 'Sarcoma', 'Leiomyosarcoma': 'Sarcoma', 'Liposarcoma': 'Sarcoma', 'Fibrosarcoma': 'Sarcoma', 'Chondrosarcoma': 'Sarcoma', 'Osteosarcoma': 'Sarcoma', 'Epithelioid Sarcoma': 'Sarcoma', 'CIC-DUX4 Sarcoma': 'Sarcoma', 'Rhabdomyosarcoma': 'Sarcoma', 'Undifferentiated Pleomorphic Sarcoma/Malignant Fibrous Histiocytoma/High-Grade Spindle Cell Sarcoma': 'Sarcoma',
    'Anaplastic Thyroid Cancer': 'Thyroid & Adrenal', 'Medullary Thyroid Cancer': 'Thyroid & Adrenal', 'Poorly Differentiated Thyroid Cancer': 'Thyroid & Adrenal', 'Well-Differentiated Thyroid Cancer': 'Thyroid & Adrenal', 'Adrenocortical Carcinoma': 'Thyroid & Adrenal',
    'Extra Gonadal Germ Cell Tumor': 'Germ Cell Tumor', 'Non-Seminomatous Germ Cell Tumor': 'Germ Cell Tumor',
    'Pleural Mesothelioma': 'Others / Undiff', 'Rhabdoid Cancer': 'Others / Undiff', 'SMARCA4-deficient undifferentiated tumor': 'Others / Undiff',
    'Non-Cancerous': 'Non-Cancerous', 'Hereditary Spherocytosis': 'Non-Cancerous'
}

plot_dir = os.path.join(output_dir, 'score_distribution_analysis')
os.makedirs(plot_dir, exist_ok=True)

with open(os.path.join(output_dir, 'transact_model.pkl'), 'rb') as f:
    transact = pickle.load(f)
with open(os.path.join(output_dir, 'selected_genes.txt'), 'r') as f:
    selected_genes = [line.strip() for line in f]
ccle_expr = pd.read_csv(ccle_expr_path, index_col=0)
X_ccle = ccle_expr[selected_genes].values
X_consensus = transact.transform_source(X_ccle)

for drug_name, drug_file in DRUG_FILES.items():
    model_path = os.path.join(output_dir, f'{drug_name}_model.pkl')
    drug_path = os.path.join(gdsc_drug_dir, drug_file)
    if not (os.path.exists(model_path) and os.path.exists(drug_path)):
        continue
    
    with open(model_path, 'rb') as f:
        model = pickle.load(f)['model']
    
    y_pred = model.predict(X_consensus)
    pred_df = pd.DataFrame({'ModelID': ccle_expr.index, 'Sensitivity_Score': -y_pred})
    
    drug_df = pd.read_csv(drug_path)
    id_col = 'Model_ID' if 'Model_ID' in drug_df.columns else 'ModelID'
    median_auc = drug_df['AUC'].median()
    drug_df['y_true'] = np.where(drug_df['AUC'] < median_auc, 1, 0)
    drug_df['Actual_Response'] = np.where(drug_df['y_true'] == 1, 'Responder', 'Non-responder')
    
    res = pred_df.merge(drug_df[[id_col, 'OncotreePrimaryDisease', 'Actual_Response', 'y_true']], 
                       left_on='ModelID', right_on=id_col, how='inner')
    res['Tissue_Group'] = res['OncotreePrimaryDisease'].map(CANCER_TYPE_MAP).fillna('Unclassified')
    
    counts = res.groupby('Tissue_Group')['Actual_Response'].value_counts().unstack(fill_value=0)
    label_map = {t: f"{t}\n(R:{counts.loc[t, 'Responder']}, NR:{counts.loc[t, 'Non-responder']})" for t in counts.index}
    res['Label_with_Count'] = res['Tissue_Group'].map(label_map)

    # --- plotting ---
    fig, ax = plt.subplots(figsize=(24, 15))
    order_tissues = res.groupby('Tissue_Group')['Sensitivity_Score'].median().sort_values(ascending=True).index
    order_labels = [label_map[t] for t in order_tissues]
    
    sns.boxplot(data=res, x='Label_with_Count', y='Sensitivity_Score', order=order_labels, 
                color='white', width=0.6, showfliers=False, linewidth=2.0, ax=ax)
    sns.stripplot(data=res, x='Label_with_Count', y='Sensitivity_Score', order=order_labels, 
                  hue='Actual_Response', hue_order=['Responder', 'Non-responder'],
                  palette={'Responder': 'red', 'Non-responder': 'blue'}, alpha=0.6, size=6, dodge=False, ax=ax)
    
    # y-range of the whole figure
    global_min = res['Sensitivity_Score'].min()
    global_max = res['Sensitivity_Score'].max()
    y_range = global_max - global_min

    # --- AUROC, annotated directly above each group ---
    for i, tissue in enumerate(order_tissues):
        subset = res[res['Tissue_Group'] == tissue]
        
        # highest predicted score in this group
        local_max = subset['Sensitivity_Score'].max()
        
        if len(np.unique(subset['y_true'])) == 2:
            auc = roc_auc_score(subset['y_true'], subset['Sensitivity_Score'])
            color = 'darkgreen' if auc >= 0.7 else 'black' if auc >= 0.5 else 'darkred'
            
            # place it 3% of the y-range above local_max
            ax.text(i, local_max + (y_range * 0.03), f"AUC\n{auc:.2f}", 
                    ha='center', va='bottom', fontsize=14, fontweight='bold', color=color)
        else:
            ax.text(i, local_max + (y_range * 0.03), "AUC\nN/A", 
                    ha='center', va='bottom', fontsize=12, color='gray')

    plt.xticks(rotation=45, ha='right', fontsize=16)
    plt.yticks(fontsize=16)
    plt.title(f'Shortcut Analysis: {drug_name} (Intra-Tissue AUROC)', fontsize=28, pad=30)
    plt.ylabel('Sensitivity Score (-Predicted AUC)', fontsize=22)
    plt.xlabel('Tissue Group', fontsize=22)
    plt.legend(title='Actual Response', fontsize=18, loc='upper left')
    plt.grid(axis='y', linestyle='--', alpha=0.3)
    
    # widen the top a little so the labels are not clipped
    plt.ylim(global_min - (y_range * 0.05), global_max + (y_range * 0.15))
    
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, f'{drug_name}.png'), dpi=300)
    plt.close()

print(f"Plots saved to: {plot_dir}")
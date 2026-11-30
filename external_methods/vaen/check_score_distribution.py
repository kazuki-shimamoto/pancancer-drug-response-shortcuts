import os
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_auc_score
from vaen_model import VAENPipelineFast

# cancer type mapping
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

# settings
EPOCHS = 200
METHOD = ""
OUTPUT_DIR = f'./vaen_output_epochs{EPOCHS}{METHOD}'
# Paths resolve inside the repository, so a checkout is self-contained;
# data/external_methods/ is populated by the user (README, Data). This block is
# the only change from the original working copy.
import os as _os
_DATA = _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))),
    "data", "external_methods")

CCLE_EXPR_PATH = _os.path.join(_DATA, 'unified_expr', 'ccle_expression_common_genes_with_geo.csv')
DRUG_DATA_DIR = _os.path.join(_DATA, 'gdsc_union')

# Pooled per drug by scripts/build_gdsc_union.py, not one GDSC drug ID; the
# per-ID names are kept beside them for reference.
LEGACY_DRUG_FILES = {
    '5-Fluorouracil': '1073_5-Fluorouracil.csv',
    'Cisplatin': '1005_Cisplatin.csv',
    'Sorafenib': '30_Sorafenib.csv',
}
DRUG_FILES = {drug: f'{drug}.csv' for drug in LEGACY_DRUG_FILES}

def analyze_shortcut_learning(drug_name, drug_file_name):
    print(f"\nAnalyzing {drug_name}...")
    
    dist_dir = os.path.join(OUTPUT_DIR, 'score_distribution')
    os.makedirs(dist_dir, exist_ok=True)
    
    # 1. load the model and predict
    pipeline = VAENPipelineFast(output_dir=OUTPUT_DIR)
    pipeline.load_models(prefix='vaen')
    ccle_expr = pipeline.load_and_preprocess_expression(CCLE_EXPR_PATH)
    predictions = pipeline.predict(ccle_expr, drug_name)
    
    pred_df = pd.DataFrame({'ModelID': ccle_expr.index, 'Predicted_Score': predictions})
    
    # 2. merge
    drug_path = os.path.join(DRUG_DATA_DIR, drug_file_name)
    drug_df = pd.read_csv(drug_path)
    id_col = 'Model_ID' if 'Model_ID' in drug_df.columns else 'ModelID'
    drug_df['Cancer_Group'] = drug_df['OncotreePrimaryDisease'].map(CANCER_TYPE_MAP).fillna('Others / Undiff')
    
    auc_median = drug_df['AUC'].median()
    drug_df['Actual_Response'] = drug_df['AUC'].apply(lambda x: 'Responder' if x <= auc_median else 'Non-Responder')
    
    merged_df = pd.merge(pred_df, drug_df[[id_col, 'Cancer_Group', 'Actual_Response']], left_on='ModelID', right_on=id_col)
    
    group_order = merged_df.groupby('Cancer_Group')['Predicted_Score'].median().sort_values().index.tolist()
    
    # 3. plot
    plt.figure(figsize=(20, 13))
    sns.violinplot(data=merged_df, x='Cancer_Group', y='Predicted_Score', inner=None, color="lightgray", alpha=0.3, order=group_order)
    sns.stripplot(data=merged_df, x='Cancer_Group', y='Predicted_Score', hue='Actual_Response',
                  palette={'Responder': 'red', 'Non-Responder': 'blue'}, alpha=0.7, jitter=0.25, order=group_order)
    
    # --- AUROC, coloured by value ---
    y_range_global = merged_df['Predicted_Score'].max() - merged_df['Predicted_Score'].min()
    offset = y_range_global * 0.04
    
    for i, group in enumerate(group_order):
        group_data = merged_df[merged_df['Cancer_Group'] == group]
        
        if len(group_data['Actual_Response'].unique()) == 2:
            y_true = (group_data['Actual_Response'] == 'Responder').astype(int)
            y_score = group_data['Predicted_Score']
            try:
                auc = roc_auc_score(y_true, y_score)
                label = f"AUROC\n{auc:.2f}"
                
                # colour by the AUROC value
                if auc >= 0.7:
                    text_color = 'green'    # good
                elif auc >= 0.5:
                    text_color = 'black'    # middling
                else:
                    text_color = 'red'      # poor
            except:
                label, text_color = "AUROC\nN/A", "black"
        else:
            label, text_color = "n/a", "gray"
            
        local_max = group_data['Predicted_Score'].max()
        plt.text(i, local_max + offset, label, ha='center', va='bottom', 
                 fontsize=12, fontweight='bold', color=text_color)

    plt.axhline(y=merged_df['Predicted_Score'].median(), color='black', linestyle='--', alpha=0.4)
    plt.xticks(rotation=45, ha='right', fontsize=14, fontweight='bold')
    plt.title(f'Drug Sensitivity Analysis: {drug_name}', fontsize=20)
    plt.xlabel('Cancer Group (Sorted by Median Score)', fontsize=16)
    plt.ylabel('Predicted Score (-AUC)', fontsize=16)
    plt.legend(title='Actual Status', loc='upper left', fontsize=12)
    plt.grid(axis='y', linestyle=':', alpha=0.5)
    
    plt.ylim(merged_df['Predicted_Score'].min() - offset, merged_df['Predicted_Score'].max() + offset * 7)
    
    plt.tight_layout()
    save_path = os.path.join(dist_dir, f'{drug_name}.png')
    plt.savefig(save_path, dpi=300)
    print(f"  Plot successfully saved to: {save_path}")

if __name__ == "__main__":
    for drug, file in DRUG_FILES.items():
        if os.path.exists(os.path.join(DRUG_DATA_DIR, file)):
            try:
                analyze_shortcut_learning(drug, file)
            except Exception as e:
                print(f"  Error: {e}")
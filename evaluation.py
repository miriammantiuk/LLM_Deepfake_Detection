# ---------------------------------------------------------
# evaluation.py Analysis, visualisation and export functions
# ---------------------------------------------------------
# Standard library
import json
import glob
import os
import re
import itertools
from functools import lru_cache

# Third-party
import pandas as pd
import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
import torch
from scipy.stats import chi2_contingency, fisher_exact
from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix, roc_curve, auc
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.decomposition import PCA
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from sentence_transformers import SentenceTransformer, util

# Local
from config import *
from metrics import calculate_metrics, get_word_count

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

# Centralised colour palette: ensures consistent styling across all plots
def get_model_color(model_name):
    """Map a model name to its family colour, shaded by prompt variant.

    Detects the variant from technical suffixes (_indicators, _thinking)
    or display labels (+I, +T). Returns a hex colour string.
    """
    name_str = str(model_name).lower() # lowercase for consistent matching
    
    # 1. Identify model family
    if 'gemini' in name_str: family = 'Gemini'
    elif 'gpt' in name_str: family = 'GPT'
    elif 'qwen' in name_str: family = 'Qwen'
    elif 'kimi' in name_str: family = 'Kimi'
    elif 'seed' in name_str: family = 'Seed'
    else: family = 'Other'
        
    # 2. Identify variant (Index 0-3)
    if '_thinking_indicators' in name_str or '+i+t' in name_str:
        variant = 3 # Lightest shade
    elif '_thinking' in name_str or '+t' in name_str:
        variant = 2
    elif '_indicators' in name_str or '+i' in name_str:
        variant = 1
    else:
        variant = 0 # Baseline (darkest shade)
        
    # Color palettes: dark (baseline) to light (+I+T)
    palettes = {
        'Gemini': ['#08519c', '#3182bd', '#6baed6', '#bdd7e7'],
        'GPT':    ['#006d2c', '#31a354', '#74c476', '#bae4b3'],
        'Qwen':   ['#a63603', '#e6550d', '#fd8d3c', '#fdbe85'],
        'Kimi':   ['#54278f', '#756bb1', '#9e9ac8', '#cbc9e2'],
        'Seed':   ['#ce1256', '#e7298a', '#df65b0', '#d4b9da'],
        'Other':  ['#252525', '#737373', '#bdbdbd', '#f0f0f0']
    }
    
    return palettes[family][variant]



# Domain-specific stop words for keyword analysis (extends sklearn English stop words) 
DOMAIN_STOPS = list(ENGLISH_STOP_WORDS) + [
    'video', 'clip', 'footage', 'appears', 'seems', 'looks', 'shows', 
    'detected', 'generated', 'ai', 'content', 'likely', 'probability', 
    'confidence', 'based', 'analysis', 'observe', 'observed', 'visual', 
    'anomalies', 'artifacts', 'signs', 'potential', 'deepfake'
]

# Anchor keyword definitions: shared by cluster_keywords() and analyze_region_coverage()
KEYWORD_ANCHORS = {
    # MARE facial regions
    'Skin':          'skin, cheek, forehead, complexion, dermal, face',
    'Nose':          'nose, nostril, nasal',
    'Mouth':         'mouth, lip, lips',
    'Teeth':         'tooth, teeth',
    'Eye':           'right-eye, left-eye, eye, ocular',
    'Eyebrow':       'right-eyebrow, left-eyebrow, eyebrow, brow',
    'Chin':          'chin, jaw, jawline, lower face',
    'Beard':         'beard, mustache, moustache, goatee',
    'Hairline':      'hairline, hair line, hair',
    'Ear':           'ear, ears',
    # Additional keywords: body regions
    'Head_Neck':     'neck, head, throat',
    'Torso':         'shoulder, torso, chest, arm, posture',
    'Hands':         'hand, hands, finger, fingers',
    # Additional keywords: background and temporal
    'Lighting':      'lighting, illumination, shadow, brightness, light source',
    'Scene':         'scene, background, environment, setting',
    'Temporal':      'flickering, temporal, inconsistency, frame rate',
    'General_Artifacts':     'edge, noise, blur, blending, compression, artifact, consistent, natural',
    # Additional keywords: audio features
    'Voice':         'voice, speech, pronunciation, accent, audio, sound, tone',
    'Lip_Sync':      'lip sync, synchronization, mouth movement, lipsync',
}

KEYWORD_HIERARCHY = {
    'Skin':            ('Face',       'Frame'),
    'Nose':            ('Face',       'Frame'),
    'Mouth':           ('Face',       'Frame'),
    'Teeth':           ('Face',       'Frame'),
    'Eye':             ('Face',       'Frame'),
    'Eyebrow':         ('Face',       'Frame'),
    'Chin':            ('Face',       'Frame'),
    'Beard':           ('Face',       'Frame'),
    'Hairline':        ('Face',       'Frame'),
    'Ear':             ('Face',       'Frame'),
    'Head_Neck':       ('Body',       'Frame'),
    'Torso':           ('Body',       'Frame'),
    'Hands':           ('Body',       'Frame'),
    'Lighting':        ('Background', 'Frame'),
    'Scene':           ('Background', 'Frame'),
    'Temporal':        ('Background', 'Frame'),
    'Voice':           ('Audio',      'Audio'),
    'Lip_Sync':        ('Audio',      'Audio'),
    'General_Artifacts': ('Background', 'Frame'),
}

# Load SBERT model shared across all semantic analysis functions
@lru_cache(maxsize=1)
def get_sbert():
    """Load and cache the SBERT model (loaded once on first call)."""
    print(" -> Loading SBERT model (all-MiniLM-L6-v2)...")
    return SentenceTransformer('all-MiniLM-L6-v2')

# ---------------------------------------------------------
# HELPER FUNCTIONS
# ---------------------------------------------------------

def run_baseline_distribution_analysis(df_master, save_folder="Baseline_Distributions"):
    """Generate baseline distribution plots for all metadata features.

    Creates histograms for numerical features and count plots for categorical
    ones. Used to verify dataset balance before analyses.
    """
    print("\n=== Baseline Distribution Analysis ===")
    
    target_folder = os.path.join(base_plot_folder, save_folder)
    os.makedirs(target_folder, exist_ok=True)
    
    # Deduplicate to ensure exactly N=50 unique videos
    if 'video_id' in df_master.columns:
        df_unique = df_master.drop_duplicates(subset=['video_id']).copy()
    else:
        print(" WARNING: Column 'video_id' not found. Distribution may be skewed!")
        df_unique = df_master.copy()
        
    n_videos = len(df_unique)
    print(f" -> Analysing unique videos: N = {n_videos}")

    for feat in META_COLS:
        if feat not in df_unique.columns:
            continue
            
        plt.figure(figsize=(7, 4))
        
        feat_label = FEAT_LABELS.get(feat, feat)

        # Numerical features: histogram
        if pd.api.types.is_numeric_dtype(df_unique[feat]):
            sns.histplot(data=df_unique, x=feat, discrete=True, kde=True,
             color='#4e79a7', edgecolor='white', linewidth=1.2)
            plt.title(f'Verteilung: {feat_label} (N = {n_videos})', fontweight='bold')
            plt.xlabel(feat_label)

        # Categorical features: count plot sorted by frequency
        else:
            order = df_unique[feat].value_counts().index
            ax = sns.countplot(data=df_unique, x=feat, order=order, palette='Set2')

            plt.title(f'Verteilung: {feat_label} (N = {n_videos})', fontweight='bold')
            plt.xlabel('')
            ax.set_xticklabels([CAT_LABELS.get(t.get_text(), t.get_text())
                                 for t in ax.get_xticklabels()])
            plt.xticks(rotation=30, ha='right')

            # Annotate each bar with the exact count
            for p in ax.patches:
                n_count = int(p.get_height())
                ax.annotate(f'n={n_count}',
                            (p.get_x() + p.get_width() / 2., p.get_height()),
                            ha='center', va='bottom', fontsize=10,
                            color='black', xytext=(0, 3), textcoords='offset points')

        # Shared axis formatting
        plt.ylabel('Anzahl der Videos')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Expand y-axis to prevent count annotations from being clipped
        ymin, ymax = plt.ylim()
        plt.ylim(ymin, ymax * 1.15)
        
        plt.tight_layout()
        file_path = os.path.join(target_folder, f'Dist_{feat}.png')
        plt.savefig(file_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f" -> Distribution plot for '{feat}' saved.")

    print("=== Baseline Analysis complete. ===\n")

def get_plot_label(model_name):
    """Convert a technical model name to a human-readable plot label.

    Looks up the base name in BASE_MODEL_DISPLAY_NAMES and appends variant
    suffixes (+I, +T) detected from the filename. Falls back to the raw
    model name for unknown models.
    """
    # Priority: match known base names first (longest match wins)
    sorted_bases = sorted(BASE_MODEL_DISPLAY_NAMES.keys(), key=len, reverse=True)
    for base_key in sorted_bases:
        if model_name.startswith(base_key):
            rest = model_name[len(base_key):]
            display_name = BASE_MODEL_DISPLAY_NAMES[base_key]
            suffix = ''
            if '_indicators' in rest:
                suffix += '+I'
            if '_thinking' in rest:
                suffix += '+T'
            return display_name + suffix

    # Unknown model: parse suffix directly from name
    suffix_map = [('_indicators', '+I'), ('_thinking', '+T')]
    display_name = model_name
    suffix = ''
    for key, token in suffix_map:
        if display_name.endswith(key):
            display_name = display_name[: -len(key)]
            suffix += token

    # Fallback: use original name if display name resolves to empty string
    if display_name.strip() == '':
        display_name = model_name

    return display_name + suffix

# ---------------------------------------------------------
# ETL AND AGGREGATION
# ---------------------------------------------------------

def run_analysis(suffix=""):
    """Parse JSON result files for one run and export to Excel.

    Loads all JSON files matching the given suffix, maps assessment strings
    to binary y_pred labels, computes justification word counts, and writes
    a combined Excel file to the results folder.
    """
    output_file = os.path.join(RESULTS_FOLDER, f'results{suffix}.xlsx')
    print(f"--- JSON extraction for {suffix} ---")
    json_files = glob.glob(os.path.join(JSON_FOLDER, f'*{suffix}.json'))

    if not json_files: return

    all_data = []
    for file_path in json_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f: data = json.load(f)
            df_t = pd.DataFrame(data)
            df_t['model'] = os.path.splitext(os.path.basename(file_path))[0]
            df_t['video_id'] = df_t['video_id'].astype(str).str.replace(r'(?i)\.mp4$', '', regex=True)
            if 'justification' in df_t.columns:
                df_t['justification_length'] = df_t['justification'].apply(get_word_count)
            all_data.append(df_t)
        except Exception as e:
            print(f" [WARN] Error loading {file_path}: {e}")

    if not all_data: return

    df_all = pd.concat(all_data, ignore_index=True)
    df_all['y_pred'] = df_all['assessment'].map({"Real": 0, "real": 0, "Fake": 1, "fake": 1, 0: 0, 1: 1})
    df_all.to_excel(output_file, index=False)
    print(f" saved: {output_file}")

def run_aggregation_and_benchmark():
    """Aggregate per-run result files and compute benchmark metrics.

    Part 1 merges individual run Excel files and attaches ground truth.
    Part 2 computes accuracy, F1, precision, recall, and AUC at multiple
    confidence thresholds and exports LaTeX tables.
    """
    print("\n=== Aggregation & Benchmarking ===")
    
    # --- PART 1: AGGREGATION ---
    dfs = {}
    
    # Load individual run result files
    for suffix in RUN_SUFFIXES:
        try:
            df = pd.read_excel(os.path.join(RESULTS_FOLDER, f'results{suffix}.xlsx'))
            
            # Strip run suffix to create merge key
            df['base_model'] = df['model'].str.replace(rf'{suffix}$', '', regex=True)

            # Define the order
            cols = list(df.columns)
            if 'video_id' in cols and 'base_model' in cols:
                other_cols = [c for c in cols if c not in ['video_id', 'base_model']]
                df = df[['video_id', 'base_model'] + other_cols]

            # Rename non-key columns with run suffix before merge
            merge_keys = ['video_id', 'base_model']
            rename_map = {c: f'{c}{suffix}' for c in df.columns if c not in merge_keys}
            dfs[suffix] = df.rename(columns=rename_map)
            
        except FileNotFoundError: 
            print(f"WARNING: results{suffix}.xlsx not found.")
            return

    # Merge all runs on video_id + base_model
    df_final = dfs[RUN_SUFFIXES[0]]
    for suffix in RUN_SUFFIXES[1:]:
        df_final = pd.merge(df_final, dfs[suffix], on=['video_id', 'base_model'], how='outer')

    # Attach ground truth labels and metadata
    try:
        df_info = pd.read_excel(INFO_DATEI)
        df_info['video_id'] = df_info['video_id'].astype(str)
        df_final = pd.merge(df_final, df_info, on='video_id', how='left')

        if 'deepfake' in df_final.columns:
            df_final['y_true'] = df_final['deepfake'].map({"Real": 0, "real": 0, "Fake": 1, "fake": 1, 0: 0, 1: 1})
    except Exception as e:
        print(f" [WARN] Ground truth could not be loaded: {e}")
    
    df_final.to_excel(SUMMARIZED_FILE, index=False)
    print(f" {SUMMARIZED_FILE} created.")

    # --- PART 2: BENCHMARKING ---
    print(" -> Computing metrics (Mean ± Std) for various thresholds...")
    results = []
    thresholds = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]

    for run_label, df_run in iterate_runs(df_final):
        for model_name, group in df_run.groupby('base_model'):
            
            # Extract predicted probabilities if available
            y_score = None
            if 'probability_fake' in group.columns:
                y_score = pd.to_numeric(group['probability_fake'], errors='coerce').fillna(0)
                if y_score.max() > 1.0: y_score = y_score / 100.0
            
            # Evaluate at each confidence threshold
            for threshold in thresholds:
                if y_score is not None:
                    y_pred_thresh = (y_score > threshold).astype(int)
                else:
                    # Fallback: binary predictions only valid at the default 0.5 threshold
                    if threshold == 0.5:
                        y_pred_thresh = group['y_pred']
                    else:
                        continue  

                # Compute metrics
                metrics = calculate_metrics(group['y_true'], y_pred_thresh, y_score)
                
                # Metadata
                metrics.update({
                    'Model': f"{model_name} ({run_label.replace('_', ' ')})", 
                    'Base_Model': model_name,
                    'Type': run_label.replace('_', ' '),
                    'Threshold': threshold,
                    'Videos': len(group)
                })
                results.append(metrics)

    # --- PART 3: REPORT GENERATION ---
    if not results:
        print(" No benchmark results.")
        return

    df_metrics = pd.DataFrame(results)

    # Map technical names to human-readable display names
    df_metrics['Display_Name'] = df_metrics['Base_Model'].map(get_plot_label)

    # A) Detailed per-run report
    cols_order = ['Model', 'Display_Name', 'Type', 'Threshold', 'Accuracy (%)', 'F1-Score (%)', 'Videos']
    cols_order = [c for c in cols_order if c in df_metrics.columns] + [c for c in df_metrics.columns if c not in cols_order]
    df_metrics[cols_order].to_excel(os.path.join(RESULTS_FOLDER, 'benchmark_detailed_runs.xlsx'), index=False)
    print(" benchmark_detailed_runs.xlsx created.")

    # B) Scientific report: mean +- std with auto-generated LaTeX tables
    metric_cols = ['Accuracy (%)', 'Precision (%)', 'Recall (%)', 'F1-Score (%)', 'ROC AUC']
    metric_cols = [c for c in metric_cols if c in df_metrics.columns]
    
    with pd.ExcelWriter(os.path.join(RESULTS_FOLDER, 'benchmark_scientific_report.xlsx')) as writer:
        for threshold in thresholds:
            sub_df = df_metrics[df_metrics['Threshold'] == threshold]
            if sub_df.empty:
                continue
                
            # Aggregate: mean and std across runs per model
            summary = sub_df.groupby('Base_Model')[metric_cols].agg(['mean', 'std'])
            summary.index = summary.index.map(get_plot_label)
            summary = summary.sort_index(key=lambda x: x.str.lower())

            # Scale ROC AUC from [0,1] to % for consistent display
            #if 'ROC AUC' in summary.columns.get_level_values(0):
            #    summary[('ROC AUC', 'mean')] *= 100
            #    summary[('ROC AUC', 'std')]  *= 100
            #    summary = summary.rename(columns={'ROC AUC': 'ROC AUC (%)'}, level=0)
            #display_metric_cols = ['ROC AUC (%)' if m == 'ROC AUC' else m for m in metric_cols]
            display_metric_cols = metric_cols
            summary = summary.round(2)

            summary.to_excel(writer, sheet_name=f'Threshold_{threshold}')

            # Auto-generate LaTeX table for this threshold
            # Identify best models for bold formatting  # 'mean')
            idx_max_acc = summary[('Accuracy (%)', 'mean')].idxmax()
            idx_max_f1 = summary[('F1-Score (%)', 'mean')].idxmax()

            latex_df = pd.DataFrame(index=summary.index)

            for metric in display_metric_cols:
                if metric in summary.columns.get_level_values(0):
                    means = summary[(metric, 'mean')].map('{:.2f}'.format).str.replace('.', '{,}')
                    stds = summary[(metric, 'std')].map('{:.2f}'.format).str.replace('.', '{,}')
                    
                    formatted_cells = []
                    for idx in summary.index:
                        # Bold the best accuracy and F1 scores
                        is_best_acc = (metric == 'Accuracy (%)' and idx == idx_max_acc)
                        is_best_f1 = (metric == 'F1-Score (%)' and idx == idx_max_f1)
                        
                        if is_best_acc or is_best_f1:
                            cell_text = f"$\\mathbf{{{means[idx]} \\pm {stds[idx]}}}$"
                        else:
                            # Standard format
                            cell_text = f"${means[idx]} \\pm {stds[idx]}$"
                        
                        formatted_cells.append(cell_text)
                    
                    # Escape special LaTeX characters in column names
                    safe_metric_name = metric.replace('%', r'\%')
                    latex_df[safe_metric_name] = formatted_cells

            latex_df = latex_df.reset_index()
            latex_df.rename(columns={latex_df.columns[0]: 'Base Model'}, inplace=True)

            filename = os.path.join(RESULTS_FOLDER, f'benchmark_results_{threshold}.tex')
            col_format = 'l' + 'c' * (len(latex_df.columns) - 1)
            latex_df.to_latex(filename, escape=False, index=False, column_format=col_format)
            print(f" LaTeX file for threshold {threshold} created: {filename}")

    print("\n=== Generating F1-Score heatmap for all models ===")

    df_metrics['Threshold'] = pd.to_numeric(df_metrics['Threshold'])
    df_metrics['F1-Score (%)'] = pd.to_numeric(df_metrics['F1-Score (%)'])

    # Map technical model names to display labels
    df_metrics['Clean_Name'] = df_metrics['Base_Model'].apply(get_plot_label)

    # Pivot: rows=models, columns=thresholds
    pivot_df = df_metrics.pivot_table(
        index='Clean_Name', 
        columns='Threshold',
        values='F1-Score (%)',
        aggfunc='mean'
    )

    # Enforce canonical family x variant ordering
    familien = sorted(set(BASE_MODEL_DISPLAY_NAMES.values()), key=str.lower)
    
    sorted_list = []
    for fam in familien:
        for var in VARIANT_ORDER:
            name = f"{fam}{var}"
            if name in pivot_df.index:
                sorted_list.append(name)
                
    # Apply ordering with fallback for unrecognised model names
    remaining = [x for x in pivot_df.index if x not in sorted_list]
    pivot_df = pivot_df.reindex(sorted_list + remaining)

    plt.figure(figsize=(10, 8)) 
    
    ax = sns.heatmap(
        pivot_df, 
        annot=True,       
        fmt=".1f",        
        cmap="YlGnBu",    
        cbar_kws={'label': 'F1-Score (%)'},
        linewidths=.5,    
        vmin=0, vmax=100  
    )

    # Add white separator lines between model families for visual grouping
    y_lines = []
    current_fam = None
    for i, name in enumerate(pivot_df.index):
        # Extract family name from the first word of the display label
        fam = str(name).split()[0] 
        if current_fam and fam != current_fam:
            y_lines.append(i)
        current_fam = fam

    if y_lines:
        ax.hlines(y_lines, *ax.get_xlim(), colors='white', linewidth=3)

    plt.xlabel('Klassifikations-Schwellenwert')
    plt.ylabel('') 
    
    plt.tight_layout()

    heatmap_filename = 'f1_threshold_heatmap.png'
    try:
        save_path = os.path.join(base_plot_folder, heatmap_filename)
    except NameError:
        save_path = heatmap_filename
        
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

    print(f" -> {heatmap_filename} generated.")

# ---------------------------------------------------------
# DATA LOADING AND RUN ITERATION
# ---------------------------------------------------------

def load_master_data():
    """Load aggregated results and metadata into a single master DataFrame.

    Reads the summarised Excel file, merges dataset metadata from INFO_DATEI,
    and derives the y_true column from the deepfake label.
    Returns None if the summarised file does not yet exist.
    """
    print("\n--- MASTER DATA LOADER ---")
    if not os.path.exists(SUMMARIZED_FILE):
        print(f"WARNING: {SUMMARIZED_FILE} does not exist yet.")
        return None

    print(" -> Loading aggregated results...")
    df = pd.read_excel(SUMMARIZED_FILE)
    df['video_id'] = df['video_id'].astype(str)

    if os.path.exists(INFO_DATEI):
        df_info = pd.read_excel(INFO_DATEI)
        df_info['video_id'] = df_info['video_id'].astype(str)

        # Only merge metadata columns not already present in results
        new_cols = [c for c in df_info.columns
                    if c != 'video_id' and c not in df.columns]

        if new_cols:
            print(f" -> Merging metadata from {INFO_DATEI}: {new_cols}")
            df = pd.merge(df, df_info[['video_id'] + new_cols],
                          on='video_id', how='left')
        else:
            print(f" -> All metadata already present, no merge needed.")

        if 'y_true' not in df.columns and 'deepfake' in df.columns:
            df['y_true'] = df['deepfake'].map(
                {"Real": 0, "real": 0, "Fake": 1, "fake": 1, 0: 0, 1: 1}
            )
    else:
        print(f"WARNING: {INFO_DATEI} missing! Analyses will be incomplete.")

    print(f"Data loaded: {len(df)} rows, {len(df.columns)} columns.")
    return df

def iterate_runs(df_master):
    """Yield a prepared DataFrame for each run.

    Strips run suffixes from column names so all downstream functions access
    predictions via consistent names (y_pred, justification, etc.).
    Yields (run_label, df_run) tuples.
    """
    for suffix in RUN_SUFFIXES:
        run_label = f"Run{suffix}"
        col_pred = f'y_pred{suffix}'
        
        if col_pred not in df_master.columns:
            continue
            
        # Select base info, metadata, and run-specific columns
        cols_base = ['video_id', 'base_model', 'y_true'] + [c for c in META_COLS if c in df_master.columns]
        
        # Identify run-specific columns by suffix
        cols_run = [c for c in df_master.columns if c.endswith(suffix)]
        
        df_run = df_master[cols_base + cols_run].copy()
        
        # Strip run suffix for uniform column access in all downstream functions
        rename_dict = {c: c[:-len(suffix)] for c in cols_run}
        # Ensure y_pred is always available under a consistent name
        rename_dict[col_pred] = 'y_pred' 
        
        df_run = df_run.rename(columns=rename_dict)
        
        # Drop rows with missing labels or predictions
        df_run = df_run.dropna(subset=['y_true', 'y_pred'])
        
        yield run_label, df_run


# ---------------------------------------------------------
# ANALYSIS FUNCTIONS
# ---------------------------------------------------------

def generate_plots(df_master):
    """Generate confusion matrices and ROC curves for every model and run.

    Creates one confusion matrix heatmap and, where probability scores are
    available, one ROC curve per model. Saves all plots to the per-run
    subdirectory under the base plot folder.
    """
    print("\n=== Generating Plots (Per Run) ===")

    for run_label, df_run in iterate_runs(df_master):
        print(f"Plots for {run_label}...")
        run_folder = os.path.join(base_plot_folder, run_label)
        os.makedirs(run_folder, exist_ok=True)

        for model_name, group in df_run.groupby('base_model'):
            # Confusion Matrix
            cm = confusion_matrix(group['y_true'], group['y_pred'], labels=[0, 1])
            plt.figure(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, xticklabels=['Real', 'Fake'], yticklabels=['Real', 'Fake'])
            plot_label = get_plot_label(model_name)
            plt.title(f'Konfusionsmatrix: {plot_label}')
            plt.xlabel('Vorhergesagte Klasse')
            plt.ylabel('Wahre Klasse')
            plt.tight_layout()
            plt.savefig(os.path.join(run_folder, f'CM_{model_name}.png'))
            plt.close()

            # ROC curve (only when probability scores are available)
            if 'probability_fake' in group.columns:
                y_prob = pd.to_numeric(group['probability_fake'], errors='coerce').fillna(0)
                if y_prob.max() > 1.0: y_prob = y_prob / 100.0
                fpr, tpr, _ = roc_curve(group['y_true'], y_prob)
                roc_auc_val = auc(fpr, tpr)
                plt.figure(figsize=(6, 6))
                plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC-Kurve (AUC = {roc_auc_val:.2f})')
                plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate')
                plt.ylabel('True Positive Rate')
                plt.title(f'ROC: {plot_label}')
                plt.legend(loc="lower right")
                plt.tight_layout()
                plt.savefig(os.path.join(run_folder, f'ROC_{model_name}.png'))
                plt.close()

def run_global_baseline_roc_analysis(df_master):
    """Plot aggregated ROC curves for all baseline models across all three runs."""
    print("\n=== Global Baseline ROC Analysis (Aggregated) ===")
    
    plt.figure(figsize=(10, 8))
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Zufallsniveau (AUC = 0.5)')
    
    agg_folder = os.path.join(base_plot_folder, 'Aggregated')
    os.makedirs(agg_folder, exist_ok=True)

    has_data = False
    
    # Baseline models only (no +I / +T variants)
    for tech_base_name, display_name in BASE_MODEL_DISPLAY_NAMES.items():
        model_group = df_master[df_master['base_model'] == tech_base_name]
        
        if model_group.empty:
            continue
            
        # Per-run ROC curves → averaged curve + mean AUC (consistent with benchmark)
        per_run_fprs = []
        per_run_tprs = []
        per_run_aucs = []
        y_true_vec   = model_group['y_true'].tolist()

        for suffix in RUN_SUFFIXES:
            prob_col = f'probability_fake{suffix}'
            if prob_col not in model_group.columns:
                continue
            probs = pd.to_numeric(model_group[prob_col], errors='coerce').fillna(0)
            if probs.max() > 1.0:
                probs = probs / 100.0
            try:
                fpr_r, tpr_r, _ = roc_curve(y_true_vec, probs.tolist())
                per_run_fprs.append(fpr_r)
                per_run_tprs.append(tpr_r)
                per_run_aucs.append(auc(fpr_r, tpr_r))
            except Exception:
                pass

        if per_run_aucs:
            has_data = True
            # Interpolate each run's TPR to a shared FPR grid, then average
            mean_fpr  = np.linspace(0, 1, 200)
            mean_tpr  = np.mean(
                [np.interp(mean_fpr, fpr_r, tpr_r)
                 for fpr_r, tpr_r in zip(per_run_fprs, per_run_tprs)],
                axis=0)
            roc_auc_val = float(np.mean(per_run_aucs))

            color = get_model_color(tech_base_name)
            plt.plot(mean_fpr, mean_tpr, color=color, lw=3,
                     label=f'{display_name} (AUC = {roc_auc_val:.2f})')

    if has_data:
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate (FPR)')
        plt.ylabel('True Positive Rate (TPR / Recall)')
        plt.title('ROC: Basis-Modelle', fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        
        save_path = os.path.join(agg_folder, 'Global_Baseline_ROC_Comparison.png')
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f" -> Aggregated baseline ROC plot saved: {save_path}")
    else:
        print(" -> No probability data found for ROC plot.")


def run_family_variant_roc_comparison(df_master):
    """
    Generates one ROC figure per model family showing all four prompt variants.
    """   
    print("\n=== Family Variant ROC Comparison (Aggregated) ===")
    
    family_folder = os.path.join(base_plot_folder, 'Family_Comparison')
    os.makedirs(family_folder, exist_ok=True)

    # Extract family names
    all_families = sorted(set(BASE_MODEL_DISPLAY_NAMES.values()), key=str.lower)
    
    for fam in all_families:
        plt.figure(figsize=(8, 7))
        plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Zufallsniveau')
        
        has_plot_data = False
        
        # Find all model variants belonging to this family
        model_variants_in_fam = [
            m for m in df_master['base_model'].unique() 
            if fam in get_plot_label(m)
        ]
        
        # Sort variants by canonical VARIANT_ORDER
        model_variants_in_fam.sort(key=lambda x: next((i for i, v in enumerate(VARIANT_ORDER) if v in get_plot_label(x)), 99))

        for tech_model_name in model_variants_in_fam:
            model_rows = df_master[df_master['base_model'] == tech_model_name]

            per_run_fprs, per_run_tprs, per_run_aucs = [], [], []
            for r_suffix in RUN_SUFFIXES:
                prob_col = f'probability_fake{r_suffix}'
                if prob_col not in model_rows.columns:
                    continue
                temp_df = model_rows.dropna(subset=['y_true', prob_col])
                if temp_df.empty:
                    continue
                probs = pd.to_numeric(temp_df[prob_col], errors='coerce').fillna(0)
                if probs.max() > 1.0:
                    probs = probs / 100.0
                y_true_run = temp_df['y_true'].astype(int).tolist()
                if len(np.unique(y_true_run)) < 2:
                    continue
                try:
                    fpr_r, tpr_r, _ = roc_curve(y_true_run, probs.tolist())
                    per_run_fprs.append(fpr_r)
                    per_run_tprs.append(tpr_r)
                    per_run_aucs.append(auc(fpr_r, tpr_r))
                except Exception:
                    pass

            if per_run_aucs:
                has_plot_data = True
                mean_fpr = np.linspace(0, 1, 200)
                mean_tpr = np.mean([np.interp(mean_fpr, fpr_r, tpr_r)
                                    for fpr_r, tpr_r in zip(per_run_fprs, per_run_tprs)], axis=0)
                roc_auc_val = float(np.mean(per_run_aucs))
                color = get_model_color(tech_model_name)
                label = get_plot_label(tech_model_name)
                plt.plot(mean_fpr, mean_tpr, color=color, lw=2.5,
                         label=f'{label} (AUC = {roc_auc_val:.2f})')

        if has_plot_data:
            plt.xlim([0.0, 1.0])
            plt.ylim([0.0, 1.05])
            plt.xlabel('False Positive Rate (FPR)')
            plt.ylabel('True Positive Rate (TPR)')
            plt.title(f'ROC: {fam}', fontweight='bold')
            plt.legend(loc="lower right")
            plt.grid(alpha=0.2)
            plt.tight_layout()
            
            plt.savefig(os.path.join(family_folder, f'ROC_Comparison_{fam}.png'), dpi=250)
            plt.close()
            print(f" -> Plot created for family: {fam}")
        else:
            plt.close()
            print(f" -> No valid data found for family {fam}.")

def run_feature_importance_analysis(df_master):
    """Visualise the relationship between video metadata features and model outcomes.

    Uses normalised stacked bar charts for categorical features and
    box-strip plots for numerical features (e.g. video_length).
    A Random Forest is not used here due to the small sample size (N=50).
    Restricted to baseline models only.
    """
    print("\n=== Feature Importance (Stacked Bar + Swarm, Per Run & Feature) ===")

    baseline_keys = [k for k in BASE_MODEL_DISPLAY_NAMES
                     if '_indicators' not in k and '_thinking' not in k]

    # ── shared plot helpers ───────────────────────────────────────────────────

    def _plot_swarm(feat, models, df_long, save_dir, title):
        """Box/strip plot for numeric features. df_long must have Model/feat/Outcome cols."""
        n = len(models)
        palette = {'Korrekt': '#2ca02c', 'Fehler': '#d62728'}
        fig, axes_grid = plt.subplots(1, n, figsize=(2.5 * n, 4.5),
                                      sharey=True, squeeze=False)
        for idx, (ax, model) in enumerate(zip(axes_grid.flatten(), models)):
            sub = df_long[df_long['Model'] == model].dropna(subset=[feat])
            sns.boxplot(data=sub, x='Outcome', y=feat, ax=ax, palette=palette,
                        width=0.4, order=['Korrekt', 'Fehler'],
                        showfliers=False, linewidth=1.2)
            sns.stripplot(data=sub, x='Outcome', y=feat, ax=ax, palette=palette,
                          size=4, alpha=0.7, jitter=True, order=['Korrekt', 'Fehler'])
            ax.set_title(model, fontweight='bold')
            ax.set_xlabel('')
            ax.set_ylabel(FEAT_LABELS.get(feat, feat) if idx == 0 else '')
        for ax in axes_grid.flatten()[n:]:
            ax.set_visible(False)
        fig.suptitle(title, fontweight='bold')
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, f'Swarm_{feat}.png'), dpi=300, bbox_inches='tight')
        plt.close()

    def _plot_stacked_bar(feat, models, prop_dfs, categories, save_dir, title):
        """Stacked bar chart for categorical features.

        prop_dfs: dict {model_name: DataFrame(index=Group,
                        columns=['Korrekt','Fehler','N','Std'])}
        Error bars are drawn when Std > 0.
        """
        max_label_len = max(len(c) for c in categories)
        n_cats = len(categories)
        if max_label_len <= 5:
            tick_rotation, tick_ha, bottom_margin = 0, 'center', 0.20
        elif max_label_len <= 18:
            tick_rotation, tick_ha, bottom_margin = 45, 'right', 0.40
        else:
            tick_rotation, tick_ha, bottom_margin = 90, 'right', 0.52
        fig_height = 5.5 if n_cats > 6 else 4.5
        n = len(models)
        fig, axes_grid = plt.subplots(1, n, figsize=(2.5 * n, fig_height), squeeze=False)
        axes = axes_grid.flatten()
        for idx, (ax, model) in enumerate(zip(axes, models)):
            df_prop = prop_dfs[model]
            df_prop[['Korrekt', 'Fehler']].plot(
                kind='bar', stacked=True, ax=ax,
                color=['#2ca02c', '#d62728'],
                edgecolor='white', linewidth=0.5, legend=False)
            for i, row in enumerate(df_prop.itertuples()):
                if row.Std > 0:
                    ax.errorbar(i, row.Korrekt, yerr=row.Std,
                                fmt='none', color='black', capsize=4,
                                linewidth=1.5, zorder=5)
            if n_cats <= 6:
                for i, row in enumerate(df_prop.itertuples()):
                    ax.text(i, 103, f'n={int(row.N)}', ha='center', va='bottom',
                            fontsize=12, color='gray')
            ax.set_title(model, fontweight='bold', pad=6)
            ax.set_xlabel('')
            ax.set_ylabel('Anteil (%)' if idx == 0 else '')
            ax.set_ylim(0, 118)
            ax.axhline(50, color='gray', linewidth=0.8, linestyle='--', alpha=0.6)
            ax.set_xticklabels([CAT_LABELS.get(t.get_text(), t.get_text())
                                 for t in ax.get_xticklabels()])
            plt.setp(ax.get_xticklabels(), rotation=tick_rotation, ha=tick_ha)
            if idx > 0:
                ax.tick_params(left=False)
                ax.yaxis.set_ticklabels([])
                ax.spines['left'].set_visible(False)
        for ax in axes[n:]:
            ax.set_visible(False)
        plt.subplots_adjust(top=0.82, bottom=bottom_margin,
                            left=0.10, right=0.98, wspace=0.05)
        fig.suptitle(title, fontweight='bold')
        plt.savefig(os.path.join(save_dir, f'StackedBar_{feat}.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()

    # ── PER-RUN ──────────────────────────────────────────────────────────────

    for run_label, df_run in iterate_runs(df_master):
        print(f" -> {run_label}...")
        save_dir = os.path.join(base_plot_folder, run_label, 'Feature_Importance')
        os.makedirs(save_dir, exist_ok=True)

        df_run = df_run[df_run['base_model'].isin(baseline_keys)].copy()
        df_run['Outcome'] = (df_run['y_pred'] == df_run['y_true']).map(
            {True: 'Korrekt', False: 'Fehler'})
        df_run['Model'] = df_run['base_model'].apply(get_plot_label)

        if df_run.empty:
            print(f"    No baseline data for {run_label}.")
            continue

        models_ordered = sorted(df_run['Model'].unique(), key=str.lower)

        for feat in META_COLS:
            if feat not in df_run.columns:
                continue
            is_numeric = (pd.api.types.is_numeric_dtype(df_run[feat])
                          and df_run[feat].nunique() > 2)
            if is_numeric:
                _plot_swarm(feat, models_ordered, df_run, save_dir,
                            f'{run_label} – Verteilung „{FEAT_LABELS.get(feat, feat)}" nach Klassifikationsergebnis')
            else:
                categories = sorted(df_run[feat].dropna().unique().astype(str))
                prop_dfs = {}
                for model in models_ordered:
                    sub = df_run[df_run['Model'] == model].dropna(subset=[feat])
                    counts = (sub.groupby([feat, 'Outcome'], observed=False)
                              .size().unstack(fill_value=0).sort_index())
                    for col in ['Korrekt', 'Fehler']:
                        if col not in counts.columns:
                            counts[col] = 0
                    df_prop = counts.div(counts.sum(axis=1), axis=0) * 100
                    df_prop = df_prop[['Korrekt', 'Fehler']].copy()
                    df_prop['N']   = counts.sum(axis=1).astype(int)
                    df_prop['Std'] = 0.0
                    prop_dfs[model] = df_prop
                _plot_stacked_bar(feat, models_ordered, prop_dfs, categories, save_dir,
                                  f'{run_label} – Klassifikationsergebnis nach „{FEAT_LABELS.get(feat, feat)}"')

    # ── AVERAGED ACROSS RUNS ──────────────────────────────────────────────────

    print(" -> Alle_Runs (gemittelte Feature-Importance)...")
    pred_cols  = [f'y_pred{s}' for s in RUN_SUFFIXES]
    avail_pred = [c for c in pred_cols if c in df_master.columns]
    if len(avail_pred) >= 2:
        df_base_all = df_master[df_master['base_model'].isin(baseline_keys)].copy()
        df_base_all['Model'] = df_base_all['base_model'].apply(get_plot_label)
        models_avg  = sorted(df_base_all['Model'].unique(), key=str.lower)
        save_dir_avg = os.path.join(base_plot_folder, 'Alle_Runs', 'Feature_Importance')
        os.makedirs(save_dir_avg, exist_ok=True)

        for feat in META_COLS:
            if feat not in df_base_all.columns:
                continue
            is_numeric = (pd.api.types.is_numeric_dtype(df_base_all[feat])
                          and df_base_all[feat].nunique() > 2)
            if is_numeric:
                frames = []
                for col in avail_pred:
                    tmp = df_base_all[['Model', feat, 'y_true', col]].dropna().copy()
                    tmp['Outcome'] = (tmp[col] == tmp['y_true']).map(
                        {True: 'Korrekt', False: 'Fehler'})
                    frames.append(tmp[['Model', feat, 'Outcome']])
                df_long = pd.concat(frames, ignore_index=True)
                _plot_swarm(feat, models_avg, df_long, save_dir_avg,
                            f'Alle Runs – Verteilung „{FEAT_LABELS.get(feat, feat)}" nach Klassifikationsergebnis')
            else:
                categories = sorted(df_base_all[feat].dropna().unique().astype(str))
                prop_dfs = {}
                for model in models_avg:
                    sub = df_base_all[df_base_all['Model'] == model].dropna(subset=[feat])
                    rows = []
                    for group_val in categories:
                        grp = sub[sub[feat].astype(str) == group_val]
                        if grp.empty:
                            rows.append({'Group': group_val, 'Korrekt': 0.0,
                                         'Fehler': 100.0, 'N': 0, 'Std': 0.0})
                            continue
                        pcts = []
                        for col in avail_pred:
                            col_grp = grp.dropna(subset=[col])
                            if not col_grp.empty:
                                pcts.append(
                                    (col_grp[col] == col_grp['y_true']).mean() * 100)
                        mean_c = float(np.mean(pcts)) if pcts else 0.0
                        std_c  = float(np.std(pcts, ddof=1)) if len(pcts) >= 2 else 0.0
                        rows.append({'Group': group_val, 'Korrekt': mean_c,
                                     'Fehler': 100.0 - mean_c, 'N': len(grp), 'Std': std_c})
                    prop_dfs[model] = pd.DataFrame(rows).set_index('Group')
                _plot_stacked_bar(feat, models_avg, prop_dfs, categories, save_dir_avg,
                                  f'Alle Runs – Klassifikationsergebnis nach „{FEAT_LABELS.get(feat, feat)}" (Mittelwert)')


def run_feature_analysis(df_master):
    """Compute and plot per-model F1 scores broken down by each metadata feature.

    Iterates over all runs, models, and META_COLS features. Groups with fewer
    than 5 videos are skipped. Exports a combined Excel file and saves bar
    charts (≤3 groups) or heatmaps (>3 groups) per run and feature.
    """
    print("\n=== Feature Analysis (Per Run) ===")
    baseline_keys = [k for k in BASE_MODEL_DISPLAY_NAMES
                     if '_indicators' not in k and '_thinking' not in k]
    all_results = []

    for run_label, df_run in iterate_runs(df_master):
        for model_name, model_df in df_run[
                df_run['base_model'].isin(baseline_keys)].groupby('base_model'):
            for feat in META_COLS:
                if feat not in model_df.columns: continue
                
                for group_name, grp_data in model_df.groupby(feat, observed=False):
                    if len(grp_data) < 5: continue
                    m = calculate_metrics(grp_data['y_true'], grp_data['y_pred'])
                    m.update({'Run': run_label, 'Model': model_name, 'Display_Name': BASE_MODEL_DISPLAY_NAMES.get(model_name, model_name), 'Feature': feat, 'Group': str(group_name), 'Videos': len(grp_data)})
                    if 'ROC AUC' in m: del m['ROC AUC']
                    all_results.append(m)

    if all_results:
        df_res = pd.DataFrame(all_results)
        df_res = df_res.sort_values(['Run', 'Display_Name', 'Feature'])
        df_res.to_excel(os.path.join(RESULTS_FOLDER, 'feature_analysis.xlsx'), index=False)
        
        for run_label in df_res['Run'].unique():
            run_folder = os.path.join(base_plot_folder, run_label)
            os.makedirs(run_folder, exist_ok=True)
            run_data = df_res[df_res['Run'] == run_label]
            
            for feat in run_data['Feature'].unique():
                subset = run_data[run_data['Feature'] == feat]
                try:
                    pivot = subset.pivot(index='Display_Name', columns='Group', values='F1-Score (%)')
                    pivot.index = [get_plot_label(model) for model in pivot.index]
                    
                    # Choose plot type based on number of groups
                    n_groups = len(pivot.columns)
                    
                    if n_groups <= 3: 
                        df_plot = subset.copy()

                        df_plot['Model_Short'] = df_plot['Model'].apply(get_plot_label)

                        unique_models = df_plot['Model_Short'].unique()

                        color_dict = {m: get_model_color(m) for m in unique_models}

                        plt.figure(figsize=(12, 6))
                        sns.barplot(
                            data=df_plot, 
                            x='Group', 
                            y='F1-Score (%)', 
                            hue='Model_Short', 
                            palette=color_dict,
                            hue_order=sorted(unique_models, key=str.lower),
                            edgecolor='black'
                        )

                        
                        plt.title(f'{run_label}: {FEAT_LABELS.get(feat, feat)} – F1-Score nach Gruppe')
                        plt.ylabel('F1-Score (%)')
                        plt.xlabel('')
                        ax_bar = plt.gca()
                        ax_bar.set_xticklabels([CAT_LABELS.get(t.get_text(), t.get_text())
                                                for t in ax_bar.get_xticklabels()])
                        plt.ylim(0, 100)
                        plt.legend(title='Modell', bbox_to_anchor=(1.05, 1), loc='upper left')
                        plt.grid(axis='y', linestyle='--', alpha=0.7)
                        plt.tight_layout()
                        plt.savefig(os.path.join(run_folder, f'Feature_Analysis_{feat}_Bar.png'))
                        plt.close()

                    else:
                        plt.figure(figsize=(10, len(pivot)*0.5 + 2))
                        pivot.columns = [CAT_LABELS.get(c, c) for c in pivot.columns]
                        sns.heatmap(pivot, annot=True, cmap='RdYlGn', fmt='.1f', vmin=0, vmax=100)
                        plt.title(f'{run_label}: {FEAT_LABELS.get(feat, feat)} – F1-Score nach Gruppe')
                        plt.tight_layout()
                        plt.savefig(os.path.join(run_folder, f'Feature_Analysis_{feat}_Heatmap.png'))
                        plt.close()
                except Exception as e:
                    print(f" [WARN] Feature plot for '{feat}' failed: {e}")

        # ── AVERAGED ACROSS RUNS ──────────────────────────────────────────
        print(" -> Alle_Runs: gemittelte Feature-Analyse...")
        save_dir_avg = os.path.join(base_plot_folder, 'Alle_Runs')
        os.makedirs(save_dir_avg, exist_ok=True)

        df_avg = (df_res.groupby(['Model', 'Feature', 'Group'])['F1-Score (%)']
                  .agg(['mean', 'std'])
                  .reset_index()
                  .rename(columns={'mean': 'Mean', 'std': 'Std'}))
        df_avg['Display_Name'] = df_avg['Model'].apply(get_plot_label)
        df_avg['Std'] = df_avg['Std'].fillna(0)

        for feat in df_avg['Feature'].unique():
            subset = df_avg[df_avg['Feature'] == feat]
            try:
                pivot_mean = subset.pivot(index='Display_Name', columns='Group', values='Mean')
                pivot_std  = subset.pivot(index='Display_Name', columns='Group', values='Std')
                pivot_mean = pivot_mean.sort_index(key=lambda x: x.str.lower())
                pivot_std  = pivot_std.reindex(pivot_mean.index).fillna(0)
                n_groups   = len(pivot_mean.columns)

                if n_groups <= 3:
                    groups   = list(pivot_mean.columns)
                    models_p = list(pivot_mean.index)
                    x        = np.arange(len(groups))
                    width    = 0.8 / len(models_p) if models_p else 0.8
                    fig, ax  = plt.subplots(figsize=(12, 6))
                    for i, model in enumerate(models_p):
                        means = [pivot_mean.loc[model, g] if g in pivot_mean.columns else 0
                                 for g in groups]
                        stds  = [pivot_std.loc[model, g] if g in pivot_std.columns else 0
                                 for g in groups]
                        ax.bar(x + i * width, means, width,
                               label=model, color=get_model_color(model),
                               edgecolor='black',
                               yerr=stds, capsize=3, error_kw={'elinewidth': 1})
                    ax.set_xticks(x + width * (len(models_p) - 1) / 2)
                    ax.set_xticklabels([CAT_LABELS.get(g, g) for g in groups])
                    ax.set_ylabel('F1-Score (%)')
                    ax.set_ylim(0, 105)
                    ax.set_title(f'Alle Runs: {FEAT_LABELS.get(feat, feat)} – F1-Score nach Gruppe (μ ± σ)')
                    ax.legend(title='Modell', bbox_to_anchor=(1.05, 1), loc='upper left')
                    ax.grid(axis='y', linestyle='--', alpha=0.7)
                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir_avg,
                                             f'Feature_Analysis_{feat}_Bar_Mean.png'))
                    plt.close()
                else:
                    annot = (pivot_mean.round(1).astype(str) + '\n±'
                             + pivot_std.round(1).astype(str))
                    pivot_mean.columns = [CAT_LABELS.get(c, c) for c in pivot_mean.columns]
                    plt.figure(figsize=(10, len(pivot_mean) * 0.5 + 2))
                    sns.heatmap(pivot_mean, annot=annot, cmap='RdYlGn', fmt='', vmin=0, vmax=100)
                    plt.title(f'Alle Runs: {FEAT_LABELS.get(feat, feat)} – F1-Score nach Gruppe (μ ± σ)')
                    plt.tight_layout()
                    plt.savefig(os.path.join(save_dir_avg,
                                             f'Feature_Analysis_{feat}_Heatmap_Mean.png'))
                    plt.close()
            except Exception as e:
                print(f" [WARN] Averaged feature plot for '{feat}' failed: {e}")

def run_fairness_analysis(df_master):
    """Test whether model performance differs significantly across demographic groups.

    For each run, model, and META_COLS feature, computes per-group accuracy and
    applies Fisher's Exact Test (small groups) or Chi² (larger groups) to detect
    statistically significant disparities. Exports results to Excel and saves
    grouped bar plots per feature.
    """
    print("\n=== Fairness Analysis (Per Run) ===")
    all_results = []

    for run_label, df_run in iterate_runs(df_master):
        print(f" -> {run_label}...")
        for model_name, model_df in df_run.groupby('base_model'):
            global_acc = accuracy_score(model_df['y_true'], model_df['y_pred'])
            
            for feat in META_COLS:
                if feat not in model_df.columns: continue
                
                for name in model_df[feat].dropna().unique():
                    g = model_df[model_df[feat] == name]
                    rest = model_df[model_df[feat] != name]
                    if len(g) < 5 or len(rest) < 5: continue
                    
                    acc_group = accuracy_score(g['y_true'], g['y_pred'])
                    tbl = [[(g['y_true']==g['y_pred']).sum(), (g['y_true']!=g['y_pred']).sum()],
                           [(rest['y_true']==rest['y_pred']).sum(), (rest['y_true']!=rest['y_pred']).sum()]]
                    
                    # Fisher for small groups or sparse cells; Chi² for larger datasets
                    if (len(g) < 30) or any(v < 5 for r in tbl for v in r):
                        _, p = fisher_exact(tbl); test = "Fisher"
                    else:
                        _, p, _, _ = chi2_contingency(tbl); test = "Chi2"

                    # Cramér's V (= phi for 2×2): effect size independent of n
                    a, b = tbl[0]; c, d = tbl[1]
                    n_tbl = a + b + c + d
                    denom = (a+b) * (c+d) * (a+c) * (b+d)
                    cramer_v = abs(a*d - b*c) / np.sqrt(denom) if denom > 0 else 0.0

                    all_results.append({
                        'Run': run_label, 'Model': model_name,
                        'Display_Name': BASE_MODEL_DISPLAY_NAMES.get(model_name, model_name),
                        'Feature': feat, 'Group': str(name),
                        'Accuracy (%)': round(acc_group*100, 1),
                        'Diff to Global': round((acc_group-global_acc)*100, 2),
                        'P-Value': round(p, 4), 'Test': test,
                        "Cramér's V": round(cramer_v, 3),
                    })

    if all_results:
        df_res = pd.DataFrame(all_results).sort_values(['Run', 'Display_Name', 'P-Value'])

        # BH-FDR correction per (model, run): family = all feature tests of one model
        # within one run, matching the research question "is model X fair?"
        adj_col = pd.Series(df_res['P-Value'].values.copy(), index=df_res.index)
        for (run, model), grp in df_res.groupby(['Run', 'Display_Name']):
            if len(grp) < 2:
                continue
            _, p_adj, _, _ = multipletests(grp['P-Value'], method='fdr_bh')
            adj_col.loc[grp.index] = p_adj
        df_res['P-Value-adj (BH)'] = adj_col.round(4)

        df_res.to_excel(os.path.join(RESULTS_FOLDER, 'fairness_analysis.xlsx'), index=False)
        
        # Heatmaps (Bias)
        for run_label in df_res['Run'].unique():
            run_folder = os.path.join(base_plot_folder, run_label)
            run_data = df_res[df_res['Run'] == run_label]
            
            for feat in run_data['Feature'].unique():
                try:
                    subset = run_data[run_data['Feature'] == feat]
                    pivot = subset.pivot(index='Display_Name', columns='Group', values='Diff to Global')
                    pivot.index = [get_plot_label(model) for model in pivot.index]
                    pivot.columns = [CAT_LABELS.get(c, c) for c in pivot.columns]
                    plt.figure(figsize=(10, len(pivot)*0.5 + 2))
                    sns.heatmap(pivot, annot=True, cmap='RdBu', center=0, fmt='.1f')
                    plt.title(f'{run_label}: Bias nach {FEAT_LABELS.get(feat, feat)}')
                    plt.tight_layout()
                    plt.savefig(os.path.join(run_folder, f'Fairness_Bias_{feat}.png'))
                    plt.close()
                except Exception as e:
                    print(f" [WARN] Fairness plot for '{feat}' failed: {e}")

        # ── AVERAGED ACROSS RUNS ──────────────────────────────────────────
        print(" -> Alle_Runs: gemittelte Bias-Heatmaps...")
        save_dir_avg = os.path.join(base_plot_folder, 'Alle_Runs')
        os.makedirs(save_dir_avg, exist_ok=True)

        df_avg_fair = (df_res.groupby(['Model', 'Feature', 'Group'])['Diff to Global']
                       .agg(['mean', 'std'])
                       .reset_index()
                       .rename(columns={'mean': 'Mean', 'std': 'Std'}))
        df_avg_fair['Display_Name'] = df_avg_fair['Model'].apply(get_plot_label)
        df_avg_fair['Std'] = df_avg_fair['Std'].fillna(0)

        for feat in df_avg_fair['Feature'].unique():
            try:
                subset     = df_avg_fair[df_avg_fair['Feature'] == feat]
                pivot_mean = subset.pivot(index='Display_Name', columns='Group', values='Mean')
                pivot_std  = subset.pivot(index='Display_Name', columns='Group', values='Std')
                pivot_mean = pivot_mean.sort_index(key=lambda x: x.str.lower())
                pivot_std  = pivot_std.reindex(pivot_mean.index).fillna(0)
                pivot_mean.columns = [CAT_LABELS.get(c, c) for c in pivot_mean.columns]
                pivot_std.columns  = pivot_mean.columns
                annot = (pivot_mean.round(1).astype(str) + '\n±'
                         + pivot_std.round(1).astype(str))
                plt.figure(figsize=(10, len(pivot_mean) * 0.5 + 2))
                sns.heatmap(pivot_mean, annot=annot, cmap='RdBu', center=0, fmt='')
                plt.title(f'Alle Runs: Bias nach {FEAT_LABELS.get(feat, feat)} (μ ± σ)')
                plt.tight_layout()
                plt.savefig(os.path.join(save_dir_avg, f'Fairness_Bias_{feat}_Mean.png'))
                plt.close()
            except Exception as e:
                print(f" [WARN] Averaged fairness plot for '{feat}' failed: {e}")

        # ── SUMMARY TABLE: significant subgroups ──────────────────────────
        print(" -> Summary: signifikante Subgruppen je Modell...")
        n_runs = df_res['Run'].nunique()

        summary = (df_res.groupby(['Model', 'Feature', 'Group'])
                   .agg(
                       Sig_Runs     = ('P-Value-adj (BH)', lambda x: (x < 0.05).sum()),
                       P_Min        = ('P-Value-adj (BH)', 'min'),
                       P_Max        = ('P-Value-adj (BH)', 'max'),
                       CramerV_Mean = ("Cramér's V",       'mean'),
                       Diff_Mean    = ('Diff to Global',   'mean'),
                   )
                   .reset_index())
        summary['Display_Name'] = summary['Model'].apply(get_plot_label)

        def _effect_label(v):
            if v >= 0.5: return 'groß'
            if v >= 0.3: return 'mittel'
            if v >= 0.1: return 'klein'
            return 'vernachlässigbar'
        summary['Effekt'] = summary['CramerV_Mean'].apply(_effect_label)

        # Remove deepfake_type (redundant with deepfake_category)
        summary = summary[summary['Feature'] != 'deepfake_type'].copy()

        # Identify truly binary features: exactly 2 unique groups across ALL models/runs
        # (global check prevents collapsing multi-category features that happen to have
        # only 2 groups surviving the n≥5 filter for one specific model)
        binary_features = {
            feat for feat in summary['Feature'].unique()
            if summary[summary['Feature'] == feat]['Group'].nunique() == 2
        }

        # Collapse binary features: both groups carry identical p/V → keep one row
        # labelled "A vs. B", retaining the group with larger |Diff_Mean|
        collapsed = []
        for (model, feat), grp in summary.groupby(['Model', 'Feature'], sort=False):
            if feat in binary_features and len(grp) == 2:
                row = grp.loc[grp['Diff_Mean'].abs().idxmax()].copy()
                labels = sorted(grp['Group'].tolist(), key=str.lower)
                row['Group'] = f"{labels[0]} vs. {labels[1]}"
                # Binary test is symmetric → Sig_Runs identical in both rows
                row['Sig_Runs'] = grp['Sig_Runs'].max()
                collapsed.append(row)
            else:
                for _, r in grp.iterrows():
                    collapsed.append(r)
        summary = pd.DataFrame(collapsed).reset_index(drop=True)

        # Threshold: significant in ≥ 2/3 runs (survives stricter scrutiny)
        summary_sig = (summary[summary['Sig_Runs'] >= 2]
                       .sort_values(['Sig_Runs', 'P_Min'], ascending=[False, True])
                       .reset_index(drop=True))

        summary_sig['Sign. Runs'] = (summary_sig['Sig_Runs'].astype(str)
                                     + f'/{n_runs}')
        summary_sig['p-Bereich']  = (summary_sig['P_Min'].map('{:.3f}'.format)
                                     + '–'
                                     + summary_sig['P_Max'].map('{:.3f}'.format))

        export_cols = {
            'Display_Name': 'Modell',
            'Feature':      'Feature',
            'Group':        'Gruppe',
            'Sign. Runs':   'Sign. Runs',
            'p-Bereich':    'p-Bereich',
            'CramerV_Mean': "Ø Cramér's V",
            'Effekt':       'Effektgröße',
            'Diff_Mean':    'Ø Δ Accuracy (%)',
        }
        df_export = (summary_sig[list(export_cols.keys())]
                     .rename(columns=export_cols)
                     .round({"Ø Cramér's V": 3, 'Ø Δ Accuracy (%)': 1}))
        df_export.to_excel(
            os.path.join(RESULTS_FOLDER, 'fairness_summary.xlsx'), index=False)

        # LaTeX export — 8 columns
        caption = (
            r'\caption{Signifikante Subgruppen der Fairness-Analyse '
            r'($p_{\text{adj}}<0{,}05$ in mind.\,2\,von\,' + str(n_runs) + r'\,Runs; '
            r'Benjamini-Hochberg-FDR-Korrektur je Run; '
            r'\textit{deepfake\_type} ausgenommen)}'
        )
        tex_lines = [
            r'\begin{table}[htbp]',
            r'\centering',
            r'\small',
            caption,
            r'\label{tab:fairness_summary}',
            r'\resizebox{\textwidth}{!}{%', 
            r'\begin{tabular}{lllccrrl}',
            r'\toprule',
            r'Modell & Feature & Gruppe & Sign.\,Runs & '
            r'$p$-Bereich & $\overline{V}$ & Effekt & '
            r'$\overline{\Delta}$\,Acc.\,(\%) \\',
            r'\midrule',
        ]

        for _, row in df_export.iterrows():
            cramer_col = "Ø Cramér's V"
            cramer_str = f"{float(row[cramer_col]):.3f}".replace('.', '{,}')
            diff_str   = f"{float(row['Ø Δ Accuracy (%)']):.1f}".replace('.', '{,}')
            p_range    = str(row['p-Bereich']).replace('.', '{,}')
            
            
            modell_str  = str(row['Modell']).replace('_', r'\_')
            feature_str = str(row['Feature']).replace('_', r'\_')
            gruppe_str  = str(row['Gruppe']).replace('_', r'\_')
            
            tex_lines.append(
                f"{modell_str} & {feature_str} & {gruppe_str} & "
                f"{row['Sign. Runs']} & {p_range} & "
                f"{cramer_str} & {row['Effektgröße']} & {diff_str} \\\\"
            )

        tex_lines += [
            r'\bottomrule', 
            r'\end{tabular}%',
            r'}',
            r'\end{table}'
        ]

        tex_path = os.path.join(RESULTS_FOLDER, 'fairness_summary.tex')
        with open(tex_path, 'w', encoding='utf-8') as fh:
            fh.write('\n'.join(tex_lines))

        print(f"    -> {len(summary_sig)} signifikante Subgruppen "
              f"exportiert (fairness_summary.xlsx / .tex)")


def run_intra_model_consistency_check(df_master):
    """Measure semantic consistency of model justifications across runs.

    Encodes each run's justifications with SBERT and computes pairwise
    cosine similarity. The consistency score per video is the mean across
    all run pairs — e.g. (1,2), (1,3), (2,3) for three runs.
    """
    print("\n=== Intra-Model Consistency Check (Stability) ===")
    
    # Dynamically build column names from RUN_SUFFIXES
    justification_cols = [f'justification{suffix}' for suffix in RUN_SUFFIXES]
    
    if not all(c in df_master.columns for c in justification_cols):
        fehlend = [c for c in justification_cols if c not in df_master.columns]
        print(f"WARNING: The following justification columns are missing: {fehlend}")
        return

    df_cons = df_master.dropna(subset=justification_cols + ['base_model', 'video_id']).copy()
    if df_cons.empty:
        print("No complete data available for consistency check.")
        return

    results = []
    
    # Calculation per model
    for model_name, group in df_cons.groupby('base_model'):
        
        # Encode justification texts with SBERT
        embeddings = []
        for col in justification_cols:
            texts = group[col].astype(str).tolist()
            emb = get_sbert().encode(texts, convert_to_tensor=True, show_progress_bar=False)
            embeddings.append(emb)
        
        # Compute pairwise cosine similarities across run combinations
        n_runs = len(embeddings)
        if n_runs < 2:
            print("WARNING: At least 2 runs are required for comparison.")
            return
            
        pairwise_sims = []
        # All pairwise combinations: (0,1), (0,2), (1,2) for 3 runs
        for i, j in itertools.combinations(range(n_runs), 2):
            sim = util.cos_sim(embeddings[i], embeddings[j]).diag().cpu().numpy()
            pairwise_sims.append(sim)
        
        # Average consistency per video across all run pairs
        avg_consistency = np.mean(pairwise_sims, axis=0)
        
        for vid, score in zip(group['video_id'], avg_consistency):
            results.append({
                'base_model': model_name,
                'video_id': vid,
                'Consistency_Score': score
            })

    if not results: return

    df_res = pd.DataFrame(results)
    df_res.to_excel(os.path.join(RESULTS_FOLDER, 'consistency_analysis_intra_model_raw.xlsx'), index=False)
    
    summary = df_res.groupby('base_model')['Consistency_Score'].agg(['mean', 'std']).sort_values('mean', ascending=False)
    summary.reset_index().to_excel(os.path.join(RESULTS_FOLDER, 'consistency_summary_per_model.xlsx'), index=False)
    print("\n--- Summary ---")
    print(summary)

    df_res['plot_label'] = df_res['base_model'].map(get_plot_label)

    # Plot 1: distribution of consistency scores
    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df_res, x='plot_label', y='Consistency_Score', hue='Consistency_Score', palette="Blues", legend=False)
    plt.title('Konsistenz der Begründungen: Verteilung (SBERT)')
    plt.ylabel('Konsistenz-Score')
    plt.ylim(0, 1.1)
    plt.xticks(rotation=45, ha='right', rotation_mode='anchor')
    plt.tight_layout()
    plt.savefig(os.path.join(base_plot_folder, 'Model_Consistency_Boxplot.png'))
    plt.close()

    # Plot 2: mean consistency with error bars
    plt.figure(figsize=(10, 6))
    x_pos = range(len(summary))
    summary.index = summary.index.map(get_plot_label)
    model_colors = [get_model_color(model) for model in summary.index]
    
    plt.bar(x_pos, summary['mean'], yerr=summary['std'], align='center', alpha=0.8, ecolor='black', capsize=10, color=model_colors)
    plt.xticks(x_pos, summary.index, rotation=45, ha='right', rotation_mode='anchor')
    plt.ylabel('Mittlere semantische Konsistenz (0–1)')
    plt.title('Vorhersage-Stabilität der Modelle (Mittelwert ± Std.-Abw.)')
    plt.ylim(0, 1.1)
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(base_plot_folder, 'Model_Consistency_BarChart_with_Std.png'))
    plt.close()
    
    print("Consistency plots (Boxplot & BarChart) saved.")




def analyze_region_coverage(df):
    """Audit how well KEYWORD_ANCHORS cover the actual justification vocabulary.

    Reports hit rates per anchor region and lists the most frequent
    uncovered keywords as candidates for anchor expansion.
    """
    justification_cols = [f'justification{s}' for s in RUN_SUFFIXES]
    justification_cols = [c for c in justification_cols if c in df.columns]
    if not justification_cols:
        print("No justification columns found.")
        return

    all_texts = pd.concat(
        [df[c].dropna().astype(str) for c in justification_cols]
    ).str.lower()
    total = len(all_texts)

    # Build a regex pattern per anchor region from comma-separated keyword strings
    #   e.g. "skin, cheek, forehead" → r'skin|cheek|forehead'
    region_patterns = {
        region: '|'.join(re.escape(t.strip()) for t in anchor_text.split(','))
        for region, anchor_text in KEYWORD_ANCHORS.items()
    }

    print("\n=== Region Coverage in Justifications ===")
    print(f"Total justifications: {total}\n")

    results = []
    for region, pattern in region_patterns.items():
        l2, l1 = KEYWORD_HIERARCHY.get(region, ('?', '?'))
        count = all_texts.str.contains(pattern, regex=True).sum()
        pct   = round(count / total * 100, 1)
        results.append({'Region (L3)': region, 'L2': l2, 'L1': l1,
                        'Treffer': count, 'Anteil (%)': pct})
        print(f"  [{l1:6} › {l2:12}] {region:<18} {count:>5}x  ({pct}%)")

    df_res = pd.DataFrame(results).sort_values('Anteil (%)', ascending=False)

    # Identify frequent keywords not covered by any anchor — candidates for expansion
    combined_pattern = '|'.join(f'(?:{p})' for p in region_patterns.values())
    cv = CountVectorizer(ngram_range=(1, 2), stop_words=DOMAIN_STOPS, min_df=5, max_features=500)
    try:
        mat = cv.fit_transform(all_texts)
        kw_counts = pd.DataFrame({
            'keyword': cv.get_feature_names_out(),
            'count':   mat.sum(axis=0).A1
        }).sort_values('count', ascending=False)

        kw_counts['covered'] = kw_counts['keyword'].str.contains(combined_pattern, regex=True)
        uncovered = kw_counts[~kw_counts['covered']].head(40)
        uncovered['Anteil (%)'] = (uncovered['count'] / total * 100).round(1)

        print("\n--- Top-40 uncovered frequent keywords ---")
        print("(Candidates for new anchors in KEYWORD_ANCHORS)\n")
        for _, row in uncovered.iterrows():
            print(f"  {row['keyword']:<35} {int(row['count']):>5}x  ({row['Anteil (%)']}%)")

        save_path = os.path.join(RESULTS_FOLDER, 'region_coverage.xlsx')
        with pd.ExcelWriter(save_path) as writer:
            df_res.to_excel(writer, sheet_name='Coverage', index=False)
            uncovered.to_excel(writer, sheet_name='Uncovered_Keywords', index=False)
        print(f"\n -> Results saved: {save_path}")
    except ValueError:
        save_path = os.path.join(RESULTS_FOLDER, 'region_coverage.xlsx')
        df_res.to_excel(save_path, index=False)

    return df_res


def export_keyword_inventory(df):
    """Extract all 1-to-3-gram keywords across all runs and save as Excel."""
    
    # Build column names dynamically from RUN_SUFFIXES
    justification_cols = [f'justification{suffix}' for suffix in RUN_SUFFIXES]
    
    justification_cols = [col for col in justification_cols if col in df.columns]
    if not justification_cols:
        print("ERROR: No 'justification_X' columns found in DataFrame.")
        return

    # Flatten justification texts from all runs into a single list
    texts = []
    for col in justification_cols:
        texts.extend(df[col].dropna().astype(str).tolist())
        
    if not texts: 
        print("No texts found for inventory.")
        return

    # Extract unigrams to trigrams 
    cv = CountVectorizer(ngram_range=(1, 3), stop_words=DOMAIN_STOPS, min_df=2)
    counts = cv.fit_transform(texts)
    
    inventory = pd.DataFrame({
        'keyword': cv.get_feature_names_out(),
        'count': counts.sum(axis=0).A1
    }).sort_values(by='count', ascending=False)
    
    save_path = os.path.join(RESULTS_FOLDER, 'keyword_inventory.xlsx')
    inventory.to_excel(save_path, index=False)
    print(f"Inventory saved: keyword_inventory.xlsx (based on {len(justification_cols)} runs)")
    return inventory


def cluster_keywords(inventory_df, output_filename='keyword_inventory_clustered.xlsx'):
    """Assign each keyword to its closest MARE anchor via SBERT cosine similarity.

    Level 3 is the nearest anchor; levels 2 and 1 are derived statically
    from KEYWORD_HIERARCHY. Keywords below a similarity threshold of 0.4
    fall back to General_Artifacts.

    Hierarchy:
        Frame -> Face (MARE regions), Body, Background
        Audio -> Voice, Lip_Sync
    """
    print(" -> Starting SBERT clustering")

    model = get_sbert()

    df = inventory_df.copy()

    region_names = list(KEYWORD_ANCHORS.keys())
    anchor_texts = list(KEYWORD_ANCHORS.values())

    # Encode anchor descriptions and all keywords, assign by cosine similarity
    region_embeddings  = model.encode(anchor_texts, convert_to_tensor=True)
    keyword_list       = df['keyword'].tolist()
    keyword_embeddings = model.encode(keyword_list, convert_to_tensor=True)

    cosine_scores = util.cos_sim(keyword_embeddings, region_embeddings)
    best_indices  = torch.argmax(cosine_scores, dim=1).tolist()
    confidences   = torch.max(cosine_scores, dim=1).values.tolist()

    # Assign each keyword to the closest anchor (level 3)
    df['level_3']    = [region_names[i] for i in best_indices]
    df['confidence'] = confidences

    # Low-confidence assignments (< 0.4) fall back to General_Artifacts  # 'General Artifacts'
    df.loc[df['confidence'] < 0.4, 'level_3'] = 'General_Artifacts'

    # Derive level 2 and level 1 from static hierarchy (fallback: Background/Frame)
    df['level_2'] = df['level_3'].map(
        lambda r: KEYWORD_HIERARCHY.get(r, ('Background', 'Frame'))[0]
    )
    df['level_1'] = df['level_3'].map(
        lambda r: KEYWORD_HIERARCHY.get(r, ('Background', 'Frame'))[1]
    )

    # Save ambiguous assignments for manual review
    scores_df = pd.DataFrame(
        cosine_scores.cpu().numpy(),
        columns=region_names,
        index=keyword_list
    )
    scores_df.index.name = 'keyword'
    scores_df['winner']     = df['level_3'].values
    scores_df['confidence'] = confidences
    ambiguous = scores_df[scores_df['confidence'] < 0.5].reset_index()
    if not ambiguous.empty:
        debug_path = os.path.join(RESULTS_FOLDER, 'debug_ambiguous_keywords.xlsx')
        ambiguous.to_excel(debug_path, index=False)
        print(f" -> {len(ambiguous)} ambiguous keywords saved: {debug_path}")

    df = df.sort_values(
        by=['level_1', 'level_2', 'level_3', 'confidence'],
        ascending=[True, True, True, False]
    )
    save_path = os.path.join(RESULTS_FOLDER, output_filename)
    df.to_excel(save_path, index=False)

    print(f"Keyword clustering complete. File saved: {save_path}")
    return df

# --- MODULE 2: HIERARCHICAL KEYWORD PLOTS ---

def _build_shared_vectorizer(groups: dict, max_features=150):
    """Fit a shared CountVectorizer on TP+FP texts, then transform all groups.
    METHODOLOGY: 
    The vectorizer is intentionally fitted exclusively on TP and FP texts, as these 
    represent the most analytically relevant cases for hallucination detection (deepfake indicators). 
    FN/TN are subsequently transformed into this established vector space.
    """
    # Fit vocabulary on TP+FP texts 
    fit_texts = groups.get('TP', []) + groups.get('FP', [])
    if not fit_texts:
        # Fallback: use all available texts
        fit_texts = [t for texts in groups.values() for t in texts]
    if not fit_texts:
        return None, {}
    cv = CountVectorizer(ngram_range=(1, 3), stop_words=DOMAIN_STOPS, max_features=max_features)
    try:
        cv.fit(fit_texts)
    except ValueError:
        return None, {}
    matrices = {}
    for name, texts in groups.items():
        if texts:
            matrices[name] = cv.transform(texts)
        else:
            matrices[name] = None
    return cv, matrices


def _counts_from_matrix(mat, cv, n_texts, normalize=False):
    """Reduces a sparse text x keyword count Matrix to a keyword→value DataFrame.

    normalize=True: percentage of texts that mention the keyword at least once
    (0-100), i.e. presence per text, not repeated mentions within one text.
    normalize=False: raw total mention count across all texts.
    """
    if mat is None or n_texts == 0:
        return pd.DataFrame(columns=['keyword', 'count'])
    if normalize:
        counts = (mat > 0).sum(axis=0).A1 / n_texts * 100
    else:
        counts = mat.sum(axis=0).A1
    return pd.DataFrame({'keyword': cv.get_feature_names_out(), 'count': counts})


def _build_lookup(clustered_df):
    """Builds a keyword→level_3/level_2/level_1 lookup table from clustered_df."""
    lookup = clustered_df[['keyword', 'level_3']].drop_duplicates('keyword').copy()
    lookup['level_2'] = lookup['level_3'].map(lambda r: KEYWORD_HIERARCHY.get(r, ('Background', 'Frame'))[0])
    lookup['level_1'] = lookup['level_3'].map(lambda r: KEYWORD_HIERARCHY.get(r, ('Background', 'Frame'))[1])
    return lookup


def _extract_texts(model_df):
    """Extracts TP/FP/FN/TN-Justification-Lists from a model DataFrame."""
    masks = {
        'TP': (model_df['y_true'] == 1) & (model_df['y_pred'] == 1),
        'FP': (model_df['y_true'] == 0) & (model_df['y_pred'] == 1),
        'FN': (model_df['y_true'] == 1) & (model_df['y_pred'] == 0),
        'TN': (model_df['y_true'] == 0) & (model_df['y_pred'] == 0),
    }
    return {k: model_df[m]['justification'].dropna().tolist() for k, m in masks.items()}


def plot_grouped_rates(df_kw, group_col, model_name, run_label, save_folder, level_name, top_n=20, xlim=None):
    """Grouped bar chart of the share of texts mentioning a keyword/region, per outcome group.

    Each group (TP/FP/FN/TN) has its own bar and its own denominator, because
    group sizes differ across models. A longer FP bar for 'Face' means the
    model mentions face keywords more often in false-positive texts.
    Values are percentages (0-100): for group_col='keyword' this is the share
    of texts mentioning that exact keyword; for aggregated levels (L1/L2/L3)
    it is averaged across the constituent keywords, so it stays on the same
    0-100 scale instead of growing with the number of keywords in a bucket.
    """
    cols = [c for c in ['TP', 'FP', 'FN', 'TN'] if c in df_kw.columns]
    df = df_kw.groupby(group_col)[cols].mean().reset_index()
    df['total'] = df[cols].sum(axis=1)
    df = df[df['total'] > 0].nlargest(top_n, 'total').sort_values('total')

    if df.empty:
        return

    plot_label = get_plot_label(model_name)
    safe_name  = re.sub(r'[^\w\-_]', '_', model_name)
    labels     = df[group_col].tolist()
    n_groups   = len(cols)
    bar_height = 0.25
    palette    = {'TP': '#2ca25f', 'FP': '#de2d26', 'FN': '#f59b00', 'TN': '#6baed6'}

    _, ax = plt.subplots(figsize=(10, max(4, len(df) * 0.7 + 1)))

    scale_ref = xlim if xlim is not None else df[cols].max().max()
    y = range(len(labels))
    for i, c in enumerate(cols):
        offsets = [pos + (i - n_groups / 2 + 0.5) * bar_height for pos in y]
        vals = df[c].values
        bars = ax.barh(offsets, vals, height=bar_height, color=palette[c], label=c)
        for bar, val in zip(bars, vals):
            if val > 0:
                ax.text(val + scale_ref * 0.01, bar.get_y() + bar.get_height() / 2,
                        f'{val:.1f}%', va='center', fontsize=12, color=palette[c])

    if xlim is not None:
        ax.set_xlim(0, xlim)

    ax.set_yticks(list(y))
    ax.set_yticklabels(labels, fontsize=13)
    ax.set_xlabel('Anteil der Texte mit Erwähnung (%)', fontsize=14)
    ax.set_title(f"{plot_label} | {run_label} | {level_name}", fontsize=15)
    ax.tick_params(axis='x', labelsize=13)
    ax.legend(loc='lower right', fontsize=13)
    ax.grid(axis='x', linestyle='--', alpha=0.3)
    plt.tight_layout()

    filename = f"{safe_name}_grouped_{level_name}_{run_label}.png"
    plt.savefig(os.path.join(save_folder, filename), dpi=200)
    plt.close()


def plot_diverging_bars(df_kw, group_col, model_name, run_label, save_folder, level_name, top_n=20, xlim=None):
    """Diverging bar chart: TP bars extend right (green), FP bars left (red).

    Immediately highlights which keywords are TP-characteristic vs FP-characteristic.
    Values are the percentage of texts mentioning the keyword/region (0-100);
    aggregated levels (L1/L2/L3) average across constituent keywords, so the
    scale stays 0-100 regardless of how many keywords fall into a bucket.
    xlim: if set, fixes the x-axis to [-xlim, xlim] instead of auto-scaling to the
    data max (useful to keep multiple charts visually comparable in scale).
    """
    df = df_kw.groupby(group_col)[['TP', 'FP']].mean().reset_index()
    df['total'] = df['TP'] + df['FP']
    df = df[df['total'] > 0].nlargest(top_n, 'total').sort_values('total')

    if df.empty:
        return

    plot_label = get_plot_label(model_name)
    safe_name  = re.sub(r'[^\w\-_]', '_', model_name)
    labels     = df[group_col].tolist()
    max_val    = df[['TP', 'FP']].max().max()
    scale_ref  = xlim if xlim is not None else max_val

    _, ax = plt.subplots(figsize=(11, max(4, len(df) * 0.55 + 1)))

    ax.barh(labels, df['TP'].values,  color='#2ca25f', label='TP', zorder=2)
    ax.barh(labels, -df['FP'].values, color='#de2d26', label='FP', zorder=2)
    ax.axvline(0, color='black', linewidth=1, zorder=3)

    offset = scale_ref * 0.015
    for idx, row in enumerate(df.itertuples()):
        if row.TP > 0:
            ax.text(row.TP + offset, idx, f'{row.TP:.1f}%',
                    va='center', fontsize=13, color='#2ca25f')
        if row.FP > 0:
            ax.text(-row.FP - offset, idx, f'{row.FP:.1f}%',
                    va='center', ha='right', fontsize=13, color='#de2d26')

    if xlim is not None:
        ax.set_xlim(-xlim, xlim)

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{abs(x):.0f}%'))
    ax.set_xlabel('← FP  |  TP →\n(Anteil der Texte mit Erwähnung des Keywords in %)', fontsize=14)
    ax.set_title(f"{plot_label} | {run_label} | {level_name}", fontsize=15)
    ax.tick_params(axis='both', labelsize=13)
    ax.legend(loc='lower right', fontsize=13)
    ax.grid(axis='x', linestyle='--', alpha=0.4, zorder=1)
    plt.tight_layout()

    filename = f"{safe_name}_diverging_{level_name}_{run_label}.png"
    plt.savefig(os.path.join(save_folder, filename), dpi=200)
    plt.close()


# Distinct color per L2 region, used only for the vertical region labels
_L2_REGION_COLORS = {'Face': '#8e44ad', 'Background': '#2980b9', 'Body': '#d35400', 'Audio': '#16a085'}


def plot_diverging_bars_by_region(df_kw, model_name, run_label, save_folder, top_n_per_region=8, xlim=100):
    """Diverging bar chart of all L3 subregions in a single plot, grouped by L2
    region (Face/Background/Body/Audio), for direct cross-region comparison.

    Rows are grouped by level_2 so regions stay visually separated (separator
    lines + a vertical region label next to the L3 tick labels) rather than
    sorted purely by TP/FP value, which would scatter regions across the
    chart and defeat the comparison. Blocks are ordered by total region
    magnitude (descending, top to bottom); within a block, subregions are
    sorted by magnitude too. Values are % of texts mentioning the subregion
    (mean across its keywords).
    """
    df = df_kw.groupby(['level_2', 'level_3'])[['TP', 'FP']].mean().reset_index()
    df['total'] = df['TP'] + df['FP']
    df = df[df['total'] > 0]
    if df.empty:
        return

    # Keep only the top-N subregions per region for readability
    df = df.groupby('level_2', group_keys=False).apply(
        lambda g: g.nlargest(top_n_per_region, 'total'))

    # Sort so the largest region's largest subregion ends up at the top of the
    # chart (barh draws row 0 at the bottom, last row at the top)
    region_totals = df.groupby('level_2')['total'].sum()
    df['region_total'] = df['level_2'].map(region_totals)
    df = df.sort_values(['region_total', 'total'], ascending=[True, True]).reset_index(drop=True)

    plot_label = get_plot_label(model_name)
    safe_name  = re.sub(r'[^\w\-_]', '_', model_name)
    labels     = df['level_3'].tolist()

    _, ax = plt.subplots(figsize=(11, max(5, len(df) * 0.5 + 1)))

    ax.barh(labels, df['TP'].values,  color='#2ca25f', label='TP', zorder=2)
    ax.barh(labels, -df['FP'].values, color='#de2d26', label='FP', zorder=2)
    ax.axvline(0, color='black', linewidth=1, zorder=3)

    offset = xlim * 0.015
    for idx, row in enumerate(df.itertuples()):
        if row.TP > 0:
            ax.text(row.TP + offset, idx, f'{row.TP:.1f}%',
                    va='center', fontsize=11, color='#2ca25f')
        if row.FP > 0:
            ax.text(-row.FP - offset, idx, f'{row.FP:.1f}%',
                    va='center', ha='right', fontsize=11, color='#de2d26')

    # Region separator lines; L3 tick labels stay black (no color-coding)
    for idx in range(1, len(df)):
        if df.loc[idx, 'level_2'] != df.loc[idx - 1, 'level_2']:
            ax.axhline(idx - 0.5, color='black', linewidth=1, alpha=0.6, zorder=3)

    # Vertical region label (English name) next to each block's L3 labels,
    # replacing a separate legend for the region colors
    for region in df['level_2'].unique():
        rows = df.index[df['level_2'] == region]
        center = (rows.min() + rows.max()) / 2
        ax.text(-0.32, center, region, transform=ax.get_yaxis_transform(),
                rotation=90, va='center', ha='center', fontsize=13,
                fontweight='bold', color=_L2_REGION_COLORS.get(region, 'black'))

    ax.set_xlim(-xlim, xlim)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f'{abs(x):.0f}%'))
    ax.set_xlabel('← FP  |  TP →\n(Anteil der Texte mit Erwähnung des Keywords in %)', fontsize=14)
    ax.set_title(f"{plot_label} | {run_label} | L3-Subregionen (alle Bereiche)", fontsize=15)
    ax.tick_params(axis='both', labelsize=12, colors='black')
    ax.grid(axis='x', linestyle='--', alpha=0.4, zorder=1)

    outcome_handles = [
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#2ca25f', markersize=10, label='TP'),
        Line2D([0], [0], marker='s', color='none', markerfacecolor='#de2d26', markersize=10, label='FP'),
    ]
    ax.legend(handles=outcome_handles, loc='lower right', fontsize=11)
    plt.tight_layout()

    filename = f"{safe_name}_diverging_L3_AllRegions_{run_label}.png"
    plt.savefig(os.path.join(save_folder, filename), dpi=200, bbox_inches='tight')
    plt.close()


def plot_keywords_hierarchical(groups, model_name, run_label, save_folder, clustered_df):
    """Generate hierarchical keyword plots for all four outcome groups.

    Args:
        groups: dict with keys 'TP', 'FP', 'FN', 'TN', each a list of texts.

    All rates are percentages of texts mentioning the keyword/region at least
    once (0-100), for cross-group comparability.
    """
    cv, matrices = _build_shared_vectorizer(groups)
    if cv is None:
        return

    df_kw = pd.DataFrame({'keyword': cv.get_feature_names_out()})
    for name, texts in groups.items():
        rates = _counts_from_matrix(matrices[name], cv, len(texts), normalize=True)
        df_kw[name] = df_kw['keyword'].map(rates.set_index('keyword')['count']).fillna(0) if not rates.empty else 0.0
    df_kw['total'] = df_kw[list(groups.keys())].sum(axis=1)

    # Attach hierarchy labels (always re-derived from current KEYWORD_HIERARCHY)
    df_kw = pd.merge(df_kw, _build_lookup(clustered_df), on='keyword', how='inner')
    if df_kw.empty:
        return

    # L1/L2 overview: grouped rates and TP vs FP diverging chart
    # xlim=100 fixes the scale to the metric's true bound (% of texts), for direct
    # comparability across L1/L2/L3 charts (L4/keyword stays auto-scaled: finest
    # granularity, not aggregated, so no explosion risk and auto-scale reads better)
    plot_grouped_rates(df_kw, 'level_1', model_name, run_label, save_folder, 'L1_Modality',  top_n=5,  xlim=100)
    plot_grouped_rates(df_kw, 'level_2', model_name, run_label, save_folder, 'L2_Regions',   top_n=10, xlim=100)
    plot_diverging_bars(df_kw,   'level_2', model_name, run_label, save_folder, 'L2_Regions',   top_n=10, xlim=100)

    # All L3 subregions in one chart, grouped by L2 region, for direct
    # Face/Background/Body/Audio comparison
    plot_diverging_bars_by_region(df_kw, model_name, run_label, save_folder)

    # Detailed L3/L4 breakdown per L2 category
    for l2_name, df_l2 in df_kw.groupby('level_2'):
        if df_l2.empty:
            continue
        safe_l2 = l2_name.replace('/', '_')
        plot_grouped_rates(df_l2, 'level_3', model_name, run_label, save_folder,
                              f'L3_Subregion_{safe_l2}', top_n=15, xlim=100)
        plot_grouped_rates(df_l2, 'keyword',  model_name, run_label, save_folder,
                              f'L4_Keywords_{safe_l2}',  top_n=20)
        # Diverging chart: TP vs FP for quick comparison (FN excluded)
        # xlim=100 matches the L2_Regions diverging chart (both bounded 0-100%)
        plot_diverging_bars(df_l2, 'level_3', model_name, run_label, save_folder,
                            f'L3_Subregion_{safe_l2}', top_n=15, xlim=100)
        plot_diverging_bars(df_l2, 'keyword',  model_name, run_label, save_folder,
                            f'L4_Keywords_{safe_l2}',  top_n=20)

    



def plot_model_comparison_heatmap(model_texts, clustered_df, save_folder, metric='FP', level='level_2'):
    """Heatmap comparing normalised keyword mention rates across models per region.

    Rows = regions (L2 or L3), columns = models, cells = mention rate
    for the chosen metric (FP/TP/FN/TN). Useful for comparing which model
    hallucinates most in which facial or background region.
    """
    lookup = _build_lookup(clustered_df)
    records = []

    for model_name, texts in model_texts.items():
        cv, matrices = _build_shared_vectorizer(texts)
        if cv is None:
            continue

        n = len(texts.get(metric, []))
        if n == 0:
            continue

        df_counts = _counts_from_matrix(matrices.get(metric), cv, n, normalize=True)
        if df_counts.empty:
            continue

        df_counts = pd.merge(df_counts, lookup, on='keyword', how='inner')
        if df_counts.empty:
            continue

        for region, grp in df_counts.groupby(level):
            records.append({
                'Model':  get_plot_label(model_name),
                'Region': region,
                'Rate':   grp['count'].mean()  
            })

    if not records:
        print(f"No data for model comparison heatmap ({metric}).")
        return

    df_heat = pd.DataFrame(records).pivot(index='Region', columns='Model', values='Rate').fillna(0)

    # Sort regions by total mention rate (descending)
    df_heat = df_heat.loc[df_heat.sum(axis=1).sort_values(ascending=False).index]

    fig_h = max(5, len(df_heat) * 0.5 + 1)
    fig_w = max(10, len(df_heat.columns) * 1.2 + 2)
    plt.figure(figsize=(fig_w, fig_h))
    sns.heatmap(
        df_heat, annot=True, fmt='.1f', cmap='YlOrRd', annot_kws={'fontsize': 12},
        vmin=0, vmax=100, linewidths=0.4,
        cbar_kws={'label': f'{metric}-Rate (% der Texte mit Erwähnung)'}
    )
    level_label = {'level_2': 'L2-Region', 'level_3': 'L3-Kategorie'}.get(level, level)
    plt.title(f'Modellvergleich: {metric}-Rate je {level_label} (aggregiert über alle Runs)', fontsize=16)
    plt.xlabel('')
    plt.ylabel('')
    plt.xticks(rotation=30, ha='right', fontsize=13)
    plt.yticks(fontsize=13)
    plt.tight_layout()

    fname = os.path.join(save_folder, f'model_comparison_heatmap_{metric}_{level}.png')
    plt.savefig(fname, dpi=250)
    plt.close()
    print(f" -> Model comparison heatmap saved: {fname}")


def plot_chapter_overview_heatmap(model_texts, clustered_df, save_folder):
    """Three-panel overview heatmap: TP-rate | FP-rate | FN-rate.

    Rows = models, columns = L2 regions, colour = normalised mention rate.
    Gives an at-a-glance view of where each model succeeds (TP), produces
    false alarms (FP), or misses deepfakes (FN).
    """
    lookup = _build_lookup(clustered_df)

    L2_ORDER        = ['Face', 'Background', 'Body', 'Audio']
    L2_ORDER_LABELS = ['Gesicht', 'Hintergrund', 'Körper', 'Audio']
    metrics   = ['TP', 'FP', 'FN']
    titles    = ['TP-Rate\n(korrekte Deepfake-Erkennung)',
                 'FP-Rate\n(Fehlalarme bei echten Videos)',
                 'FN-Rate\n(übersehene Deepfakes)']
    cmaps     = ['Greens', 'Reds', 'Oranges']

    # Compute mention rates per metric
    # {metric: DataFrame with index=Model, columns=L2}
    rate_tables = {m: {} for m in metrics}

    for model_name, texts in model_texts.items():
        cv, matrices = _build_shared_vectorizer(texts)
        if cv is None:
            continue

        display = get_plot_label(model_name)
        for metric in metrics:
            n = len(texts.get(metric, []))
            if n == 0:
                for l2 in L2_ORDER:
                    rate_tables[metric].setdefault(l2, {})[display] = 0.0
                continue

            df_m = _counts_from_matrix(matrices.get(metric), cv, n, normalize=True)
            if df_m.empty:
                continue
            df_m = pd.merge(df_m, lookup, on='keyword', how='inner')
            if df_m.empty:
                continue

            for l2, grp in df_m.groupby('level_2'):
                rate_tables[metric].setdefault(l2, {})[display] = grp['count'].mean()

    dfs = {}
    for metric in metrics:
        df = pd.DataFrame(rate_tables[metric]).reindex(columns=L2_ORDER).fillna(0)
        # Sort models by family for consistent ordering
        family_order = []
        for fam in sorted(set(BASE_MODEL_DISPLAY_NAMES.values()), key=str.lower):
            for var in ['', '+I', '+T', '+I+T']:
                name = f'{fam}{var}'
                if name in df.index:
                    family_order.append(name)
        remaining = [m for m in df.index if m not in family_order]
        dfs[metric] = df.reindex(family_order + remaining)

    # --- Plot ---
    fig, axes = plt.subplots(1, 3, figsize=(16, max(4, len(dfs['TP']) * 0.55 + 2)),
                             sharey=True)

    for ax, metric, title, cmap in zip(axes, metrics, titles, cmaps):
        df_plot = dfs[metric]
        im = ax.imshow(df_plot.values, aspect='auto', cmap=cmap, vmin=0, vmax=100)

        ax.set_xticks(range(len(L2_ORDER)))
        ax.set_xticklabels(L2_ORDER_LABELS, fontsize=14, rotation=30, ha='right')
        ax.set_yticks(range(len(df_plot)))
        ax.set_yticklabels(df_plot.index, fontsize=13)
        ax.set_title(title, pad=8, fontsize=15)

        # White separator lines between model families
        prev_fam = None
        for i, name in enumerate(df_plot.index):
            fam = next((v for _, v in BASE_MODEL_DISPLAY_NAMES.items()
                        if name.startswith(v)), None)
            if fam and fam != prev_fam and i > 0:
                ax.axhline(i - 0.5, color='white', linewidth=2)
            prev_fam = fam

        # Annotate cell values (threshold relative to the fixed 0-100 color scale)
        for r in range(df_plot.shape[0]):
            for c in range(df_plot.shape[1]):
                val = df_plot.values[r, c]
                text_color = 'white' if val > 60 else 'black'
                ax.text(c, r, f'{val:.1f}', ha='center', va='center',
                        fontsize=12, color=text_color)

        cbar = plt.colorbar(im, ax=ax, shrink=0.6,
                     label='Anteil Texte mit Erwähnung (%)')
        cbar.ax.tick_params(labelsize=12)
        cbar.set_label('Anteil Texte mit Erwähnung (%)', fontsize=13)

    fig.suptitle('Modellvergleich: Keyword-Erwähnungsraten je L2-Region (aggregiert über alle Runs)',
                 fontweight='bold', y=1.01, fontsize=18)
    plt.tight_layout()

    fname = os.path.join(save_folder, 'chapter_overview_heatmap_L2.png')
    plt.savefig(fname, dpi=300, bbox_inches='tight')
    plt.close()
    print(f" -> Chapter overview heatmap saved: {fname}")


# ---------------------------------------------------------------------------
# MODULAR HELPER FUNCTIONS (can be called independently)
# ---------------------------------------------------------------------------

def _load_clustered_df(force_recluster=False):
    """Load cached keyword clustering from Excel if available.

    Returns None if no cache exists, force_recluster=True, or if the cache
    contains level_3 values absent from the current KEYWORD_HIERARCHY.
    """
    cache_path = os.path.join(RESULTS_FOLDER, 'keyword_inventory_clustered.xlsx')
    if not force_recluster and os.path.exists(cache_path):
        df = pd.read_excel(cache_path)
        valid_l3 = set(KEYWORD_HIERARCHY.keys())
        cached_l3 = set(df['level_3'].dropna().unique())
        invalid = cached_l3 - valid_l3
        if invalid:
            print(f" -> Cache outdated (unknown level_3 values: {invalid}) — starting re-clustering ...")
            return None
        # Re-derive level_2/level_1 to ensure consistency with current KEYWORD_HIERARCHY
        df['level_2'] = df['level_3'].map(lambda r: KEYWORD_HIERARCHY.get(r, ('Background', 'Frame'))[0])
        df['level_1'] = df['level_3'].map(lambda r: KEYWORD_HIERARCHY.get(r, ('Background', 'Frame'))[1])
        print(f" -> Loading cached keyword clustering: {cache_path}")
        return df
    print(" -> No cache found or force_recluster=True — starting SBERT clustering ...")
    return None


def _extract_all_model_texts(df_master):
    """Aggregate TP/FP/FN/TN justification texts per model across all runs."""
    all_model_texts = {}
    for _, df_run in iterate_runs(df_master):
        for model_name, model_df in df_run.groupby('base_model'):
            t = _extract_texts(model_df)
            if model_name not in all_model_texts:
                all_model_texts[model_name] = {'TP': [], 'FP': [], 'FN': [], 'TN': []}
            for k in ('TP', 'FP', 'FN', 'TN'):
                all_model_texts[model_name][k].extend(t[k])
    return all_model_texts


def run_kw_clustering(df_master, force_recluster=False):
    """Step 1 (slow): build keyword inventory and run SBERT clustering.

    Result is cached to Excel. Subsequent calls load from cache unless
    force_recluster=True.
    """
    clustered_df = _load_clustered_df(force_recluster)
    if clustered_df is not None:
        return clustered_df
    inventory_df = export_keyword_inventory(df_master)
    if inventory_df is None:
        return None
    return cluster_keywords(inventory_df)


def run_kw_per_model_plots(df_master, clustered_df=None, force_recluster=False):
    """Step 2: generate hierarchical keyword plots per run x model.

    Loads clustered_df from cache if not passed explicitly.
    """
    if clustered_df is None:
        clustered_df = _load_clustered_df(force_recluster)
    if clustered_df is None:
        print("ERROR: No clustered_df — call run_kw_clustering() first.")
        return

    for run_label, df_run in iterate_runs(df_master):
        run_folder = os.path.join(base_plot_folder, run_label, 'Keywords_Analysis')
        os.makedirs(run_folder, exist_ok=True)
        for model_name, model_df in df_run.groupby('base_model'):
            t = _extract_texts(model_df)
            print(f"  [{run_label}] {model_name}: TP={len(t['TP'])}, FP={len(t['FP'])}, FN={len(t['FN'])}, TN={len(t['TN'])}")
            plot_keywords_hierarchical(t, model_name, run_label, run_folder, clustered_df)



def run_kw_comparison_heatmaps(df_master, clustered_df=None, force_recluster=False):
    """Step 3: generate model comparison heatmaps and chapter overview heatmap.

    Can be re-run without repeating the SBERT clustering step.
    """
    if clustered_df is None:
        clustered_df = _load_clustered_df(force_recluster)
    if clustered_df is None:
        print("ERROR: No clustered_df — call run_kw_clustering() first.")
        return

    all_model_texts = _extract_all_model_texts(df_master)
    cmp_folder = os.path.join(base_plot_folder, 'Aggregated', 'Model_Comparison')
    os.makedirs(cmp_folder, exist_ok=True)

    print(" -> Creating model comparison heatmaps ...")
    for metric in ['FP', 'FN']:
        plot_model_comparison_heatmap(all_model_texts, clustered_df, cmp_folder,
                                      metric=metric, level='level_2')
        plot_model_comparison_heatmap(all_model_texts, clustered_df, cmp_folder,
                                      metric=metric, level='level_3')

    print(" -> Creating chapter overview heatmap ...")
    plot_chapter_overview_heatmap(all_model_texts, clustered_df, cmp_folder)


# --- MANAGER: Keywords functions at once ---
def run_justification_deep_analysis(df_master, force_recluster=False):
    """Run the full keyword analysis pipeline.

    Runs region coverage audit, SBERT clustering (cached), per-model plots,
    and model comparison heatmaps.

    Individual steps can be called independently:
        run_kw_clustering(df_master)           # SBERT clustering (slow, run once)
        run_kw_per_model_plots(df_master)      # per run x model plots
        run_kw_comparison_heatmaps(df_master)  # comparison heatmaps (fast)
    """
    analyze_region_coverage(df_master)

    clustered_df = run_kw_clustering(df_master, force_recluster=force_recluster)
    if clustered_df is None:
        return

    run_kw_per_model_plots(df_master, clustered_df)
    run_kw_comparison_heatmaps(df_master, clustered_df)



def run_best_per_family_ensemble(df_master):
    """Run Best-per-Family and Top-3 ensemble experiments.

    For each run, selects the highest-F1 model per family and combines
    predictions via majority voting. Also evaluates a Top-3 variant
    restricted to the three best-performing families.
    Saves results to Excel and LaTeX.
    """
    print("\n=== Best-per-Family Ensemble (Per Run) ===")

    # Derive family names from global display name mapping
    families = sorted(set(BASE_MODEL_DISPLAY_NAMES.values()), key=str.lower)
    ensemble_results = []
    top3_results = []

    all_runs = {r: d for r, d in iterate_runs(df_master)}

    for run_label in RUN_SUFFIXES:
        run_name = f"Run{run_label}"
        df_run = all_runs.get(run_name)
        if df_run is None:
            continue

        print(f" -> Computing ensemble for {run_name}...")

        # Find the best model per family (champion) — computed once, reused for both ensembles
        family_champions = []  # [(tech_name, f1_score), ...]
        for fam_name in families:
            fam_df = df_run[df_run['base_model'].apply(lambda x: get_plot_label(x).startswith(fam_name))]
            if fam_df.empty:
                continue
            best_f1, champion_tech = -1, None
            for model_tech_name, model_data in fam_df.groupby('base_model'):
                f1 = f1_score(model_data['y_true'], model_data['y_pred'], pos_label=1, zero_division=0)
                if f1 > best_f1:
                    best_f1, champion_tech = f1, model_tech_name
            if champion_tech:
                family_champions.append((champion_tech, best_f1))

        if not family_champions:
            continue

        # Ground truth map — shared by both ensemble evaluations
        y_true_map = df_run.drop_duplicates('video_id').set_index('video_id')['y_true']

        # ── BEST-PER-FAMILY ENSEMBLE (all families) ──────────────────────────
        best_models_tech    = [m for m, _ in family_champions]
        best_models_display = [get_plot_label(m) for m in best_models_tech]

        df_champions    = df_run[df_run['base_model'].isin(best_models_tech)].copy()
        ensemble_preds  = df_champions.groupby('video_id')['y_pred'].mean()
        ensemble_binary = (ensemble_preds > 0.5).astype(int)
        common_idx      = ensemble_binary.index.intersection(y_true_map.index)

        metrics = calculate_metrics(y_true_map.loc[common_idx], ensemble_binary.loc[common_idx])
        metrics.update({
            'Run': run_name.replace('_', ' '),
            'Models_Used_Display': ", ".join(best_models_display)
        })
        ensemble_results.append(metrics)

        # ── TOP-3 BEST-PER-FAMILY ENSEMBLE ───────────────────────────────────
        print(f" -> Computing Top-3 Best-per-Family ensemble for {run_name}...")

        # Sort all family champions by F1 and keep only the top-3
        top3_tech    = [m for m, _ in sorted(family_champions, key=lambda x: x[1], reverse=True)[:3]]
        top3_display = [get_plot_label(m) for m in top3_tech]

        df_top3         = df_run[df_run['base_model'].isin(top3_tech)].copy()
        ensemble_preds  = df_top3.groupby('video_id')['y_pred'].mean()
        ensemble_binary = (ensemble_preds > 0.5).astype(int)
        common_idx      = ensemble_binary.index.intersection(y_true_map.index)

        metrics = calculate_metrics(y_true_map.loc[common_idx], ensemble_binary.loc[common_idx])
        metrics.update({
            'Run': run_name.replace('_', ' '),
            'Models_Used_Display': ", ".join(top3_display)
        })
        top3_results.append(metrics)

    if ensemble_results:
        df_ens  = pd.DataFrame(ensemble_results)
        df_top3 = pd.DataFrame(top3_results) if top3_results else pd.DataFrame()

        with pd.ExcelWriter(os.path.join(RESULTS_FOLDER, 'results_ensemble_best_per_family.xlsx'), engine='openpyxl') as writer:
            df_ens.to_excel(writer, sheet_name='Best_per_Family', index=False)
            if not df_top3.empty:
                df_top3.to_excel(writer, sheet_name='Top3_Global', index=False)
        
        # Generate LaTeX tables
        # Helper: DataFrame to .tex file
        def _to_latex_file(df_in, filename, caption, label):
            metric_cols = ['F1-Score (%)', 'Accuracy (%)', 'Precision (%)', 'Recall (%)']
            df_l = df_in[cols_latex].copy()

            # Compute mean ± std across runs before formatting individual values
            mean_std_row = {'Run': r'\textit{Mean $\pm$ SD}', 'Models_Used_Display': ''}
            for col in metric_cols:
                m = pd.to_numeric(df_l[col], errors='coerce').mean()
                s = pd.to_numeric(df_l[col], errors='coerce').std()
                mean_std_row[col] = f"{m:.1f} $\\pm$ {s:.1f}".replace('.', ',')

            # Format individual run values
            for col in metric_cols:
                df_l[col] = df_l[col].map(lambda x: f"{x:.1f}".replace('.', ','))

            # Append mean ± std row
            df_l = pd.concat([df_l, pd.DataFrame([mean_std_row])], ignore_index=True)

            df_l.columns = [c.replace('%', r'\%').replace('_', r'\_')
                            for c in df_l.columns]
            df_l.to_latex(
                filename,
                index=False,
                escape=False,
                column_format='lcccc p{6cm}',
                caption=caption,
                label=label
            )
            print(f" -> LaTeX table saved: {filename}")

        cols_latex = ['Run', 'F1-Score (%)', 'Accuracy (%)',
                      'Precision (%)', 'Recall (%)', 'Models_Used_Display']

        # Best-per-Family
        _to_latex_file(
            df_ens,
            os.path.join(RESULTS_FOLDER, 'table_ensemble_best_per_family.tex'),
            caption="Ergebnisse des Best-per-Family Ensembles über alle Runs",
            label="tab:ensemble_best_per_family"
        )

        # Top-3 Global
        if not df_top3.empty:
            _to_latex_file(
                df_top3,
                os.path.join(RESULTS_FOLDER, 'table_ensemble_top3.tex'),
                caption="Ergebnisse des Top-3 Best-per-Family Ensembles über alle Runs",
                label="tab:ensemble_top3"
            )


def run_worst_case_extraction(df_master):
    """Identify the hardest samples per run.

    Computes a failure rate per video across all model configurations and
    extracts the top-10 most misclassified videos, separately for FN
    (missed deepfakes) and FP (false alarms on real videos).
    Saves results to Excel and extracts middle frames via OpenCV.
    """
    print("\n=== Worst Case / Hardest Samples Analysis (Top 10) ===")
    
    for run_label, df_run in iterate_runs(df_master):
        # Extract ground truth and metadata per unique video
        meta_cols_needed = ['y_true'] + [c for c in META_COLS if c in df_run.columns]
        meta_info = (df_run[['video_id'] + meta_cols_needed]
                     .drop_duplicates('video_id')
                     .set_index('video_id'))

        # Pivot: rows=videos, columns=models, values=correctness flag
        df_run['is_correct'] = (df_run['y_pred'] == df_run['y_true']).astype(int)
        pivot = df_run.pivot(index='video_id', columns='base_model', values='is_correct')

        model_cols = list(pivot.columns)
        pivot['correct_count'] = pivot[model_cols].sum(axis=1)
        pivot['total_models']  = len(model_cols)
        pivot['failure_rate']  = 1.0 - (pivot['correct_count'] / pivot['total_models'])

        # Attach ground truth for FN/FP separation
        pivot = pivot.join(meta_info[['y_true']], how='left')

        def _top10(mask, label):
            sub = pivot[mask & (pivot['failure_rate'] > 0)]
            sub = sub.sort_values(
                by=['failure_rate', 'correct_count'], ascending=[False, True]
            ).head(10)
            if sub.empty:
                print(f"    {label}: no errors.")
                return pd.DataFrame()
            result = sub[['correct_count', 'total_models', 'failure_rate']].join(
                meta_info, how='inner'
            )
            result['failure_rate'] = result['failure_rate'].round(2)
            print(f"    {label}: {len(result)} videos "
                  f"(hardest: {result.index[0]}, "
                  f"{result.iloc[0]['failure_rate']*100:.0f}% failure rate)")
            return result

        # FN: real deepfakes misclassified as real
        fn_result = _top10(pivot['y_true'] == 1, 'FN (Deepfake als Real)')
        # FP: genuine videos misclassified as fake
        fp_result = _top10(pivot['y_true'] == 0, 'FP (Real als Deepfake)')

        if not fn_result.empty or not fp_result.empty:
            filename = os.path.join(RESULTS_FOLDER, f'{run_label}_Hardest_Samples.xlsx')
            with pd.ExcelWriter(filename, engine='openpyxl') as writer:
                if not fn_result.empty:
                    fn_result.to_excel(writer, sheet_name='FN_Deepfake_als_Real')
                if not fp_result.empty:
                    fp_result.to_excel(writer, sheet_name='FP_Real_als_Deepfake')
            print(f" -> {run_label}: Hardest samples saved to '{filename}'.")

            # ── FRAME EXTRACTION ─────────────────────────────────────────────
            for error_type, result_df in [('FN', fn_result), ('FP', fp_result)]:
                if result_df.empty:
                    continue
                frame_dir = os.path.join('frames', run_label, error_type)
                os.makedirs(frame_dir, exist_ok=True)

                for video_id in result_df.index:
                    # Search for video file recursively under VIDEO_SOURCE_PATH
                    pattern = os.path.join(VIDEO_SOURCE_PATH, '**',
                                           f'{video_id}.mp4')
                    matches = glob.glob(pattern, recursive=True)
                    if not matches:
                        print(f"    [WARN] Video not found: {video_id}")
                        continue

                    cap = cv2.VideoCapture(matches[0])
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    # Extract middle frame as a representative thumbnail
                    mid = max(0, total_frames // 2)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, mid)
                    ret, frame = cap.read()
                    cap.release()

                    if ret:
                        out_path = os.path.join(frame_dir, f'{video_id}.jpg')
                        cv2.imwrite(out_path, frame)
                    else:
                        print(f"    [WARN] Frame could not be read: {video_id}")

                print(f"    Frames saved: frames/{run_label}/{error_type}/")
        else:
            print(f" -> {run_label}: No errors found.")

    print(" Hardest samples analysis complete.")


def run_inter_model_similarity(df_master):
    """Compute cross-model semantic similarity of justifications via SBERT.

    Per-run and averaged-across-all-runs outputs:
        1. PCA scatter plot of all 20 variants (colour=family, shape=variant)
        2. 5x5 family cosine similarity heatmap (baseline models only)
    """
    print("\n=== Inter-Model Semantic Similarity (SBERT) ===")

    def _make_plots(mean_embeddings, save_dir, title_prefix):
        """Generate PCA scatter + family heatmap from a mean-embedding dict."""
        valid_models = list(mean_embeddings.keys())
        if len(valid_models) < 2:
            return

        emb_matrix = np.stack([mean_embeddings[m] for m in valid_models])
        labels  = [get_plot_label(m) for m in valid_models]
        colors  = [get_model_color(m) for m in valid_models]
        variants = [next((v for v in ['+I+T', '+T', '+I', ''] if l.endswith(v)), '')
                    for l in labels]

        # Plot 1: PCA scatter
        pca = PCA(n_components=2, random_state=42)
        coords = pca.fit_transform(emb_matrix)
        var_explained = pca.explained_variance_ratio_ * 100

        _, ax = plt.subplots(figsize=(10, 8))
        for i, (label, color, variant) in enumerate(zip(labels, colors, variants)):
            marker = VARIANT_MARKERS.get(variant, 'o')
            ax.scatter(coords[i, 0], coords[i, 1],
                       color=color, marker=marker,
                       s=120, edgecolors='white', linewidths=0.8, zorder=3)
            ax.annotate(label, (coords[i, 0], coords[i, 1]),
                        textcoords='offset points', xytext=(6, 4),
                        fontsize=14, color=color)

        legend_variants = [
            Line2D([0], [0], marker=m, color='gray', linestyle='None',
                   markersize=8, label=f'Basis{v}' if v == '' else v)
            for v, m in VARIANT_MARKERS.items()
        ]
        ax.legend(handles=legend_variants, title='Prompt-Variante', loc='lower right',
                  fontsize=13, title_fontsize=14)
        ax.set_xlabel(f'PC1 ({var_explained[0]:.1f}% Varianz)', fontsize=17)
        ax.set_ylabel(f'PC2 ({var_explained[1]:.1f}% Varianz)', fontsize=17)
        ax.set_title(f'{title_prefix}: Semantische Ähnlichkeit der Begründungen (PCA)',
                     fontweight='bold', fontsize=18)
        ax.tick_params(axis='both', labelsize=15)
        ax.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'Similarity_PCA_Scatter.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> {title_prefix}: PCA scatter saved.")

        # Plot 2: family cosine similarity heatmap
        fam_embs = {}
        for tech_key, display_name in BASE_MODEL_DISPLAY_NAMES.items():
            if '_indicators' in tech_key or '_thinking' in tech_key:
                continue
            if display_name not in fam_embs and tech_key in mean_embeddings:
                fam_embs[display_name] = mean_embeddings[tech_key]

        fam_names = sorted(fam_embs.keys(), key=str.lower)
        if len(fam_names) < 2:
            return

        n_fam = len(fam_names)
        sim_fam = np.zeros((n_fam, n_fam))
        for i, f1 in enumerate(fam_names):
            for j, f2 in enumerate(fam_names):
                e1 = fam_embs[f1] / np.linalg.norm(fam_embs[f1])
                e2 = fam_embs[f2] / np.linalg.norm(fam_embs[f2])
                sim_fam[i, j] = float(np.dot(e1, e2))

        df_fam = pd.DataFrame(sim_fam, index=fam_names, columns=fam_names)
        _, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(df_fam, annot=True, fmt='.2f', cmap='YlOrRd',
                    vmin=0.5, vmax=1.0, linewidths=0.5,
                    cbar_kws={'label': 'Kosinus-Ähnlichkeit'}, ax=ax)
        ax.set_title(f'{title_prefix}: Semantische Ähnlichkeit zwischen Modellfamilien\n'
                     f'(Basis-Modelle)', fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir, 'Similarity_Family_Heatmap.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(f" -> {title_prefix}: Family heatmap saved.")

    family_sim_matrices = []
    family_names_ref    = None

    for run_label, df_run in iterate_runs(df_master):
        save_dir = os.path.join(base_plot_folder, run_label)
        os.makedirs(save_dir, exist_ok=True)

        if 'justification' not in df_run.columns:
            print(f" -> {run_label}: No justification column found.")
            continue

        models = sorted(df_run['base_model'].dropna().unique(),
                        key=lambda x: get_plot_label(x).lower())
        print(f" -> {run_label}: Encoding {len(models)} models...")

        mean_embeddings = {}
        for m in models:
            texts = (df_run[df_run['base_model'] == m]['justification']
                     .dropna().astype(str).tolist())
            if len(texts) < 3:
                continue
            emb = get_sbert().encode(texts, convert_to_tensor=False,
                                     show_progress_bar=False)
            mean_embeddings[m] = emb.mean(axis=0)

        if len(mean_embeddings) < 2:
            print(f" -> {run_label}: Too few models.")
            continue

        _make_plots(mean_embeddings, save_dir, run_label)

        # Collect per-run family similarity matrix for cross-run averaging
        fam_embs_run = {}
        for tech_key, display_name in BASE_MODEL_DISPLAY_NAMES.items():
            if '_indicators' in tech_key or '_thinking' in tech_key:
                continue
            if display_name not in fam_embs_run and tech_key in mean_embeddings:
                fam_embs_run[display_name] = mean_embeddings[tech_key]

        fam_names_run = sorted(fam_embs_run.keys(), key=str.lower)
        if len(fam_names_run) >= 2:
            n = len(fam_names_run)
            mat = np.zeros((n, n))
            for i, fa in enumerate(fam_names_run):
                for j, fb in enumerate(fam_names_run):
                    e1 = fam_embs_run[fa] / np.linalg.norm(fam_embs_run[fa])
                    e2 = fam_embs_run[fb] / np.linalg.norm(fam_embs_run[fb])
                    mat[i, j] = float(np.dot(e1, e2))
            family_sim_matrices.append(mat)
            if family_names_ref is None:
                family_names_ref = fam_names_run

    # --- μ ± σ heatmap: average the three per-run similarity matrices ---
    if len(family_sim_matrices) >= 2 and family_names_ref is not None:
        stacked  = np.stack(family_sim_matrices)
        mean_mat = stacked.mean(axis=0)
        std_mat  = stacked.std(axis=0, ddof=1)

        annot = np.array([[f"{mean_mat[i,j]:.2f}\n±{std_mat[i,j]:.2f}"
                           for j in range(len(family_names_ref))]
                          for i in range(len(family_names_ref))])

        save_dir_avg = os.path.join(base_plot_folder, 'Aggregated')
        os.makedirs(save_dir_avg, exist_ok=True)

        df_mean = pd.DataFrame(mean_mat,
                               index=family_names_ref, columns=family_names_ref)
        _, ax = plt.subplots(figsize=(7, 5))
        sns.heatmap(df_mean, annot=annot, fmt='', cmap='YlOrRd',
                    vmin=0.5, vmax=1.0, linewidths=0.5,
                    cbar_kws={'label': 'Kosinus-Ähnlichkeit'}, ax=ax)
        ax.set_title('Semantische Ähnlichkeit zwischen Modellfamilien\n'
                     '(Basis-Modelle, μ ± σ über alle Runs)',
                     fontweight='bold')
        ax.set_xticklabels(ax.get_xticklabels(), rotation=30, ha='right')
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(save_dir_avg, 'Similarity_Family_Heatmap_Mean.png'),
                    dpi=300, bbox_inches='tight')
        plt.close()
        print(" -> Alle Runs: μ±σ family heatmap saved.")


def run_significance_tests(df_master):
    """Test whether LLMs and prompt variants differ significantly in classification accuracy.

    Uses Cochran's Q (omnibus) + pairwise McNemar post-hoc (Holm correction).
    Binary outcome per video: majority-vote correct/incorrect across all 3 runs.

    Test 1 — Baseline LLMs: compares all baseline models against each other.
    Test 2 — Prompt Variants: compares Baseline / +I / +T / +I+T within each family.

    Exports results to significance_tests.xlsx and four LaTeX tables.
    """
    print("\n=== Significance Tests (Cochran's Q + McNemar Post-hoc) ===")

    # --- Step 1: Majority vote per video × model ---
    pred_cols = [f'y_pred{s}' for s in RUN_SUFFIXES]
    available = [c for c in pred_cols if c in df_master.columns]

    if len(available) < 2:
        print(" ERROR: Need at least 2 run columns for majority vote.")
        return

    df = df_master[['video_id', 'base_model', 'y_true'] + available].copy()
    df = df.dropna(subset=['y_true'] + available)

    # Majority vote: >= 2 out of 3 runs must agree
    n_runs = len(available)
    df['y_vote'] = (df[available].sum(axis=1) > n_runs / 2).astype(int)
    df['correct'] = (df['y_vote'] == df['y_true']).astype(int)

    # Pivot: rows = video_id, columns = base_model, values = correct (0/1)
    pivot = df.pivot_table(index='video_id', columns='base_model', values='correct')

    # --- Helper: sort model keys by canonical variant order ---
    def _variant_sort_key(model_key):
        label = get_plot_label(model_key)
        for v in ['+I+T', '+T', '+I', '']:  # longest first so '' doesn't swallow others
            if label.endswith(v):
                return VARIANT_ORDER.index(v) if v in VARIANT_ORDER else len(VARIANT_ORDER)
        return len(VARIANT_ORDER)

    # --- Helper: Cochran's Q ---
    def _cochrans_q(mat, names):
        sub = mat[names].dropna()
        if sub.shape[1] < 2 or sub.shape[0] < 5:
            return None, None
        try:
            result = cochrans_q(sub.values)
            stat = float(result.statistic)
            pval = float(result.pvalue)
        except Exception as e:
            print(f"  WARNING: Cochran's Q failed ({e})")
            return None, None

        sig = '***' if pval < 0.001 else '**' if pval < 0.01 else '*' if pval < 0.05 else 'n.s.'
        return {
            'Q': round(stat, 3),
            'df': int(sub.shape[1] - 1),
            'p': round(pval, 4),
            'N': int(sub.shape[0]),
            'sig': sig,
        }, sub

    # --- Helper: pairwise McNemar + Holm ---
    def _mcnemar_posthoc(sub, names):
        pairs = list(itertools.combinations(range(len(names)), 2))
        raw_ps, labels = [], []

        for i, j in pairs:
            a = sub.iloc[:, i].values.astype(int)
            b = sub.iloc[:, j].values.astype(int)
            n10 = int(((a == 1) & (b == 0)).sum())
            n01 = int(((a == 0) & (b == 1)).sum())
            table = [[int(((a == 1) & (b == 1)).sum()), n10],
                     [n01,                               int(((a == 0) & (b == 0)).sum())]]
            use_exact = (n10 + n01) < 25
            res = mcnemar(table, exact=use_exact, correction=(not use_exact))
            raw_ps.append(float(res.pvalue))
            labels.append(f"{names[i]} vs {names[j]}")

        if not raw_ps:
            return pd.DataFrame()

        _, p_adj, _, _ = multipletests(raw_ps, method='holm')
        return pd.DataFrame({
            'Comparison':   labels,
            'p_raw':        [round(p, 4) for p in raw_ps],
            'p_adj (Holm)': [round(p, 4) for p in p_adj],
            'sig':          ['***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else 'n.s.'
                             for p in p_adj],
        })

    # --- Helper: accuracy per model from majority vote ---
    def _accuracy_row(keys, names):
        accs = {}
        for k, n in zip(keys, names):
            col = pivot[k].dropna()
            accs[n] = round(float(col.mean()) * 100, 1)
        return accs

    # ======================================================
    # TEST 1: Baseline LLMs
    # ======================================================
    print("\n--- Test 1: Baseline LLMs ---")

    bl_keys = sorted(
        [k for k in BASE_MODEL_DISPLAY_NAMES
         if '_indicators' not in k and '_thinking' not in k and k in pivot.columns],
        key=lambda x: get_plot_label(x).lower()
    )
    bl_names = [get_plot_label(k) for k in bl_keys]

    mat_llm = pivot[bl_keys].rename(columns=dict(zip(bl_keys, bl_names)))
    q_llm, sub_llm = _cochrans_q(mat_llm, bl_names)
    ph_llm = _mcnemar_posthoc(sub_llm, bl_names) if sub_llm is not None else pd.DataFrame()

    if q_llm:
        print(f"  Q = {q_llm['Q']}, df = {q_llm['df']}, p = {q_llm['p']}, "
              f"N = {q_llm['N']}  [{q_llm['sig']}]")
        acc_llm = _accuracy_row(bl_keys, bl_names)
        print(f"  Accuracy (majority vote): {acc_llm}")

    # ======================================================
    # TEST 2: Prompt Variants per Family
    # ======================================================
    print("\n--- Test 2: Prompt Variants per Family ---")

    families = sorted(set(BASE_MODEL_DISPLAY_NAMES.values()), key=str.lower)
    q_var_rows, ph_var_list = [], []

    for fam in families:
        fam_keys = sorted(
            [k for k in pivot.columns if get_plot_label(k).startswith(fam)],
            key=_variant_sort_key
        )
        fam_names = [get_plot_label(k) for k in fam_keys]

        if len(fam_keys) < 2:
            print(f"  {fam}: only {len(fam_keys)} variant(s) — skipped.")
            continue

        mat_var = pivot[fam_keys].rename(columns=dict(zip(fam_keys, fam_names)))
        q_res, sub_var = _cochrans_q(mat_var, fam_names)

        if q_res:
            q_res['Family'] = fam
            q_var_rows.append(q_res)
            print(f"  {fam}: Q = {q_res['Q']}, df = {q_res['df']}, "
                  f"p = {q_res['p']}, N = {q_res['N']}  [{q_res['sig']}]")

        ph = _mcnemar_posthoc(sub_var, fam_names) if sub_var is not None else pd.DataFrame()
        if not ph.empty:
            ph.insert(0, 'Family', fam)
            ph_var_list.append(ph)

    # ======================================================
    # TEST 3: Best Single Model vs Ensembles
    # ======================================================
    print("\n--- Test 3: Best Single Model vs Best-per-Family vs Top-3 Ensemble ---")

    # Best single model: mean F1 across runs (identical to benchmark_scientific_report)
    def _mean_f1(key):
        rows = df_master[df_master['base_model'] == key]
        if rows.empty:
            return 0.0
        f1s = []
        for col in available:
            sub = rows[['y_true', col]].dropna()
            if sub.empty:
                continue
            f1s.append(f1_score(sub['y_true'], sub[col], pos_label=1, zero_division=0))
        return float(np.mean(f1s)) if f1s else 0.0

    best_key  = max(pivot.columns, key=_mean_f1)
    best_name = get_plot_label(best_key)
    best_f1   = _mean_f1(best_key)
    print(f"  Best single model: {best_name} "
          f"(mean F1 = {best_f1*100:.1f}%)")

    y_true_map_ens = (df_master.drop_duplicates('video_id')
                               .set_index('video_id')['y_true'])
    all_video_ids = sorted(y_true_map_ens.index)
    families_ens  = sorted(set(BASE_MODEL_DISPLAY_NAMES.values()), key=str.lower)

    def _ensemble_for_run(suffix, top_n=None):
        col = f'y_pred{suffix}'
        if col not in df_master.columns:
            return None
        run_df = (df_master[['video_id', 'base_model', 'y_true', col]]
                  .rename(columns={col: 'y_pred'})
                  .dropna(subset=['y_pred', 'y_true']))
        champions = []
        for fam_name in families_ens:
            fam_df = run_df[run_df['base_model'].apply(
                lambda x: get_plot_label(x).startswith(fam_name))]
            if fam_df.empty:
                continue
            best_f1, champ = -1, None
            for tech, data in fam_df.groupby('base_model'):
                f1 = f1_score(data['y_true'], data['y_pred'],
                              pos_label=1, zero_division=0)
                if f1 > best_f1:
                    best_f1, champ = f1, tech
            if champ:
                champions.append((champ, best_f1))
        if not champions:
            return None
        if top_n is not None:
            use = [m for m, _ in sorted(champions, key=lambda x: x[1],
                                         reverse=True)[:top_n]]
        else:
            use = [m for m, _ in champions]
        df_use = run_df[run_df['base_model'].isin(use)]
        return (df_use.groupby('video_id')['y_pred'].mean() > 0.5).astype(int)

    ens_runs, top3_runs = [], []
    for s in RUN_SUFFIXES:
        e  = _ensemble_for_run(s, top_n=None)
        t3 = _ensemble_for_run(s, top_n=3)
        if e  is not None: ens_runs.append(e)
        if t3 is not None: top3_runs.append(t3)

    def _mv_across_runs(preds_list):
        df_s = pd.concat(preds_list, axis=1).reindex(all_video_ids)
        return (df_s.sum(axis=1) > df_s.shape[1] / 2).astype(int)

    ens_vote  = _mv_across_runs(ens_runs)
    top3_vote = _mv_across_runs(top3_runs)

    ens_correct  = (ens_vote  == y_true_map_ens.reindex(all_video_ids)).astype(int)
    top3_correct = (top3_vote == y_true_map_ens.reindex(all_video_ids)).astype(int)

    sys_names = [best_name, 'Best-per-Family', 'Top-3 Ensemble']
    mat_ens = pd.DataFrame({
        best_name:         pivot[best_key].reindex(all_video_ids),
        'Best-per-Family': ens_correct,
        'Top-3 Ensemble':  top3_correct,
    }).dropna()

    for name in sys_names:
        print(f"  {name}: acc = {mat_ens[name].mean()*100:.1f}%  (N={len(mat_ens)})")

    q_ens, sub_ens = _cochrans_q(mat_ens, sys_names)
    ph_ens = _mcnemar_posthoc(sub_ens, sys_names) if sub_ens is not None else pd.DataFrame()
    if q_ens:
        print(f"  Cochran's Q = {q_ens['Q']}, df = {q_ens['df']}, "
              f"p = {q_ens['p']}, N = {q_ens['N']}  [{q_ens['sig']}]")

    # ======================================================
    # EXPORT: Excel
    # ======================================================
    excel_path = os.path.join(RESULTS_FOLDER, 'significance_tests.xlsx')
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        if q_llm:
            df_q_llm = pd.DataFrame([q_llm])
            df_q_llm.insert(0, 'Models', ', '.join(bl_names))
            df_q_llm.to_excel(writer, sheet_name='CochransQ_LLMs', index=False)
        if not ph_llm.empty:
            ph_llm.to_excel(writer, sheet_name='McNemar_LLMs', index=False)
        if q_var_rows:
            # Reorder columns: Family first
            df_q_var = pd.DataFrame(q_var_rows)[['Family', 'Q', 'df', 'p', 'N', 'sig']]
            df_q_var.to_excel(writer, sheet_name='CochransQ_Variants', index=False)
        if ph_var_list:
            pd.concat(ph_var_list, ignore_index=True).to_excel(
                writer, sheet_name='McNemar_Variants', index=False)
        if q_ens:
            df_q_ens = pd.DataFrame([q_ens])
            df_q_ens.insert(0, 'Systems', ' | '.join(sys_names))
            df_q_ens.to_excel(writer, sheet_name='CochransQ_Ensemble', index=False)
        if not ph_ens.empty:
            ph_ens.to_excel(writer, sheet_name='McNemar_Ensemble', index=False)

    print(f"\n -> Excel saved: {excel_path}")

    # ======================================================
    # EXPORT: LaTeX
    # ======================================================
    def _to_latex(df_in, filename, col_fmt):
        df_l = df_in.copy()
        df_l.columns = [c.replace('_', r'\_') for c in df_l.columns]
        df_l.to_latex(os.path.join(RESULTS_FOLDER, filename),
                      index=False, escape=False, column_format=col_fmt)
        print(f" -> LaTeX saved: {filename}")

    if q_llm:
        _to_latex(pd.DataFrame([{k: v for k, v in q_llm.items()}]),
                  'sig_cochransq_llms.tex', 'ccccc')
    if not ph_llm.empty:
        _to_latex(ph_llm, 'sig_mcnemar_llms.tex', 'lcccl')
    if q_var_rows:
        _to_latex(pd.DataFrame(q_var_rows)[['Family', 'Q', 'df', 'p', 'N', 'sig']],
                  'sig_cochransq_variants.tex', 'lccccc')
    if ph_var_list:
        _to_latex(pd.concat(ph_var_list, ignore_index=True),
                  'sig_mcnemar_variants.tex', 'llcccl')
    if q_ens:
        _to_latex(pd.DataFrame([q_ens]), 'sig_cochransq_ensemble.tex', 'ccccc')
    if not ph_ens.empty:
        _to_latex(ph_ens, 'sig_mcnemar_ensemble.tex', 'lccccl')

    print("=== Significance Tests complete. ===")


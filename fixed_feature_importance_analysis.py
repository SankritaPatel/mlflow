import os
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau
import seaborn as sns
import logging
import glob
from datetime import datetime
import re
# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)


def discover_chunk_models():
    """
    Discover all available chunk models from the directory structure
    """
    possible_locations = ['models/chunks']
    discovered_models = {}

    for location in possible_locations:
        if os.path.exists(location):
            logger.info(f"🔍 Scanning {location} for chunk models...")
            pkl_files = glob.glob(os.path.join(location, "*.pkl"))

            for pkl_file in pkl_files:
                filename = os.path.basename(pkl_file)

                # Skip full models (not chunk models)
                if filename.endswith('_model.pkl'):
                    continue

                # Extract model type and chunk ID using flexible pattern matching
                model_type = None
                chunk_id = None

                # Pattern matching for different filename formats
                patterns = [
                    # Pattern 1: detailed format (model_type_chunk_X.pkl)
                    (r'^(decision_tree|logistic|gaussian_nb)_chunk_(\d+)\.pkl$', 2),
                    # Pattern 2: simple format (model_type_X.pkl)
                    (r'^(decision_tree|logistic|gaussian_nb)_(\d+)\.pkl$', 2),
                ]

                for pattern, group_idx in patterns:
                    match = re.match(pattern, filename)
                    if match:
                        model_type = match.group(1)
                        chunk_id = f"chunk_{match.group(group_idx)}"
                        break

                if model_type and chunk_id:
                    if model_type not in discovered_models:
                        discovered_models[model_type] = {}

                    if chunk_id not in discovered_models[model_type]:
                        discovered_models[model_type][chunk_id] = []

                    discovered_models[model_type][chunk_id].append({
                        'filepath': pkl_file,
                        'timestamp': chunk_id.split('_')[-1],
                        'filename': filename,
                        'format': 'detailed' if 'chunk_' in filename else 'simple'
                    })

    # Print discovery summary
    logger.info("📋 Discovered chunk models:")
    total_models = 0
    for model_type, chunks in discovered_models.items():
        model_count = sum(len(files) for files in chunks.values())
        total_models += model_count
        logger.info(f"  {model_type}: {len(chunks)} chunks, {model_count} total models")
        for chunk_id, files in chunks.items():
            formats = [f['format'] for f in files]
            logger.info(f"    {chunk_id}: {len(files)} versions ({', '.join(formats)})")

    logger.info(f"📊 Total chunk models discovered: {total_models}")
    return discovered_models


def no_discover_chunk_models():
    """
    Discover all available chunk models from the directory structure
    """
    # Based on your tree, models are in models/chunks/
    possible_locations = [
        'models/chunks',
        'tmp/models/chunks'
    ]
    
    discovered_models = {}
    
    for location in possible_locations:
        if os.path.exists(location):
            logger.info(f"🔍 Scanning {location} for chunk models...")
            pkl_files = glob.glob(os.path.join(location, "*.pkl"))
            
            for pkl_file in pkl_files:
                filename = os.path.basename(pkl_file)
                
                if filename.startswith('decision_tree_chunk_'):
                    model_type = 'decision_tree'
                elif filename.startswith('logistic_chunk_'):
                    model_type = 'logistic'
                elif filename.startswith('gaussian_nb_chunk_'):
                    model_type = 'gaussian_nb'
                else:
                    continue
                
                parts = filename.replace('.pkl', '').split('_')
                if len(parts) >= 4:
                    chunk_id = f"{parts[2]}_{parts[3]}"  # chunk_001_20250920
                    timestamp = parts[3]  # 20250920
                    
                    if model_type not in discovered_models:
                        discovered_models[model_type] = {}
                    
                    if chunk_id not in discovered_models[model_type]:
                        discovered_models[model_type][chunk_id] = []
                    
                    discovered_models[model_type][chunk_id].append({
                        'filepath': pkl_file,
                        'timestamp': timestamp,
                        'filename': filename
                    })
    
    # Print discovery summary
    logger.info("📋 Discovered chunk models:")
    for model_type, chunks in discovered_models.items():
        logger.info(f"  {model_type}: {len(chunks)} chunks")
        for chunk_id, files in chunks.items():
            logger.info(f"    {chunk_id}: {len(files)} versions")
    
    return discovered_models

def get_latest_models(discovered_models):
    """
    Get the latest version of each chunk model for each model type
    """
    latest_models = {}
    
    for model_type, chunks in discovered_models.items():
        latest_models[model_type] = {}
        
        for chunk_id, files in chunks.items():
            # Sort by timestamp and get the latest
            latest_file = sorted(files, key=lambda x: x['timestamp'], reverse=True)[0]
            latest_models[model_type][chunk_id] = latest_file
    
    return latest_models

def extract_feature_importances(model, model_type):
    """Extract feature importances from different model types with shape consistency"""
    try:
        if hasattr(model, 'feature_importances_'):
            # Tree-based models
            importances = model.feature_importances_
            result = importances.flatten() if hasattr(importances, 'flatten') else importances
            logger.debug(f"✓ Extracted feature_importances_ for {model_type}, shape: {result.shape}")
            return result
            
        elif hasattr(model, 'coef_'):
            # Linear models
            coef = model.coef_
            if coef.ndim > 1:
                # Multi-class: take mean absolute value across classes
                importances = np.mean(np.abs(coef), axis=0)
            else:
                # Binary classification
                importances = np.abs(coef)
            result = importances.flatten() if hasattr(importances, 'flatten') else importances
            logger.debug(f"✓ Extracted coef_ for {model_type}, shape: {result.shape}")
            return result
            
        elif model_type == 'gaussian_nb':
            # Gaussian Naive Bayes - handle carefully
            if hasattr(model, 'sigma_'):
                sigma = model.sigma_
                logger.debug(f"GaussianNB sigma_ shape: {sigma.shape}")
                if sigma.ndim > 1:
                    # Multi-class: average across classes
                    sigma = np.mean(sigma, axis=0)
                # Use inverse of variance as importance (lower variance = more important)
                importances = 1.0 / (sigma + 1e-12)
                result = importances.flatten() if hasattr(importances, 'flatten') else importances
                logger.debug(f"✓ Extracted sigma_ for GaussianNB, shape: {result.shape}")
                return result
                
            elif hasattr(model, 'var_'):
                var = model.var_
                logger.debug(f"GaussianNB var_ shape: {var.shape}")
                if var.ndim > 1:
                    var = np.mean(var, axis=0)
                importances = 1.0 / (var + 1e-12)
                result = importances.flatten() if hasattr(importances, 'flatten') else importances
                logger.debug(f"✓ Extracted var_ for GaussianNB, shape: {result.shape}")
                return result
                
            else:
                logger.warning(f"GaussianNB model missing both sigma_ and var_ attributes")
                return None
                
        else:
            logger.warning(f"Unknown model type or no feature importance method for {model_type}")
            return None
            
    except Exception as e:
        logger.error(f"Error extracting feature importances from {model_type}: {e}")
        return None

def load_chunk_models_from_files(chunk_files):
    """Load chunk models from discovered file paths"""
    chunk_models = {}
    
    for chunk_id, file_info in chunk_files.items():
        filepath = file_info['filepath']
        
        try:
            with open(filepath, 'rb') as f:
                model = pickle.load(f)
                chunk_models[chunk_id] = model
                logger.debug(f"✓ Loaded {file_info['filename']}")
        except Exception as e:
            logger.error(f"❌ Failed to load {filepath}: {e}")
    
    return chunk_models

def get_feature_names():
    """Get feature names from metadata files discovered in the tree"""
    # Check multiple possible metadata locations based on your tree
    metadata_locations = [
        'data/processed/metadata_*.json',
        'tmp/data/processed/metadata_*.json'
    ]
    
    for location_pattern in metadata_locations:
        metadata_files = glob.glob(location_pattern)
        if metadata_files:
            # Get the latest metadata file
            latest_metadata = sorted(metadata_files)[-1]
            try:
                with open(latest_metadata, 'r') as f:
                    metadata = json.load(f)
                
                feature_names = metadata.get('feature_names', [])
                if feature_names:
                    logger.info(f"✓ Loaded {len(feature_names)} feature names from {latest_metadata}")
                    return feature_names
                    
            except Exception as e:
                logger.warning(f"Could not load metadata from {latest_metadata}: {e}")
    
    # Fallback: try to infer from any model file
    logger.info("🔍 Inferring feature names from model files...")
    for model_type in ['decision_tree', 'logistic', 'gaussian_nb']:
        model_files = glob.glob(f'models/chunks/{model_type}_chunk_*.pkl')
        if not model_files:
            model_files = glob.glob(f'tmp/models/chunks/{model_type}_chunk_*.pkl')
        
        if model_files:
            try:
                with open(model_files[0], 'rb') as f:
                    model = pickle.load(f)
                
                importances = extract_feature_importances(model, model_type)
                if importances is not None:
                    num_features = len(importances)
                    feature_names = [f'feature_{i:03d}' for i in range(num_features)]
                    logger.info(f"✓ Inferred {num_features} feature names from {model_type}")
                    return feature_names
                    
            except Exception as e:
                logger.warning(f"Error inferring features from {model_files[0]}: {e}")
    
    # Final fallback
    logger.warning("⚠️ Using default feature names (fallback)")
    return [f'feature_{i:03d}' for i in range(100)]

def analyze_model_feature_importance(model_type, chunk_models, feature_names):
    """Analyze feature importance changes for a specific model type with shape validation"""
    analysis = {
        'model_type': model_type,
        'num_chunks': len(chunk_models),
        'chunk_ids': [],
        'feature_importances': {},
        'feature_stability': {},
        'ranking_changes': {},
        'analysis_timestamp': datetime.now().isoformat(),
        'warnings': []
    }
    
    # First pass: extract importances and validate shapes
    expected_length = None
    valid_chunks = {}
    
    for chunk_id, model in chunk_models.items():
        importances = extract_feature_importances(model, model_type)
        print(f"Chunk {chunk_id}..{model_type}..{importances}")
 
        if importances is None:
            analysis['warnings'].append(f"Chunk {chunk_id}: No feature importances extracted")
            continue
            
        # Convert to numpy array and ensure 1D
        importances_array = np.array(importances).flatten()
        current_length = len(importances_array)
        
        # Set expected length from first valid chunk
        if expected_length is None:
            expected_length = current_length
            logger.info(f"📏 Expected feature length for {model_type}: {expected_length}")
        
        # Validate shape consistency
        if current_length != expected_length:
            warning_msg = f"Chunk {chunk_id}: Feature length mismatch ({current_length} vs {expected_length})"
            analysis['warnings'].append(warning_msg)
            logger.warning(warning_msg)
            
            # Try to handle mismatch by truncating/padding (with warning)
            if current_length > expected_length:
                importances_array = importances_array[:expected_length]
                analysis['warnings'].append(f"Chunk {chunk_id}: Truncated from {current_length} to {expected_length}")
            else:
                # Pad with zeros
                padding = expected_length - current_length
                importances_array = np.pad(importances_array, (0, padding), mode='constant')
                analysis['warnings'].append(f"Chunk {chunk_id}: Padded with {padding} zeros")
        
        # Store valid importances
        valid_chunks[chunk_id] = importances_array.tolist()
    
    if not valid_chunks:
        logger.error(f"❌ No valid feature importances found for {model_type}")
        return None
    
    # Update analysis with valid chunks only
    analysis['chunk_ids'] = list(valid_chunks.keys())
    analysis['feature_importances'] = valid_chunks
    analysis['num_valid_chunks'] = len(valid_chunks)
    
    # Check if we have enough chunks for analysis
    if len(valid_chunks) < 2:
        analysis['warnings'].append(f"Only {len(valid_chunks)} valid chunks found - insufficient for variance analysis")
        logger.warning(f"Only {len(valid_chunks)} valid chunks for {model_type}")
        return analysis
    
    try:
        # Create importances matrix with consistent shape
        importances_matrix = np.array([valid_chunks[cid] for cid in analysis['chunk_ids']])
        
        # Verify matrix shape
        if importances_matrix.ndim != 2:
            error_msg = f"Importances matrix has incorrect dimensions: {importances_matrix.shape}"
            logger.error(error_msg)
            analysis['warnings'].append(error_msg)
            return analysis
        
        logger.info(f"📊 Importances matrix shape: {importances_matrix.shape}")
        
        # Feature variance and stability
        feature_variance = np.var(importances_matrix, axis=0)
        feature_mean = np.mean(importances_matrix, axis=0)
        feature_cv = feature_variance / (feature_mean + 1e-12)
        
        analysis['feature_stability'] = {
            'variance': feature_variance.tolist(),
            'mean': feature_mean.tolist(),
            'coefficient_of_variation': feature_cv.tolist(),
            'std': np.std(importances_matrix, axis=0).tolist()
        }
        
        # Ranking stability analysis
        rankings = [np.argsort(imp)[::-1] for imp in importances_matrix]
        ranking_correlations = []
        
        for i in range(len(rankings)):
            for j in range(i + 1, len(rankings)):
                tau, _ = kendalltau(rankings[i], rankings[j])
                if not np.isnan(tau):  # Filter out NaN correlations
                    ranking_correlations.append(float(tau))
        
        analysis['ranking_changes'] = {
            'avg_ranking_correlation': float(np.mean(ranking_correlations)) if ranking_correlations else 0.0,
            'min_ranking_correlation': float(np.min(ranking_correlations)) if ranking_correlations else 0.0,
            'max_ranking_correlation': float(np.max(ranking_correlations)) if ranking_correlations else 0.0,
            'num_comparisons': len(ranking_correlations)
        }
        
        # Identify important features
        if len(feature_names) >= len(feature_mean):
            # Get indices for top features
            n_features = min(10, len(feature_mean))
            
            stable_idx = np.argsort(feature_variance)[:n_features]
            unstable_idx = np.argsort(feature_variance)[-n_features:][::-1]
            important_idx = np.argsort(feature_mean)[-n_features:][::-1]
            
            analysis['most_stable_features'] = [
                {
                    'feature': feature_names[i] if i < len(feature_names) else f'feature_{i}',
                    'mean_importance': float(feature_mean[i]), 
                    'variance': float(feature_variance[i])
                }
                for i in stable_idx
            ]
            
            analysis['least_stable_features'] = [
                {
                    'feature': feature_names[i] if i < len(feature_names) else f'feature_{i}',
                    'mean_importance': float(feature_mean[i]), 
                    'variance': float(feature_variance[i])
                }
                for i in unstable_idx
            ]
            
            analysis['most_important_features'] = [
                {
                    'feature': feature_names[i] if i < len(feature_names) else f'feature_{i}',
                    'mean_importance': float(feature_mean[i]), 
                    'variance': float(feature_variance[i])
                }
                for i in important_idx
            ]
        
        logger.info(f"✅ Completed analysis for {model_type}: {len(analysis['chunk_ids'])} valid chunks")
        
    except Exception as e:
        logger.error(f"❌ Error in analysis for {model_type}: {e}")
        analysis['warnings'].append(f"Analysis error: {str(e)}")
        return analysis
    
    return analysis

def generate_detailed_feature_visualizations(analysis, model_type, results_dir, feature_names):
    """Generate detailed feature importance visualizations with error handling"""
    if not analysis['chunk_ids'] or len(analysis['chunk_ids']) < 2:
        logger.warning(f"Not enough chunks for visualization: {model_type}")
        return
    
    try:
        # Safely create importances matrix
        importances_list = [analysis['feature_importances'][cid] for cid in analysis['chunk_ids']]
        
        # Ensure all arrays have the same length
        lengths = [len(imp) for imp in importances_list]
        if len(set(lengths)) > 1:
            logger.warning(f"Inconsistent feature lengths: {lengths}")
            # Use the minimum length
            min_length = min(lengths)
            importances_list = [imp[:min_length] for imp in importances_list]
            feature_names = feature_names[:min_length] if len(feature_names) > min_length else feature_names
        
        importances_matrix = np.array(importances_list)
        
        # 1. Comprehensive feature importance heatmap
        plt.figure(figsize=(max(12, len(analysis['chunk_ids'])), 
                          max(10, len(feature_names) // 3)))
        
        # Show all features or top 30 if too many
        if len(feature_names) > 30:
            mean_importance = np.array(analysis['feature_stability']['mean'])
            top_features_idx = np.argsort(mean_importance)[-30:][::-1]
            display_matrix = importances_matrix[:, top_features_idx].T
            display_features = [feature_names[i] for i in top_features_idx]
            title_suffix = " (Top 30 Features)"
        else:
            display_matrix = importances_matrix.T
            display_features = feature_names
            title_suffix = ""
        
        sns.heatmap(display_matrix, 
                    xticklabels=analysis['chunk_ids'],
                    yticklabels=display_features,
                    cmap='viridis', 
                    cbar_kws={'label': 'Feature Importance'})
        plt.title(f'{model_type.upper()} - Feature Importance Across Chunks{title_suffix}')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(f'{results_dir}/comparison_plots/{model_type}_comprehensive_heatmap.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Feature importance evolution line plot
        plt.figure(figsize=(16, 10))
        
        # Plot top 10 most important features over chunks
        mean_importance = np.array(analysis['feature_stability']['mean'])
        top_features_idx = np.argsort(mean_importance)[-10:][::-1]
        
        for i, feature_idx in enumerate(top_features_idx):
            if feature_idx >= len(feature_names):
                continue
            feature_name = feature_names[feature_idx]
            importance_values = importances_matrix[:, feature_idx]
            plt.plot(range(len(analysis['chunk_ids'])), importance_values, 
                    marker='o', linewidth=2, markersize=6, label=feature_name)
        
        plt.xlabel('Chunk Sequence')
        plt.ylabel('Feature Importance')
        plt.title(f'{model_type.upper()} - Top Feature Importance Evolution Across Chunks')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.xticks(range(len(analysis['chunk_ids'])), analysis['chunk_ids'], rotation=45)
        plt.tight_layout()
        plt.savefig(f'{results_dir}/comparison_plots/{model_type}_feature_evolution.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"✓ Generated detailed visualizations for {model_type}")
        
    except Exception as e:
        logger.error(f"Error generating detailed visualizations for {model_type}: {e}")

def generate_individual_chunk_visualizations(analysis, model_type, results_dir, feature_names):
    """Generate individual feature importance plots for each chunk"""
    if not analysis['chunk_ids']:
        return
    
    try:
        # Create directory for this model type
        model_dir = f'{results_dir}/individual_chunks/{model_type}'
        os.makedirs(model_dir, exist_ok=True)
        
        for chunk_id in analysis['chunk_ids']:
            importances = analysis['feature_importances'][chunk_id]
            
            # Create bar plot for this chunk
            plt.figure(figsize=(12, 8))
            
            # Get top 20 features for this chunk
            top_indices = np.argsort(importances)[-20:][::-1]
            top_importances = [importances[i] for i in top_indices]
            top_features = [feature_names[i] if i < len(feature_names) else f'feature_{i}' 
                           for i in top_indices]
            
            colors = plt.cm.viridis(np.linspace(0, 1, len(top_importances)))
            bars = plt.barh(range(len(top_importances)), top_importances, color=colors)
            
            plt.yticks(range(len(top_features)), top_features, fontsize=10)
            plt.xlabel('Feature Importance')
            plt.title(f'{model_type.upper()} - Top Feature Importances\nChunk: {chunk_id}')
            plt.gca().invert_yaxis()
            plt.grid(True, alpha=0.3, axis='x')
            
            # Add value labels on bars
            for i, (bar, value) in enumerate(zip(bars, top_importances)):
                plt.text(bar.get_width() + 0.001, bar.get_y() + bar.get_height()/2, 
                        f'{value:.4f}', ha='left', va='center', fontsize=8)
            
            plt.tight_layout()
            plt.savefig(f'{model_dir}/{chunk_id}_feature_importances.png', 
                       dpi=300, bbox_inches='tight')
            plt.close()
            
        logger.info(f"✓ Generated individual chunk plots for {model_type} in {model_dir}")
        
    except Exception as e:
        logger.error(f"Error generating individual chunk visualizations for {model_type}: {e}")

def generate_cross_model_comparisons(results, results_dir, feature_names):
    """Generate visualizations comparing feature importances across different models"""
    if len(results) < 2:
        return
    
    try:
        plt.figure(figsize=(15, 12))
        
        models = list(results.keys())
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        # Plot 1: Feature importance means comparison
        for model_type in models:
            if model_type in results:
                mean_importances = results[model_type]['feature_stability']['mean']
                # Normalize for better comparison
                mean_importances = np.array(mean_importances)
                if np.sum(mean_importances) > 0:
                    mean_importances = mean_importances / np.sum(mean_importances)
                axes[0].plot(mean_importances, alpha=0.7, label=model_type, linewidth=2)
        
        axes[0].set_xlabel('Feature Index')
        axes[0].set_ylabel('Normalized Mean Importance')
        axes[0].set_title('Normalized Mean Feature Importances Across Models')
        axes[0].legend()
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Feature variance comparison
        for model_type in models:
            if model_type in results:
                variances = results[model_type]['feature_stability']['variance']
                axes[1].plot(variances, alpha=0.7, label=model_type, linewidth=2)
        
        axes[1].set_xlabel('Feature Index')
        axes[1].set_ylabel('Variance')
        axes[1].set_title('Feature Importance Variance Across Models')
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Ranking correlation comparison
        ranking_data = []
        model_labels = []
        for model_type in models:
            if model_type in results and 'ranking_changes' in results[model_type]:
                corr = results[model_type]['ranking_changes'].get('avg_ranking_correlation', 0)
                ranking_data.append(corr)
                model_labels.append(model_type)
        
        if ranking_data:
            bars = axes[2].bar(model_labels, ranking_data, alpha=0.7, 
                              color=['skyblue', 'lightcoral', 'lightgreen'])
            axes[2].set_ylabel('Average Ranking Correlation')
            axes[2].set_title('Feature Ranking Stability Across Models')
            for bar, corr in zip(bars, ranking_data):
                axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                           f'{corr:.3f}', ha='center', va='bottom', fontweight='bold')
            axes[2].grid(True, alpha=0.3)
        
        # Plot 4: Number of chunks analyzed
        chunk_counts = [len(results[model_type]['chunk_ids']) for model_type in models 
                       if model_type in results]
        if chunk_counts:
            bars = axes[3].bar(model_labels, chunk_counts, alpha=0.7,
                              color=['gold', 'lightblue', 'pink'])
            axes[3].set_ylabel('Number of Chunks')
            axes[3].set_title('Chunks Analyzed per Model Type')
            for bar, count in zip(bars, chunk_counts):
                axes[3].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                           f'{count}', ha='center', va='bottom', fontweight='bold')
            axes[3].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(f'{results_dir}/model_comparisons/cross_model_comparison.png', 
                   dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info("✓ Generated cross-model comparison visualizations")
        
    except Exception as e:
        logger.error(f"Error generating cross-model comparisons: {e}")

def save_comprehensive_report(results, results_dir):
    """Save comprehensive analysis report"""
    report = {
        'timestamp': datetime.now().isoformat(),
        'analysis': results,
        'summary': generate_summary(results),
        'discovery_info': {
            'total_models_analyzed': sum(len(data['chunk_ids']) for data in results.values()),
            'model_types': list(results.keys())
        }
    }
    
    with open(f'{results_dir}/comprehensive_feature_analysis.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    
    logger.info(f"✓ Report saved to {results_dir}/comprehensive_feature_analysis.json")

def generate_summary(results):
    """Generate summary of all model analyses"""
    summary = {}
    for model_type, analysis in results.items():
        summary[model_type] = {
            'num_chunks_analyzed': len(analysis['chunk_ids']),
            'avg_ranking_correlation': analysis['ranking_changes'].get('avg_ranking_correlation', 0),
            'avg_feature_variance': float(np.mean(analysis['feature_stability']['variance'])),
            'most_stable_feature': analysis.get('most_stable_features', [{}])[0].get('feature', 'N/A'),
            'most_important_feature': analysis.get('most_important_features', [{}])[0].get('feature', 'N/A'),
            'analysis_timestamp': analysis.get('analysis_timestamp', 'N/A')
        }
    return summary

def print_summary(results):
    """Print summary of findings"""
    print("\n" + "="*80)
    print("🎯 FEATURE IMPORTANCE ANALYSIS SUMMARY")
    print("="*80)
    
    total_chunks = sum(len(analysis['chunk_ids']) for analysis in results.values())
    print(f"\n📊 Total chunks analyzed: {total_chunks}")
    
    for model_type, analysis in results.items():
        print(f"\n🔍 {model_type.upper()}:")
        print(f"   Chunks analyzed: {len(analysis['chunk_ids'])}")
        print(f"   Average ranking correlation: {analysis['ranking_changes'].get('avg_ranking_correlation', 0):.3f}")
        print(f"   Average feature variance: {np.mean(analysis['feature_stability']['variance']):.6f}")
        
        if analysis.get('most_stable_features'):
            print(f"   Most stable feature: {analysis['most_stable_features'][0]['feature']}")
        
        if analysis.get('most_important_features'):
            print(f"   Most important feature: {analysis['most_important_features'][0]['feature']}")
    
    print("\n" + "="*80)
    print("📁 Visualizations saved to:")
    print("  - reports/feature_importance_analysis/individual_chunks/ (per-chunk plots)")
    print("  - reports/feature_importance_analysis/comparison_plots/ (comparison plots)")
    print("  - reports/feature_importance_analysis/model_comparisons/ (cross-model plots)")
    print("="*80)

def analyze_all_models_feature_importance_with_detailed_visualizations():
    """
    Analyze feature importances for all discovered models with detailed visualizations
    """
    # Discover available models
    discovered_models = discover_chunk_models()
    if not discovered_models:
        logger.error("❌ No chunk models found in any location!")
        return {}
    
    # Get latest versions
    latest_models = get_latest_models(discovered_models)
    
    results_dir = 'reports/feature_importance_analysis'
    os.makedirs(results_dir, exist_ok=True)
    
    # Create subdirectories for organized output
    os.makedirs(f'{results_dir}/individual_chunks', exist_ok=True)
    os.makedirs(f'{results_dir}/comparison_plots', exist_ok=True)
    os.makedirs(f'{results_dir}/model_comparisons', exist_ok=True)
    
    results = {}
    feature_names = get_feature_names()
    
    for model_type, chunk_files in latest_models.items():
        logger.info(f"🔍 Analyzing {model_type} feature importance changes...")
        
        # Load chunk models
        chunk_models = load_chunk_models_from_files(chunk_files)
        if not chunk_models:
            logger.warning(f"No valid chunk models found for {model_type}")
            continue
            
        logger.info(f"Loaded {len(chunk_models)} {model_type} chunk models")
        
        # Analyze feature importances with proper shape validation
        analysis = analyze_model_feature_importance(model_type, chunk_models, feature_names)
        
        if analysis:  # Only add if analysis succeeded
            results[model_type] = analysis
            
            # Generate detailed visualizations
            generate_detailed_feature_visualizations(analysis, model_type, results_dir, feature_names)
            
            # Generate individual chunk visualizations
            generate_individual_chunk_visualizations(analysis, model_type, results_dir, feature_names)
        else:
            logger.warning(f"Skipping visualizations for {model_type} due to analysis issues")
    
    # Generate cross-model comparison visualizations
    if results:  # Only if we have successful analyses
        generate_cross_model_comparisons(results, results_dir, feature_names)
        
        # Save comprehensive report
        save_comprehensive_report(results, results_dir)
        
        # Print summary
        print_summary(results)
    else:
        logger.error("❌ No successful analyses to report!")
    
    return results

# Run the analysis
if __name__ == '__main__':
    try:
        logger.info("🚀 Starting comprehensive feature importance analysis...")
        results = analyze_all_models_feature_importance_with_detailed_visualizations()
        if results:
            logger.info("✅ Analysis completed successfully!")
        else:
            logger.warning("⚠️ Analysis completed with issues - check logs for details")
    except Exception as e:
        logger.exception(f"❌ Failed to run feature importance analysis: {e}")

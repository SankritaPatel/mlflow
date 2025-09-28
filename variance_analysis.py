# variance_analysis.py - FINAL REVISED: Corrected results_dir
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy import stats

class VarianceAnalyzer:
    # FIX: Change results_dir to point to where chunk metrics are saved
    def __init__(self, results_dir="reports/chunk_training"): 
        self.results_dir = results_dir
        self.variance_results = {}
    
    def analyze_all_models(self):
        """Analyze variance for all model types"""
        for model_type in ['logistic', 'decision_tree', 'gaussian_nb']:
            self.analyze_model_variance(model_type)
        
        return pd.DataFrame(self.variance_results.values())
    
    def analyze_model_variance(self, model_type):
        """Analyze variance for a specific model type"""
        try:
            # Find latest test results in the corrected directory
            test_files = [f for f in os.listdir(self.results_dir) 
                         if f.startswith(model_type) and f.endswith('.json')]
            
            if not test_files:
                # This message will now be less frequent due to the directory fix
                print(f"No test results found for {model_type}") 
                return None
            
            latest_file = sorted(test_files)[-1]
            with open(f'{self.results_dir}/{latest_file}', 'r') as f:
                results = json.load(f)
            
            # Extract accuracies
            accuracies = []
            chunk_sizes = []
            
            for chunk_id, metrics in results.items():
                if isinstance(metrics, dict) and 'accuracy' in metrics:
                    accuracies.append(metrics['accuracy'])
                    # Chunk size information is not always in the metrics, using placeholder or derived value
                    # For simplicity, we assume metrics don't contain chunk_size here, but we proceed with accuracies
            
            if not accuracies:
                print(f"Found file for {model_type} but no accuracies were present.")
                return None
            
            # Calculate metrics
            mean_accuracy = np.mean(accuracies)
            variance = np.var(accuracies)
            std_dev = np.std(accuracies)
            
            result = {
                'model_type': model_type,
                'mean_accuracy': mean_accuracy,
                'variance': variance,
                'std_dev': std_dev,
                'num_chunks': len(accuracies),
                'accuracies': accuracies 
            }
            
            self.variance_results[model_type] = result
            print(f"Analyzed {model_type}: Mean Accuracy={mean_accuracy:.4f}, Variance={variance:.6f}")
            
            return result
            
        except Exception as e:
            print(f"Error analyzing variance for {model_type}: {e}")
            return None

    def plot_variance_analysis(self, analysis_df):
        """Generate visualizations for variance analysis"""
        if analysis_df.empty:
            print("No analysis data to plot.")
            return

        os.makedirs('reports/variance_analysis', exist_ok=True)
        
        # 1. Accuracy distribution
        plt.figure(figsize=(12, 6))
        for i, row in analysis_df.iterrows():
            plt.hist(row['accuracies'], bins=5, alpha=0.6, label=row['model_type'], density=True)
            
        plt.xlabel('Accuracy on Test Set (Across Chunks)')
        plt.ylabel('Density')
        plt.title('Accuracy Distribution Across Chunks by Model Type')
        plt.legend()
        plt.savefig('reports/variance_analysis/accuracy_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Variance comparison
        plt.figure(figsize=(10, 6))
        models = analysis_df['model_type']
        variances = analysis_df['variance']
        
        plt.bar(models, variances, alpha=0.7)
        plt.xlabel('Model Type')
        plt.ylabel('Variance')
        plt.title('Model Variance Comparison')
        plt.xticks(rotation=45)
        plt.savefig('reports/variance_analysis/variance_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Accuracy vs Variance scatter (Trade-off)
        plt.figure(figsize=(10, 6))
        plt.scatter(analysis_df['mean_accuracy'], analysis_df['variance'], s=100, alpha=0.7)
        
        for i, row in analysis_df.iterrows():
            plt.annotate(row['model_type'], (row['mean_accuracy'], row['variance']),
                        xytext=(5, 5), textcoords='offset points')
        
        plt.xlabel('Mean Accuracy')
        plt.ylabel('Variance')
        plt.title('Accuracy vs Variance Trade-off')
        plt.grid(True, alpha=0.3)
        plt.savefig('reports/variance_accuracy_tradeoff.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Variance analysis plots saved.")
        return analysis_df

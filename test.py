# test.py - REVISED for minimal MLflow embedding
import pandas as pd
import numpy as np
import time
import os
import json
from scipy.sparse import issparse
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
# Original imports for comparison
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB

# --- MLFLOW IMPORTS ---
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
# ----------------------

class ModelTester:
    def __init__(self, processor, trainer):
        self.processor = processor
        self.trainer = trainer
        self.chunk_test_results = {}
        self.final_test_results = {} # To store registered model test results

    # --- ORIGINAL benchmark_models (Preserved) ---
    def benchmark_models(self):
        """Compare all model types (Original function preserved)"""
        results = {}
        model_types = ['logistic', 'decision_tree', 'gaussian_nb']

        # Ensure full-data models are trained if not already
        for model_type in model_types:
            if model_type not in self.trainer.trained_models:
                self.trainer.train_model(model_type)

        for model_type in model_types:
            try:
                print(f"\nStarting benchmark for {model_type}...")
                model = self.trainer.trained_models.get(model_type)
                
                # Evaluate on test data
                X_test, y_test = self.processor.get_test_data()
                
                if model_type == "gaussian_nb" and issparse(X_test): X_test = X_test.toarray()
                
                y_pred = model.predict(X_test)

                accuracy = float(accuracy_score(y_test, y_pred))
                f1 = float(f1_score(y_test, y_pred, average='weighted'))
                
                results[model_type] = {'Accuracy': accuracy, 'F1_Score': f1}

            except Exception as e:
                print(f"Error in benchmarking {model_type}: {e}")
                
        # Save results to JSON file
        os.makedirs("reports/testing", exist_ok=True)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"reports/testing/benchmark_results_{timestamp}.json"
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
            
        return results

    # --- NEW: MLFLOW-AWARE Testing Function ---
    def test_registered_model(self, model_uri):
        """
        Loads the best model from the MLflow Model Registry and tests it 
        on the full test dataset, logging final KPIs/metrics.
        """
        if not MLFLOW_AVAILABLE:
            print("MLflow not available. Cannot test registered model.")
            return {'error': 'MLflow not available'}

        # Use provided URI or fallback to trainer's best model URI
        if model_uri is None and hasattr(self.trainer, 'best_model_uri'):
            model_uri = self.trainer.best_model_uri
        
        if not model_uri:
            print("No model URI provided for testing")
            return {'error': 'No model URI available'}
            
        try:
            model = mlflow.sklearn.load_model(model_uri)
            
            X_test, y_test = self.processor.get_test_data()
            
            # Predict and calculate metrics
            y_pred = model.predict(X_test)
            
            accuracy = float(accuracy_score(y_test, y_pred))
            f1_weighted = float(f1_score(y_test, y_pred, average='weighted', zero_division=0))
            precision_weighted = float(precision_score(y_test, y_pred, average='weighted', zero_division=0))
            recall_weighted = float(recall_score(y_test, y_pred, average='weighted', zero_division=0))
            
            self.final_test_results = {
                'accuracy': accuracy,
                'f1_score_weighted': f1_weighted,
            }

            # Log final KPIs/metrics to the main MLflow run
            mlflow.log_metrics({
                "final_test_accuracy_kpi": accuracy,
                "final_test_f1_score_kpi": f1_weighted,
                "final_test_precision": precision_weighted,
                "final_test_recall": recall_weighted,
            })
            mlflow.set_tag("model_tested_uri", model_uri)
            
            # Log Confusion Matrix artifact (simplified)
            cm = confusion_matrix(y_test, y_pred)
            cm_df = pd.DataFrame(cm)
            cm_path = "reports/final_confusion_matrix.csv"
            os.makedirs("reports", exist_ok=True)
            cm_df.to_csv(cm_path)
            mlflow.log_artifact(cm_path)
            
            return self.final_test_results
            
        except Exception as e:
            print(f"❌ Error testing registered model: {e}")
            return {'error': str(e)}
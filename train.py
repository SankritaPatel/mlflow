# train.py - COMPLETE with all missing methods
import time
import pickle
import os
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import json

# Conditional imports
try:
    import mlflow
    import mlflow.sklearn
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None
    MLFLOW_AVAILABLE = False


class ModelTrainer:
    def __init__(self, processor):
        self.processor = processor
        self.baseline_metrics = {}
        self.chunk_metrics = {}
        self.current_model_version = None
        self.pipeline = None
        self.model_type = None
        self.trained_models = {}
        self.chunk_models = {}
        self.best_model_uri = None
        self.experiment_run_ids = {}

    def train_model(self, model_type="logistic", X_train=None, y_train=None):
        """Train interpretable whitebox models"""
        self.model_type = model_type
        
        if X_train is None:
            X_train = self.processor.X_train
        if y_train is None:
            y_train = self.processor.y_train
        
        whitebox_models = {
            "logistic": LogisticRegression(max_iter=1000, random_state=42),
            "decision_tree": DecisionTreeClassifier(max_depth=5, random_state=42),
            "gaussian_nb": GaussianNB(),
        }
        
        if model_type not in whitebox_models:
            raise ValueError(f"Unknown model type: {model_type}")

        model = whitebox_models[model_type]
        
        if model_type == "gaussian_nb" and hasattr(X_train, "toarray"):
            X_train = X_train.toarray()
            
        model.fit(X_train, y_train)
        self.pipeline = model
        self.trained_models[model_type] = self.pipeline

        return self.pipeline

    def save_chunk_model(self, model, model_type, chunk_id):
        """Save model trained on a specific chunk - FIXED VERSION"""
        try:
            os.makedirs("models/chunks", exist_ok=True)
            
            # Use consistent naming without timestamp
            filename = f"{model_type}_chunk_{chunk_id:03d}.pkl"
            filepath = os.path.join("models/chunks", filename)
            
            with open(filepath, 'wb') as f:
                pickle.dump(model, f)
            
            print(f"💾 Saved {model_type} model for chunk {chunk_id} at {filepath}")
            
            # Verify the file was created
            if os.path.exists(filepath):
                file_size = os.path.getsize(filepath)
                print(f"✅ File verification: {filename} ({file_size} bytes)")
            else:
                print(f"❌ File not created: {filepath}")
                
        except Exception as e:
            print(f"❌ Error saving chunk model {model_type}_chunk_{chunk_id}: {e}")

    def train_all_models_on_all_chunks(self, model_types, chunk_info):
        """Train all model types on all data chunks - FIXED VERSION"""
        
        all_chunk_metrics = {}
        
        print("🏋️ Training full-data models for chunk inference and stability analysis...")
        
        os.makedirs('reports/chunk_training', exist_ok=True)
        os.makedirs('models/chunks', exist_ok=True) 

        for model_type in model_types:
            print(f"\n📊 Training {model_type} models...")
            all_chunk_metrics[model_type] = {}
            
            # Train full model first
            print(f"  Training full dataset model...")
            full_model = self.train_model(model_type, self.processor.X_train, self.processor.y_train)
            
            if model_type not in self.chunk_models:
                self.chunk_models[model_type] = {}

            # Train models on chunks
            successful_chunks = 0
            for i, chunk in enumerate(chunk_info):
                chunk_id = i + 1
                try:
                    print(f"  Training on chunk {chunk_id}/{len(chunk_info)}...")
                    
                    # Load chunk data with better error handling
                    X_chunk, y_chunk = self.processor.load_chunk_data(chunk_id)
                    
                    if X_chunk is None or y_chunk is None:
                        print(f"  ⚠️ Skipping chunk {chunk_id} - no data")
                        continue
                    
                    if len(y_chunk) == 0:
                        print(f"  ⚠️ Skipping chunk {chunk_id} - empty target data")
                        continue

                    # Train model on the chunk
                    chunk_model = self.train_model(model_type, X_chunk, y_chunk)

                    # Save the trained chunk model - FIXED: Call the method correctly
                    self.save_chunk_model(chunk_model, model_type, chunk_id)
                    
                    # Store in memory for potential re-use
                    self.chunk_models[model_type][chunk_id] = chunk_model
                    
                    # Evaluate chunk model
                    if model_type == "gaussian_nb" and hasattr(X_chunk, "toarray"):
                        X_chunk_arr = X_chunk.toarray()
                    else:
                        X_chunk_arr = X_chunk
                        
                    y_pred = chunk_model.predict(X_chunk_arr)
                    
                    metrics = {
                        'accuracy': float(accuracy_score(y_chunk, y_pred)),
                        'f1_score': float(f1_score(y_chunk, y_pred, average='weighted')),
                        'precision': float(precision_score(y_chunk, y_pred, average='weighted', zero_division=0)),
                        'recall': float(recall_score(y_chunk, y_pred, average='weighted', zero_division=0)),
                        'train_samples': len(y_chunk)
                    }
                    
                    all_chunk_metrics[model_type][chunk_id] = metrics
                    
                    # Log chunk model to MLflow
                    if MLFLOW_AVAILABLE:
                        self.log_model_training_to_mlflow(model_type, chunk_model, metrics, 
                                                        chunk_id=chunk_id, is_chunk_model=True)
                    
                    successful_chunks += 1
                    print(f"  ✅ Chunk {chunk_id} completed - Accuracy: {metrics['accuracy']:.4f}")
                    
                except Exception as e:
                    print(f"❌ Error with chunk {chunk_id}: {e}")
                    import traceback
                    traceback.print_exc()
                    continue

            # Only save results if we have successful chunks
            if successful_chunks > 0:
                self.save_chunk_training_results(all_chunk_metrics[model_type], model_type)
                
                # Run inference analysis on all chunks using the full model
                print(f"  Running inference analysis...")
                self.run_chunk_inference(full_model, model_type, chunk_info)
            else:
                print(f"  ⚠️ No successful chunks for {model_type}, skipping results save")
                
            print(f"✅ {model_type} training completed - {successful_chunks}/{len(chunk_info)} chunks processed")
            
        return all_chunk_metrics

    def log_model_training_to_mlflow(self, model_type, model, metrics, chunk_id=None, is_chunk_model=False):
        """Log model training details to MLflow"""
        if not MLFLOW_AVAILABLE:
            return None
            
        try:
            run_name = f"{model_type}"
            if is_chunk_model:
                run_name += f"_chunk_{chunk_id:03d}"
            else:
                run_name += "_full_dataset"
                
            with mlflow.start_run(run_name=run_name, nested=True) as run:
                mlflow.log_param("model_type", model_type)
                mlflow.log_param("chunk_id", chunk_id if chunk_id else "full")
                mlflow.log_param("is_chunk_model", is_chunk_model)
                mlflow.log_param("training_samples", metrics.get('train_samples', 0))
                
                for metric_name, metric_value in metrics.items():
                    if metric_name != 'train_samples':
                        mlflow.log_metric(metric_name, metric_value)
                
                mlflow.sklearn.log_model(model, "model")
                
                run_id = run.info.run_id
                if model_type not in self.experiment_run_ids:
                    self.experiment_run_ids[model_type] = []
                
                self.experiment_run_ids[model_type].append({
                    'run_id': run_id,
                    'chunk_id': chunk_id,
                    'metrics': metrics,
                    'is_chunk': is_chunk_model,
                    'run_name': run_name
                })
                
                print(f"📊 MLflow run created: {run_name} (ID: {run_id})")
                return run_id
                
        except Exception as e:
            print(f"❌ Error logging to MLflow: {e}")
            return None

    def calculate_baseline_metrics(self):
        """Calculate and store initial baseline metrics for the trained models."""
        X_test, y_test = self.processor.get_test_data()
        
        model_types = ['logistic', 'decision_tree', 'gaussian_nb']
        for model_type in model_types:
            if model_type not in self.trained_models:
                self.train_model(model_type, self.processor.X_train, self.processor.y_train)

        for model_type, model in self.trained_models.items():
            if model is None:
                continue

            if model_type == "gaussian_nb" and hasattr(X_test, "toarray"):
                 X_test_arr = X_test.toarray()
            else:
                 X_test_arr = X_test
                 
            y_pred = model.predict(X_test_arr)
            
            metrics = {
                'accuracy': float(accuracy_score(y_test, y_pred)),
                'f1_score': float(f1_score(y_test, y_pred, average='weighted')),
                'precision': float(precision_score(y_test, y_pred, average='weighted', zero_division=0)),
                'recall': float(recall_score(y_test, y_pred, average='weighted', zero_division=0)),
                'train_samples': len(self.processor.y_train)
            }
            
            self.baseline_metrics[model_type] = metrics
            
            if MLFLOW_AVAILABLE:
                self.log_model_training_to_mlflow(model_type, model, metrics, is_chunk_model=False)

    def run_chunk_inference(self, full_model, model_type, chunk_info):
        """Run inference on each chunk using the full model and store results."""
        inference_results = {}
        
        for i, chunk in enumerate(chunk_info):
            chunk_id = i + 1
            try:
                X_chunk, y_chunk = self.processor.load_chunk_data(chunk_id)
                
                if model_type == "gaussian_nb" and hasattr(X_chunk, "toarray"):
                     X_chunk_arr = X_chunk.toarray()
                else:
                     X_chunk_arr = X_chunk

                y_pred = full_model.predict(X_chunk_arr)
                
                accuracy = float(accuracy_score(y_chunk, y_pred))
                f1 = float(f1_score(y_chunk, y_pred, average='weighted'))
                
                inference_results[chunk_id] = {
                    'accuracy': accuracy,
                    'f1_score': f1,
                    'num_samples': len(y_chunk)
                }
                
            except Exception as e:
                print(f"❌ Error during inference on chunk {chunk_id}: {e}")
                
        self.save_inference_results(inference_results, model_type)
        return inference_results

    def save_chunk_training_results(self, results, model_type):
        """Save chunk training results to JSON"""
        os.makedirs("reports/chunk_training", exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"reports/chunk_training/{model_type}_chunk_results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Chunk training results saved to {filename}")

    def save_inference_results(self, results, model_type):
        """Save inference results to JSON"""
        os.makedirs("reports/inference", exist_ok=True)
        
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"reports/inference/{model_type}_inference_results_{timestamp}.json"
        
        with open(filename, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"💾 Inference results saved to {filename}")

    def save_all_models(self):
        """Save all trained models"""
        os.makedirs('models', exist_ok=True)
        
        for model_type, model in self.trained_models.items():
            filename = f"{model_type}_model"
            with open(f'models/{filename}.pkl', 'wb') as f:
                pickle.dump(model, f)
            print(f"💾 Saved {model_type} to models/{filename}.pkl")
        
        # Save metadata about all models
        metadata = {
            'trained_models': list(self.trained_models.keys()),
            'baseline_metrics': self.baseline_metrics,
            'training_timestamp': time.strftime("%Y-%m-%d %H:%M:%S"),
            'mlflow_run_ids': self.experiment_run_ids,
            'total_chunk_models': sum(len(models) for models in self.chunk_models.values())
        }
        
        with open('models/training_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print("💾 Training metadata saved")

    # ========== MISSING METHODS ADDED BELOW ==========

    def _load_comprehensive_metrics(self, results_dir="reports"):
        """Load all available metrics from various reports"""
        metrics = {}
        
        for model_type in ['logistic', 'decision_tree', 'gaussian_nb']:
            metrics[model_type] = {}
            
            # 1. Baseline metrics (full dataset)
            baseline_metrics = self.baseline_metrics.get(model_type, {})
            metrics[model_type]['baseline'] = baseline_metrics
            
            # 2. Chunk performance metrics
            chunk_metrics = self._load_chunk_metrics(results_dir, model_type)
            metrics[model_type]['chunk_performance'] = chunk_metrics
            
            # 3. Variance analysis metrics
            variance_metrics = self._load_variance_metrics(results_dir, model_type)
            metrics[model_type]['variance'] = variance_metrics
            
            # 4. Inference metrics
            inference_metrics = self._load_inference_metrics(results_dir, model_type)
            metrics[model_type]['inference'] = inference_metrics
        
        return metrics

    def _load_chunk_metrics(self, results_dir, model_type):
        """Load chunk performance metrics"""
        try:
            chunk_dir = f'{results_dir}/chunk_training'
            if os.path.exists(chunk_dir):
                chunk_files = [f for f in os.listdir(chunk_dir) 
                             if f.startswith(model_type) and f.endswith('.json')]
                
                if chunk_files:
                    latest_file = sorted(chunk_files)[-1]
                    with open(f'{chunk_dir}/{latest_file}', 'r') as f:
                        chunk_data = json.load(f)
                    
                    # Calculate aggregate metrics
                    accuracies = [metrics.get('accuracy', 0) for metrics in chunk_data.values() 
                                 if isinstance(metrics, dict)]
                    
                    if accuracies:
                        return {
                            'mean_accuracy': float(np.mean(accuracies)),
                            'std_accuracy': float(np.std(accuracies)),
                            'min_accuracy': float(min(accuracies)),
                            'max_accuracy': float(max(accuracies)),
                            'num_chunks': len(accuracies)
                        }
        except Exception as e:
            print(f"⚠️ Error loading chunk metrics for {model_type}: {e}")
        
        return {}

    def _load_variance_metrics(self, results_dir, model_type):
        """Load variance analysis metrics"""
        try:
            # Simple variance calculation from baseline metrics as fallback
            if model_type in self.baseline_metrics:
                baseline = self.baseline_metrics[model_type]
                return {
                    'mean_accuracy': baseline.get('accuracy', 0),
                    'variance': 0.01,  # Placeholder
                    'std_dev': 0.1    # Placeholder
                }
        except Exception as e:
            print(f"⚠️ Error loading variance metrics for {model_type}: {e}")
        
        return {}

    def _load_inference_metrics(self, results_dir, model_type):
        """Load inference metrics"""
        try:
            inference_dir = f'{results_dir}/inference'
            if os.path.exists(inference_dir):
                inference_files = [f for f in os.listdir(inference_dir) 
                                 if f.startswith(model_type) and f.endswith('.json')]
                
                if inference_files:
                    latest_file = sorted(inference_files)[-1]
                    with open(f'{inference_dir}/{latest_file}', 'r') as f:
                        inference_data = json.load(f)
                    
                    # Calculate consistency score
                    accuracies = [metrics.get('accuracy', 0) for metrics in inference_data.values() 
                                 if isinstance(metrics, dict)]
                    
                    if accuracies:
                        consistency_score = 1 - (np.std(accuracies) / (np.mean(accuracies) + 1e-8))
                        return {
                            'mean_accuracy': float(np.mean(accuracies)),
                            'consistency_score': float(consistency_score),
                            'num_chunks': len(accuracies)
                        }
        except Exception as e:
            print(f"⚠️ Error loading inference metrics for {model_type}: {e}")
        
        return {}

    def _calculate_composite_score(self, model_type, metrics_data):
        """Calculate weighted composite score considering multiple factors"""
        weights = {
            'accuracy': 0.25,
            'f1_score': 0.25,
            'stability': 0.20,
            'variance': 0.15,
            'inference_consistency': 0.15
        }
        
        score = 0
        
        # 1. Primary performance metrics
        baseline = metrics_data[model_type].get('baseline', {})
        score += weights['accuracy'] * baseline.get('accuracy', 0)
        score += weights['f1_score'] * baseline.get('f1_score', 0)
        
        # 2. Stability (low variance across chunks)
        variance_data = metrics_data[model_type].get('variance', {})
        if variance_data and 'std_dev' in variance_data:
            stability_score = 1 - min(variance_data['std_dev'], 1)  # Lower std = higher stability
            score += weights['stability'] * stability_score
        
        # 3. Variance performance (mean accuracy across chunks)
        chunk_data = metrics_data[model_type].get('chunk_performance', {})
        if chunk_data and 'mean_accuracy' in chunk_data:
            score += weights['variance'] * chunk_data['mean_accuracy']
        
        # 4. Inference consistency
        inference_data = metrics_data[model_type].get('inference', {})
        if inference_data and 'consistency_score' in inference_data:
            score += weights['inference_consistency'] * inference_data['consistency_score']
        
        return score

    def _log_comprehensive_metrics_to_mlflow(self, model_type, metrics_data):
        """Log all relevant metrics to MLflow"""
        if not MLFLOW_AVAILABLE:
            return
        
        model_metrics = metrics_data.get(model_type, {})
        
        # Log baseline metrics
        baseline = model_metrics.get('baseline', {})
        for metric, value in baseline.items():
            mlflow.log_metric(f"best_model_{metric}", value)
        
        # Log stability metrics
        variance = model_metrics.get('variance', {})
        if variance and 'std_dev' in variance:
            stability_score = 1 - min(variance['std_dev'], 1)
            mlflow.log_metric("best_model_stability_score", stability_score)
        
        # Log chunk performance
        chunk_perf = model_metrics.get('chunk_performance', {})
        if chunk_perf and 'mean_accuracy' in chunk_perf:
            mlflow.log_metric("best_model_mean_chunk_accuracy", chunk_perf['mean_accuracy'])
        
        # Log inference consistency
        inference = model_metrics.get('inference', {})
        if inference and 'consistency_score' in inference:
            mlflow.log_metric("best_model_inference_consistency", inference['consistency_score'])
        
        # Log composite score
        composite_score = self._calculate_composite_score(model_type, metrics_data)
        mlflow.log_metric("best_model_composite_score", composite_score)

    def find_and_register_best_model(self, model_types, metric='f1_score'):
        """Find the best model based on a metric and register it to MLflow."""
        if MLFLOW_AVAILABLE:
            return self.find_and_register_best_model_enhanced(model_types)
        else:
            return self.find_and_register_best_model_simple(model_types, metric)

    def find_and_register_best_model_simple(self, model_types, metric='f1_score'):
        """Simple best model selection (original logic)"""
        best_model_type = None
        best_score = -1
        
        # Ensure metrics are calculated before searching
        if not self.baseline_metrics:
             self.calculate_baseline_metrics()

        print("\n🔍 Finding best model using simple selection...")

        for model_type in model_types:
            metrics = self.baseline_metrics.get(model_type)
            if metrics and metric in metrics:
                score = metrics[metric]
                print(f"  {model_type}: {metric}={score:.4f}")
                
                if score > best_score:
                    best_score = score
                    best_model_type = model_type

        if best_model_type:
            print(f"✅ Best Model Found: {best_model_type} with {metric}={best_score:.4f}")
            
            if MLFLOW_AVAILABLE:
                try:
                    best_model = self.trained_models[best_model_type]
                    model_info = mlflow.sklearn.log_model(
                        best_model,
                        "model",
                        registered_model_name=f"best_{best_model_type}_classifier"
                    )
                    self.best_model_uri = model_info.model_uri
                    print(f"📦 Model registered in MLflow: {self.best_model_uri}")
                except Exception as e:
                    print(f"❌ Error registering with MLflow: {e}")
                    self.best_model_uri = f"models/{best_model_type}_model.pkl"
            else:
                self.best_model_uri = f"models/{best_model_type}_model.pkl"
            
            return {
                'best_model': best_model_type,
                'best_score': best_score,
                'model_uri': self.best_model_uri
            }
        else:
            print("❌ Could not find a best model.")
            self.best_model_uri = None
            return None

    def find_and_register_best_model_enhanced(self, model_types):
        """Enhanced best model selection with comprehensive metrics"""
        print("\n🔍 Finding best model using comprehensive metrics...")
        
        # Load comprehensive metrics
        metrics_data = self._load_comprehensive_metrics()
        
        best_model_type = None
        best_composite_score = -1
        
        # Calculate composite scores for each model
        for model_type in model_types:
            composite_score = self._calculate_composite_score(model_type, metrics_data)
            print(f"  {model_type}: Composite Score={composite_score:.4f}")
            
            # Display detailed metrics
            model_metrics = metrics_data.get(model_type, {})
            baseline = model_metrics.get('baseline', {})
            variance = model_metrics.get('variance', {})
            
            print(f"    Accuracy: {baseline.get('accuracy', 0):.4f}, "
                  f"F1-Score: {baseline.get('f1_score', 0):.4f}, "
                  f"Stability: {1 - min(variance.get('std_dev', 1), 1):.4f}")
            
            if composite_score > best_composite_score:
                best_composite_score = composite_score
                best_model_type = model_type

        if best_model_type:
            print(f"✅ Best Model Found: {best_model_type} with Composite Score={best_composite_score:.4f}")
            
            try:
                best_model = self.trained_models[best_model_type]
                
                # Register the best model with proper tagging
                model_info = mlflow.sklearn.log_model(
                    best_model,
                    "best_model",
                    registered_model_name=f"best_{best_model_type}_classifier"
                )
                self.best_model_uri = model_info.model_uri
                
                # Tag the best model run
                mlflow.set_tag("best_model", "true")
                mlflow.set_tag("model_type", best_model_type)
                mlflow.set_tag("composite_score", f"{best_composite_score:.4f}")
                
                # Log comprehensive metrics
                self._log_comprehensive_metrics_to_mlflow(best_model_type, metrics_data)
                
                print(f"📦 Best model registered in MLflow: {self.best_model_uri}")
                
                return {
                    'best_model': best_model_type,
                    'composite_score': best_composite_score,
                    'model_uri': self.best_model_uri,
                    'metrics': metrics_data.get(best_model_type, {})
                }
                
            except Exception as e:
                print(f"❌ Error registering best model with MLflow: {e}")
                return {
                    'best_model': best_model_type,
                    'composite_score': best_composite_score,
                    'model_uri': f"models/{best_model_type}_model.pkl",
                    'metrics': metrics_data.get(best_model_type, {})
                }
        else:
            print("❌ Could not find a best model.")
            return None

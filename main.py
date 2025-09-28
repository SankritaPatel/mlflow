# main.py - Enhanced MLflow experiment tracking
from dataprocessing import DataProcessor
from train import ModelTrainer
from test import ModelTester
from validate import ModelValidator
from explain import ModelExplainer
from report_generator import ReportGenerator
from fixed_feature_importance_analysis import *
import json
from datetime import datetime
from variance_analysis import VarianceAnalyzer
import os

# --- MLFLOW IMPORTS ---
try:
    import mlflow
    MLFLOW_AVAILABLE = True
except ImportError:
    MLFLOW_AVAILABLE = False
# ----------------------

def setup_mlflow_experiment():
    """Setup MLflow experiment with proper organization"""
    if not MLFLOW_AVAILABLE:
        return None
    
    experiment_name = "Text_Classifier_Stability_Analysis"
    mlflow.set_experiment(experiment_name)
    
    # Create parent run for the entire pipeline
    parent_run = mlflow.start_run(
        run_name=f"Pipeline_Run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        description="Comprehensive model training and evaluation pipeline"
    )
    
    # Log pipeline-level parameters
    mlflow.log_param("pipeline_version", "2.0")
    mlflow.log_param("pipeline_start_time", datetime.now().isoformat())
    mlflow.log_param("total_models", 3)  # logistic, decision_tree, gaussian_nb
    
    return parent_run


def get_latest_best_metrics(trainer, results_dir="reports"):
    """Get the latest comprehensive metrics for model selection"""

    metrics_summary = {}

    for model_type in ['logistic', 'decision_tree', 'gaussian_nb']:
        metrics_summary[model_type] = {}

        # 1. Check for latest test results - with error handling
        test_dir = f'{results_dir}/testing'
        if os.path.exists(test_dir):
            test_files = [f for f in os.listdir(test_dir)
                         if f.startswith(model_type) and f.endswith('.json')]
            if test_files:
                latest_test = sorted(test_files)[-1]
                try:
                    with open(f'{test_dir}/{latest_test}', 'r') as f:
                        test_data = json.load(f)
                    # Aggregate test metrics
                    if test_data and model_type in test_data:
                        metrics_summary[model_type]['latest_test'] = test_data[model_type]
                except Exception as e:
                    print(f"Error loading test metrics for {model_type}: {e}")
        else:
            print(f"Testing directory not found: {test_dir}")

        # 2. Check for variance analysis
        try:
            analyzer = VarianceAnalyzer()
            variance_results = analyzer.analyze_model_variance(model_type)
            if variance_results:
                metrics_summary[model_type]['variance'] = {
                    'mean_accuracy': variance_results.get('mean_accuracy', 0),
                    'variance': variance_results.get('variance', 0),
                    'std_dev': variance_results.get('std_dev', 0)
                }
        except Exception as e:
            print(f"Error loading variance metrics for {model_type}: {e}")

    return metrics_summary


def main():
    print("=" * 70)
    print("ENHANCED MLOps Pipeline - Comprehensive MLflow Tracking")
    print("=" * 70)
    
    # Initialize components
    processor = DataProcessor()
    trainer = ModelTrainer(processor)
    tester = ModelTester(processor, trainer)
    validator = ModelValidator(processor, trainer)
    explainer = ModelExplainer(processor, trainer)
    report_generator = ReportGenerator(processor)

    # Setup MLflow experiment
    if MLFLOW_AVAILABLE:
        parent_run = setup_mlflow_experiment()
        mlflow.log_param("dataset_version", processor.data_version if hasattr(processor, 'data_version') else "unknown")
    else:
        parent_run = None
        print("MLflow not available - running without experiment tracking")
    
    try:
        # Run enhanced pipeline with comprehensive tracking
        print("\n1. Loading and processing data...")
        processor.load_data()

        print("\n2. Engineering features with versioning...")
        X_train, X_test, y_train, y_test = processor.prepare_train_test_split()
        
        if MLFLOW_AVAILABLE:
            mlflow.log_param("training_samples", X_train.shape[0])
            mlflow.log_param("test_samples", X_test.shape[0])
            mlflow.log_param("num_features", X_train.shape[1])
            mlflow.log_param("num_classes", len(processor.class_names))
        
        print("\n3. Creating data chunks for streaming analysis...")
        chunk_info = processor.create_data_chunks(chunk_size=100)
        print(f"   Created {len(chunk_info)} data chunks")
        
        if MLFLOW_AVAILABLE:
            mlflow.log_param("num_chunks", len(chunk_info))
            mlflow.log_param("chunk_size", 100)

        print("\n4. Training models on all chunks with MLflow tracking...")
        chunk_results = trainer.train_all_models_on_all_chunks(
            model_types=["logistic", "decision_tree", "gaussian_nb"],
            chunk_info=chunk_info
        )

        # Calculate baseline metrics (this will log full models to MLflow)
        print("\n4b. Calculating baseline metrics...")
        trainer.calculate_baseline_metrics()

        # Save all models and metadata
        trainer.save_all_models()
        
        print("\n5. Testing the final models...")
        test_results = tester.benchmark_models()

        # Get latest metrics for analysis
        from main import get_latest_best_metrics
        latest_metrics = get_latest_best_metrics(trainer)
        print("Latest metrics for model selection:")
        print(json.dumps(latest_metrics, indent=2))
        
        # Find and register best model
        print("\n5b. Selecting and registering best model...")
        best_model_info = trainer.find_and_register_best_model(
            model_types=["logistic", "decision_tree", "gaussian_nb"]
        )
        
        if MLFLOW_AVAILABLE and best_model_info:
            mlflow.set_tag("best_model_type", best_model_info.get('model_type'))
            mlflow.log_metric("best_model_composite_score", best_model_info.get('composite_score', 0))

        # Test the registered best model
        if MLFLOW_AVAILABLE and trainer.best_model_uri:
            print("\n5c. Testing REGISTERED best model...")
            final_test_results = tester.test_registered_model(trainer.best_model_uri)
            if final_test_results and 'error' not in final_test_results:
                mlflow.log_metric("final_production_accuracy", final_test_results.get('accuracy', 0))
                mlflow.log_metric("final_production_f1", final_test_results.get('f1_score_weighted', 0))
            
        print("\n6. Running model validation (Drift Detection)...")
        data_drift = validator.detect_data_drift(processor.get_test_data()[0], threshold=0.9)
        concept_drift = validator.detect_concept_drift(None, None, threshold=0.05)
        validator.save_drift_history()
        
        if MLFLOW_AVAILABLE:
            mlflow.log_artifact("reports/drift_history.csv")

        print("\n7. Generating Explainability Reports...")
        explainer.save_lime_explanation(num_explanations=5)
        explainer.generate_dice_counterfactuals(num_counterfactuals=2)
        
        if MLFLOW_AVAILABLE:
            mlflow.log_artifact("reports/lime/", artifact_path="explanations")
            mlflow.log_artifact("reports/dice/", artifact_path="explanations")

        print("\n8. Analyzing Model Variance and Generating Final Report...")
        analyzer = VarianceAnalyzer()
        variance_df = analyzer.analyze_all_models()
        analyze_all_models_feature_importance_with_detailed_visualizations()
        
        if MLFLOW_AVAILABLE:
            if os.path.exists("reports/variance_accuracy_tradeoff.png"):
                mlflow.log_artifact("reports/variance_accuracy_tradeoff.png")
            if os.path.exists("reports/feature_importance_analysis/"):
                mlflow.log_artifact("reports/feature_importance_analysis/", artifact_path="analysis")

        comprehensive_report = report_generator.generate_comprehensive_report()
        
        if MLFLOW_AVAILABLE and comprehensive_report:
            mlflow.log_artifact(comprehensive_report, artifact_path="reports")

        # Create final summary
        summary = {
            'pipeline_status': 'COMPLETED',
            'best_model': best_model_info.get('best_model', 'N/A') if best_model_info else 'N/A',
            'best_score': best_model_info.get('composite_score', best_model_info.get('best_score', 0)) if best_model_info else 0,
            'total_chunks': len(chunk_info),
            'total_models_trained': len(trainer.trained_models),
            'mlflow_experiment_runs': len(trainer.experiment_run_ids) if hasattr(trainer, 'experiment_run_ids') else 0,
            'completion_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # Save summary
        os.makedirs("reports", exist_ok=True)
        with open('reports/pipeline_summary.json', 'w') as f:
            json.dump(summary, f, indent=2)
        
        if MLFLOW_AVAILABLE:
            mlflow.log_param("pipeline_end_time", datetime.now().isoformat())
            mlflow.log_metric("pipeline_success", 1)
            mlflow.log_artifact('reports/pipeline_summary.json')
            
            # Log experiment summary
            if hasattr(trainer, 'experiment_run_ids'):
                mlflow.log_dict(trainer.experiment_run_ids, "experiment_run_ids.json")

        print("\n" + "=" * 70)
        print("COMPREHENSIVE PIPELINE COMPLETED WITH MLFLOW TRACKING!")
        if MLFLOW_AVAILABLE:
            print(f"MLflow Experiment: {mlflow.get_experiment_by_name('Text_Classifier_Stability_Analysis').name}")
            print(f"Parent Run ID: {parent_run.info.run_id if parent_run else 'N/A'}")
            print(f"Total Runs Logged: {sum(len(runs) for runs in trainer.experiment_run_ids.values())}")
        if best_model_info:
            print(f"Best Model: {best_model_info.get('best_model')} "
                  f"(Score: {best_model_info.get('composite_score', best_model_info.get('best_score', 0)):.4f})")
        print("=" * 70)

    except Exception as e:
        if MLFLOW_AVAILABLE:
            mlflow.set_tag("status", "FAILED")
            mlflow.log_metric("pipeline_success", 0)
            mlflow.log_param("error_message", str(e))
        print(f"\nError in pipeline execution: {e}")
        import traceback
        traceback.print_exc()

    finally:
        if MLFLOW_AVAILABLE and parent_run:
            mlflow.end_run()

if __name__ == '__main__':
    main()

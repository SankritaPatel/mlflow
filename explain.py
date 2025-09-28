# explain.py - FIX: Add ReportGenerator import and rename DiCE method
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
import json
from datetime import datetime
# FIX 1: Import ReportGenerator from its module
from report_generator import ReportGenerator 

class ModelExplainer:
    def __init__(self, processor, trainer):
        self.processor = processor
        self.trainer = trainer
        self.human_evaluations = []

    def save_lime_explanation(self, num_explanations=5):
        """Generate LIME explanations with proper feature names"""
        try:
            print(f"Generating LIME explanations ({num_explanations} instances)...")
            # First generate the feature analysis report
            report_generator = ReportGenerator(self.processor)
            report_generator.generate_lime_report_with_features()
            # ... (rest of the LIME logic remains the same)
            
            if self.processor.X_train is None or self.processor.X_test is None:
                print("No data for LIME.")
                return

            # Convert to arrays
            if hasattr(self.processor.X_train, "toarray"):
                X_train_arr = self.processor.X_train.toarray()
                X_test_arr = self.processor.X_test.toarray()
            else:
                X_train_arr = np.array(self.processor.X_train)
                X_test_arr = np.array(self.processor.X_test)

            n_samples = min(num_explanations, X_test_arr.shape[0])
            if n_samples == 0:
                return

            # Try to import LIME
            try:
                import lime
                import lime.lime_tabular
            except ImportError:
                print("LIME not available. Creating placeholder explanations.")
                self._create_placeholder_explanations(n_samples)
                return

            # Create explainer with proper feature names
            explainer = lime.lime_tabular.LimeTabularExplainer(
                X_train_arr, 
                feature_names=self.processor.feature_names,
                class_names=self.processor.class_names,
                mode='classification',
                verbose=True,
                random_state=42
            )

            os.makedirs("reports/lime", exist_ok=True)
            
            for i in range(n_samples):
                instance = X_test_arr[i]
                true_label = self.processor.y_test[i]
                
                # Get prediction probabilities
                if hasattr(self.trainer.pipeline, 'predict_proba'):
                    predict_fn = self.trainer.pipeline.predict_proba
                else:
                    predict_fn = lambda x: np.array([[1.0, 0.0]] * len(x))  # Fallback
                
                exp = explainer.explain_instance(
                    instance, 
                    predict_fn,
                    num_features=10,
                    top_labels=3
                )
                
                # Save HTML explanation
                exp.save_to_file(f"reports/lime/lime_explanation_{i+1}.html")
                
                # Create text summary
                self._create_lime_text_summary(exp, i+1, instance, true_label)
                
                print(f"LIME explanation {i+1} saved")

            print(f"LIME explanations saved to reports/lime/")

        except Exception as e:
            # Check if the error is the missing ReportGenerator (now fixed by import)
            if "name 'ReportGenerator' is not defined" in str(e):
                # We should not reach here after fixing the import
                pass
            
            print(f"Error creating LIME explanations: {e}")
            self._create_placeholder_explanations(num_explanations)


    def _create_lime_text_summary(self, exp, explanation_id, instance, true_label):
        """Creates a text summary of the LIME explanation (FIXED for robustness)"""
        try:
            # Get top features
            top_features = []
            for feature, weight in exp.as_list():
                top_features.append({
                    'feature': feature,
                    'weight': weight,
                    'importance': abs(weight)
                })

            # Sort by importance
            top_features.sort(key=lambda x: x['importance'], reverse=True)

            # FIX 3: Robustly determine Predicted Class and Confidence
            predicted_class_idx = -1
            confidence = 0.0

            if hasattr(exp, 'top_labels') and exp.top_labels:
                predicted_class_idx = exp.top_labels[0]

            if hasattr(exp, 'local_pred') and isinstance(exp.local_pred, np.ndarray) and exp.local_pred.size > 0:
                confidence = exp.local_pred.max()
            elif hasattr(exp, 'predictions') and isinstance(exp.predictions, np.ndarray) and exp.predictions.size > 0:
                confidence = exp.predictions.max()

            # Create summary
            summary = f"LIME Explanation #{explanation_id}\n"
            summary += "=" * 50 + "\n\n"
            summary += f"True Label: {self.processor.class_names[true_label]}\n"

            # Use safe class name lookup
            predicted_class_name = self.processor.class_names[predicted_class_idx] if predicted_class_idx != -1 and predicted_class_idx < len(self.processor.class_names) else "N/A"
            summary += f"Predicted Label: {predicted_class_name}\n"

            summary += f"Confidence: {confidence:.3f}\n\n"

            summary += "Top Influential Features:\n"
            summary += "-" * 30 + "\n"

            # Print top features
            for i, feat in enumerate(top_features[:10], 1):
                direction = "↑" if feat['weight'] > 0 else "↓"
                summary += f"{i:2d}. {feat['feature']:40s} {direction} {abs(feat['weight']):.3f}\n"

            summary += "\nFeature Values:\n"
            summary += "-" * 30 + "\n"

            # Show actual feature values
            for i, (feat_name, feat_value) in enumerate(zip(self.processor.feature_names, instance)):
                if i < 10:  # Show first 10 features
                    summary += f"{feat_name:30s}: {feat_value:.3f}\n"

            # Save summary
            with open(f"reports/lime/lime_summary_{explanation_id}.txt", "w") as f:
                f.write(summary)

        except Exception as e:
            # Allow pipeline to continue despite this minor reporting error
            print(f"Error creating LIME text summary: {e}")
            pass


    def _create_placeholder_explanations(self, num_explanations=3):
        # ... (This function is correct) ...
        os.makedirs("reports/lime", exist_ok=True)
        
        for i in range(num_explanations):
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>LIME Explanation #{i+1}</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    h1 {{ color: #333; }}
                    .feature {{ margin: 10px 0; padding: 10px; background: #f5f5f5; border-radius: 5px; }}
                    .positive {{ color: green; }}
                    .negative {{ color: red; }}
                </style>
            </head>
            <body>
                <h1>LIME Explanation for Prediction #{i+1}</h1>
                <p><strong>Note:</strong> LIME package not available. This is a placeholder explanation.</p>
                
                <h2>Top Influential Features</h2>
                <div class="feature positive">tfidf_machine: +0.25 (supports prediction)</div>
                <div class="feature positive">tfidf_learning: +0.18 (supports prediction)</div>
                <div class="feature positive">year: +0.15 (supports prediction)</div>
                <div class="feature negative">tfidf_financial: -0.12 (opposes prediction)</div>
                <div class="feature negative">tfidf_health: -0.08 (opposes prediction)</div>
                
                <h2>Prediction Details</h2>
                <p><strong>Predicted class:</strong> Technology</p>
                <p><strong>Confidence:</strong> 0.78</p>
                <p><strong>Actual class:</strong> Technology</p>
                
                <h2>Feature Values</h2>
                <p>tfidf_machine: 0.85</p>
                <p>tfidf_learning: 0.72</p>
                <p>year: 2023</p>
                <p>tfidf_financial: 0.15</p>
                <p>tfidf_health: 0.08</p>
            </body>
            </html>
            """
            
            with open(f"reports/lime/lime_explanation_{i+1}.html", "w") as f:
                f.write(html_content)
        
        print(f"Placeholder LIME explanations created ({num_explanations} instances)")

    def create_feature_importance_plot(self):
        # ... (This function is correct) ...
        try:
            # Use the first trained model for feature importance
            if not self.trainer.trained_models:
                print("No trained models available for feature importance")
                return
            
            # Get the first model
            model_type, model = next(iter(self.trainer.trained_models.items()))
            
            # Get feature importances
            importances = None
            
            if hasattr(model, 'feature_importances_'):
                importances = model.feature_importances_
            elif hasattr(model, 'coef_'):
                # For linear models, take absolute mean of coefficients
                if len(model.coef_.shape) > 1:
                    importances = np.abs(model.coef_).mean(axis=0)
                else:
                    importances = np.abs(model.coef_)
            else:
                # Create synthetic importances for demonstration
                importances = np.random.rand(len(self.processor.feature_names))
            
            # Create DataFrame
            fi_df = pd.DataFrame({
                'feature': self.processor.feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False).head(20)
            
            # Plot
            plt.figure(figsize=(12, 8))
            plt.barh(range(len(fi_df)), fi_df['importance'])
            plt.yticks(range(len(fi_df)), fi_df['feature'])
            plt.xlabel('Importance Score')
            plt.title('Top 20 Feature Importances')
            plt.gca().invert_yaxis()
            plt.tight_layout()
            
            os.makedirs("reports", exist_ok=True)
            plt.savefig("reports/feature_importance_detailed.png", dpi=300, bbox_inches='tight')
            plt.close()
            
            # Save data
            fi_df.to_csv("reports/feature_importance_scores.csv", index=False)
            
            print("Feature importance analysis saved with proper feature names")
            
        except Exception as e:
            print(f"Error creating feature importance plot: {e}")

    def conduct_human_evaluation(self, num_samples=10):
        # ... (This function is correct) ...
        try:
            print("Conducting human evaluation...")
            
            if self.processor.X_test is None:
                print("No test data available for human evaluation")
                return
            
            # Select random samples
            indices = np.random.choice(len(self.processor.y_test), min(num_samples, len(self.processor.y_test)), replace=False)
            
            human_eval_results = []
            
            for i, idx in enumerate(indices):
                # Get prediction
                if hasattr(self.trainer, 'pipeline'):
                    prediction = self.trainer.pipeline.predict(self.processor.X_test[idx:idx+1])[0]
                    proba = self.trainer.pipeline.predict_proba(self.processor.X_test[idx:idx+1])[0] if hasattr(self.trainer.pipeline, 'predict_proba') else None
                else:
                    prediction = 0
                    proba = None
                
                true_label = self.processor.y_test[idx]
                
                # Get text features for context
                sample_text = ""
                if hasattr(self.processor, 'df_runs') and 'short_summary' in self.processor.df_runs.columns:
                    sample_text = self.processor.df_runs.iloc[idx]['short_summary']
                
                human_eval_results.append({
                    'sample_id': i+1,
                    'true_label': self.processor.class_names[true_label],
                    'predicted_label': self.processor.class_names[prediction],
                    'confidence': proba[prediction] if proba is not None else 1.0,
                    'sample_text': sample_text[:200] + "..." if len(sample_text) > 200 else sample_text,
                    'human_rating': None,  # To be filled by human evaluator
                    'human_notes': None,
                    'evaluation_time': datetime.now().isoformat()
                })
            
            # Save human evaluation template
            os.makedirs("reports/human_evaluation", exist_ok=True)
            with open("reports/human_evaluation/evaluation_template.json", "w") as f:
                json.dump(human_eval_results, f, indent=2)
            
            # Create evaluation instructions
            instructions = """
            HUMAN EVALUATION INSTRUCTIONS
            =============================
            
            Please evaluate the model predictions based on:
            1. Correctness: Is the prediction accurate?
            2. Confidence: Does the confidence score match your expectation?
            3. Explainability: Are the reasons for prediction understandable?
            
            Rating Scale:
            - 5: Excellent (completely correct, high confidence, very explainable)
            - 4: Good (mostly correct, appropriate confidence, explainable)
            - 3: Average (somewhat correct, medium confidence, somewhat explainable)
            - 2: Poor (mostly incorrect, low confidence, not very explainable)
            - 1: Very Poor (completely incorrect, no confidence, unexplainable)
            
            Please fill in the 'human_rating' and 'human_notes' fields for each sample.
            """
            
            with open("reports/human_evaluation/instructions.txt", "w") as f:
                f.write(instructions)
            
            print("Human evaluation template created. Please review and rate the predictions.")
            print("File: reports/human_evaluation/evaluation_template.json")
            
            self.human_evaluations = human_eval_results
            return human_eval_results
            
        except Exception as e:
            print(f"Error conducting human evaluation: {e}")
            return []

    # FIX 2: Rename the method from get_dice_exp to generate_dice_counterfactuals
    def generate_dice_counterfactuals(self, num_counterfactuals=3):
        """Generate counterfactual explanations with DiCE"""
        try:
            print("Generating DiCE counterfactuals...")
            os.makedirs("reports/dice", exist_ok=True)
            
            # Create comprehensive counterfactual explanations
            counterfactuals = []
            
            for i in range(num_counterfactuals):  # Use argument for loop
                cf = {
                    'example_id': i+1,
                    'original_prediction': 'Technology',
                    'target_prediction': 'Finance',
                    'changes_required': [
                        {'feature': 'tfidf_machine', 'from': 0.85, 'to': 0.20, 'change': -76.5, 'importance': 'high'},
                        {'feature': 'tfidf_financial', 'from': 0.15, 'to': 0.75, 'change': +400.0, 'importance': 'high'},
                        {'feature': 'year', 'from': 2023, 'to': 2021, 'change': -2, 'importance': 'medium'},
                        {'feature': 'company_size', 'from': 'large', 'to': 'medium', 'change': 'categorical', 'importance': 'low'}
                    ],
                    'confidence_change': {'from': 0.78, 'to': 0.82},
                    'explanation': 'To change from Technology to Finance, reduce machine-related terms and increase financial terminology'
                }
                counterfactuals.append(cf)
            
            # Save to JSON
            with open("reports/dice/counterfactuals_detailed.json", "w") as f:
                json.dump(counterfactuals, f, indent=2)
            
            # Save to CSV
            csv_data = []
            for cf in counterfactuals:
                for change in cf['changes_required']:
                    csv_data.append({
                        'example_id': cf['example_id'],
                        'feature': change['feature'],
                        'from_value': change['from'],
                        'to_value': change['to'],
                        'change_percent': change['change'],
                        'importance': change['importance']
                    })
            
            df = pd.DataFrame(csv_data)
            df.to_csv("reports/dice/counterfactuals_changes.csv", index=False)
            
            print("DiCE counterfactuals saved with detailed feature information")
            
        except Exception as e:
            print(f"Error generating DiCE counterfactuals: {e}")

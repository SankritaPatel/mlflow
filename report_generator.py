# report_generator.py
import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

class ReportGenerator:
    def __init__(self, processor):
        self.processor = processor
        self.reports_dir = "reports"
        
    def generate_comprehensive_report(self):
        """Generate comprehensive HTML report from all JSON files"""
        try:
            print("Generating comprehensive report...")
            
            # Collect data from all JSON files
            report_data = self._collect_report_data()
            
            # Generate HTML report
            html_content = self._create_html_report(report_data)
            
            # Save report
            os.makedirs(self.reports_dir, exist_ok=True)
            report_path = os.path.join(self.reports_dir, "comprehensive_report.html")
            
            with open(report_path, 'w') as f:
                f.write(html_content)
            
            print(f"Comprehensive report saved to {report_path}")
            return report_path
            
        except Exception as e:
            print(f"Error generating comprehensive report: {e}")
            return None

    def _collect_report_data(self):
        """Collect data from all JSON report files"""
        data = {
            'chunk_training': {},
            'inference': {},
            'testing': {},
            'drift': {},
            'feature_importance': {},
            'summary': {}
        }
        
        # Load chunk training results
        try:
            chunk_files = [f for f in os.listdir('reports/chunk_training') if f.endswith('.json')]
            if chunk_files:
                latest_chunk = sorted(chunk_files)[-1]
                with open(f'reports/chunk_training/{latest_chunk}', 'r') as f:
                    data['chunk_training'] = json.load(f)
        except Exception as e:
            print(f"Error loading chunk training data: {e}")
        
        # Load inference results
        try:
            for model_type in ['logistic', 'decision_tree', 'gaussian_nb']:
                inference_files = [f for f in os.listdir('reports/inference') if f.startswith(model_type) and f.endswith('.json')]
                if inference_files:
                    latest_inference = sorted(inference_files)[-1]
                    with open(f'reports/inference/{latest_inference}', 'r') as f:
                        data['inference'][model_type] = json.load(f)
        except Exception as e:
            print(f"Error loading inference data: {e}")
        
        # Load testing results
        try:
            for model_type in ['logistic', 'decision_tree', 'gaussian_nb']:
                test_files = [f for f in os.listdir('reports/testing') if f.startswith(model_type) and f.endswith('.json')]
                if test_files:
                    latest_test = sorted(test_files)[-1]
                    with open(f'reports/testing/{latest_test}', 'r') as f:
                        data['testing'][model_type] = json.load(f)
        except Exception as e:
            print(f"Error loading testing data: {e}")
        
        # Load drift data
        try:
            if os.path.exists('reports/drift/drift_summary.json'):
                with open('reports/drift/drift_summary.json', 'r') as f:
                    data['drift']['summary'] = json.load(f)
            
            if os.path.exists('reports/drift/chunk_drift_analysis.json'):
                with open('reports/drift/chunk_drift_analysis.json', 'r') as f:
                    data['drift']['chunk_analysis'] = json.load(f)
        except Exception as e:
            print(f"Error loading drift data: {e}")
        
        # Load feature importance
        try:
            if os.path.exists('reports/feature_importance_scores.csv'):
                data['feature_importance'] = pd.read_csv('reports/feature_importance_scores.csv').to_dict('records')
        except Exception as e:
            print(f"Error loading feature importance: {e}")
        
        # Load comprehensive summary
        try:
            if os.path.exists('reports/comprehensive_summary.json'):
                with open('reports/comprehensive_summary.json', 'r') as f:
                    data['summary'] = json.load(f)
        except Exception as e:
            print(f"Error loading summary data: {e}")
        
        return data

    def _create_html_report(self, data):
        """Create comprehensive HTML report"""
        html = f"""
        <!DOCTYPE html>
        <html lang="en">
        <head>
            <meta charset="UTF-8">
            <meta name="viewport" content="width=device-width, initial-scale=1.0">
            <title>MLOps Pipeline Comprehensive Report</title>
            <style>
                body {{ font-family: Arial, sans-serif; margin: 40px; background-color: #f5f5f5; }}
                .container {{ max-width: 1200px; margin: 0 auto; background: white; padding: 30px; border-radius: 10px; box-shadow: 0 4px 6px rgba(0,0,0,0.1); }}
                .header {{ text-align: center; margin-bottom: 30px; padding: 20px; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; border-radius: 10px; }}
                .section {{ margin-bottom: 30px; padding: 20px; border: 1px solid #ddd; border-radius: 8px; background: #fafafa; }}
                .subsection {{ margin: 15px 0; padding: 15px; background: white; border-radius: 6px; border-left: 4px solid #667eea; }}
                .metric-card {{ background: white; padding: 15px; margin: 10px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); text-align: center; }}
                .metric-value {{ font-size: 24px; font-weight: bold; color: #667eea; }}
                .metric-label {{ font-size: 14px; color: #666; }}
                table {{ width: 100%; border-collapse: collapse; margin: 15px 0; }}
                th, td {{ padding: 12px; text-align: left; border-bottom: 1px solid #ddd; }}
                th {{ background-color: #f8f9fa; font-weight: bold; }}
                tr:hover {{ background-color: #f5f5f5; }}
                .chart-container {{ margin: 20px 0; }}
                .feature-list {{ max-height: 300px; overflow-y: auto; border: 1px solid #ddd; padding: 15px; border-radius: 6px; background: white; }}
                .feature-item {{ padding: 5px; border-bottom: 1px solid #eee; }}
                .feature-item:last-child {{ border-bottom: none; }}
                .positive {{ color: green; font-weight: bold; }}
                .negative {{ color: red; font-weight: bold; }}
                .neutral {{ color: blue; font-weight: bold; }}
            </style>
        </head>
        <body>
            <div class="container">
                <div class="header">
                    <h1>🤖 MLOps Pipeline Comprehensive Report</h1>
                    <p>Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
                </div>
        """
        
        # Add summary section
        html += self._create_summary_section(data)
        
        # Add chunk performance section
        html += self._create_chunk_performance_section(data)
        
        # Add model comparison section
        html += self._create_model_comparison_section(data)
        
        # Add drift analysis section
        html += self._create_drift_analysis_section(data)
        
        # Add feature importance section
        html += self._create_feature_importance_section(data)
        
        # Add detailed metrics section
        html += self._create_detailed_metrics_section(data)
        
        html += """
            </div>
        </body>
        </html>
        """
        
        return html

    def _create_summary_section(self, data):
        """Create summary section of the report"""
        summary = data.get('summary', {})
        data_stats = summary.get('data_statistics', {})
        
        section = """
        <div class="section">
            <h2>📊 Executive Summary</h2>
            <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0;">
        """
        
        metrics = [
            ('Data Version', summary.get('data_version', 'N/A')),
            ('Total Samples', data_stats.get('num_samples', 'N/A')),
            ('Number of Features', data_stats.get('num_features', 'N/A')),
            ('Number of Classes', data_stats.get('num_classes', 'N/A')),
            ('Data Chunks', data_stats.get('num_chunks', 'N/A')),
            ('Chunk Size', summary.get('chunk_size', 'N/A'))
        ]
        
        for label, value in metrics:
            section += f"""
            <div class="metric-card">
                <div class="metric-value">{value}</div>
                <div class="metric-label">{label}</div>
            </div>
            """
        
        section += """
            </div>
        </div>
        """
        
        return section

    def _create_chunk_performance_section(self, data):
        """Create chunk performance section"""
        section = """
        <div class="section">
            <h2>📈 Chunk Performance Analysis</h2>
        """
        
        for model_type in ['logistic', 'decision_tree', 'gaussian_nb']:
            test_data = data.get('testing', {}).get(model_type, {})
            if test_data:
                # Create performance table
                rows = []
                for chunk_id, metrics in test_data.items():
                    if isinstance(metrics, dict) and 'accuracy' in metrics:
                        rows.append({
                            'Chunk ID': chunk_id,
                            'Accuracy': f"{metrics['accuracy']:.4f}",
                            'F1 Score': f"{metrics.get('f1_score', 0):.4f}",
                            'Chunk Size': metrics.get('chunk_size', 'N/A')
                        })
                
                if rows:
                    df = pd.DataFrame(rows)
                    section += f"""
                    <div class="subsection">
                        <h3>{model_type.upper()} Model Performance by Chunk</h3>
                        {df.to_html(index=False, classes='table table-striped')}
                    </div>
                    """
        
        section += """
        </div>
        """
        return section

    def _create_model_comparison_section(self, data):
        """Create model comparison section"""
        section = """
        <div class="section">
            <h2>⚖️ Model Comparison</h2>
        """
        
        # Compare best performance across models
        comparison_data = []
        for model_type in ['logistic', 'decision_tree', 'gaussian_nb']:
            test_data = data.get('testing', {}).get(model_type, {})
            if test_data:
                accuracies = [metrics.get('accuracy', 0) for metrics in test_data.values() if isinstance(metrics, dict)]
                if accuracies:
                    comparison_data.append({
                        'Model': model_type,
                        'Best Accuracy': f"{max(accuracies):.4f}",
                        'Average Accuracy': f"{np.mean(accuracies):.4f}",
                        'Worst Accuracy': f"{min(accuracies):.4f}",
                        'Number of Chunks': len(accuracies)
                    })
        
        if comparison_data:
            df = pd.DataFrame(comparison_data)
            section += f"""
            <div class="subsection">
                <h3>Performance Comparison Across Models</h3>
                {df.to_html(index=False, classes='table table-striped')}
            </div>
            """
        
        section += """
        </div>
        """
        return section

    def _create_drift_analysis_section(self, data):
        """Create drift analysis section"""
        drift_data = data.get('drift', {})
        section = """
        <div class="section">
            <h2>🔄 Drift Analysis</h2>
        """
        
        if drift_data.get('summary'):
            summary = drift_data['summary']
            section += f"""
            <div class="subsection">
                <h3>Drift Detection Summary</h3>
                <div style="display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px;">
                    <div class="metric-card">
                        <div class="metric-value">{summary.get('total_drift_events', 0)}</div>
                        <div class="metric-label">Total Drift Events</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{summary.get('data_drift_events', 0)}</div>
                        <div class="metric-label">Data Drift Events</div>
                    </div>
                    <div class="metric-card">
                        <div class="metric-value">{summary.get('concept_drift_events', 0)}</div>
                        <div class="metric-label">Concept Drift Events</div>
                    </div>
                </div>
            </div>
            """
        
        section += """
        </div>
        """
        return section

    def _create_feature_importance_section(self, data):
        """Create feature importance section with ALL feature names"""
        section = """
        <div class="section">
            <h2>🎯 Feature Importance</h2>
        """
        
        # Show top 20 features from feature importance data
        fi_data = data.get('feature_importance', [])
        if fi_data:
            top_features = sorted(fi_data, key=lambda x: x.get('importance', 0), reverse=True)[:20]
            
            section += """
            <div class="subsection">
                <h3>Top 20 Most Important Features</h3>
                <table>
                    <tr><th>Rank</th><th>Feature Name</th><th>Importance Score</th></tr>
            """
            
            for i, feature in enumerate(top_features, 1):
                section += f"""
                <tr>
                    <td>{i}</td>
                    <td>{feature.get('feature', 'N/A')}</td>
                    <td>{feature.get('importance', 0):.6f}</td>
                </tr>
                """
            
            section += """
                </table>
            </div>
            """
        
        # Show ALL feature names available in the processor
        if hasattr(self.processor, 'feature_names') and self.processor.feature_names:
            section += f"""
            <div class="subsection">
                <h3>All Available Features ({len(self.processor.feature_names)} total)</h3>
                <div class="feature-list">
            """
            
            for i, feature in enumerate(self.processor.feature_names, 1):
                section += f'<div class="feature-item">{i}. {feature}</div>'
            
            section += """
                </div>
            </div>
            """
        else:
            section += """
            <div class="subsection">
                <h3>Feature Information</h3>
                <p>Feature names not available in the processor. Ensure feature engineering completed successfully.</p>
            </div>
            """
        
        section += """
        </div>
        """
        return section

    def _create_detailed_metrics_section(self, data):
        """Create detailed metrics section"""
        section = """
        <div class="section">
            <h2>📋 Detailed Metrics</h2>
            <div class="subsection">
                <h3>Data Statistics</h3>
                <pre>
        """
        
        # Add pretty-printed JSON data
        try:
            section += json.dumps(data.get('summary', {}), indent=2)
        except:
            section += "No detailed metrics available"
        
        section += """
                </pre>
            </div>
        </div>
        """
        return section

    def generate_lime_report_with_features(self, num_features=50):
        """Generate enhanced LIME report with all feature names"""
        try:
            # Get all feature names from processor
            if not hasattr(self.processor, 'feature_names') or not self.processor.feature_names:
                print("No feature names available in processor")
                # Try to load from processed data metadata
                feature_names = self._load_feature_names_from_metadata()
                if not feature_names:
                    print("Could not load feature names from metadata")
                    return None
            else:
                feature_names = self.processor.feature_names
            
            # Create enhanced LIME report
            html_content = f"""
            <!DOCTYPE html>
            <html>
            <head>
                <title>LIME Explanation with All Features</title>
                <style>
                    body {{ font-family: Arial, sans-serif; margin: 40px; }}
                    h1, h2 {{ color: #333; }}
                    .feature-section {{ margin: 20px 0; }}
                    .feature-grid {{
                        display: grid;
                        grid-template-columns: repeat(auto-fill, minmax(300px, 1fr));
                        gap: 15px;
                        margin: 20px 0;
                    }}
                    .feature-card {{
                        padding: 15px;
                        background: #f8f9fa;
                        border-radius: 8px;
                        border-left: 4px solid #667eea;
                    }}
                    .feature-name {{ font-weight: bold; color: #333; }}
                    .feature-type {{ color: #666; font-size: 12px; }}
                    .feature-index {{ color: #999; font-size: 11px; }}
                    .summary-stats {{
                        background: #e3f2fd;
                        padding: 20px;
                        border-radius: 8px;
                        margin: 20px 0;
                    }}
                    .stat-item {{ margin: 5px 0; }}
                </style>
            </head>
            <body>
                <h1>📊 LIME Feature Analysis Report</h1>
                <p>Generated on {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</p>
                
                <div class="summary-stats">
                    <h2>Feature Statistics</h2>
                    <div class="stat-item"><strong>Total Features:</strong> {len(feature_names)}</div>
                    <div class="stat-item"><strong>Feature Types:</strong> TF-IDF and Numerical</div>
                    <div class="stat-item"><strong>Data Version:</strong> {getattr(self.processor, 'data_version', 'N/A')}</div>
                </div>
                
                <h2>All Feature Names</h2>
                <div class="feature-grid">
            """
            
            # Add all features to the report
            for i, feature in enumerate(feature_names[:num_features], 1):
                feature_type = "TF-IDF" if feature.startswith(('tfidf', 'word_', 'ngram_')) or len(feature) > 20 else "Numerical"
                
                html_content += f"""
                <div class="feature-card">
                    <div class="feature-index">#{i}</div>
                    <div class="feature-name">{feature}</div>
                    <div class="feature-type">{feature_type}</div>
                </div>
                """
            
            html_content += """
                </div>
                
                <div class="feature-section">
                    <h2>Feature Categories</h2>
                    <ul>
                        <li><strong>TF-IDF Features:</strong> Text-based features from short_summary field</li>
                        <li><strong>Numerical Features:</strong> Structured data features (year, etc.)</li>
                    </ul>
                </div>
                
                <div class="feature-section">
                    <h2>How to Interpret LIME Results</h2>
                    <p>LIME (Local Interpretable Model-agnostic Explanations) shows which features were most influential for each prediction:</p>
                    <ul>
                        <li><span style="color: green; font-weight: bold;">Positive values</span>: Features that supported the prediction</li>
                        <li><span style="color: red; font-weight: bold;">Negative values</span>: Features that opposed the prediction</li>
                        <li><strong>Magnitude</strong>: How strongly the feature influenced the prediction</li>
                    </ul>
                </div>
            </body>
            </html>
            """
            
            # Save the report
            os.makedirs("reports/lime", exist_ok=True)
            report_path = "reports/lime/feature_analysis_report.html"
            
            with open(report_path, 'w') as f:
                f.write(html_content)
            
            print(f"LIME feature analysis report saved to {report_path}")
            return report_path
            
        except Exception as e:
            print(f"Error generating LIME feature report: {e}")
            return None

    def _load_feature_names_from_metadata(self):
        """Try to load feature names from processed data metadata"""
        try:
            # Look for the latest metadata file
            processed_dir = "data/processed"
            if os.path.exists(processed_dir):
                metadata_files = [f for f in os.listdir(processed_dir) if f.startswith('metadata_') and f.endswith('.json')]
                if metadata_files:
                    latest_metadata = sorted(metadata_files)[-1]
                    with open(f'{processed_dir}/{latest_metadata}', 'r') as f:
                        metadata = json.load(f)
                    return metadata.get('feature_names', [])
        except Exception as e:
            print(f"Error loading feature names from metadata: {e}")
        return []

"""
Main pipeline script for coagulation analysis
"""
import yaml
import pandas as pd
import numpy as np
import os
from typing import Dict, List, Optional

from src.preprocessing import ClinicalDataPreprocessor
from src.scoring import CoagulationScorer
from src.trajectory import TrajectoryAnalyzer
from src.embedding import SemanticBridgeGenerator
from src.dr_learner import DRLearnerAnalyzer
from src.visualization import CoagulationVisualizer


class CoagulationAnalysisPipeline:
    """Main pipeline for coagulation analysis"""
    
    def __init__(self, config_path: str = "config/paths.yaml"):
        """Initialize pipeline with configuration"""
        self.config = self.load_config(config_path)
        self.setup_directories()
        
        # Initialize components
        self.preprocessor = ClinicalDataPreprocessor()
        self.scorer = CoagulationScorer()
        self.trajectory_analyzer = TrajectoryAnalyzer()
        self.embedding_generator = SemanticBridgeGenerator()
        self.dr_analyzer = DRLearnerAnalyzer()
        self.visualizer = CoagulationVisualizer()
        
        # Data storage
        self.data = {}
        self.results = {}
    
    def load_config(self, config_path: str) -> Dict:
        """Load configuration from YAML file"""
        with open(config_path, 'r') as f:
            config = yaml.safe_load(f)
        
        # Load parameters if available
        params_path = "config/parameters.yaml"
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                params = yaml.safe_load(f)
                config.update(params)
        
        return config
    
    def setup_directories(self):
        """Create necessary directories"""
        dirs_to_create = [
            self.config.get('data', {}).get('processed', 'data/processed'),
            self.config.get('results', {}).get('figures', 'results/figures'),
            self.config.get('results', {}).get('tables', 'results/tables'),
            self.config.get('results', {}).get('embeddings', 'results/embeddings')
        ]
        
        for directory in dirs_to_create:
            os.makedirs(directory, exist_ok=True)
    
    def load_data(self) -> pd.DataFrame:
        """Load and preprocess data"""
        print("Step 1: Loading and preprocessing data...")
        
        # Load raw data
        raw_data_path = self.config['data']['raw']
        df_raw = pd.read_csv(raw_data_path, encoding='utf-8-sig')
        
        # Define feature columns
        feature_cols = ['TAT', 'PIC', 't-PAIC', 'TM', 'PT', 'APTT', 'TT', 
                       'Fib', 'DD', 'PLT', 'Hb', 'HCT', 'CRP', 'LDH', 'Ca']
        
        # Preprocess data
        df_processed = self.preprocessor.run_full_preprocessing(
            df=df_raw,
            feature_cols=feature_cols,
            id_col='unique_id',
            time_col='Time',
            dept_col='科室',
            treat_col='Treat'
        )
        
        # Save processed data
        processed_path = self.config['data']['processed']
        df_processed.to_csv(processed_path, index=False, encoding='utf-8-sig')
        
        self.data['processed'] = df_processed
        print(f"Preprocessed data shape: {df_processed.shape}")
        
        return df_processed
    
    def calculate_coagulation_states(self) -> pd.DataFrame:
        """Calculate coagulation state scores"""
        print("\nStep 2: Calculating coagulation states...")
        
        if 'processed' not in self.data:
            self.load_data()
        
        df = self.data['processed'].copy()
        
        # Calculate initial scores
        df_with_scores = self.scorer.calculate_scores_for_dataframe(df)
        
        # Build dynamic trajectories
        df_dynamic = self.trajectory_analyzer.build_dynamic_states(df_with_scores)
        
        # Calculate rewards
        df_with_rewards = self.trajectory_analyzer.compute_rewards(df_dynamic)
        
        self.data['with_scores'] = df_with_rewards
        print(f"Added coagulation scores and rewards")
        
        return df_with_rewards
    
    def generate_semantic_embeddings(self) -> Dict:
        """Generate semantic embeddings and bridges"""
        print("\nStep 3: Generating semantic embeddings...")
        
        if 'with_scores' not in self.data:
            self.calculate_coagulation_states()
        
        df = self.data['with_scores']
        
        # Get unique treatment groups
        treat_groups = df["Treat_group"].dropna().unique().tolist()
        treat_groups = sorted([g for g in treat_groups if g != "Unknown"])
        
        # Generate treatment embeddings
        print("  Generating treatment embeddings...")
        treat_emb = self.embedding_generator.generate_treatment_embeddings(treat_groups)
        
        # Generate clinical embeddings
        print("  Generating clinical embeddings...")
        clin_emb = self.embedding_generator.generate_clinical_embeddings()
        
        # Load and generate module embeddings
        print("  Generating module embeddings...")
        gsva_path = self.config['data'].get('gsva', 'data/raw/gsva_res.csv')
        gsva_data = pd.read_csv(gsva_path)
        module_emb = self.embedding_generator.generate_module_embeddings(gsva_data)
        
        # Compute similarity matrices
        print("  Computing similarity matrices...")
        similarity_matrices = self.embedding_generator.compute_similarity_matrices(
            treat_emb, clin_emb, module_emb
        )
        
        # Map clinical data to modules
        print("  Mapping clinical features to modules...")
        clinical_cols = ['TAT', 'PIC', 't-PAIC', 'TM', 'PT', 'APTT', 'TT', 
                        'Fib', 'DD', 'PLT', 'Hb', 'HCT', 'CRP']
        module_names = module_emb["Module"].tolist()
        
        df_module_scores = self.embedding_generator.map_clinical_to_modules(
            df=df,
            sim_mod_clin=similarity_matrices['module_clinical'].iloc[:, 1:].values,
            clinical_cols=clinical_cols,
            module_names=module_names
        )
        
        # Generate embedding features
        print("  Generating embedding features...")
        module_cols = [c for c in df_module_scores.columns if c.startswith('mod_')]
        
        df_with_embeddings = self.embedding_generator.generate_embedding_features(
            df=df.merge(df_module_scores, on='unique_id', how='left'),
            time_cols=clinical_cols,
            module_cols=module_cols,
            group_col='unique_id',
            n_embedding=5,
            n_heads=4
        )
        
        # Store results
        self.results['embeddings'] = {
            'treat_emb': treat_emb,
            'clin_emb': clin_emb,
            'module_emb': module_emb,
            'similarity_matrices': similarity_matrices,
            'df_with_embeddings': df_with_embeddings
        }
        
        # Save embeddings
        embeddings_dir = self.config['results']['embeddings']
        treat_emb.to_csv(f"{embeddings_dir}/treat_embeddings.csv", index=False)
        clin_emb.to_csv(f"{embeddings_dir}/clin_embeddings.csv", index=False)
        module_emb.to_csv(f"{embeddings_dir}/module_embeddings.csv", index=False)
        
        for name, matrix in similarity_matrices.items():
            matrix.to_csv(f"{embeddings_dir}/similarity_{name}.csv", index=False)
        
        self.data['with_embeddings'] = df_with_embeddings
        print("Semantic embeddings generated and saved")
        
        return self.results['embeddings']
    
    def estimate_treatment_effects(self) -> Dict:
        """Estimate heterogeneous treatment effects"""
        print("\nStep 4: Estimating treatment effects...")
        
        if 'with_embeddings' not in self.data:
            self.generate_semantic_embeddings()
        
        df = self.data['with_embeddings']
        
        # Prepare features for ablation study
        print("  Preparing features for ablation study...")
        embedding_cols = [c for c in df.columns if c.startswith('clinical_embedding')]
        
        prepared_data = self.dr_analyzer.prepare_features(
            df=df,
            outcome_col='reward_smooth',
            module_prefix='mod_',
            embedding_cols=embedding_cols
        )
        
        # Run ablation study
        print("  Running ablation study...")
        results_dir = self.config['results']['tables']
        ablation_df, individual_cate = self.dr_analyzer.run_ablation_study(
            prepared_data=prepared_data,
            save_path=results_dir
        )
        
        # Calculate Cohen's d
        print("  Calculating effect sizes...")
        cohens_d_df = self.dr_analyzer.calculate_cohens_d(ablation_df)
        
        # Analyze individual-level significance
        print("  Analyzing individual-level significance...")
        comparisons = [
            ("clin_core_only", "clin_core_module"),
            ("clin_core_module", "clin_core_random")
        ]
        
        key_treatments = [t for t in ['Treat_Anticoagulant', 'Treat_Hemostatic', 
                                     'Treat_Antifibrinolytic', 'Treat_Antiplatelet',
                                     'Treat_Blood Product'] 
                         if t in prepared_data['treatment_cols']]
        
        significance_df = self.dr_analyzer.analyze_individual_level_significance(
            individual_cate=individual_cate,
            df_original=prepared_data['df'],
            comparisons=comparisons,
            key_treatments=key_treatments
        )
        
        # Store results
        self.results['treatment_effects'] = {
            'ablation_df': ablation_df,
            'individual_cate': individual_cate,
            'cohens_d_df': cohens_d_df,
            'significance_df': significance_df
        }
        
        # Save results
        ablation_df.to_csv(f"{results_dir}/ablation_results.csv", index=False)
        cohens_d_df.to_csv(f"{results_dir}/cohens_d_results.csv", index=False)
        significance_df.to_csv(f"{results_dir}/significance_results.csv", index=False)
        
        print("Treatment effect estimation complete")
        
        return self.results['treatment_effects']
    
    def create_visualizations(self):
        """Create all visualizations"""
        print("\nStep 5: Creating visualizations...")
        
        figures_dir = self.config['results']['figures']
        
        # 1. State distribution plots
        print("  Creating state distribution plots...")
        if 'with_scores' in self.data:
            df = self.data['with_scores']
            
            # 2D state distribution
            fig1 = self.visualizer.plot_state_distribution(
                df=df,
                save_path=f"{figures_dir}/state_distribution.png"
            )
            
            # 3D state distribution
            fig2 = self.visualizer.plot_3d_state_distribution(
                df=df,
                save_path=f"{figures_dir}/state_distribution_3d.png"
            )
        
        # 2. Ablation study results
        print("  Creating ablation study visualizations...")
        if 'treatment_effects' in self.results:
            ablation_df = self.results['treatment_effects']['ablation_df']
            
            fig3 = self.visualizer.plot_ablation_results(
                ablation_df=ablation_df,
                save_path=f"{figures_dir}/ablation_results.png"
            )
        
        # 3. Semantic network
        print("  Creating semantic network visualization...")
        if 'embeddings' in self.results:
            embeddings = self.results['embeddings']
            
            sim_mod_clin = embeddings['similarity_matrices']['module_clinical'].iloc[:, 1:].values
            sim_clin_treat = embeddings['similarity_matrices']['clinical_treatment'].iloc[:, 1:].values
            
            modules = embeddings['module_emb']["Module"].tolist()
            clinicals = embeddings['clin_emb']["ClinicalIndex"].tolist()
            treatments = embeddings['treat_emb']["Treatment"].tolist()
            
            fig4 = self.visualizer.plot_semantic_network(
                sim_mod_clin=sim_mod_clin,
                sim_clin_treat=sim_clin_treat,
                modules=modules,
                clinicals=clinicals,
                treatments=treatments,
                save_path=f"{figures_dir}/semantic_network.png"
            )
        
        # 4. Individual patient trajectories
        print("  Creating patient trajectory visualizations...")
        if 'with_scores' in self.data:
            df = self.data['with_scores']
            
            # Select top patients by number of measurements
            patient_counts = df.groupby('unique_id').size()
            top_patients = patient_counts.nlargest(6).index.tolist()
            
            trajectory_dir = f"{figures_dir}/trajectories"
            self.visualizer.plot_patient_trajectories(
                df=df,
                patient_ids=top_patients,
                save_dir=trajectory_dir
            )
        
        # 5. Module activity distribution
        print("  Creating module activity distribution plot...")
        if 'embeddings' in self.results:
            # Load GSVA data
            gsva_path = self.config['data'].get('gsva', 'data/raw/gsva_res.csv')
            gsva_data = pd.read_csv(gsva_path)
            gsva_data = gsva_data.rename(columns={gsva_data.columns[0]: 'Module'})
            gsva_data = gsva_data.set_index('Module')
            
            # Define module colors
            module_colors = {
                "mod_brown": "brown",
                "mod_cyan": "cyan",
                "mod_greenyellow": "greenyellow",
                "mod_pink": "pink",
                "mod_red": "red",
                "mod_yellow": "yellow"
            }
            
            fig5 = self.visualizer.plot_module_activity_distribution(
                gsva_data=gsva_data,
                module_colors=module_colors,
                save_path=f"{figures_dir}/module_activity.png"
            )
        
        # 6. Similarity heatmaps
        print("  Creating similarity heatmaps...")
        if 'embeddings' in self.results:
            embeddings = self.results['embeddings']
            
            # Module-Clinical heatmap
            sim_mod_clin_df = embeddings['similarity_matrices']['module_clinical']
            matrix1 = sim_mod_clin_df.iloc[:, 1:].values
            x_labels1 = sim_mod_clin_df.columns[1:].tolist()
            y_labels1 = sim_mod_clin_df['Module'].tolist()
            
            self.visualizer.plot_similarity_heatmap(
                matrix=matrix1,
                x_labels=x_labels1,
                y_labels=y_labels1,
                title="Module–Clinical Semantic Similarity",
                save_path=f"{figures_dir}/heatmap_mod_clin.png"
            )
            
            # Clinical-Treatment heatmap
            sim_clin_treat_df = embeddings['similarity_matrices']['clinical_treatment']
            matrix2 = sim_clin_treat_df.iloc[:, 1:].values
            x_labels2 = sim_clin_treat_df.columns[1:].tolist()
            y_labels2 = sim_clin_treat_df['ClinicalIndex'].tolist()
            
            self.visualizer.plot_similarity_heatmap(
                matrix=matrix2,
                x_labels=x_labels2,
                y_labels=y_labels2,
                title="Clinical–Treatment Semantic Similarity",
                save_path=f"{figures_dir}/heatmap_clin_treat.png"
            )
        
        print("All visualizations created")
    
    def run_full_analysis(self) -> Dict:
        """Run complete analysis pipeline"""
        print("=" * 60)
        print("Starting Coagulation Analysis Pipeline")
        print("=" * 60)
        
        try:
            # Step 1: Data preprocessing
            self.load_data()
            
            # Step 2: Coagulation state calculation
            self.calculate_coagulation_states()
            
            # Step 3: Semantic embedding generation
            self.generate_semantic_embeddings()
            
            # Step 4: Treatment effect estimation
            self.estimate_treatment_effects()
            
            # Step 5: Visualization
            self.create_visualizations()
            
            print("\n" + "=" * 60)
            print("Analysis Complete!")
            print("=" * 60)
            
            # Print summary statistics
            self.print_summary_statistics()
            
            return self.results
            
        except Exception as e:
            print(f"\nError in analysis pipeline: {str(e)}")
            import traceback
            traceback.print_exc()
            raise
    
    def print_summary_statistics(self):
        """Print summary statistics of the analysis"""
        print("\nSUMMARY STATISTICS:")
        print("-" * 40)
        
        if 'processed' in self.data:
            df = self.data['processed']
            print(f"Total patients: {df['unique_id'].nunique()}")
            print(f"Total measurements: {len(df)}")
            print(f"Average measurements per patient: {len(df) / df['unique_id'].nunique():.1f}")
        
        if 'with_scores' in self.data:
            df = self.data['with_scores']
            print(f"\nCoagulation State Statistics:")
            print(f"  Bleeding score - Mean: {df['bleeding_score_dynamic'].mean():.2f}, "
                  f"Std: {df['bleeding_score_dynamic'].std():.2f}")
            print(f"  Thrombosis score - Mean: {df['thrombosis_score_dynamic'].mean():.2f}, "
                  f"Std: {df['thrombosis_score_dynamic'].std():.2f}")
            print(f"  Fibrinolysis score - Mean: {df['fibrinolysis_score_dynamic'].mean():.2f}, "
                  f"Std: {df['fibrinolysis_score_dynamic'].std():.2f}")
        
        if 'treatment_effects' in self.results:
            ablation_df = self.results['treatment_effects']['ablation_df']
            print(f"\nTreatment Effect Statistics:")
            print(f"  Number of feature sets: {ablation_df['FeatureSet'].nunique()}")
            print(f"  Number of treatments: {ablation_df['Treatment'].nunique()}")
            print(f"  Average CATE mean: {ablation_df['CATE_mean'].mean():.4f}")
            print(f"  Average CATE std: {ablation_df['CATE_std'].mean():.4f}")


def main():
    """Main entry point for the pipeline"""
    # Initialize pipeline
    pipeline = CoagulationAnalysisPipeline()
    
    # Run full analysis
    results = pipeline.run_full_analysis()
    
    return results


if __name__ == "__main__":
    main()
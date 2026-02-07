"""
Double Robust Learning for heterogeneous treatment effect estimation
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from sklearn.preprocessing import StandardScaler, RobustScaler, QuantileTransformer
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingClassifier
from econml.dr import DRLearner
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')


class DRLearnerAnalyzer:
    """Analyze treatment effects using Double Robust Learning"""
    
    def __init__(self, config: Dict = None):
        """Initialize DRLearner analyzer"""
        self.config = config or {}
        self.set_default_parameters()
    
    def set_default_parameters(self):
        """Set default parameters for DRLearner"""
        self.params = {
            'random_state': 42,
            'scale_method': 'robust',  # 'standard', 'robust', 'quantile', or None
            'module_scale': 1.0,
            'force_exempt_treat': ['Treat_Antifibrinolytic'],
            'force_keep_treats': ['Treat_Anticoagulant', 'Treat_Blood Product', 
                                 'Treat_Hemostatic', 'Treat_Antiplatelet'],
            'n_estimators': 100,
            'max_depth': 10,
            'treatment_threshold': 0.05  # Minimum treatment proportion
        }
    
    def prepare_features(self, df: pd.DataFrame, 
                        outcome_col: str,
                        module_prefix: str = 'mod_',
                        embedding_cols: Optional[List[str]] = None) -> Dict:
        """
        Prepare feature sets for ablation study
        
        Args:
            df: Input DataFrame
            outcome_col: Outcome column name
            module_prefix: Prefix for module feature columns
            embedding_cols: List of embedding column names
            
        Returns:
            Dictionary with prepared feature sets
        """
        df_out = df.copy().reset_index(drop=True)
        
        # Validate outcome column
        if outcome_col not in df_out.columns:
            raise ValueError(f"Outcome column '{outcome_col}' not found")
        
        df_out = df_out.dropna(subset=[outcome_col]).reset_index(drop=True)
        
        if len(df_out) < 10:
            raise ValueError(f"Insufficient samples ({len(df_out)}) for model fitting")
        
        # Identify treatment columns
        treatment_cols = [
            c for c in df_out.columns
            if c.startswith('Treat_')
            and c not in ['Treat_group', 'Treat_Other', 'Treat_Thrombolytic']
            and df_out[c].dropna().isin([0, 1, True, False]).all()
        ]
        
        # Force include exempt treatments
        for treat in self.params['force_exempt_treat']:
            if treat in df_out.columns and treat not in treatment_cols:
                treatment_cols.append(treat)
        
        if len(treatment_cols) == 0:
            raise ValueError("No valid treatment columns found")
        
        # Convert to int
        for col in treatment_cols:
            df_out[col] = df_out[col].fillna(0).astype(int)
        
        print(f"Identified treatment columns: {treatment_cols}")
        
        # Define feature categories
        clin_core = ['TAT', 'PIC', 't-PAIC', 'TM', 'PT', 'APTT', 'TT', 'Fib', 'DD', 'PLT']
        clin_all = clin_core + ['Hb', 'HCT', 'PH', 'LAC', 'CRP', 'Alb', 'LDH',
                               'GOT/AST', 'GPT/ALT', 'Ca', 'UA', 'Scr']
        
        # Filter to existing columns
        clin_core_valid = [col for col in clin_core if col in df_out.columns]
        clin_all_valid = [col for col in clin_all if col in df_out.columns]
        module_cols = [c for c in df_out.columns if c.startswith(module_prefix)]
        
        if embedding_cols is None:
            embedding_cols = []
        embedding_cols_valid = [c for c in embedding_cols if c in df_out.columns]
        
        # Remove low variance features
        temp_imp = SimpleImputer(strategy='median')
        
        if len(clin_core_valid) > 0:
            clin_core_temp = temp_imp.fit_transform(df_out[clin_core_valid])
            clin_core_temp_df = pd.DataFrame(clin_core_temp, columns=clin_core_valid)
            clin_core_valid = [c for c in clin_core_valid if clin_core_temp_df[c].std() > 1e-6]
        
        if len(clin_all_valid) > 0:
            clin_all_temp = temp_imp.fit_transform(df_out[clin_all_valid])
            clin_all_temp_df = pd.DataFrame(clin_all_temp, columns=clin_all_valid)
            clin_all_valid = [c for c in clin_all_valid if clin_all_temp_df[c].std() > 1e-6]
        
        # Impute missing values
        imp_clin_core = SimpleImputer(strategy='median')
        imp_clin_all = SimpleImputer(strategy='median')
        imp_module = SimpleImputer(strategy='median')
        imp_embedding = SimpleImputer(strategy='median')
        
        X_clin_core_raw = pd.DataFrame(index=df_out.index)
        if len(clin_core_valid) > 0:
            X_clin_core_raw = pd.DataFrame(
                imp_clin_core.fit_transform(df_out[clin_core_valid]),
                columns=clin_core_valid, index=df_out.index
            )
        
        X_clin_all_raw = pd.DataFrame(index=df_out.index)
        if len(clin_all_valid) > 0:
            X_clin_all_raw = pd.DataFrame(
                imp_clin_all.fit_transform(df_out[clin_all_valid]),
                columns=clin_all_valid, index=df_out.index
            )
        
        X_module_raw = pd.DataFrame(
            imp_module.fit_transform(df_out[module_cols]) if len(module_cols) > 0 
            else np.zeros((len(df_out), 0)),
            columns=module_cols, index=df_out.index
        )
        
        X_embedding_raw = pd.DataFrame(index=df_out.index)
        if len(embedding_cols_valid) > 0:
            X_embedding_raw = pd.DataFrame(
                imp_embedding.fit_transform(df_out[embedding_cols_valid]),
                columns=embedding_cols_valid, index=df_out.index
            )
        
        # Scale features
        if self.params['scale_method'] == 'standard':
            scaler = StandardScaler()
        elif self.params['scale_method'] == 'robust':
            scaler = RobustScaler()
        elif self.params['scale_method'] == 'quantile':
            scaler = QuantileTransformer(output_distribution='normal', 
                                        random_state=self.params['random_state'])
        else:
            scaler = None
        
        def maybe_scale(df_raw, scaler_obj):
            if scaler_obj is None or df_raw.shape[1] == 0 or len(df_raw) == 0:
                return df_raw.copy()
            df_raw = df_raw.copy()
            for col in df_raw.columns:
                if df_raw[col].std() < 1e-6:
                    df_raw[col] = 0
            scaled = pd.DataFrame(
                scaler_obj.fit_transform(df_raw),
                columns=df_raw.columns,
                index=df_raw.index
            )
            return scaled
        
        X_clin_core = maybe_scale(X_clin_core_raw, scaler)
        X_clin_all = maybe_scale(X_clin_all_raw, scaler)
        X_module = maybe_scale(X_module_raw, scaler)
        X_module = X_module * np.clip(self.params['module_scale'], 0.1, 10.0)
        X_embedding = maybe_scale(X_embedding_raw, scaler)
        
        # Create random module features
        X_mod_random = pd.DataFrame(index=X_module.index)
        if X_module.shape[1] > 0:
            mu = X_module.mean(axis=0).values
            sigma = X_module.std(axis=0).replace(0, 1).values
            X_mod_random = pd.DataFrame(
                np.random.normal(loc=mu, scale=sigma, size=X_module.shape),
                columns=X_module.columns, index=X_module.index
            )
        
        # Define feature sets
        feature_sets = {
            "clin_core_only": X_clin_core,
            "clin_all_only": X_clin_all,
            "clin_core_module": pd.concat([X_clin_core, X_module], axis=1, sort=False),
            "clin_core_random": pd.concat([X_clin_core, X_mod_random], axis=1, sort=False),
            "clin_all_module": pd.concat([X_clin_all, X_module], axis=1, sort=False),
            "embedding_only": X_embedding,
            "clin_core_embedding": pd.concat([X_clin_core, X_embedding], axis=1, sort=False)
        }
        
        # Filter empty feature sets
        feature_sets = {k: v for k, v in feature_sets.items() if v.shape[1] > 0}
        
        if len(feature_sets) == 0:
            raise ValueError("All feature sets are empty")
        
        print(f"Valid feature sets: {list(feature_sets.keys())}")
        
        return {
            'df': df_out,
            'treatment_cols': treatment_cols,
            'outcome_col': outcome_col,
            'feature_sets': feature_sets
        }
    
    def run_ablation_study(self, 
                          prepared_data: Dict,
                          save_path: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
        """
        Run ablation study with different feature sets
        
        Args:
            prepared_data: Dictionary with prepared data
            save_path: Path to save results
            
        Returns:
            Tuple of (summary DataFrame, individual CATE dictionaries)
        """
        df = prepared_data['df']
        treatment_cols = prepared_data['treatment_cols']
        outcome_col = prepared_data['outcome_col']
        feature_sets = prepared_data['feature_sets']
        
        results_summary = {}
        results_individual = {}
        
        # Initialize DRLearner model
        dr_model = DRLearner(
            model_regression=RandomForestRegressor(
                n_estimators=self.params['n_estimators'],
                max_depth=self.params['max_depth'],
                random_state=self.params['random_state'],
                n_jobs=-1
            ),
            model_propensity=HistGradientBoostingClassifier(
                max_depth=8,
                random_state=self.params['random_state']
            ),
            model_final=RandomForestRegressor(
                n_estimators=self.params['n_estimators'],
                max_depth=self.params['max_depth'],
                random_state=self.params['random_state'],
                n_jobs=-1
            ),
            random_state=self.params['random_state']
        )
        
        # Process each feature set
        for feat_name, X in tqdm(feature_sets.items(), desc="Processing feature sets"):
            results_summary[feat_name] = {}
            results_individual[feat_name] = pd.DataFrame(index=df.index)
            
            X_filled = X
            
            # Process each treatment
            for treat_col in treatment_cols:
                y = df[outcome_col].values
                w = df[treat_col].values
                
                # Check treatment distribution
                unique_vals = np.unique(w)
                if len(unique_vals) < 2:
                    print(f"Warning: Treatment {treat_col} has no variation")
                    continue
                
                # Skip distribution check for exempt treatments
                if treat_col not in self.params['force_exempt_treat']:
                    treat_ratio = np.sum(w == 1) / len(w)
                    if treat_ratio < self.params['treatment_threshold'] or treat_ratio > 1 - self.params['treatment_threshold']:
                        print(f"Warning: Treatment {treat_col} has extreme distribution ({treat_ratio:.2%})")
                        continue
                
                # Fit DRLearner model
                try:
                    dr_model.fit(Y=y, T=w, X=X_filled)
                    tau = dr_model.effect(X_filled)
                    
                    # Store individual CATE
                    tau_series = pd.Series(tau, index=df.index, name=treat_col)
                    results_individual[feat_name][treat_col] = tau_series
                    
                    # Calculate statistics
                    tau_valid = tau[np.isfinite(tau)]
                    tau_valid = tau_valid[(tau_valid >= np.percentile(tau_valid, 1)) & 
                                         (tau_valid <= np.percentile(tau_valid, 99))]
                    
                    outcome_std = np.std(y) if np.std(y) != 0 else 1.0
                    cate_mean = np.mean(tau_valid) if len(tau_valid) > 0 else 0
                    cate_std = np.std(tau_valid) if len(tau_valid) > 0 else 0
                    
                    results_summary[feat_name][treat_col] = {
                        "CATE_mean": cate_mean,
                        "CATE_std": cate_std,
                        "CATE_mean_std_scaled": cate_mean / outcome_std
                    }
                    
                    print(f"  {feat_name} - {treat_col}: CATE mean = {cate_mean:.6f}")
                    
                except Exception as e:
                    print(f"Error fitting {feat_name} - {treat_col}: {str(e)}")
                    continue
        
        # Create summary DataFrame
        rows = []
        for feat_set, treat_dict in results_summary.items():
            for treat, stats in treat_dict.items():
                rows.append([
                    feat_set, treat, 
                    stats["CATE_mean"], stats["CATE_std"], 
                    stats["CATE_mean_std_scaled"]
                ])
        
        ablation_df = pd.DataFrame(
            rows,
            columns=['FeatureSet', 'Treatment', 'CATE_mean', 'CATE_std', 'CATE_mean_std_scaled']
        )
        
        # Fill NaN values
        for feat_set in results_individual.keys():
            results_individual[feat_set] = results_individual[feat_set].fillna(0)
        
        # Save results if path provided
        if save_path:
            ablation_df.to_csv(f"{save_path}/ablation_results.csv", 
                              index=False, encoding='utf-8-sig')
            
            for feat_set, cate_df in results_individual.items():
                safe_name = feat_set.replace('+', '_').replace(' ', '_')
                cate_df.to_csv(f"{save_path}/individual_cate_{safe_name}.csv", 
                              index=False, encoding='utf-8-sig')
        
        return ablation_df, results_individual
    
    def calculate_cohens_d(self, ablation_df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate Cohen's d effect sizes for module features
        
        Args:
            ablation_df: Ablation study results DataFrame
            
        Returns:
            DataFrame with Cohen's d for each treatment
        """
        treatments = ablation_df['Treatment'].unique()
        individual_results = []
        
        for treatment in treatments:
            # Get baseline and module results
            baseline = ablation_df[(ablation_df['Treatment'] == treatment) & 
                                  (ablation_df['FeatureSet'] == 'clin_core_only')]
            module = ablation_df[(ablation_df['Treatment'] == treatment) & 
                                (ablation_df['FeatureSet'] == 'clin_core_module')]
            
            if len(baseline) > 0 and len(module) > 0:
                baseline_std = baseline['CATE_std'].values[0]
                module_std = module['CATE_std'].values[0]
                
                # Calculate Cohen's d
                mean_diff = baseline_std - module_std
                pooled_sd = np.sqrt((baseline_std**2 + module_std**2) / 2)
                cohens_d = mean_diff / pooled_sd if pooled_sd > 0 else 0
                
                # Interpret effect size
                d_abs = abs(cohens_d)
                if d_abs >= 0.8:
                    effect_size = 'Large'
                elif d_abs >= 0.5:
                    effect_size = 'Medium'
                elif d_abs >= 0.2:
                    effect_size = 'Small'
                else:
                    effect_size = 'Negligible'
                
                individual_results.append({
                    'Treatment': treatment,
                    'Treatment_clean': treatment.replace('Treat_', ''),
                    'Baseline_Std': baseline_std,
                    'Module_Std': module_std,
                    'Mean_Difference': mean_diff,
                    'Percent_Improvement': (mean_diff / baseline_std * 100) if baseline_std > 0 else 0,
                    'Cohens_d': cohens_d,
                    'Effect_Size': effect_size
                })
        
        return pd.DataFrame(individual_results)
    
    def analyze_individual_level_significance(self, 
                                            individual_cate: Dict,
                                            df_original: pd.DataFrame,
                                            comparisons: List[Tuple[str, str]],
                                            key_treatments: List[str]) -> pd.DataFrame:
        """
        Analyze individual-level statistical significance
        
        Args:
            individual_cate: Dictionary of individual CATE DataFrames
            df_original: Original DataFrame with treatment information
            comparisons: List of feature set comparisons
            key_treatments: List of key treatment columns
            
        Returns:
            DataFrame with statistical test results
        """
        from scipy import stats
        from statsmodels.stats.multitest import multipletests
        
        # Identify treated individuals
        treat_cols_in_data = [col for col in df_original.columns if col.startswith('Treat_')]
        df_original['has_treatment'] = df_original[treat_cols_in_data].apply(
            lambda x: (x == 1).any(), axis=1
        )
        treated_indices = df_original[df_original['has_treatment'] == True].index
        
        # Create wide format DataFrame
        df_individual_cate_wide = pd.DataFrame(index=treated_indices)
        
        for feat_set, cate_df in individual_cate.items():
            for treat in key_treatments:
                if treat in cate_df.columns:
                    cate_vals = cate_df[treat].loc[treated_indices]
                    df_individual_cate_wide[f"{feat_set}_{treat}"] = cate_vals
        
        df_individual_cate_wide = df_individual_cate_wide.dropna(how='all')
        
        # Perform statistical tests
        test_results = []
        
        for treat in key_treatments:
            for group1, group2 in comparisons:
                col1 = f"{group1}_{treat}"
                col2 = f"{group2}_{treat}"
                
                if col1 not in df_individual_cate_wide.columns or col2 not in df_individual_cate_wide.columns:
                    continue
                
                # Pairwise comparison
                df_pair = df_individual_cate_wide[[col1, col2]].dropna()
                
                if len(df_pair) < 10:
                    continue
                
                # Wilcoxon signed-rank test
                stat, raw_p = stats.wilcoxon(df_pair[col1], df_pair[col2], alternative='two-sided')
                
                test_results.append([
                    treat, group1, group2, len(df_pair), stat, raw_p, np.nan, 'ns'
                ])
        
        # Create results DataFrame
        test_df = pd.DataFrame(
            test_results,
            columns=['Treatment', 'Group1', 'Group2', 'SampleSize', 
                    'Statistic', 'raw_p', 'corrected_p', 'significance']
        )
        
        # Multiple testing correction
        valid_p_mask = test_df['raw_p'].notna()
        valid_p = test_df.loc[valid_p_mask, 'raw_p']
        
        if len(valid_p) > 0:
            _, corrected_p, _, _ = multipletests(valid_p, method='fdr_bh', alpha=0.05)
            test_df.loc[valid_p_mask, 'corrected_p'] = corrected_p
        
        # Add significance labels
        def sig_label(p):
            if pd.isna(p):
                return 'NA'
            elif p < 0.001:
                return '***'
            elif p < 0.01:
                return '**'
            elif p < 0.05:
                return '*'
            else:
                return 'ns'
        
        test_df['significance'] = test_df['corrected_p'].apply(sig_label)
        
        return test_df
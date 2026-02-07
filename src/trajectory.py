"""
Trajectory analysis for coagulation states
"""
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


class TrajectoryAnalyzer:
    """Analyze temporal trajectories of coagulation states"""
    
    def __init__(self, config: Dict = None):
        """Initialize trajectory analyzer"""
        self.config = config or {}
        self.set_default_parameters()
    
    def set_default_parameters(self):
        """Set default trajectory analysis parameters"""
        self.params = {
            'max_step_delta': 1.0,
            'total_delta_limit': 3.0,
            'dimension_weights': (2.0, 1.0, 1.0),  # bleeding, thrombosis, fibrinolysis
            'hb_weight': 0.5,
            'hct_weight': 0.5,
            'smooth_alpha': 0.5,
            'safe_thresholds': (1.0, 1.0, 1.0),
            'safe_bonus': 1.0,
            'treat_bonus': 0.5,
            'value_cols': ['TAT', 'PIC', 't-PAIC', 'TM', 'PT', 'APTT', 'TT', 'Fib', 'DD', 'PLT']
        }
        
        # Direction mapping for state updates
        self.direction_map = {
            'APTT': {'bleeding': +1},
            'PT': {'bleeding': +1},
            'TT': {'bleeding': +1},
            'PLT': {'bleeding': -1},
            'Fib': {'bleeding': -1, 'thrombosis': +1},
            'TAT': {'thrombosis': +1},
            'TM': {'thrombosis': +1},
            't-PAIC': {'thrombosis': +1, 'fibrinolysis': -1},
            'DD': {'fibrinolysis': +1},
            'PIC': {'fibrinolysis': +1}
        }
    
    def build_dynamic_states(self, df: pd.DataFrame, 
                             id_col: str = "unique_id", 
                             time_col: str = "Time") -> pd.DataFrame:
        """
        Build dynamic state trajectories
        
        Args:
            df: DataFrame with initial coagulation scores
            id_col: Patient ID column name
            time_col: Time column name
            
        Returns:
            DataFrame with dynamic state trajectories
        """
        df = df.sort_values([id_col, time_col]).copy()
        
        # Initialize state columns
        df["bleeding_score_dynamic"] = np.nan
        df["thrombosis_score_dynamic"] = np.nan
        df["fibrinolysis_score_dynamic"] = np.nan
        
        # Process each patient
        for (pid), group in df.groupby([id_col]):
            prev_vals = None
            prev_state = None
            cumulative = np.array([0.0, 0.0, 0.0])
            
            for idx, row in group.iterrows():
                is_treat = pd.notna(row.get("Treat")) and len(str(row.get("Treat"))) > 0
                
                if prev_state is None:
                    # Initial state from scoring
                    bleeding = row.get("bleeding_score", 0)
                    thrombus = row.get("thrombosis_score", 0)
                    fibrinolysis = row.get("fibrinolysis_score", 0)
                    prev_state = np.array([bleeding, thrombus, fibrinolysis], dtype=float)
                else:
                    if is_treat:
                        # No state update during treatment
                        bleeding, thrombus, fibrinolysis = prev_state
                    else:
                        # Calculate delta based on clinical measurements
                        delta_vec = np.zeros(3)  # [bleeding, thrombosis, fibrinolysis]
                        
                        for col in self.params['value_cols']:
                            if pd.notna(row[col]) and pd.notna(prev_vals[col]):
                                diff = (row[col] - prev_vals[col]) * 0.1
                                
                                if col in self.direction_map:
                                    if 'bleeding' in self.direction_map[col]:
                                        delta_vec[0] += self.direction_map[col]['bleeding'] * diff
                                    if 'thrombosis' in self.direction_map[col]:
                                        delta_vec[1] += self.direction_map[col]['thrombosis'] * diff
                                    if 'fibrinolysis' in self.direction_map[col]:
                                        delta_vec[2] += self.direction_map[col]['fibrinolysis'] * diff
                        
                        # Limit step size
                        delta_vec = np.clip(delta_vec, 
                                           -self.params['max_step_delta'], 
                                           self.params['max_step_delta'])
                        
                        # Limit cumulative change
                        for i in range(3):
                            if cumulative[i] + delta_vec[i] > self.params['total_delta_limit']:
                                delta_vec[i] = self.params['total_delta_limit'] - cumulative[i]
                            elif cumulative[i] + delta_vec[i] < -self.params['total_delta_limit']:
                                delta_vec[i] = -self.params['total_delta_limit'] - cumulative[i]
                        
                        # Update state
                        prev_state = np.clip(prev_state + delta_vec, 0.0, np.array([6.0, 7.0, 6.0]))
                        cumulative += delta_vec
                        bleeding, thrombus, fibrinolysis = prev_state
                
                # Store values
                df.at[idx, "bleeding_score_dynamic"] = bleeding
                df.at[idx, "thrombosis_score_dynamic"] = thrombus
                df.at[idx, "fibrinolysis_score_dynamic"] = fibrinolysis
                prev_vals = row[self.params['value_cols']]
        
        return df
    
    def compute_rewards(self, df: pd.DataFrame,
                        id_col: str = "unique_id",
                        time_col: str = "Time",
                        state_cols: Tuple[str, str, str] = ("bleeding_score_dynamic", 
                                                           "thrombosis_score_dynamic", 
                                                           "fibrinolysis_score_dynamic"),
                        hb_col: str = "Hb",
                        hct_col: str = "HCT") -> pd.DataFrame:
        """
        Compute rewards based on state improvements
        
        Args:
            df: DataFrame with dynamic states
            id_col: Patient ID column
            time_col: Time column
            state_cols: State column names
            hb_col: Hemoglobin column name
            hct_col: Hematocrit column name
            
        Returns:
            DataFrame with reward columns
        """
        df = df.sort_values([id_col, time_col]).copy()
        df["reward_raw"] = 0.0
        df["reward"] = 0.0
        df["reward_smooth"] = 0.0
        
        for (pid), group in df.groupby([id_col]):
            prev_state = None
            prev_hb, prev_hct = None, None
            reward_list = []
            
            for idx, row in group.iterrows():
                current_state = np.array([row[col] for col in state_cols], dtype=float)
                hb_val, hct_val = row.get(hb_col, np.nan), row.get(hct_col, np.nan)
                is_treat = pd.notna(row.get("Treat")) and len(str(row.get("Treat"))) > 0
                
                if prev_state is None:
                    reward = 0.0
                else:
                    # State improvement reward
                    delta_state = prev_state - current_state
                    reward = np.sum(delta_state * np.array(self.params['dimension_weights']))
                    
                    # Hb/HCT improvement reward
                    if pd.notna(hb_val) and pd.notna(prev_hb):
                        reward += self.params['hb_weight'] * (hb_val - prev_hb)
                    if pd.notna(hct_val) and pd.notna(prev_hct):
                        reward += self.params['hct_weight'] * (hct_val - prev_hct)
                    
                    # Safe zone reward
                    safe_mask = np.all(current_state <= np.array(self.params['safe_thresholds']))
                    if safe_mask:
                        reward += self.params['safe_bonus']
                    
                    # Treatment reward
                    if is_treat:
                        reward += self.params['treat_bonus']
                    
                    # Scale reward
                    reward = np.tanh(reward)
                
                reward_list.append(reward)
                
                # Update previous values
                prev_state = current_state
                prev_hb, prev_hct = hb_val, hct_val
            
            # Store rewards
            df.loc[group.index, "reward_raw"] = reward_list
            df.loc[group.index, "reward"] = reward_list
            df.loc[group.index, "reward_smooth"] = pd.Series(reward_list).ewm(
                alpha=self.params['smooth_alpha']).mean().values
        
        return df
    
    def analyze_patient_trajectories(self, df: pd.DataFrame, 
                                     min_measurements: int = 3) -> Dict:
        """
        Analyze patient trajectories
        
        Args:
            df: DataFrame with dynamic states and rewards
            min_measurements: Minimum number of measurements per patient
            
        Returns:
            Dictionary with trajectory analysis results
        """
        # Filter patients with sufficient measurements
        patient_counts = df.groupby('unique_id').size()
        multi_patients = patient_counts[patient_counts >= min_measurements].index
        
        results = {
            'n_patients_with_multiple_measurements': len(multi_patients),
            'average_measurements_per_patient': patient_counts.mean(),
            'trajectory_statistics': {}
        }
        
        # Calculate trajectory statistics for each patient
        for pid in multi_patients[:10]:  # Limit to first 10 for demonstration
            patient_data = df[df['unique_id'] == pid].sort_values('Time')
            
            if len(patient_data) >= 2:
                initial_state = patient_data.iloc[0][['bleeding_score_dynamic', 
                                                     'thrombosis_score_dynamic', 
                                                     'fibrinolysis_score_dynamic']].values
                final_state = patient_data.iloc[-1][['bleeding_score_dynamic', 
                                                    'thrombosis_score_dynamic', 
                                                    'fibrinolysis_score_dynamic']].values
                
                improvement = initial_state - final_state
                total_reward = patient_data['reward_smooth'].sum()
                
                results['trajectory_statistics'][pid] = {
                    'n_measurements': len(patient_data),
                    'initial_state': initial_state.tolist(),
                    'final_state': final_state.tolist(),
                    'improvement': improvement.tolist(),
                    'total_reward': total_reward
                }
        
        return results
    
    def cluster_trajectories(self, df: pd.DataFrame, n_clusters: int = 3) -> Dict:
        """
        Cluster patients based on trajectory patterns
        
        Args:
            df: DataFrame with trajectory data
            n_clusters: Number of clusters
            
        Returns:
            Dictionary with clustering results
        """
        # Prepare features for clustering
        features = []
        patient_ids = []
        
        for pid, group in df.groupby('unique_id'):
            if len(group) >= 3:  # Need sufficient points for trajectory features
                # Calculate trajectory features
                states = group[['bleeding_score_dynamic', 
                               'thrombosis_score_dynamic', 
                               'fibrinolysis_score_dynamic']].values
                
                # Simple features: mean, std, slope
                mean_state = np.mean(states, axis=0)
                std_state = np.std(states, axis=0)
                
                # Linear regression slope for each dimension
                time_points = np.arange(len(states))
                slopes = []
                for i in range(3):
                    if np.all(states[:, i] == states[0, i]):
                        slopes.append(0)
                    else:
                        slope = np.polyfit(time_points, states[:, i], 1)[0]
                        slopes.append(slope)
                
                feature_vector = np.concatenate([mean_state, std_state, slopes])
                features.append(feature_vector)
                patient_ids.append(pid)
        
        if len(features) < n_clusters:
            print(f"Warning: Not enough patients ({len(features)}) for {n_clusters} clusters")
            return {}
        
        # Scale features
        scaler = StandardScaler()
        features_scaled = scaler.fit_transform(features)
        
        # Perform K-means clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(features_scaled)
        
        # PCA for visualization
        pca = PCA(n_components=2)
        features_pca = pca.fit_transform(features_scaled)
        
        results = {
            'patient_ids': patient_ids,
            'features': features,
            'features_scaled': features_scaled,
            'clusters': clusters,
            'cluster_centers': kmeans.cluster_centers_,
            'features_pca': features_pca,
            'pca_explained_variance': pca.explained_variance_ratio_,
            'cluster_statistics': {}
        }
        
        # Calculate cluster statistics
        for cluster_id in range(n_clusters):
            cluster_indices = np.where(clusters == cluster_id)[0]
            cluster_features = np.array(features)[cluster_indices]
            
            results['cluster_statistics'][cluster_id] = {
                'n_patients': len(cluster_indices),
                'mean_features': np.mean(cluster_features, axis=0).tolist(),
                'std_features': np.std(cluster_features, axis=0).tolist()
            }
        
        return results
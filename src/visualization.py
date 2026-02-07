"""
Visualization module for coagulation analysis results
"""
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import networkx as nx
from matplotlib.patches import Patch
from matplotlib.colors import LinearSegmentedColormap, LogNorm
import os


class CoagulationVisualizer:
    """Create visualizations for coagulation analysis"""
    
    def __init__(self, config: Dict = None):
        """Initialize visualizer with configuration"""
        self.config = config or {}
        self.set_default_styles()
    
    def set_default_styles(self):
        """Set default visualization styles"""
        plt.rcParams.update({
            'font.sans-serif': ['Arial'],
            'axes.unicode_minus': False,
            'figure.dpi': 600,
            'savefig.dpi': 600,
            'savefig.bbox': 'tight',
            'lines.linewidth': 1.8,
            'lines.markersize': 6,
            'axes.linewidth': 0.8,
            'axes.labelsize': 11,
            'axes.titlesize': 14,
            'axes.titleweight': 'bold',
            'xtick.labelsize': 10,
            'ytick.labelsize': 10,
            'legend.fontsize': 9,
            'legend.frameon': False,
            'grid.linewidth': 0.4,
            'grid.alpha': 0.2,
            'grid.linestyle': '--'
        })
        
        # Color palettes
        self.color_palettes = {
            'nature': ['#4C72B0', '#55A868', '#C44E52', '#8172B2', '#CCB974', '#64B5CD'],
            'set2': ['#66c2a5', '#fc8d62', '#8da0cb', '#e78ac3', '#a6d854', '#ffd92f'],
            'coagulation': {
                'bleeding': '#C73E1D',
                'thrombosis': '#2E86AB',
                'fibrinolysis': '#6A994E',
                'reward': '#3B1F2B',
                'smooth': '#A23B72',
                'safe_line': '#495057',
                'treatment': '#F18F01'
            },
            'treatment': {
                'Anticoagulant': '#FF6B6B',
                'Antiplatelet': '#4ECDC4',
                'Thrombolytic': '#45B7D1',
                'Antifibrinolytic': '#96CEB4',
                'Hemostatic': '#FFEAA7',
                'Blood Product': '#DDA0DD',
                'Other': '#778899'
            }
        }
        
        sns.set_style("whitegrid")
    
    def plot_state_distribution(self, df: pd.DataFrame, 
                               save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot distribution of coagulation states
        
        Args:
            df: DataFrame with state scores
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, axes = plt.subplots(1, 2, figsize=(16, 7))
        
        # Subplot A: State distribution density
        ax1 = axes[0]
        states_combined = pd.DataFrame({
            'Bleeding': df['bleeding_score_dynamic'],
            'Thrombosis': df['thrombosis_score_dynamic'],
            'Fibrinolysis': df['fibrinolysis_score_dynamic']
        })
        
        colors = [self.color_palettes['coagulation']['bleeding'],
                 self.color_palettes['coagulation']['thrombosis'],
                 self.color_palettes['coagulation']['fibrinolysis']]
        
        for i, (col, color) in enumerate(zip(states_combined.columns, colors)):
            states_combined[col].plot(kind='density', ax=ax1, linewidth=3, 
                                     color=color, label=col)
        
        ax1.set_xlabel('State Score', fontsize=12, fontweight='bold')
        ax1.set_ylabel('Density', fontsize=12, fontweight='bold')
        ax1.legend(loc='upper right', fontsize=11, framealpha=0.9)
        ax1.grid(True, alpha=0.3, linestyle='--')
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        
        # Add statistics
        stats_text = []
        for col in states_combined.columns:
            mean_val = states_combined[col].mean()
            std_val = states_combined[col].std()
            stats_text.append(f'{col}: μ={mean_val:.2f}, σ={std_val:.2f}')
        
        ax1.text(0.02, 0.95, '\n'.join(stats_text), transform=ax1.transAxes,
                fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, edgecolor='gray'))
        
        # Subplot B: Treatment effects
        ax2 = axes[1]
        
        if 'Treat_group' in df.columns:
            # Prepare treatment effect data
            treatment_effects = {}
            sample_counts = {}
            
            valid_treatments = df['Treat_group'].dropna().unique()
            treatment_order = ['Anticoagulant', 'Antiplatelet', 'Thrombolytic',
                             'Antifibrinolytic', 'Hemostatic', 'Blood Product', 'Other']
            valid_treatments = [t for t in treatment_order if t in valid_treatments]
            
            for treat_type in valid_treatments:
                treat_patients = df[df['Treat_group'] == treat_type]['unique_id'].unique()
                effects = []
                
                for pid in treat_patients:
                    patient_data = df[df['unique_id'] == pid].sort_values('Time')
                    if len(patient_data) >= 2:
                        treat_idx = (patient_data['Treat_group'].notna() & 
                                    (patient_data['Treat_group'] == treat_type))
                        
                        if treat_idx.any():
                            treat_time = patient_data[treat_idx].iloc[0]['Time']
                            pre_treat = patient_data[patient_data['Time'] < treat_time]
                            post_treat = patient_data[patient_data['Time'] >= treat_time]
                            
                            if len(pre_treat) > 0 and len(post_treat) > 0:
                                baseline = pre_treat.iloc[-1][['bleeding_score_dynamic', 
                                                              'thrombosis_score_dynamic', 
                                                              'fibrinolysis_score_dynamic']].mean()
                                post_treatment = post_treat.iloc[0][['bleeding_score_dynamic', 
                                                                   'thrombosis_score_dynamic', 
                                                                   'fibrinolysis_score_dynamic']].mean()
                                effects.append(post_treatment - baseline)
                
                if effects and len(effects) >= 3:
                    treatment_effects[treat_type] = effects
                    sample_counts[treat_type] = len(effects)
            
            # Create boxplot
            if treatment_effects:
                sorted_treatments = sorted(treatment_effects.keys(), 
                                         key=lambda x: sample_counts[x], reverse=True)
                box_data = [treatment_effects[t] for t in sorted_treatments]
                box_colors = [self.color_palettes['treatment'].get(t, '#7f7f7f') 
                            for t in sorted_treatments]
                
                positions = range(1, len(box_data) + 1)
                bp = ax2.boxplot(box_data, positions=positions, patch_artist=True, widths=0.5)
                
                for patch, color in zip(bp['boxes'], box_colors):
                    patch.set_facecolor(color)
                    patch.set_alpha(0.7)
                
                for median in bp['medians']:
                    median.set_color('black')
                    median.set_linewidth(2)
                
                # Add individual points
                for i, (treat_type, effects) in enumerate([(t, treatment_effects[t]) 
                                                          for t in sorted_treatments]):
                    x_pos = np.random.normal(positions[i], 0.06, size=len(effects))
                    ax2.scatter(x_pos, effects, alpha=0.5, color=box_colors[i], s=25,
                               edgecolors='black', linewidth=0.5, zorder=3)
                
                ax2.set_xticks(positions)
                ax2.set_xticklabels(sorted_treatments, rotation=25, ha='right', 
                                   fontsize=10, fontweight='bold')
                ax2.set_xlim(0.3, len(box_data) + 0.7)
                ax2.axhline(y=0, color='black', linestyle='--', linewidth=1.5, alpha=0.5)
                ax2.set_ylabel('State Score Change\n(Post-treatment - Pre-treatment)', 
                              fontsize=11, fontweight='bold')
        
        ax2.grid(True, alpha=0.2, axis='y', linestyle='--')
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', 
                       bbox_inches='tight', facecolor='white')
        
        return fig
    
    def plot_3d_state_distribution(self, df: pd.DataFrame,
                                  save_path: Optional[str] = None) -> plt.Figure:
        """
        Create 3D visualization of state distribution
        
        Args:
            df: DataFrame with state scores
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        from mpl_toolkits.mplot3d import Axes3D
        
        # Count state combinations
        df_counts = df.groupby(['bleeding_score_dynamic', 
                               'thrombosis_score_dynamic', 
                               'fibrinolysis_score_dynamic']).size().reset_index(name='count')
        size_scaled = np.sqrt(df_counts["count"]) * 40
        
        # Create custom colormap
        colors_custom = [(0, 'lightblue'), (0.3, 'lightgreen'), 
                        (0.6, 'gold'), (0.8, 'orange'), (1, 'darkred')]
        custom_cmap = LinearSegmentedColormap.from_list('custom_gradient', colors_custom)
        
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # Plot bubbles
        scatter = ax.scatter3D(
            df_counts["bleeding_score_dynamic"],
            df_counts["thrombosis_score_dynamic"],
            df_counts["fibrinolysis_score_dynamic"],
            s=size_scaled,
            c=df_counts["count"],
            cmap=custom_cmap,
            norm=LogNorm(vmin=1, vmax=df_counts["count"].max()),
            alpha=0.85,
            edgecolor="black",
            linewidth=0.5,
            depthshade=True
        )
        
        # Set labels and limits
        ax.set_xlabel('Bleeding Score', fontsize=12, fontweight='bold', labelpad=15)
        ax.set_ylabel('Thrombosis Score', fontsize=12, fontweight='bold', labelpad=15)
        ax.set_zlabel('Fibrinolysis Score', fontsize=12, fontweight='bold', labelpad=15)
        
        margin = 1.0
        ax.set_xlim(-margin, 6 + margin)
        ax.set_ylim(-margin, 7 + margin)
        ax.set_zlim(-margin, 6 + margin)
        
        ax.set_xticks(np.arange(0, 7, 1))
        ax.set_yticks(np.arange(0, 8, 1))
        ax.set_zticks(np.arange(0, 7, 1))
        
        ax.grid(True, alpha=0.2, linestyle='--')
        ax.view_init(elev=25, azim=45)
        
        # Add colorbar
        cbar = plt.colorbar(scatter, ax=ax, pad=0.12, shrink=0.7)
        cbar.set_label("Frequency (log scale)", fontsize=11, fontweight='bold', 
                      rotation=270, labelpad=20)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', 
                       bbox_inches='tight', facecolor='white')
        
        return fig
    
    def plot_ablation_results(self, ablation_df: pd.DataFrame,
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot ablation study results
        
        Args:
            ablation_df: Ablation results DataFrame
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        # Preprocess data
        ablation_df_clean = ablation_df.dropna(subset=['CATE_mean', 'CATE_std']).copy()
        
        # Map treatment names
        treatment_name_map = {
            'Treat_Blood Product': 'Blood Product',
            'Treat_Anticoagulant': 'Anticoagulant',
            'Treat_Hemostatic': 'Hemostatic',
            'Treat_Antiplatelet': 'Antiplatelet',
            'Treat_Antifibrinolytic': 'Antifibrinolytic'
        }
        
        ablation_df_clean['Treatment'] = ablation_df_clean['Treatment'].map(
            lambda x: treatment_name_map.get(x, x)
        )
        
        # Map feature set names
        feature_set_map = {
            '仅clin_cor': 'Clin-Core Only',
            '仅clin_all': 'Clin-All Only',
            'clin_cor+mod': 'Clin-Core + Module',
            'clin_cor+random_mod': 'Clin-Core + Random Module',
            'clin_all+mod': 'Clin-All + Module',
            '仅embedding': 'Embedding Only',
            'clin_cor+embedding': 'Clin-Core + Embedding'
        }
        
        ablation_df_clean['FeatureSet'] = ablation_df_clean['FeatureSet'].map(
            lambda x: feature_set_map.get(x, x)
        )
        
        # Group and pivot
        grouped_df = ablation_df_clean.groupby(['Treatment', 'FeatureSet']).agg(
            Avg_CATE_mean=('CATE_mean', 'mean'),
            Avg_CATE_std=('CATE_std', 'mean')
        ).reset_index()
        
        pivot_mean = grouped_df.pivot(index='Treatment', columns='FeatureSet', 
                                     values='Avg_CATE_mean').fillna(0)
        pivot_std = grouped_df.pivot(index='Treatment', columns='FeatureSet', 
                                    values='Avg_CATE_std').fillna(0)
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), sharex=True)
        fig.subplots_adjust(hspace=0.1)
        
        # Plot mean CATE
        colors = self.color_palettes['nature'][:pivot_mean.shape[1]]
        pivot_mean.plot(kind='bar', ax=ax1, width=0.8, color=colors, 
                       edgecolor='black', linewidth=0.8)
        
        ax1.set_ylabel("Average CATE Mean", fontsize=12, fontweight='medium')
        ax1.grid(axis='y', linestyle='--', alpha=0.6)
        ax1.spines['top'].set_visible(False)
        ax1.spines['right'].set_visible(False)
        ax1.legend(title="Feature Set", bbox_to_anchor=(1.02, 1),
                  loc='upper left', fontsize=9, title_fontsize=10, frameon=True)
        
        # Plot CATE standard deviation
        pivot_std.plot(kind='bar', ax=ax2, width=0.8, color=colors, 
                      edgecolor='black', linewidth=0.8)
        
        ax2.set_ylabel("Average CATE Standard Deviation", fontsize=12, fontweight='medium')
        ax2.set_xlabel("Treatment Type", fontsize=12, fontweight='medium')
        ax2.grid(axis='y', linestyle='--', alpha=0.6)
        ax2.spines['top'].set_visible(False)
        ax2.spines['right'].set_visible(False)
        ax2.get_legend().remove()
        ax2.set_xticklabels(pivot_std.index, rotation=45, ha='right', fontsize=10)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', 
                       bbox_inches='tight', facecolor='white')
        
        return fig
    
    def plot_semantic_network(self, sim_mod_clin: np.ndarray,
                             sim_clin_treat: np.ndarray,
                             modules: List[str],
                             clinicals: List[str],
                             treatments: List[str],
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot semantic network connecting modules, clinical features, and treatments
        
        Args:
            sim_mod_clin: Module-clinical similarity matrix
            sim_clin_treat: Clinical-treatment similarity matrix
            modules: List of module names
            clinicals: List of clinical feature names
            treatments: List of treatment names
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        # Create directed graph
        G = nx.DiGraph()
        
        # Add nodes
        G.add_nodes_from(modules, layer='Module')
        G.add_nodes_from(clinicals, layer='Clinical')
        G.add_nodes_from(treatments, layer='Treatment')
        
        # Add edges with threshold
        similarity_threshold = 0.1
        
        # Module → Clinical edges
        for i, mod in enumerate(modules):
            for j, clin in enumerate(clinicals):
                if i < sim_mod_clin.shape[0] and j < sim_mod_clin.shape[1]:
                    weight = sim_mod_clin[i, j]
                    if weight > similarity_threshold:
                        G.add_edge(mod, clin, weight=weight)
        
        # Clinical → Treatment edges
        for i, clin in enumerate(clinicals):
            for j, treat in enumerate(treatments):
                if i < sim_clin_treat.shape[0] and j < sim_clin_treat.shape[1]:
                    weight = sim_clin_treat[i, j]
                    if weight > similarity_threshold:
                        G.add_edge(clin, treat, weight=weight)
        
        # Position nodes
        pos = {}
        layer_gap = 5
        
        def get_uniform_x_positions(node_list, total_width=None):
            if total_width is None:
                total_width = max(len(modules), len(clinicals), len(treatments))
            x_coords = np.linspace(0, total_width, len(node_list))
            return x_coords
        
        max_width = max(len(modules), len(clinicals), len(treatments))
        mod_x = get_uniform_x_positions(modules, max_width)
        clin_x = get_uniform_x_positions(clinicals, max_width)
        treat_x = get_uniform_x_positions(treatments, max_width)
        
        for i, mod in enumerate(modules):
            pos[mod] = (mod_x[i], layer_gap * 2)
        for i, clin in enumerate(clinicals):
            pos[clin] = (clin_x[i], layer_gap)
        for i, treat in enumerate(treatments):
            pos[treat] = (treat_x[i], 0)
        
        # Create figure
        fig = plt.figure(figsize=(16, 10))
        edges = G.edges()
        
        # Set edge widths
        weights = [G[u][v]['weight'] * 3 for u, v in edges]
        weights = np.clip(weights, a_min=0.5, a_max=2)
        
        # Set node colors
        node_colors = []
        for n in G.nodes():
            layer = G.nodes[n]['layer']
            if layer == 'Module':
                node_colors.append('#FF6B6B')
            elif layer == 'Clinical':
                node_colors.append('#4ECDC4')
            elif layer == 'Treatment':
                node_colors.append('#96CEB4')
            else:
                node_colors.append('#CCCCCC')
        
        # Draw network
        nx.draw(
            G, pos, with_labels=True,
            node_size=2000,
            node_color=node_colors,
            arrowsize=15,
            width=weights,
            font_size=7,
            font_weight='bold',
            alpha=0.8,
            edge_color='#666666'
        )
        
        # Add legend
        legend_elements = [
            Patch(facecolor='#FF6B6B', label='Module Layer'),
            Patch(facecolor='#4ECDC4', label='Clinical Layer'),
            Patch(facecolor='#96CEB4', label='Treatment Layer')
        ]
        plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.title("Module–Clinical–Treatment Semantic Bridge Network", 
                 fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=600, bbox_inches='tight', facecolor='white')
            plt.savefig(save_path.replace('.png', '.pdf'), format='pdf', 
                       bbox_inches='tight', facecolor='white')
        
        return fig
    
    def plot_patient_trajectories(self, df: pd.DataFrame,
                                 patient_ids: List[str],
                                 save_dir: str) -> None:
        """
        Plot individual patient trajectories
        
        Args:
            df: DataFrame with patient data
            patient_ids: List of patient IDs to plot
            save_dir: Directory to save figures
        """
        os.makedirs(save_dir, exist_ok=True)
        
        colors = self.color_palettes['coagulation']
        
        for idx, pid in enumerate(patient_ids[:6]):  # Limit to 6 patients
            patient_data = df[df['unique_id'] == pid].sort_values("Time")
            
            if len(patient_data) < 2:
                continue
            
            # Create timepoint labels
            timepoints = [f"T{i+1}" for i in range(len(patient_data))]
            
            # Create figure
            fig = plt.figure(figsize=(18, 4.2))
            
            # 1. State trajectory plot
            ax1 = plt.subplot(1, 4, 1)
            
            ax1.plot(timepoints, patient_data["bleeding_score_dynamic"], 
                    color=colors['bleeding'], marker='o', linewidth=1.8, 
                    markersize=6, markerfacecolor='white', markeredgewidth=1.2,
                    label='Bleeding')
            
            ax1.plot(timepoints, patient_data["thrombosis_score_dynamic"], 
                    color=colors['thrombosis'], marker='s', linewidth=1.8,
                    markersize=6, markerfacecolor='white', markeredgewidth=1.2,
                    label='Thrombosis')
            
            ax1.plot(timepoints, patient_data["fibrinolysis_score_dynamic"], 
                    color=colors['fibrinolysis'], marker='^', linewidth=1.8,
                    markersize=6, markerfacecolor='white', markeredgewidth=1.2,
                    label='Fibrinolysis')
            
            ax1.set_xlabel('Timepoint', fontweight='medium')
            ax1.set_ylabel('Coagulation Score', fontweight='medium')
            ax1.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), 
                      ncol=3, fontsize=9, frameon=False, handletextpad=0.3)
            ax1.grid(True, alpha=0.2, linestyle='--')
            ax1.set_ylim(bottom=0)
            plt.setp(ax1.get_xticklabels(), rotation=45, ha='right')
            
            # Mark treatment events
            if "Treat" in patient_data.columns:
                treat_points = patient_data[patient_data["Treat"].notna()]
                for _, treat_row in treat_points.iterrows():
                    idx_pos = patient_data.index.get_loc(treat_row.name)
                    if idx_pos < len(timepoints):
                        ax1.axvline(x=idx_pos, color=colors['treatment'], 
                                   linestyle='--', alpha=0.7, linewidth=1)
            
            # 2. Reward trajectory plot
            ax2 = plt.subplot(1, 4, 2)
            
            ax2.plot(timepoints, patient_data["reward"], 
                    color=colors['reward'], marker='o', linewidth=1.8,
                    markersize=6, markerfacecolor='white', markeredgewidth=1.2,
                    label='Reward')
            
            ax2.plot(timepoints, patient_data["reward_smooth"], 
                    color=colors['smooth'], linestyle='--', linewidth=1.8,
                    label='Smoothed')
            
            ax2.axhline(y=0, color=colors['safe_line'], linestyle='-', 
                       alpha=0.5, linewidth=1)
            
            ax2.set_xlabel('Timepoint', fontweight='medium')
            ax2.set_ylabel('Reward Value', fontweight='medium')
            ax2.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), 
                      ncol=2, fontsize=9, frameon=False, handletextpad=0.3)
            ax2.grid(True, alpha=0.2, linestyle='--')
            plt.setp(ax2.get_xticklabels(), rotation=45, ha='right')
            
            # 3. 3D trajectory plot
            ax3 = plt.subplot(1, 4, 3, projection='3d')
            
            x = patient_data["bleeding_score_dynamic"].values
            y = patient_data["thrombosis_score_dynamic"].values
            z = patient_data["fibrinolysis_score_dynamic"].values
            
            norm_times = np.linspace(0, 1, len(x))
            
            # Plot trajectory with gradient color
            for i in range(len(x)-1):
                ax3.plot(x[i:i+2], y[i:i+2], z[i:i+2], 
                        color=plt.cm.viridis(norm_times[i]), 
                        linewidth=1.8, alpha=0.9)
            
            scatter = ax3.scatter(x, y, z, c=norm_times, cmap='viridis', 
                                 s=70, alpha=0.9, edgecolors='k', linewidth=0.5)
            
            ax3.set_xlabel('Bleeding', labelpad=12, fontweight='medium')
            ax3.set_ylabel('Thrombosis', labelpad=12, fontweight='medium')
            ax3.set_zlabel('Fibrinolysis', labelpad=12, fontweight='medium')
            
            # Add colorbar
            cbar = plt.colorbar(scatter, ax=ax3, shrink=0.6, pad=0.1)
            cbar.set_label('Time progression', fontsize=9)
            cbar.ax.tick_params(labelsize=8)
            
            # 4. 2D projection plot
            ax4 = plt.subplot(1, 4, 4)
            
            scatter = ax4.scatter(x, y, c=norm_times, cmap='viridis', 
                                 s=60, alpha=0.8, edgecolors='k', linewidth=0.5)
            
            ax4.set_xlabel('Bleeding Score', fontweight='medium')
            ax4.set_ylabel('Thrombosis Score', fontweight='medium')
            
            ax4.axhline(y=1.0, color=colors['safe_line'], linestyle='--', 
                       alpha=0.5, linewidth=1, label='Safe threshold')
            ax4.axvline(x=1.0, color=colors['safe_line'], linestyle='--', 
                       alpha=0.5, linewidth=1)
            
            ax4.grid(True, alpha=0.2, linestyle='--')
            ax4.legend(loc='upper center', bbox_to_anchor=(0.5, -0.18), 
                      fontsize=9, frameon=False)
            
            cbar2 = plt.colorbar(scatter, ax=ax4, shrink=0.8)
            cbar2.set_label('Time', fontsize=9)
            cbar2.ax.tick_params(labelsize=8)
            
            plt.tight_layout(rect=[0, 0.08, 1, 0.98])
            
            # Save figure
            save_path = os.path.join(save_dir, f'patient_{pid}_trajectory.png')
            plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.1)
            plt.close()
            
            print(f"Saved: {save_path}")
    
    def plot_module_activity_distribution(self, gsva_data: pd.DataFrame,
                                         module_colors: Dict[str, str],
                                         save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot distribution of module activity scores
        
        Args:
            gsva_data: GSVA activity scores DataFrame
            module_colors: Dictionary mapping module names to colors
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        # Prepare data for plotting
        plot_data = []
        
        for module in module_colors.keys():
            if module in gsva_data.index:
                values = gsva_data.loc[module].dropna()
                for val in values:
                    plot_data.append({"Module": module, "Activity_Score": val})
        
        df_plot = pd.DataFrame(plot_data)
        
        # Create figure
        plt.figure(figsize=(10, 6))
        
        # Plot density for each module
        modules_to_plot = [m for m in module_colors.keys() if m in df_plot["Module"].unique()]
        
        for mod in modules_to_plot:
            subset = df_plot[df_plot["Module"] == mod]
            sns.kdeplot(data=subset, x="Activity_Score", fill=True, alpha=0.3,
                       label=mod.replace("mod_", "").title(),
                       color=module_colors[mod], edgecolor='none',
                       linewidth=1.5, bw_adjust=1.2)
        
        plt.xlabel("Module Activity Score (GSVA)", fontsize=12)
        plt.ylabel("Density", fontsize=12)
        plt.legend(title="Modules", loc="upper right", fontsize=10,
                  title_fontsize=11, frameon=True, fancybox=True,
                  framealpha=0.9, edgecolor='gray')
        
        plt.gca().spines['top'].set_visible(False)
        plt.gca().spines['right'].set_visible(False)
        plt.axvline(x=0, color='gray', linestyle='--', linewidth=0.8, alpha=0.5)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=600, bbox_inches="tight", 
                       facecolor='white', edgecolor='none')
        
        return plt.gcf()
    
    def plot_similarity_heatmap(self, matrix: np.ndarray,
                               x_labels: List[str],
                               y_labels: List[str],
                               title: str,
                               save_path: str) -> plt.Figure:
        """
        Plot similarity heatmap
        
        Args:
            matrix: Similarity matrix
            x_labels: X-axis labels
            y_labels: Y-axis labels
            title: Plot title
            save_path: Path to save figure
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, 7))
        
        # Create heatmap
        sns.heatmap(
            matrix,
            xticklabels=x_labels,
            yticklabels=y_labels,
            cmap="coolwarm",
            annot=True,
            fmt=".2f",
            annot_kws={"size": 8},
            cbar_kws={"shrink": 0.8, "label": "Cosine Similarity"},
            ax=ax,
            linewidths=0.5,
            vmin=-1, vmax=1
        )
        
        ax.set_title(title, fontsize=14, pad=20)
        ax.set_xlabel("")
        ax.set_ylabel("")
        plt.xticks(rotation=45, ha="right")
        plt.yticks(rotation=0)
        plt.tight_layout()
        
        # Save figure
        plt.savefig(save_path, dpi=600, bbox_inches="tight", 
                   facecolor='white', edgecolor='none')
        
        # Also save as PDF
        pdf_path = save_path.replace('.png', '.pdf')
        plt.savefig(pdf_path, format='pdf', bbox_inches='tight')
        
        print(f"Saved: {save_path} and {pdf_path}")
        
        return fig
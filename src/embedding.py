"""
Semantic embedding generation for clinical terms, treatments, and genomic modules
"""
import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import warnings
warnings.filterwarnings('ignore')


class SemanticBridgeGenerator:
    """Generate semantic embeddings and bridges between different modalities"""
    
    def __init__(self, config: Dict = None):
        """Initialize semantic bridge generator"""
        self.config = config or {}
        self.set_default_parameters()
        self.model = None
    
    def set_default_parameters(self):
        """Set default parameters for embedding generation"""
        self.params = {
            'model_name': 'sentence-transformers/all-mpnet-base-v2',
            'embedding_dim': 768,
            'max_seq_length': 512,
            'batch_size': 32,
            'normalize_embeddings': True,
            'show_progress_bar': True
        }
        
        # Clinical term descriptions
        self.clinical_descriptions = {
            "TAT": "Thrombin–Antithrombin complex, a specific marker of thrombin generation and coagulation activation",
            "PIC": "Plasmin–alpha2-antiplasmin complex, a key marker of fibrinolytic system activation",
            "t-PAIC": "Plasmin–alpha2-plasmin inhibitor complex, indicator of fibrinolysis and coagulation balance",
            "TM": "Thrombomodulin, biomarker of endothelial injury and anticoagulation pathway dysfunction",
            "PT": "Prothrombin time, reflects the function of extrinsic coagulation pathway",
            "APTT": "Activated partial thromboplastin time, reflects intrinsic coagulation pathway function",
            "TT": "Thrombin time, measures the conversion of fibrinogen to fibrin in final coagulation step",
            "Fib": "Fibrinogen level, critical substrate for clot formation and coagulation capacity",
            "DD": "D-dimer, degradation product of cross-linked fibrin, specific marker of fibrinolysis",
            "PLT": "Platelet count, indicator of primary hemostasis and platelet activation status",
            "Hb": "Hemoglobin concentration, indicator of anemia and oxygen-carrying capacity",
            "HCT": "Hematocrit, proportion of red blood cells in blood, reflects volume status and anemia",
            "CRP": "C-reactive protein, key marker of systemic inflammation",
            "LDH": "Lactate dehydrogenase, marker of tissue damage/hemolysis",
            "Ca": "Calcium level, critical cofactor for coagulation cascade activation"
        }
    
    def load_model(self):
        """Load the sentence transformer model"""
        if self.model is None:
            print(f"Loading model: {self.params['model_name']}")
            self.model = SentenceTransformer(self.params['model_name'])
            self.model.max_seq_length = self.params['max_seq_length']
            print("Model loaded successfully")
        return self.model
    
    def generate_treatment_embeddings(self, treat_groups: List[str]) -> pd.DataFrame:
        """
        Generate embeddings for treatment groups
        
        Args:
            treat_groups: List of treatment group names
            
        Returns:
            DataFrame with treatment embeddings
        """
        model = self.load_model()
        
        embeddings = model.encode(
            treat_groups,
            show_progress_bar=self.params['show_progress_bar'],
            normalize_embeddings=self.params['normalize_embeddings'],
            batch_size=self.params['batch_size']
        )
        
        # Verify dimensions
        assert embeddings.shape[1] == self.params['embedding_dim'], \
            f"Expected embedding dimension {self.params['embedding_dim']}, got {embeddings.shape[1]}"
        
        # Create DataFrame
        treat_emb = pd.DataFrame(
            embeddings,
            index=treat_groups,
            columns=[f"dim_{i+1}" for i in range(self.params['embedding_dim'])]
        ).reset_index().rename(columns={"index": "Treatment"})
        
        return treat_emb
    
    def generate_clinical_embeddings(self, clinical_terms: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Generate embeddings for clinical terms
        
        Args:
            clinical_terms: List of clinical term names (optional)
            
        Returns:
            DataFrame with clinical term embeddings
        """
        model = self.load_model()
        
        if clinical_terms is None:
            clinical_terms = list(self.clinical_descriptions.keys())
        
        # Get descriptions for clinical terms
        clinical_texts = []
        valid_terms = []
        for term in clinical_terms:
            if term in self.clinical_descriptions:
                clinical_texts.append(self.clinical_descriptions[term])
                valid_terms.append(term)
            else:
                print(f"Warning: No description found for clinical term '{term}'")
        
        if not clinical_texts:
            raise ValueError("No valid clinical terms with descriptions found")
        
        embeddings = model.encode(
            clinical_texts,
            show_progress_bar=self.params['show_progress_bar'],
            normalize_embeddings=self.params['normalize_embeddings'],
            batch_size=self.params['batch_size']
        )
        
        # Create DataFrame
        clin_emb = pd.DataFrame(
            embeddings,
            index=valid_terms,
            columns=[f"dim_{i+1}" for i in range(self.params['embedding_dim'])]
        ).reset_index().rename(columns={"index": "ClinicalIndex"})
        
        return clin_emb
    
    def generate_module_embeddings(self, module_data: pd.DataFrame,
                                   module_col: str = "Module",
                                   term_col: str = "Term") -> pd.DataFrame:
        """
        Generate embeddings for genomic modules
        
        Args:
            module_data: DataFrame with module information
            module_col: Column name for module identifiers
            term_col: Column name for GO terms
            
        Returns:
            DataFrame with module embeddings
        """
        model = self.load_model()
        
        # Clean term column
        module_data = module_data.copy()
        module_data[term_col] = module_data[term_col].astype(str).str.strip().replace(
            {"nan": "", "": np.nan}
        )
        module_data = module_data.dropna(subset=[term_col]).reset_index(drop=True)
        module_data = module_data.drop_duplicates(subset=[module_col, term_col]).reset_index(drop=True)
        
        if len(module_data) == 0:
            raise ValueError("No valid module terms found")
        
        terms = module_data[term_col].tolist()
        
        embeddings = model.encode(
            terms,
            show_progress_bar=self.params['show_progress_bar'],
            normalize_embeddings=self.params['normalize_embeddings'],
            batch_size=self.params['batch_size']
        )
        
        # Combine with original data
        emb_cols = [f"dim_{i+1}" for i in range(self.params['embedding_dim'])]
        df_emb = pd.concat([
            module_data.reset_index(drop=True),
            pd.DataFrame(embeddings, columns=emb_cols)
        ], axis=1)
        
        # Average embeddings per module
        module_emb = df_emb.groupby(module_col)[emb_cols].mean().reset_index()
        
        return module_emb
    
    def compute_similarity_matrices(self, 
                                   treat_emb: pd.DataFrame,
                                   clin_emb: pd.DataFrame,
                                   module_emb: pd.DataFrame) -> Dict[str, pd.DataFrame]:
        """
        Compute cosine similarity matrices between different modalities
        
        Args:
            treat_emb: Treatment embeddings DataFrame
            clin_emb: Clinical term embeddings DataFrame
            module_emb: Module embeddings DataFrame
            
        Returns:
            Dictionary of similarity matrices
        """
        # Extract embedding vectors
        def get_embedding_matrix(df, prefix="dim_"):
            cols = [col for col in df.columns if col.startswith(prefix)]
            return df[cols].values
        
        X_treat = get_embedding_matrix(treat_emb)
        X_clin = get_embedding_matrix(clin_emb)
        X_module = get_embedding_matrix(module_emb)
        
        # Compute similarity matrices
        sim_mod_clin = cosine_similarity(X_module, X_clin)
        sim_clin_treat = cosine_similarity(X_clin, X_treat)
        sim_mod_treat = cosine_similarity(X_module, X_treat)
        
        # Create DataFrames with labels
        similarity_matrices = {}
        
        # Module-Clinical similarity
        sim_mod_clin_df = pd.DataFrame(
            sim_mod_clin,
            index=module_emb["Module"].tolist(),
            columns=clin_emb["ClinicalIndex"].tolist()
        ).reset_index().rename(columns={"index": "Module"})
        similarity_matrices['module_clinical'] = sim_mod_clin_df
        
        # Clinical-Treatment similarity
        sim_clin_treat_df = pd.DataFrame(
            sim_clin_treat,
            index=clin_emb["ClinicalIndex"].tolist(),
            columns=treat_emb["Treatment"].tolist()
        ).reset_index().rename(columns={"index": "ClinicalIndex"})
        similarity_matrices['clinical_treatment'] = sim_clin_treat_df
        
        # Module-Treatment similarity
        sim_mod_treat_df = pd.DataFrame(
            sim_mod_treat,
            index=module_emb["Module"].tolist(),
            columns=treat_emb["Treatment"].tolist()
        ).reset_index().rename(columns={"index": "Module"})
        similarity_matrices['module_treatment'] = sim_mod_treat_df
        
        return similarity_matrices
    
    def map_clinical_to_modules(self, 
                               df_clinical: pd.DataFrame,
                               sim_mod_clin: pd.DataFrame,
                               clinical_cols: List[str],
                               module_names: List[str]) -> pd.DataFrame:
        """
        Map clinical measurements to module activity scores
        
        Args:
            df_clinical: DataFrame with clinical measurements
            sim_mod_clin: Module-clinical similarity matrix
            clinical_cols: List of clinical column names
            module_names: List of module names
            
        Returns:
            DataFrame with module activity scores
        """
        # Preprocess clinical data
        df_clinical_clean = df_clinical.copy()
        
        # Handle outliers (3-sigma rule)
        for col in clinical_cols:
            if col in df_clinical_clean.columns:
                mean_val = df_clinical_clean[col].mean()
                std_val = df_clinical_clean[col].std()
                df_clinical_clean[col] = np.clip(
                    df_clinical_clean[col],
                    mean_val - 3 * std_val,
                    mean_val + 3 * std_val
                )
        
        # Standardize clinical features
        scaler = StandardScaler()
        clinical_scaled = scaler.fit_transform(df_clinical_clean[clinical_cols].fillna(0))
        
        # Group by patient ID and aggregate
        if 'unique_id' in df_clinical_clean.columns:
            # Calculate mean and std per patient
            df_agg = df_clinical_clean.groupby('unique_id')[clinical_cols].agg(['mean', 'std'])
            df_agg.columns = [f"{col}_{agg}" for col in clinical_cols for agg in ['mean', 'std']]
            df_agg = df_agg.fillna(0)
            
            # Normalize similarity matrix
            sim_mod_clin_norm = sim_mod_clin / np.linalg.norm(sim_mod_clin, axis=1, keepdims=True)
            sim_mod_clin_expand = np.hstack([sim_mod_clin_norm, sim_mod_clin_norm])
            
            # Map clinical features to modules
            X_clinical_group = df_agg.values
            X_module_group = np.dot(X_clinical_group, sim_mod_clin_expand.T)
            
            # Create DataFrame
            df_module_scores = pd.DataFrame(
                X_module_group,
                index=df_agg.index,
                columns=[f"mod_{col}" for col in module_names]
            ).reset_index(names='unique_id')
            
            return df_module_scores
        else:
            # If no patient ID, just return per-sample module scores
            X_module_scores = np.dot(clinical_scaled, sim_mod_clin.T)
            
            df_module_scores = pd.DataFrame(
                X_module_scores,
                columns=[f"mod_{col}" for col in module_names]
            )
            
            return df_module_scores
    
    def generate_embedding_features(self, 
                                   df: pd.DataFrame,
                                   time_cols: List[str],
                                   module_cols: List[str],
                                   group_col: str = 'unique_id',
                                   n_embedding: int = 5,
                                   n_heads: int = 4) -> pd.DataFrame:
        """
        Generate embedding features using attention mechanism
        
        Args:
            df: Input DataFrame
            time_cols: Time series column names
            module_cols: Module score column names
            group_col: Grouping column (e.g., patient ID)
            n_embedding: Number of embedding dimensions to keep
            n_heads: Number of attention heads
            
        Returns:
            DataFrame with embedding features
        """
        import torch
        import torch.nn as nn
        
        # Check required columns
        missing_time = [col for col in time_cols if col not in df.columns]
        missing_module = [col for col in module_cols if col not in df.columns]
        
        if missing_time:
            raise ValueError(f"Missing time columns: {missing_time}")
        if missing_module:
            raise ValueError(f"Missing module columns: {missing_module}")
        
        # Preprocess data
        df_clean = df.copy()
        df_clean[time_cols] = df_clean[time_cols].fillna(df_clean[time_cols].median()).astype(np.float32)
        df_clean[time_cols] = (df_clean[time_cols] - df_clean[time_cols].mean()) / df_clean[time_cols].std()
        
        # Prepare data structures
        groups = df_clean[group_col].unique()
        max_T = df_clean.groupby(group_col).size().max()
        D_time = len(time_cols)
        B = len(groups)
        
        # Create time series tensor
        X_time = np.zeros((B, max_T, D_time), dtype=np.float32)
        for i, g in enumerate(groups):
            tmp = df_clean.loc[df_clean[group_col] == g, time_cols].values
            if len(tmp) > 0:
                X_time[i, :tmp.shape[0], :] = tmp
        
        # Create module feature tensor
        X_module = df_clean.groupby(group_col)[module_cols].mean().fillna(0).values.astype(np.float32)
        mask_time = (X_time.sum(axis=2) == 0)
        
        # Define attention model
        d_hidden = max(n_embedding, 8)
        d_hidden = ((d_hidden + n_heads - 1) // n_heads) * n_heads
        
        class ModuleAttentionSummary(nn.Module):
            def __init__(self, d_time, d_module, d_hidden, n_heads):
                super().__init__()
                self.module_encoder = nn.Sequential(
                    nn.Linear(d_module, d_hidden),
                    nn.LayerNorm(d_hidden),
                    nn.ReLU()
                )
                self.time_encoder = nn.Sequential(
                    nn.Linear(d_time, d_hidden),
                    nn.LayerNorm(d_hidden),
                    nn.ReLU()
                )
                self.attn = nn.MultiheadAttention(
                    embed_dim=d_hidden, 
                    num_heads=n_heads, 
                    batch_first=True
                )
            
            def forward(self, X_time, X_module, key_padding_mask=None):
                mod_emb = self.module_encoder(X_module).unsqueeze(1)
                time_emb = self.time_encoder(X_time)
                attn_out, attn_weights = self.attn(
                    query=mod_emb,
                    key=time_emb,
                    value=time_emb,
                    key_padding_mask=key_padding_mask
                )
                return attn_out.squeeze(1), attn_weights
        
        # Generate embeddings
        model = ModuleAttentionSummary(
            d_time=D_time,
            d_module=X_module.shape[1],
            d_hidden=d_hidden,
            n_heads=n_heads
        )
        model.eval()
        
        with torch.no_grad():
            X_time_tensor = torch.tensor(X_time, dtype=torch.float32)
            X_module_tensor = torch.tensor(X_module, dtype=torch.float32)
            mask_tensor = torch.tensor(mask_time, dtype=torch.bool)
            embedding_full, attn_weights = model(X_time_tensor, X_module_tensor, key_padding_mask=mask_tensor)
        
        # Select most informative dimensions
        embedding_matrix = embedding_full.numpy()
        var_idx = np.argsort(embedding_matrix.var(axis=0))[-n_embedding:]
        embedding_selected = embedding_matrix[:, var_idx]
        
        # Create embedding DataFrame
        df_embedding = pd.DataFrame(
            embedding_selected,
            index=groups,
            columns=[f"clinical_embedding_{i+1}" for i in range(n_embedding)]
        )
        
        # Merge back with original data
        df_result = df_clean.merge(df_embedding, left_on=group_col, right_index=True, how='left')
        
        return df_result
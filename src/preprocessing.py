"""
Data preprocessing module for clinical coagulation data
"""
import pandas as pd
import numpy as np
import re
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class ClinicalDataPreprocessor:
    """Preprocess clinical coagulation data"""
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize preprocessor with configuration"""
        self.config = config or {}
        
    def load_data(self, filepath: str, encoding: str = 'utf-8-sig') -> pd.DataFrame:
        """Load clinical data from CSV file"""
        df = pd.read_csv(filepath, encoding=encoding)
        print(f"Loaded data shape: {df.shape}")
        return df
    
    def clean_numeric_column(self, s: any) -> float:
        """Clean numeric values in clinical measurements"""
        if pd.isna(s):
            return np.nan
        
        # Remove whitespace
        s = str(s).strip()
        
        # Handle > or < symbols
        if s.startswith('>') or s.startswith('＜') or s.startswith('<'):
            s = s[1:]
        
        # Convert to float
        try:
            return float(s)
        except:
            return np.nan
    
    def process_time_column(self, df: pd.DataFrame, time_col: str = 'Time') -> pd.DataFrame:
        """Process time column to datetime format"""
        df[time_col] = pd.to_datetime(df[time_col], errors='coerce')
        return df
    
    def process_department_column(self, df: pd.DataFrame, dept_col: str = '科室') -> pd.DataFrame:
        """Map department names to English categories"""
        # Chinese to English mapping
        dept_zh2en = {
            '重症医学科': 'Intensive Care Unit (ICU)',
            'ICU': 'Intensive Care Unit (ICU)',
            '呼吸重症医学': 'Respiratory Critical Care Medicine',
            '呼吸重症科': 'Respiratory Critical Care Medicine',
            '呼吸重症医学科': 'Respiratory Critical Care Medicine',
            '急诊医学科': 'Emergency Medicine Department',
            '急诊': 'Emergency Medicine Department',
            '急诊科': 'Emergency Medicine Department',
            '急诊病房': 'Emergency Ward',
            '呼吸内科': 'Respiratory Medicine Department',
            '神经内科': 'Neurology Department',
            '神经外科': 'Neurosurgery Department',
            '心血管内科': 'Cardiology Department',
            '心内科': 'Cardiology Department',
            '消化内科': 'Gastroenterology Department',
            '消内                        ': 'Gastroenterology Department',
            '胃肠外科': 'Gastrointestinal Surgery Department',
            '肝胆外科': 'Hepatobiliary Surgery Department',
            '肿瘤科': 'Oncology Department',
            '肿瘤内科': 'Medical Oncology Department',
            '胸部肿瘤科': 'Thoracic Oncology Department',
            '胸部肿瘤': 'Thoracic Oncology Department',
            '肿瘤': 'Oncology Department',
            '血液风湿免疫科': 'Hematology, Rheumatology and Immunology Department',
            '血液风湿科': 'Hematology and Rheumatology Department',
            '产科': 'Obstetrics Department',
            '骨科': 'Orthopedics Department',
            '肾内科': 'Nephrology Department',
            '肾内': 'Nephrology Department',
            '感染疾病科': 'Infectious Diseases Department',
            '感染科': 'Infectious Diseases Department',
            '内分泌科': 'Endocrinology Department',
            '泌尿外科': 'Urology Department',
            '妇科': 'Gynecology Department',
            '耳鼻咽喉头颈科': 'Otolaryngology Head and Neck Surgery Department',
            '皮肤科': 'Dermatology Department',
            '胸外科': 'Thoracic Surgery Department',
            '胸心外科': 'Thoracic and Cardiovascular Surgery Department',
            '肛肠科': 'Anorectal Surgery Department',
            '儿科（含新生儿科）': 'Pediatrics (Including Neonatology) Department',
            '全科医学科': 'General Practice Department',
            '全科医学': 'General Practice Department',
            '全科': 'General Practice Department',
            '头颈科': 'Head and Neck Surgery Department',
            '胃肠外科': 'Gastrointestinal Surgery Department',
            '胸外科': 'Thoracic Surgery Department'
        }
        
        # Map to English
        df['Dept_English'] = df[dept_col].map(
            lambda x: dept_zh2en.get(x.strip() if isinstance(x, str) else x, 'Unknown') 
            if pd.notna(x) else np.nan
        )
        
        return df
    
    def process_treatment_column(self, df: pd.DataFrame, treat_col: str = 'Treat') -> pd.DataFrame:
        """Categorize treatment types"""
        treat_mapping = {
            'Anticoagulant': [
                '肝素钠', '低分子肝素钠', '依诺肝素钠', '那屈肝素钙', '达肝素钠',
                '阿加曲班', '华法林钠', '利伐沙班', '阿哌沙班', '磺达肝葵钠',
                '舒洛地特', '达比加群'
            ],
            'Antiplatelet': [
                '阿司匹林', '氯吡格雷', '硫酸氢氯吡格雷', '替格瑞洛', '双嘧达莫',
                '替罗非班', '盐酸替罗非班', '盐酸替罗非班氯化钠'
            ],
            'Thrombolytic': [
                '尿激酶', '阿替普酶', '纤溶酶'
            ],
            'Antifibrinolytic': [
                '氨甲环酸', '氨甲苯酸'
            ],
            'Hemostatic': [
                '维生素K1', '人凝血酶原复合物', '冷沉淀', '人纤维蛋白原', '鱼精蛋白',
                '凝血酶', '酚磺乙胺', '巴曲酶', '蕲蛇酶', '白眉蛇毒血凝酶'
            ],
            'Blood Product': [
                '血浆', '冰冻血浆', '去白细胞冰冻血浆', '去白细胞新鲜冰冻血浆',
                '红细胞', '去白细胞单采血小板', '去白细胞洗涤红细胞', '去白细胞悬浮红细胞',
                '辐照去白细胞单采血小板', '辐照去白细胞洗涤红细胞'
            ],
            'Other': [
                '抗凝血用枸橼酸钠', '人血白蛋白', '垂体后叶素', '贝前列素钠'
            ]
        }
        
        def categorize_treat_simple(x):
            if pd.isna(x) or x == '':
                return np.nan
            x_lower = x.lower()
            priority_order = [
                'Anticoagulant', 'Antiplatelet', 'Thrombolytic',
                'Antifibrinolytic', 'Hemostatic', 'Blood Product', 'Other'
            ]
            for group in priority_order:
                for kw in treat_mapping[group]:
                    if kw.lower() in x_lower:
                        return group
            return 'Unknown'
        
        df['Treat_group'] = df[treat_col].apply(categorize_treat_simple)
        return df
    
    def clean_numeric_features(self, df: pd.DataFrame, feature_cols: List[str]) -> pd.DataFrame:
        """Clean numeric feature columns"""
        for col in feature_cols:
            df[col] = df[col].apply(self.clean_numeric_column)
        return df
    
    def remove_all_null_rows(self, df: pd.DataFrame, 
                             check_cols: List[str], 
                             id_cols: List[str] = ['unique_id', '科室', 'Time']) -> pd.DataFrame:
        """Remove rows where all feature columns are null"""
        # Identify columns to check (excluding ID columns)
        all_cols = df.columns.tolist()
        check_columns = [col for col in all_cols if col not in id_cols]
        
        # Remove rows where all check columns are NaN
        df_clean = df.dropna(subset=check_columns, how='all').reset_index(drop=True)
        print(f"Removed {len(df) - len(df_clean)} rows with all null values")
        
        return df_clean
    
    def run_full_preprocessing(self, df: pd.DataFrame, 
                               feature_cols: List[str],
                               id_col: str = 'unique_id',
                               time_col: str = 'Time',
                               dept_col: str = '科室',
                               treat_col: str = 'Treat') -> pd.DataFrame:
        """Run full preprocessing pipeline"""
        print("Starting data preprocessing...")
        
        # 1. Process time column
        df = self.process_time_column(df, time_col)
        
        # 2. Sort data
        df = df.sort_values([id_col, time_col])
        
        # 3. Clean numeric features
        df = self.clean_numeric_features(df, feature_cols)
        
        # 4. Remove all-null rows
        df = self.remove_all_null_rows(df, feature_cols)
        
        # 5. Process department column
        df = self.process_department_column(df, dept_col)
        
        # 6. Process treatment column
        df = self.process_treatment_column(df, treat_col)
        
        print(f"Preprocessing complete. Final shape: {df.shape}")
        
        return df
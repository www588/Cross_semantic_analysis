"""
Coagulation state scoring module
"""
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List


class CoagulationScorer:
    """Score coagulation states based on clinical measurements"""
    
    def __init__(self, config: Dict = None):
        """Initialize scorer with configuration"""
        self.config = config or {}
        self.set_default_reference_ranges()
    
    def set_default_reference_ranges(self):
        """Set default reference ranges for coagulation parameters"""
        self.reference_ranges = {
            'APTT': {'lower': 25.1, 'upper': 36.5},
            'PT': {'lower': 9.4, 'upper': 12.5},
            'TT': {'lower': 10.3, 'upper': 16.6},
            'PLT': {'lower': 125, 'upper': 350},
            'Fib': {'lower': 2.0, 'upper': 4.8},
            'TAT': {'upper': 4.0},
            'PIC': {'upper': 0.8},
            't-PAIC': {'upper': 17.1},
            'TM': {'lower': 3.8, 'upper': 13.3},
            'DD': {'upper': 0.5}
        }
    
    def assign_coagulation_state(self, row: pd.Series) -> Tuple[float, float, float]:
        """
        Assign coagulation state scores using 2x reference range method
        
        Args:
            row: DataFrame row with clinical measurements
            
        Returns:
            Tuple of (bleeding_score, thrombus_score, fibrinolysis_score)
        """
        # Calculate 2x reference values
        APTT_2x = self.reference_ranges['APTT']['upper'] * 2
        PT_2x = self.reference_ranges['PT']['upper'] * 2
        TT_2x = self.reference_ranges['TT']['upper'] * 2
        PLT_0_5x = self.reference_ranges['PLT']['lower'] * 0.5
        TAT_2x = self.reference_ranges['TAT']['upper'] * 2
        PIC_2x = self.reference_ranges['PIC']['upper'] * 2
        t_PAIC_2x = self.reference_ranges['t-PAIC']['upper'] * 2
        TM_2x = self.reference_ranges['TM']['upper'] * 2
        DD_2x = self.reference_ranges['DD']['upper'] * 2
        Fib_2x = self.reference_ranges['Fib']['upper'] * 2
        
        # Initialize scores
        bleeding_score = 0
        thrombus_score = 0
        fibrinolysis_score = 0
        
        # 1. Bleeding dimension
        if pd.notna(row.get("APTT")):
            if row["APTT"] > self.reference_ranges['APTT']['upper']:
                bleeding_score += 1
            if row["APTT"] > APTT_2x:
                bleeding_score += 1
                
        if pd.notna(row.get("PT")):
            if row["PT"] > self.reference_ranges['PT']['upper']:
                bleeding_score += 1
            if row["PT"] > PT_2x:
                bleeding_score += 1
                
        if pd.notna(row.get("TT")):
            if row["TT"] > self.reference_ranges['TT']['upper']:
                bleeding_score += 1
            if row["TT"] > TT_2x:
                bleeding_score += 1
                
        if pd.notna(row.get("PLT")):
            if row["PLT"] < self.reference_ranges['PLT']['lower']:
                bleeding_score += 1
            if row["PLT"] < PLT_0_5x:
                bleeding_score += 1
                
        if pd.notna(row.get("Fib")) and row["Fib"] < self.reference_ranges['Fib']['lower']:
            bleeding_score += 1
        
        # 2. Thrombosis dimension
        if pd.notna(row.get("TAT")):
            if row["TAT"] > self.reference_ranges['TAT']['upper']:
                thrombus_score += 1
            if row["TAT"] > TAT_2x:
                thrombus_score += 1
                
        if pd.notna(row.get("TM")):
            if row["TM"] > self.reference_ranges['TM']['upper']:
                thrombus_score += 1
            if row["TM"] > TM_2x:
                thrombus_score += 1
                
        if pd.notna(row.get("t-PAIC")):
            if row["t-PAIC"] > self.reference_ranges['t-PAIC']['upper']:
                thrombus_score += 1
            if row["t-PAIC"] > t_PAIC_2x:
                thrombus_score += 1
                
        if pd.notna(row.get("Fib")) and row["Fib"] >= self.reference_ranges['Fib']['lower']:
            if row["Fib"] > self.reference_ranges['Fib']['upper']:
                thrombus_score += 1
            if row["Fib"] > Fib_2x:
                thrombus_score += 1
        
        # 3. Fibrinolysis dimension
        if pd.notna(row.get("DD")):
            if row["DD"] > self.reference_ranges['DD']['upper']:
                fibrinolysis_score += 1
            if row["DD"] > DD_2x:
                fibrinolysis_score += 1
                
        if pd.notna(row.get("PIC")):
            if row["PIC"] > self.reference_ranges['PIC']['upper']:
                fibrinolysis_score += 1
            if row["PIC"] > PIC_2x:
                fibrinolysis_score += 1
        
        return bleeding_score, thrombus_score, fibrinolysis_score
    
    def calculate_scores_for_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate coagulation scores for entire DataFrame
        
        Args:
            df: Input DataFrame with clinical measurements
            
        Returns:
            DataFrame with added score columns
        """
        scores = df.apply(self.assign_coagulation_state, axis=1, result_type='expand')
        scores.columns = ['bleeding_score', 'thrombosis_score', 'fibrinolysis_score']
        
        df_with_scores = pd.concat([df, scores], axis=1)
        return df_with_scores
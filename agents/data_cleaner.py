import pandas as pd
import numpy as np
import os
import re
from typing import Dict, Any, Tuple
from core.state import VibeState


def clean_data_dynamically(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Dynamically profiles and cleans a pandas DataFrame.
    Returns the cleaned DataFrame and a metadata dictionary for the LLM.
    """
    cleaned_df = df.copy()
    metadata = {
        "original_shape": df.shape,
        "dropped_columns": [],
        "numeric_features": [],
        "categorical_features": []
    }

    # 1. Drop columns with too many missing values (> 60%)
    threshold = 0.6 * len(cleaned_df)
    cols_to_drop = cleaned_df.columns[cleaned_df.isnull().sum() > threshold].tolist()
    cleaned_df.drop(columns=cols_to_drop, inplace=True)
    metadata["dropped_columns"].extend(cols_to_drop)

    # 2. SMARTER: Global High Cardinality Check (Catches PassengerId, Name, Ticket, but ignores Year/Counts)
    cols_to_drop_cardinality = []
    for col in cleaned_df.columns:
        unique_ratio = cleaned_df[col].nunique() / len(cleaned_df)
        
        # Check if it's an integer AND the column name implies it's an ID
        is_int = pd.api.types.is_integer_dtype(cleaned_df[col])
        looks_like_id = any(keyword in col.lower() for keyword in ['id', 'no', 'index'])
        is_int_id = is_int and unique_ratio > 0.8 and looks_like_id
        
        # Text columns with > 50% uniqueness are still dropped
        is_high_card_cat = pd.api.types.is_object_dtype(cleaned_df[col]) and unique_ratio > 0.5
        
        if is_int_id or is_high_card_cat:
            cols_to_drop_cardinality.append(col)
            
    cleaned_df.drop(columns=cols_to_drop_cardinality, inplace=True)
    metadata["dropped_columns"].extend(cols_to_drop_cardinality)

    # 3. Separate column types for contextual cleaning
    numeric_cols = cleaned_df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = cleaned_df.select_dtypes(include=['object', 'category']).columns.tolist()

    # 4. Clean Numeric Data
    for col in numeric_cols:
        if cleaned_df[col].isnull().any():
            median_val = cleaned_df[col].median()
            cleaned_df[col] = cleaned_df[col].fillna(median_val)
        metadata["numeric_features"].append(col)

    # 5. Clean Categorical Data
    for col in categorical_cols:
        # Regex sanitization
        cleaned_df[col] = cleaned_df[col].astype(str).str.strip().str.lower()
        cleaned_df[col] = cleaned_df[col].apply(lambda x: re.sub(r'[^\w\s-]', '', x))

        # Fill NaNs with Mode
        if cleaned_df[col].isnull().any() or (cleaned_df[col] == 'nan').any():
            cleaned_df[col] = cleaned_df[col].replace('nan', np.nan)
            mode_val = cleaned_df[col].mode()[0] if not cleaned_df[col].mode().empty else "unknown"
            cleaned_df[col] = cleaned_df[col].fillna(mode_val)
            
        metadata["categorical_features"].append(col)

    # 6. Finalize Metadata
    metadata["final_shape"] = cleaned_df.shape
    
    return cleaned_df, metadata



def data_cleaner_node(state: VibeState) -> VibeState:
    """LangGraph Node for Agent 1: The Data Engineer"""
    print("--- AGENT 1: CLEANING DATA ---")
    
    # Load raw data from the path stored in the state
    raw_path = state["raw_data_path"]
    df = pd.read_csv(raw_path)
    
    # Run our dynamic cleaner
    cleaned_df, metadata = clean_data_dynamically(df)
    
    # Save the cleaned data to the workspace
    clean_path = os.path.join("workspace", "clean_data", "cleaned_dataset.csv")
    cleaned_df.to_csv(clean_path, index=False)
    
    # Update the State with the new file path and the metadata
    return {
        "cleaned_data_path": clean_path,
        "data_metadata": metadata
    }
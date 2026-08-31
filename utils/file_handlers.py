import os
import pandas as pd

def save_uploaded_file(uploaded_file, destination_path: str) -> str:
    """Saves a file uploaded via Streamlit to the local workspace."""
    with open(destination_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    return destination_path

def save_generated_code(code_string: str, filename: str = "generated_dashboard.py") -> str:
    """Saves the LLM-generated Streamlit code to a Python file."""
    output_path = os.path.join("workspace", "generated_apps", filename)
    with open(output_path, "w") as f:
        f.write(code_string)
    return output_path
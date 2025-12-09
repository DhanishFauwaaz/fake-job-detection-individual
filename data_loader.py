import pandas as pd
from typing import Union, Dict

def load_and_preprocess(content: str, file_type: str = 'txt') -> str:
    """
    Loads raw text data (passed as a string) and performs basic cleaning.

    Args:
        content (str): The raw text content from the uploaded file.
        file_type (str): The type of file ('txt' or 'csv').

    Returns:
        str: A single string containing all the processed text content.
    """
    try:
        # Since content is passed as a string from app.py, we only perform cleaning.
        # This removes excess whitespace and standardizes the text.
        processed_text = ' '.join(content.split())
        return processed_text

    except Exception as e:
        print(f"Error during data loading: {e}")
        return ""
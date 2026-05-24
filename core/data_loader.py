"""
core/data_loader.py
Load và cache tất cả dataset Việt Nam.
"""
import pandas as pd
import streamlit as st
from pathlib import Path

DATA_DIR = Path(__file__).parent.parent / "data"


@st.cache_data
def load_macro() -> pd.DataFrame:
    """Dữ liệu vĩ mô 2020-2025"""
    df = pd.read_csv(DATA_DIR / "vietnam_macro_2020_2025.csv")
    return df.dropna(how="all")


@st.cache_data
def load_sectors() -> pd.DataFrame:
    """10 ngành kinh tế 2024"""
    df = pd.read_csv(DATA_DIR / "vietnam_sectors_2024.csv")
    return df.dropna(how="all")


@st.cache_data
def load_regions() -> pd.DataFrame:
    """6 vùng kinh tế-xã hội 2024"""
    df = pd.read_csv(DATA_DIR / "vietnam_regions_2024.csv")
    return df.dropna(how="all")


@st.cache_data
def load_priorities() -> pd.DataFrame:
    """Trọng số ưu tiên chính sách"""
    df = pd.read_csv(DATA_DIR / "vietnam_priorities.csv")
    return df.dropna(how="all")


def get_sector_names() -> list:
    df = load_sectors()
    return df["sector_name_vi"].tolist()


def get_region_names() -> list:
    df = load_regions()
    return df["region_name_vi"].tolist()

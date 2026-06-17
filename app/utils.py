# =============================================================================
# Streamlit App Utilities - NLP Text Classification
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Helper functions untuk Streamlit application.

Module ini berisi berbagai fungsi pembantu untuk:
- Formatting dan styling
- Plotting dan visualisasi
- Session state management
- File handling
- Enhanced UI components
"""

import os
import base64
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st


# =============================================================================
# PATH CONFIGURATION
# =============================================================================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_RAW_PATH = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED_PATH = PROJECT_ROOT / "data" / "processed"
MODELS_PATH = PROJECT_ROOT / "models"
VISUALIZATIONS_PATH = PROJECT_ROOT / "visualizations"
STYLES_PATH = Path(__file__).parent / "styles.css"


def get_project_root() -> Path:
    """Mendapatkan path root project."""
    return PROJECT_ROOT


def get_data_path(folder: str = "raw") -> Path:
    """Mendapatkan path folder data."""
    if folder == "raw":
        return DATA_RAW_PATH
    elif folder == "processed":
        return DATA_PROCESSED_PATH
    return PROJECT_ROOT / "data" / folder


# =============================================================================
# CSS LOADING
# =============================================================================
def load_custom_css():
    """Load custom CSS dari file styles.css"""
    if STYLES_PATH.exists():
        with open(STYLES_PATH, 'r', encoding='utf-8') as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    else:
        # Fallback inline CSS jika file tidak ada
        st.markdown("""
        <style>
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 15px;
            margin-bottom: 2rem;
        }
        .main-header h1 { color: white; margin: 0; }
        .main-header p { color: rgba(255,255,255,0.9); margin: 0.5rem 0 0 0; }
        </style>
        """, unsafe_allow_html=True)


# =============================================================================
# FILE UTILITIES
# =============================================================================
def find_csv_files(directory: Path) -> List[Path]:
    """Mencari semua file CSV di direktori."""
    if not directory.exists():
        return []
    return list(directory.glob("*.csv"))


def check_data_exists() -> bool:
    """Cek apakah dataset sudah ada di folder data/raw."""
    csv_files = find_csv_files(DATA_RAW_PATH)
    return len(csv_files) > 0


def check_models_exist() -> bool:
    """Cek apakah trained models sudah ada."""
    if not MODELS_PATH.exists():
        return False
    pkl_files = list(MODELS_PATH.glob("*.pkl"))
    return len(pkl_files) > 0


def get_available_datasets() -> List[str]:
    """Mendapatkan daftar dataset yang tersedia."""
    csv_files = find_csv_files(DATA_RAW_PATH)
    return [f.name for f in csv_files]


# =============================================================================
# FORMATTING UTILITIES
# =============================================================================
def format_number(num: Union[int, float]) -> str:
    """Format number dengan thousand separator."""
    if isinstance(num, float):
        return f"{num:,.2f}"
    return f"{num:,}"


def format_percentage(value: float, decimals: int = 2) -> str:
    """Format nilai sebagai persentase."""
    return f"{value * 100:.{decimals}f}%"


def format_time(seconds: float) -> str:
    """Format waktu dalam detik ke format yang readable."""
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.0f}s"


# =============================================================================
# COLOR UTILITIES
# =============================================================================
def get_label_color(label: str) -> str:
    """Mendapatkan warna untuk label sentiment."""
    colors = {
        'positive': '#28a745', 'positif': '#28a745', 'pos': '#28a745', '1': '#28a745',
        'negative': '#dc3545', 'negatif': '#dc3545', 'neg': '#dc3545', '0': '#dc3545', '-1': '#dc3545',
        'neutral': '#6c757d', 'netral': '#6c757d', 'neu': '#6c757d', '2': '#6c757d'
    }
    return colors.get(str(label).lower(), '#667eea')


def get_label_emoji(label: str) -> str:
    """Mendapatkan emoji untuk label sentiment."""
    emojis = {
        'positive': '😊', 'positif': '😊', 'pos': '😊', '1': '😊',
        'negative': '😠', 'negatif': '😠', 'neg': '😠', '0': '😠', '-1': '😠',
        'neutral': '😐', 'netral': '😐', 'neu': '😐', '2': '😐'
    }
    return emojis.get(str(label).lower(), '🔵')


def get_label_icon(label: str) -> str:
    """Mendapatkan icon untuk label sentiment."""
    icons = {
        'positive': '✅', 'positif': '✅', 'pos': '✅',
        'negative': '❌', 'negatif': '❌', 'neg': '❌',
        'neutral': '➖', 'netral': '➖', 'neu': '➖'
    }
    return icons.get(str(label).lower(), '📊')


# =============================================================================
# ENHANCED UI COMPONENTS
# =============================================================================
def show_enhanced_header():
    """Display enhanced header dengan gradient background."""
    st.markdown("""
        <div class="main-header">
            <div style="display: flex; align-items: center; gap: 1rem;">
                <div style="font-size: 3rem;">📊</div>
                <div>
                    <h1 style="
                        color: white;
                        margin: 0;
                        font-size: 2.5rem;
                        font-weight: 700;
                        text-shadow: 0 2px 4px rgba(0,0,0,0.2);
                    ">Klasifikasi Teks Bahasa Indonesia</h1>
                    <p style="
                        color: rgba(255,255,255,0.95);
                        margin: 0.5rem 0 0 0;
                        font-size: 1.1rem;
                        font-weight: 400;
                    ">Natural Language Processing - UAS IF134</p>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)


def show_enhanced_metrics(metrics_dict: Dict[str, Any], columns: int = 4):
    """
    Display metrics dalam card style yang menarik.

    Parameters
    ----------
    metrics_dict : Dict
        Dictionary dengan format {label: value}
    columns : int
        Jumlah kolom untuk display
    """
    gradients = [
        "linear-gradient(135deg, #667eea 0%, #764ba2 100%)",
        "linear-gradient(135deg, #f093fb 0%, #f5576c 100%)",
        "linear-gradient(135deg, #4facfe 0%, #00f2fe 100%)",
        "linear-gradient(135deg, #43e97b 0%, #38f9d7 100%)",
        "linear-gradient(135deg, #fa709a 0%, #fee140 100%)",
        "linear-gradient(135deg, #a8edea 0%, #fed6e3 100%)",
    ]

    cols = st.columns(min(columns, len(metrics_dict)))

    for idx, (col, (label, value)) in enumerate(zip(cols, metrics_dict.items())):
        gradient = gradients[idx % len(gradients)]
        with col:
            st.markdown(f"""
                <div class="metric-card" style="background: {gradient};">
                    <div class="value">{value}</div>
                    <div class="label">{label}</div>
                </div>
            """, unsafe_allow_html=True)


def show_prediction_result(label: str, confidence: float = None, probabilities: Dict = None):
    """
    Display prediction result dengan styling menarik.

    Parameters
    ----------
    label : str
        Predicted label
    confidence : float, optional
        Confidence score (0-1)
    probabilities : Dict, optional
        Dictionary of {label: probability}
    """
    color = get_label_color(label)
    icon = get_label_icon(label)
    label_class = label.lower() if label.lower() in ['positive', 'negative', 'neutral', 'positif', 'negatif', 'netral'] else 'neutral'

    # Map Indonesian to English for CSS class
    class_map = {'positif': 'positive', 'negatif': 'negative', 'netral': 'neutral'}
    css_class = class_map.get(label_class, label_class)

    conf_display = f"{confidence:.1%}" if confidence else "N/A"
    conf_width = confidence * 100 if confidence else 0

    st.markdown(f"""
        <div class="prediction-card {css_class} animate-slide-in">
            <div class="icon">{icon}</div>
            <div class="label">{label.upper()}</div>
            <div class="confidence">Confidence: {conf_display}</div>
            <div style="
                background: rgba(255,255,255,0.3);
                height: 12px;
                border-radius: 6px;
                overflow: hidden;
                margin: 1rem auto 0 auto;
                max-width: 300px;
            ">
                <div style="
                    background: white;
                    height: 100%;
                    width: {conf_width}%;
                    border-radius: 6px;
                    transition: width 0.8s ease-out;
                "></div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Probability distribution
    if probabilities:
        st.markdown("#### 📊 Distribusi Probabilitas")
        for lbl, prob in probabilities.items():
            lbl_color = get_label_color(lbl)
            lbl_class = 'positive' if 'pos' in lbl.lower() else ('negative' if 'neg' in lbl.lower() else 'neutral')
            st.markdown(f"""
                <div class="prob-bar-container">
                    <div class="prob-bar-label">
                        <span>{lbl.upper()}</span>
                        <span>{prob:.1%}</span>
                    </div>
                    <div class="prob-bar-track">
                        <div class="prob-bar-fill {lbl_class}" style="width: {prob*100}%;"></div>
                    </div>
                </div>
            """, unsafe_allow_html=True)


def show_info_card(title: str, content: str, icon: str = "📝"):
    """Display info card dengan styling."""
    st.markdown(f"""
        <div class="info-card highlight">
            <h4 style="margin: 0 0 0.5rem 0; color: #667eea;">
                {icon} {title}
            </h4>
            <p style="margin: 0; color: #6c757d;">
                {content}
            </p>
        </div>
    """, unsafe_allow_html=True)


def show_step_indicator(step_num: int, title: str, value: str):
    """Display step indicator untuk preprocessing."""
    st.markdown(f"""
        <div class="step-indicator">
            <div class="step-number">{step_num}</div>
            <div class="step-content">
                <div class="step-title">{title}</div>
                <div class="step-value">{value}</div>
            </div>
        </div>
    """, unsafe_allow_html=True)


def show_comparison_cards(original: str, cleaned: str):
    """Display perbandingan teks sebelum dan sesudah."""
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Teks Original:**")
        st.markdown(f"""
            <div class="comparison-card before">
                {original[:500]}{'...' if len(original) > 500 else ''}
            </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("**Teks Bersih:**")
        st.markdown(f"""
            <div class="comparison-card after">
                {cleaned[:500]}{'...' if len(cleaned) > 500 else ''}
            </div>
        """, unsafe_allow_html=True)


def show_loading_animation(message: str = "Memproses..."):
    """Display loading animation."""
    st.markdown(f"""
        <div class="loading-container">
            <div class="spinner"></div>
            <div class="loading-text">{message}</div>
        </div>
    """, unsafe_allow_html=True)


def show_sidebar_header():
    """Display styled sidebar header."""
    st.markdown("""
        <div class="sidebar-header">
            <h2>⚙️ Konfigurasi</h2>
        </div>
    """, unsafe_allow_html=True)


def show_footer():
    """Display styled footer."""
    st.markdown("""
        <div class="footer">
            <p>📊 NLP Text Classification | UAS Pemrosesan Bahasa Alami (IF134)</p>
        </div>
    """, unsafe_allow_html=True)


# =============================================================================
# DOWNLOAD UTILITIES
# =============================================================================
def get_csv_download_button(df: pd.DataFrame, filename: str, label: str = "📥 Download CSV"):
    """Membuat download button untuk DataFrame."""
    csv = df.to_csv(index=False).encode('utf-8')
    st.download_button(
        label=label,
        data=csv,
        file_name=filename,
        mime='text/csv'
    )


# =============================================================================
# PLOTTING UTILITIES
# =============================================================================
def setup_plot_style():
    """Setup matplotlib style untuk konsistensi."""
    plt.style.use('seaborn-v0_8-whitegrid')
    plt.rcParams['font.family'] = 'sans-serif'
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['axes.titleweight'] = 'bold'
    plt.rcParams['axes.labelsize'] = 10
    plt.rcParams['axes.labelweight'] = 'bold'
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = '#f8f9fa'
    plt.rcParams['axes.edgecolor'] = '#dee2e6'
    plt.rcParams['grid.color'] = '#dee2e6'
    plt.rcParams['grid.alpha'] = 0.5


def get_color_palette(n: int = 6) -> List[str]:
    """Mendapatkan color palette untuk charts."""
    colors = ['#667eea', '#764ba2', '#f093fb', '#f5576c', '#4facfe', '#43e97b', '#fa709a', '#fee140']
    return colors[:n]


def plot_label_distribution(df: pd.DataFrame, label_column: str = 'label') -> plt.Figure:
    """Plot distribusi label sebagai bar chart dan pie chart."""
    setup_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    label_counts = df[label_column].value_counts()
    colors = [get_label_color(label) for label in label_counts.index]

    # Bar chart
    ax1 = axes[0]
    bars = ax1.bar(label_counts.index, label_counts.values, color=colors, edgecolor='white', linewidth=2)
    ax1.set_xlabel('Label', fontweight='bold')
    ax1.set_ylabel('Jumlah', fontweight='bold')
    ax1.set_title('Distribusi Label', fontweight='bold', fontsize=14)
    ax1.spines['top'].set_visible(False)
    ax1.spines['right'].set_visible(False)

    for bar, count in zip(bars, label_counts.values):
        ax1.annotate(f'{count:,}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 5),
                    textcoords='offset points',
                    ha='center', va='bottom', fontsize=11, fontweight='bold')

    # Pie chart
    ax2 = axes[1]
    wedges, texts, autotexts = ax2.pie(
        label_counts.values,
        labels=label_counts.index,
        autopct='%1.1f%%',
        colors=colors,
        startangle=90,
        explode=[0.02] * len(label_counts),
        shadow=True,
        textprops={'fontsize': 10, 'fontweight': 'bold'}
    )
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
    ax2.set_title('Proporsi Label', fontweight='bold', fontsize=14)

    plt.tight_layout()
    return fig


def plot_text_length_distribution(df: pd.DataFrame, text_column: str = 'text') -> plt.Figure:
    """Plot distribusi panjang teks."""
    setup_plot_style()

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    char_lengths = df[text_column].astype(str).str.len()
    word_counts = df[text_column].astype(str).str.split().str.len()

    # Char length histogram
    axes[0].hist(char_lengths, bins=50, color='#667eea', edgecolor='white', alpha=0.8)
    axes[0].set_xlabel('Jumlah Karakter', fontweight='bold')
    axes[0].set_ylabel('Frekuensi', fontweight='bold')
    axes[0].set_title('Distribusi Panjang Karakter', fontweight='bold', fontsize=12)
    axes[0].axvline(char_lengths.mean(), color='#dc3545', linestyle='--', linewidth=2, label=f'Mean: {char_lengths.mean():.0f}')
    axes[0].legend()
    axes[0].spines['top'].set_visible(False)
    axes[0].spines['right'].set_visible(False)

    # Word count histogram
    axes[1].hist(word_counts, bins=30, color='#764ba2', edgecolor='white', alpha=0.8)
    axes[1].set_xlabel('Jumlah Kata', fontweight='bold')
    axes[1].set_ylabel('Frekuensi', fontweight='bold')
    axes[1].set_title('Distribusi Jumlah Kata', fontweight='bold', fontsize=12)
    axes[1].axvline(word_counts.mean(), color='#dc3545', linestyle='--', linewidth=2, label=f'Mean: {word_counts.mean():.0f}')
    axes[1].legend()
    axes[1].spines['top'].set_visible(False)
    axes[1].spines['right'].set_visible(False)

    plt.tight_layout()
    return fig


def plot_training_time(results: Dict[str, Dict]) -> plt.Figure:
    """Plot perbandingan waktu training."""
    setup_plot_style()

    fig, ax = plt.subplots(figsize=(10, 6))

    models = list(results.keys())
    times = [results[m].get('time', 0) for m in models]
    colors = get_color_palette(len(models))

    bars = ax.barh(models, times, color=colors, edgecolor='white', linewidth=2)

    ax.set_xlabel('Waktu Training (detik)', fontweight='bold')
    ax.set_title('Perbandingan Waktu Training', fontweight='bold', fontsize=14)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    for bar, time_val in zip(bars, times):
        ax.annotate(f'{time_val:.2f}s',
                   xy=(bar.get_width(), bar.get_y() + bar.get_height()/2),
                   xytext=(5, 0),
                   textcoords='offset points',
                   ha='left', va='center', fontsize=10, fontweight='bold')

    plt.tight_layout()
    return fig


def plot_metrics_comparison(results: Dict[str, Dict], metrics: List[str] = None) -> plt.Figure:
    """Plot perbandingan metrik antar model."""
    setup_plot_style()

    if metrics is None:
        metrics = ['accuracy', 'precision', 'recall', 'f1_score']

    models = list(results.keys())
    n_models = len(models)
    n_metrics = len(metrics)

    fig, ax = plt.subplots(figsize=(12, 6))

    x = np.arange(n_models)
    width = 0.8 / n_metrics
    colors = get_color_palette(n_metrics)

    for i, metric in enumerate(metrics):
        values = [results[model].get(metric, 0) for model in models]
        offset = width * i - width * (n_metrics - 1) / 2
        bars = ax.bar(x + offset, values, width, label=metric.replace('_', ' ').title(),
                     color=colors[i], edgecolor='white', linewidth=1)

        for bar, value in zip(bars, values):
            ax.annotate(f'{value:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                       xytext=(0, 3),
                       textcoords='offset points',
                       ha='center', va='bottom', fontsize=8, fontweight='bold')

    ax.set_xlabel('Model', fontweight='bold')
    ax.set_ylabel('Score', fontweight='bold')
    ax.set_title('Perbandingan Performa Model', fontweight='bold', fontsize=14)
    ax.set_xticks(x)
    ax.set_xticklabels(models, rotation=45, ha='right')
    ax.legend(loc='upper right', frameon=True)
    ax.set_ylim(0, 1.15)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    plt.tight_layout()
    return fig


# =============================================================================
# SESSION STATE UTILITIES
# =============================================================================
def init_session_state():
    """Inisialisasi semua session state yang diperlukan."""
    defaults = {
        'df_raw': None,
        'df_preprocessed': None,
        'X_train_bow': None,
        'X_test_bow': None,
        'X_train_tfidf': None,
        'X_test_tfidf': None,
        'y_train': None,
        'y_test': None,
        'vectorizer_bow': None,
        'vectorizer_tfidf': None,
        'trained_models': {},
        'evaluation_results': {},
        'best_model_name': None,
        'preprocessing_done': False,
        'feature_extraction_done': False,
        'training_done': False,
        'text_column': 'text',
        'label_column': 'label',
        # Data sampling
        'use_sampling': False,
        'sample_size': None
    }

    for key, default_value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = default_value


def reset_session_state():
    """Reset semua session state ke default."""
    keys_to_reset = [
        'df_raw', 'df_preprocessed',
        'X_train_bow', 'X_test_bow', 'X_train_tfidf', 'X_test_tfidf',
        'y_train', 'y_test',
        'vectorizer_bow', 'vectorizer_tfidf',
        'trained_models', 'evaluation_results', 'best_model_name',
        'preprocessing_done', 'feature_extraction_done', 'training_done'
    ]

    for key in keys_to_reset:
        if key in st.session_state:
            if key in ['trained_models', 'evaluation_results']:
                st.session_state[key] = {}
            elif key in ['preprocessing_done', 'feature_extraction_done', 'training_done']:
                st.session_state[key] = False
            else:
                st.session_state[key] = None


def check_prerequisites(step_name: str, required_states: List[str]) -> bool:
    """Cek apakah prerequisites untuk suatu tahap sudah terpenuhi."""
    missing = []
    for state_key in required_states:
        value = st.session_state.get(state_key)
        if value is None:
            missing.append(state_key)
        elif isinstance(value, dict) and len(value) == 0:
            missing.append(state_key)
        elif isinstance(value, bool) and not value:
            missing.append(state_key)

    return len(missing) == 0


# =============================================================================
# DISPLAY UTILITIES
# =============================================================================
def display_sample_texts(df: pd.DataFrame, text_column: str, label_column: str, n_samples: int = 3):
    """Menampilkan contoh teks per label dengan styling."""
    labels = df[label_column].unique()

    for label in labels:
        color = get_label_color(label)
        emoji = get_label_emoji(label)

        st.markdown(f"**{emoji} {str(label).upper()}**")

        samples = df[df[label_column] == label][text_column].head(n_samples)

        for text in samples:
            display_text = str(text)[:200] + "..." if len(str(text)) > 200 else str(text)
            st.markdown(f"""
            <div style="padding: 12px 15px; margin: 8px 0; border-left: 4px solid {color};
                        background-color: #f8f9fa; border-radius: 0 8px 8px 0; font-size: 0.9rem;">
                {display_text}
            </div>
            """, unsafe_allow_html=True)

        st.markdown("")


# =============================================================================
# TESTING
# =============================================================================
if __name__ == "__main__":
    print("=" * 50)
    print("Testing App Utils")
    print("=" * 50)

    print(f"\nformat_number(1234567): {format_number(1234567)}")
    print(f"format_percentage(0.8567): {format_percentage(0.8567)}")
    print(f"format_time(0.5): {format_time(0.5)}")
    print(f"format_time(65.3): {format_time(65.3)}")
    print(f"\nget_label_color('positive'): {get_label_color('positive')}")
    print(f"get_label_emoji('negatif'): {get_label_emoji('negatif')}")
    print(f"\nProject root: {get_project_root()}")
    print(f"Data path: {get_data_path('raw')}")
    print(f"Styles path exists: {STYLES_PATH.exists()}")

    print("\n" + "=" * 50)
    print("Testing selesai!")

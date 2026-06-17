# =============================================================================
# Streamlit Application - NLP Text Classification
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Aplikasi web untuk klasifikasi teks bahasa Indonesia.

Aplikasi ini mengintegrasikan semua modul NLP untuk:
- Memuat dan mengeksplorasi dataset
- Preprocessing teks bahasa Indonesia
- Ekstraksi fitur (BoW & TF-IDF)
- Training model klasifikasi
- Evaluasi dan visualisasi
- Prediksi teks baru

Author: NLP UAS Project
"""

import sys
import time
from pathlib import Path

# Tambahkan path project ke sys.path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Import modules dari src
from src.data_loader import DataLoader
from src.preprocessing import TextPreprocessor
from src.feature_extraction import FeatureExtractor
from src.model_training import ModelTrainer
from src.evaluation import ModelEvaluator

# Import utilities
from app.utils import (
    # Session state
    init_session_state, reset_session_state, check_prerequisites,
    # CSS & UI
    load_custom_css, show_enhanced_header, show_enhanced_metrics,
    show_prediction_result, show_info_card, show_step_indicator,
    show_comparison_cards, show_sidebar_header, show_footer,
    # Data & paths
    get_data_path, find_csv_files,
    # Formatting
    format_number, format_percentage, format_time,
    get_label_color, get_label_emoji,
    # Plotting
    plot_label_distribution, plot_text_length_distribution,
    plot_training_time, plot_metrics_comparison, setup_plot_style,
    # Download
    get_csv_download_button,
    # Display
    display_sample_texts
)


# =============================================================================
# PAGE CONFIGURATION
# =============================================================================
st.set_page_config(
    page_title="Klasifikasi Teks Indonesia - NLP UAS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load custom CSS
load_custom_css()

# Initialize session state
init_session_state()


# =============================================================================
# SIDEBAR
# =============================================================================
def setup_sidebar():
    """Setup sidebar dengan konfigurasi dan informasi."""
    with st.sidebar:
        show_sidebar_header()

        # Dataset section
        st.markdown("### 📁 Dataset")

        data_source = st.radio(
            "Sumber Data:",
            ["Upload File", "Dataset Default"],
            help="Pilih sumber dataset",
            label_visibility="collapsed"
        )

        if data_source == "Upload File":
            uploaded_file = st.file_uploader(
                "Upload CSV",
                type=['csv'],
                help="File CSV dengan kolom teks dan label"
            )

            if uploaded_file is not None:
                try:
                    df = pd.read_csv(uploaded_file)
                    st.session_state['df_raw'] = df
                    st.success(f"✅ Berhasil: {len(df):,} baris")
                    st.session_state['preprocessing_done'] = False
                    st.session_state['feature_extraction_done'] = False
                    st.session_state['training_done'] = False
                except Exception as e:
                    st.error(f"❌ Error: {str(e)}")

        else:
            csv_files = find_csv_files(get_data_path("raw"))

            if csv_files:
                selected_file = st.selectbox(
                    "Pilih Dataset:",
                    [f.name for f in csv_files],
                    label_visibility="collapsed"
                )

                if st.button("📂 Muat Dataset", use_container_width=True):
                    try:
                        filepath = get_data_path("raw") / selected_file
                        loader = DataLoader()
                        df = loader.load_dataset(filepath)

                        if df is not None:
                            st.session_state['df_raw'] = df
                            st.success(f"✅ Berhasil: {len(df):,} baris")
                            st.session_state['preprocessing_done'] = False
                            st.session_state['feature_extraction_done'] = False
                            st.session_state['training_done'] = False
                        else:
                            st.error("❌ Gagal memuat dataset")
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
            else:
                st.warning("⚠️ Tidak ada dataset")
                st.caption("Jalankan setup.bat untuk download")

        # Kolom mapping
        if st.session_state.get('df_raw') is not None:
            st.markdown("---")
            st.markdown("### 🏷️ Mapping Kolom")
            df = st.session_state['df_raw']

            text_col = st.selectbox(
                "Kolom Teks:",
                df.columns.tolist(),
                index=df.columns.tolist().index('text') if 'text' in df.columns else 0
            )
            st.session_state['text_column'] = text_col

            label_col = st.selectbox(
                "Kolom Label:",
                df.columns.tolist(),
                index=df.columns.tolist().index('label') if 'label' in df.columns else (1 if len(df.columns) > 1 else 0)
            )
            st.session_state['label_column'] = label_col

            # Data Sampling
            st.markdown("---")
            st.markdown("### 📊 Data Sampling")

            total_data = len(df)
            use_sampling = st.checkbox(
                "🔢 Batasi jumlah data",
                value=False,
                help="Aktifkan untuk memproses sebagian data saja (lebih cepat untuk testing)"
            )

            if use_sampling:
                sample_method = st.radio(
                    "Metode sampling:",
                    ["Jumlah", "Persentase"],
                    horizontal=True,
                    label_visibility="collapsed"
                )

                if sample_method == "Jumlah":
                    sample_size = st.slider(
                        "Jumlah data:",
                        min_value=100,
                        max_value=total_data,
                        value=min(500, total_data),
                        step=100,
                        help=f"Total data: {total_data:,}"
                    )
                else:
                    sample_pct = st.slider(
                        "Persentase data:",
                        min_value=5,
                        max_value=100,
                        value=20,
                        step=5,
                        format="%d%%"
                    )
                    sample_size = int(total_data * sample_pct / 100)

                st.session_state['use_sampling'] = True
                st.session_state['sample_size'] = sample_size

                # Info box
                st.info(f"📊 Akan menggunakan **{sample_size:,}** dari {total_data:,} data ({sample_size/total_data*100:.1f}%)")
            else:
                st.session_state['use_sampling'] = False
                st.session_state['sample_size'] = total_data
                st.caption(f"Total data: {total_data:,}")

        # Parameters
        st.markdown("---")
        st.markdown("### 🔧 Parameters")

        st.session_state['test_size'] = st.slider(
            "Test Size", 0.1, 0.4, 0.2, 0.05,
            help="Proporsi data untuk testing"
        )

        st.session_state['max_features'] = st.slider(
            "Max Features", 500, 5000, 1000, 100,
            help="Jumlah maksimum fitur"
        )

        st.session_state['random_state'] = st.number_input(
            "Random State", 0, 100, 42,
            help="Seed untuk reproducibility"
        )

        # Reset button
        st.markdown("---")
        if st.button("🔄 Reset Semua", use_container_width=True, type="secondary"):
            reset_session_state()
            st.rerun()

        # Info section
        st.markdown("---")
        st.markdown("""
            <div style="
                background: linear-gradient(135deg, rgba(102,126,234,0.1) 0%, rgba(118,75,162,0.1) 100%);
                padding: 1rem;
                border-radius: 8px;
                border-left: 4px solid #667eea;
            ">
                <h4 style="margin: 0 0 0.5rem 0; color: #667eea;">📖 Tentang</h4>
                <p style="margin: 0; font-size: 0.85rem; color: #6c757d;">
                    <strong>NLP Text Classification</strong><br>
                    Project UAS IF134<br><br>
                    Klasifikasi sentimen teks Indonesia menggunakan Machine Learning.
                </p>
            </div>
        """, unsafe_allow_html=True)

        # Help section
        with st.expander("❓ Panduan"):
            st.markdown("""
            **Langkah-langkah:**
            1. 📁 Upload/pilih dataset
            2. 📊 Overview: Lihat statistik
            3. 🔄 Preprocessing: Bersihkan data
            4. 🎯 Features: Extract fitur
            5. 🚀 Training: Latih model
            6. 📈 Evaluasi: Lihat performa
            7. 🔮 Prediksi: Test teks baru
            """)


# =============================================================================
# TAB 1: DATA OVERVIEW
# =============================================================================
def show_data_overview():
    """Menampilkan overview dan statistik dataset."""
    st.markdown("## 📊 Overview Dataset")

    if st.session_state.get('df_raw') is None:
        st.warning("⚠️ Dataset belum dimuat. Silakan upload atau pilih dataset di sidebar.")
        return

    df = st.session_state['df_raw']
    text_col = st.session_state.get('text_column', 'text')
    label_col = st.session_state.get('label_column', 'label')

    # Enhanced Metrics
    st.markdown("### 📈 Statistik Umum")

    n_labels = df[label_col].nunique() if label_col in df.columns else 0
    missing = df.isna().sum().sum()
    missing_pct = f"{(missing / (len(df) * len(df.columns))) * 100:.1f}%"

    show_enhanced_metrics({
        'Total Data': format_number(len(df)),
        'Jumlah Kolom': len(df.columns),
        'Jumlah Label': n_labels,
        'Missing Values': missing_pct
    })

    st.markdown("---")

    # Preview data
    col_left, col_right = st.columns([2, 1])

    with col_left:
        st.markdown("### 👁️ Preview Data")
        n_preview = st.slider("Jumlah baris:", 5, 50, 10, key="preview_slider")
        st.dataframe(df.head(n_preview), use_container_width=True, height=400)

    with col_right:
        st.markdown("### 📋 Info Kolom")
        col_info = pd.DataFrame({
            'Kolom': df.columns,
            'Tipe': df.dtypes.astype(str).values,
            'Non-Null': df.count().values,
            'Null': df.isna().sum().values
        })
        st.dataframe(col_info, use_container_width=True, hide_index=True, height=400)

    st.markdown("---")

    # Distribusi label
    if label_col in df.columns:
        st.markdown("### 📊 Distribusi Label")
        fig = plot_label_distribution(df, label_col)
        st.pyplot(fig)
        plt.close()

    st.markdown("---")

    # Text statistics
    if text_col in df.columns:
        st.markdown("### 📝 Statistik Teks")
        fig = plot_text_length_distribution(df, text_col)
        st.pyplot(fig)
        plt.close()

        # Sample texts
        st.markdown("### 📄 Contoh Teks per Label")
        if label_col in df.columns:
            display_sample_texts(df, text_col, label_col, n_samples=2)


# =============================================================================
# TAB 2: PREPROCESSING
# =============================================================================
def show_preprocessing():
    """Menampilkan dan menjalankan preprocessing."""
    st.markdown("## 🔄 Text Preprocessing")

    if st.session_state.get('df_raw') is None:
        st.warning("⚠️ Dataset belum dimuat. Silakan upload dataset di sidebar.")
        return

    df_original = st.session_state['df_raw'].copy()
    text_col = st.session_state.get('text_column', 'text')
    label_col = st.session_state.get('label_column', 'label')

    # Cek sampling
    use_sampling = st.session_state.get('use_sampling', False)
    sample_size = st.session_state.get('sample_size', len(df_original))
    total_data = len(df_original)

    # Info preprocessing
    show_info_card(
        "Pipeline Preprocessing",
        "Case Folding → Cleaning → Tokenisasi → Stopword Removal → Stemming",
        "🔄"
    )

    st.markdown("")

    # Tampilkan info sampling
    if use_sampling and sample_size < total_data:
        st.info(f"📊 **Data Sampling Aktif**: Akan memproses **{sample_size:,}** dari {total_data:,} data ({sample_size/total_data*100:.1f}%)")
    else:
        st.caption(f"📊 Akan memproses semua **{total_data:,}** data")

    st.markdown("")

    # Options
    col1, col2 = st.columns(2)
    with col1:
        use_stemming = st.checkbox("✂️ Gunakan Stemming", value=True,
                                   help="Stemming mengubah kata ke bentuk dasar (lebih lambat)")
    with col2:
        show_steps = st.checkbox("👁️ Tampilkan Detail", value=False)

    # Estimasi waktu
    if use_stemming:
        est_time = sample_size * 0.01  # ~10ms per teks dengan stemming
    else:
        est_time = sample_size * 0.001  # ~1ms per teks tanpa stemming

    if est_time > 60:
        st.caption(f"⏱️ Estimasi waktu: ~{est_time/60:.1f} menit")
    elif est_time > 5:
        st.caption(f"⏱️ Estimasi waktu: ~{est_time:.0f} detik")

    st.markdown("---")

    # Run preprocessing
    if st.button("▶️ Jalankan Preprocessing", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            status_text.info("🔧 Menginisialisasi preprocessor...")
            progress_bar.progress(10)

            preprocessor = TextPreprocessor(use_stemming=use_stemming)
            progress_bar.progress(15)

            # Apply sampling jika diaktifkan
            if use_sampling and sample_size < total_data:
                status_text.info(f"📊 Mengambil sampel {sample_size:,} data...")
                # Stratified sampling untuk menjaga proporsi label
                from sklearn.model_selection import train_test_split
                df, _ = train_test_split(
                    df_original,
                    train_size=sample_size,
                    random_state=st.session_state.get('random_state', 42),
                    stratify=df_original[label_col] if label_col in df_original.columns else None
                )
                df = df.reset_index(drop=True)
            else:
                df = df_original.copy()

            progress_bar.progress(20)
            status_text.info(f"🔄 Memproses {len(df):,} teks...")

            total = len(df)
            cleaned_texts = []

            for i, text in enumerate(df[text_col]):
                cleaned = preprocessor.preprocess(text)
                cleaned_texts.append(cleaned)

                if i % max(1, total // 20) == 0:
                    progress = 20 + int((i / total) * 75)
                    progress_bar.progress(progress)
                    status_text.info(f"🔄 Memproses teks... ({i+1:,}/{total:,})")

            df['cleaned_text'] = cleaned_texts
            st.session_state['df_preprocessed'] = df
            st.session_state['preprocessing_done'] = True

            progress_bar.progress(100)
            status_text.empty()

            st.success(f"✅ Preprocessing selesai! ({len(df):,} data diproses)")

            # Stats
            stats = preprocessor.stats
            show_enhanced_metrics({
                'Teks Diproses': format_number(stats['total_processed']),
                'Token Sebelum': format_number(stats['total_tokens_before']),
                'Token Sesudah': format_number(stats['total_tokens_after']),
                'Stopwords Dihapus': format_number(stats['stopwords_removed'])
            })

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")
            progress_bar.progress(0)

    st.markdown("---")

    # Show results
    if st.session_state.get('preprocessing_done') and st.session_state.get('df_preprocessed') is not None:
        df_clean = st.session_state['df_preprocessed']

        st.markdown("### 📋 Hasil Preprocessing")

        # Comparison table
        st.markdown("**Perbandingan Sebelum & Sesudah:**")
        comparison_df = df_clean[[text_col, 'cleaned_text']].head(10).copy()
        comparison_df.columns = ['Teks Original', 'Teks Bersih']
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)

        # Download
        st.markdown("---")
        get_csv_download_button(df_clean, "preprocessed_data.csv", "📥 Download Data Terpreproses")

        # Detailed view
        if show_steps:
            st.markdown("---")
            st.markdown("### 🔍 Detail Preprocessing")

            sample_idx = st.selectbox(
                "Pilih sampel:",
                range(min(10, len(df_clean))),
                format_func=lambda x: f"Sampel {x+1}"
            )

            sample_text = df_clean[text_col].iloc[sample_idx]
            preprocessor = TextPreprocessor(use_stemming=use_stemming)

            show_step_indicator(1, "Original", str(sample_text)[:200])
            show_step_indicator(2, "Case Folding", preprocessor.case_folding(sample_text)[:200])

            step2 = preprocessor.cleaning(preprocessor.case_folding(sample_text))
            show_step_indicator(3, "Cleaning", step2[:200])

            step3 = preprocessor.tokenize(step2)
            show_step_indicator(4, "Tokenisasi", str(step3)[:200])

            step4 = preprocessor.remove_stopwords(step3)
            show_step_indicator(5, "Stopword Removal", str(step4)[:200])

            if use_stemming:
                step5 = preprocessor.stemming(step4)
                show_step_indicator(6, "Stemming", str(step5)[:200])

            final = df_clean['cleaned_text'].iloc[sample_idx]
            show_step_indicator("✓", "Final Result", final[:200] if final else "(kosong)")


# =============================================================================
# TAB 3: FEATURE EXTRACTION
# =============================================================================
def show_feature_extraction():
    """Menampilkan dan menjalankan feature extraction."""
    st.markdown("## 🎯 Feature Extraction")

    if not st.session_state.get('preprocessing_done'):
        st.warning("⚠️ Silakan jalankan preprocessing terlebih dahulu.")
        return

    df = st.session_state['df_preprocessed']
    label_col = st.session_state.get('label_column', 'label')

    show_info_card(
        "Metode Ekstraksi Fitur",
        "Bag of Words (BoW): Frekuensi kata | TF-IDF: Bobot berdasarkan kepentingan",
        "🎯"
    )

    st.markdown("")

    # Options
    col1, col2 = st.columns(2)

    with col1:
        method = st.radio(
            "Metode:",
            ["Both (Perbandingan)", "Bag of Words (BoW)", "TF-IDF"],
            horizontal=True
        )

    with col2:
        ngram = st.selectbox(
            "N-gram:",
            ["Unigram (1,1)", "Bigram (1,2)", "Trigram (1,3)"]
        )
        ngram_map = {"Unigram (1,1)": (1, 1), "Bigram (1,2)": (1, 2), "Trigram (1,3)": (1, 3)}
        ngram_range = ngram_map[ngram]

    st.markdown("---")

    # Run extraction
    if st.button("▶️ Extract Features", type="primary", use_container_width=True):
        progress_bar = st.progress(0)
        status_text = st.empty()

        try:
            texts = df['cleaned_text'].fillna('')
            labels = df[label_col]

            from sklearn.model_selection import train_test_split
            test_size = st.session_state.get('test_size', 0.2)
            random_state = st.session_state.get('random_state', 42)
            max_features = st.session_state.get('max_features', 1000)

            X_train_text, X_test_text, y_train, y_test = train_test_split(
                texts, labels, test_size=test_size, random_state=random_state, stratify=labels
            )

            st.session_state['y_train'] = y_train
            st.session_state['y_test'] = y_test

            progress_bar.progress(20)

            extractor = FeatureExtractor(max_features=max_features, ngram_range=ngram_range, min_df=2)

            if method in ["Both (Perbandingan)", "Bag of Words (BoW)"]:
                status_text.info("📊 Extracting Bag of Words...")
                X_train_bow = extractor.extract_bow(X_train_text, fit=True)
                X_test_bow = extractor.extract_bow(X_test_text, fit=False)
                st.session_state['X_train_bow'] = X_train_bow
                st.session_state['X_test_bow'] = X_test_bow
                st.session_state['vectorizer_bow'] = extractor.bow_vectorizer
                progress_bar.progress(50)

            if method in ["Both (Perbandingan)", "TF-IDF"]:
                status_text.info("📊 Extracting TF-IDF...")
                X_train_tfidf = extractor.extract_tfidf(X_train_text, fit=True)
                X_test_tfidf = extractor.extract_tfidf(X_test_text, fit=False)
                st.session_state['X_train_tfidf'] = X_train_tfidf
                st.session_state['X_test_tfidf'] = X_test_tfidf
                st.session_state['vectorizer_tfidf'] = extractor.tfidf_vectorizer
                progress_bar.progress(80)

            st.session_state['feature_extraction_done'] = True
            progress_bar.progress(100)
            status_text.empty()

            st.success("✅ Feature extraction berhasil!")

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

    st.markdown("---")

    # Show results
    if st.session_state.get('feature_extraction_done'):
        # Data split info
        st.markdown("### 📊 Hasil Data Split")
        y_train = st.session_state.get('y_train')
        y_test = st.session_state.get('y_test')

        if y_train is not None and y_test is not None:
            total_data = len(y_train) + len(y_test)
            show_enhanced_metrics({
                'Total Data': format_number(total_data),
                'Data Training': f"{len(y_train):,} ({len(y_train)/total_data*100:.0f}%)",
                'Data Testing': f"{len(y_test):,} ({len(y_test)/total_data*100:.0f}%)",
                'Jumlah Kelas': len(y_train.unique())
            }, columns=4)

        st.markdown("---")
        st.markdown("### 🎯 Perbandingan Representasi Fitur BoW vs TF-IDF")

        # Tabel perbandingan
        comparison_data = []

        if st.session_state.get('X_train_bow') is not None:
            X_train_bow = st.session_state['X_train_bow']
            X_test_bow = st.session_state['X_test_bow']
            vectorizer_bow = st.session_state.get('vectorizer_bow')
            sparsity_bow = (1 - X_train_bow.nnz / (X_train_bow.shape[0] * X_train_bow.shape[1])) * 100

            comparison_data.append({
                'Metode': 'Bag of Words (BoW)',
                'Jumlah Fitur': X_train_bow.shape[1],
                'Shape Training': f"{X_train_bow.shape[0]} x {X_train_bow.shape[1]}",
                'Shape Testing': f"{X_test_bow.shape[0]} x {X_test_bow.shape[1]}",
                'Sparsity': f"{sparsity_bow:.2f}%",
                'Tipe Nilai': 'Frekuensi (Integer)'
            })

        if st.session_state.get('X_train_tfidf') is not None:
            X_train_tfidf = st.session_state['X_train_tfidf']
            X_test_tfidf = st.session_state['X_test_tfidf']
            vectorizer_tfidf = st.session_state.get('vectorizer_tfidf')
            sparsity_tfidf = (1 - X_train_tfidf.nnz / (X_train_tfidf.shape[0] * X_train_tfidf.shape[1])) * 100

            comparison_data.append({
                'Metode': 'TF-IDF',
                'Jumlah Fitur': X_train_tfidf.shape[1],
                'Shape Training': f"{X_train_tfidf.shape[0]} x {X_train_tfidf.shape[1]}",
                'Shape Testing': f"{X_test_tfidf.shape[0]} x {X_test_tfidf.shape[1]}",
                'Sparsity': f"{sparsity_tfidf:.2f}%",
                'Tipe Nilai': 'Bobot (Float 0-1)'
            })

        if comparison_data:
            st.dataframe(pd.DataFrame(comparison_data), use_container_width=True, hide_index=True)

        # Top words comparison
        st.markdown("---")
        st.markdown("### 📝 Perbandingan Top 10 Kata")

        col1, col2 = st.columns(2)

        if st.session_state.get('X_train_bow') is not None and st.session_state.get('vectorizer_bow') is not None:
            with col1:
                st.markdown("**Bag of Words (Frekuensi Tertinggi)**")
                vectorizer_bow = st.session_state['vectorizer_bow']
                X_train_bow = st.session_state['X_train_bow']
                feature_names = vectorizer_bow.get_feature_names_out()
                word_freq = X_train_bow.sum(axis=0).A1
                top_indices = word_freq.argsort()[-10:][::-1]

                top_bow = []
                for rank, idx in enumerate(top_indices, 1):
                    top_bow.append({
                        'No': rank,
                        'Kata': feature_names[idx],
                        'Frekuensi': int(word_freq[idx])
                    })
                st.dataframe(pd.DataFrame(top_bow), use_container_width=True, hide_index=True)

        if st.session_state.get('X_train_tfidf') is not None and st.session_state.get('vectorizer_tfidf') is not None:
            with col2:
                st.markdown("**TF-IDF (Score Tertinggi)**")
                vectorizer_tfidf = st.session_state['vectorizer_tfidf']
                X_train_tfidf = st.session_state['X_train_tfidf']
                feature_names = vectorizer_tfidf.get_feature_names_out()
                tfidf_scores = X_train_tfidf.mean(axis=0).A1
                top_indices = tfidf_scores.argsort()[-10:][::-1]

                top_tfidf = []
                for rank, idx in enumerate(top_indices, 1):
                    top_tfidf.append({
                        'No': rank,
                        'Kata': feature_names[idx],
                        'TF-IDF Score': f"{tfidf_scores[idx]:.4f}"
                    })
                st.dataframe(pd.DataFrame(top_tfidf), use_container_width=True, hide_index=True)

        # Penjelasan perbedaan
        st.markdown("---")
        st.markdown("### 📖 Penjelasan Perbedaan BoW vs TF-IDF")

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                        padding: 1rem; border-radius: 10px; color: white;">
                <h4 style="margin: 0 0 0.5rem 0; color: white;">📦 Bag of Words (BoW)</h4>
                <ul style="margin: 0; padding-left: 1.2rem; font-size: 0.9rem;">
                    <li>Menghitung <strong>frekuensi</strong> kemunculan kata</li>
                    <li>Nilai berupa <strong>integer</strong> (bilangan bulat)</li>
                    <li>Kata yang sering muncul = nilai tinggi</li>
                    <li>Tidak mempertimbangkan kepentingan kata</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)

        with col2:
            st.markdown("""
            <div style="background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                        padding: 1rem; border-radius: 10px; color: white;">
                <h4 style="margin: 0 0 0.5rem 0; color: white;">📊 TF-IDF</h4>
                <ul style="margin: 0; padding-left: 1.2rem; font-size: 0.9rem;">
                    <li>Menghitung <strong>bobot</strong> kepentingan kata</li>
                    <li>Nilai berupa <strong>float</strong> (0-1)</li>
                    <li>Kata unik di dokumen = nilai tinggi</li>
                    <li>Kata umum di semua dokumen = nilai rendah</li>
                </ul>
            </div>
            """, unsafe_allow_html=True)


# =============================================================================
# TAB 4: MODEL TRAINING
# =============================================================================
def show_model_training():
    """Menampilkan dan menjalankan model training."""
    st.markdown("## 🚀 Model Training")

    if not st.session_state.get('feature_extraction_done'):
        st.warning("⚠️ Silakan jalankan feature extraction terlebih dahulu.")
        return

    show_info_card(
        "Model Klasifikasi",
        "Naive Bayes | Decision Tree | Support Vector Machine (SVM)",
        "🤖"
    )

    st.markdown("")

    # Model selection
    st.markdown("### 📌 Pilih Model")
    col1, col2, col3 = st.columns(3)

    with col1:
        train_nb = st.checkbox("🎯 Naive Bayes", value=True)
    with col2:
        train_dt = st.checkbox("🌳 Decision Tree", value=True)
    with col3:
        train_svm = st.checkbox("⚡ SVM", value=True)

    # Feature selection
    st.markdown("### 📊 Metode Fitur")
    col1, col2 = st.columns(2)

    with col1:
        use_bow = st.checkbox("Bag of Words", value=True,
                             disabled=st.session_state.get('X_train_bow') is None)
    with col2:
        use_tfidf = st.checkbox("TF-IDF", value=True,
                               disabled=st.session_state.get('X_train_tfidf') is None)

    # Parameters
    with st.expander("⚙️ Hyperparameters"):
        col1, col2, col3 = st.columns(3)
        with col1:
            nb_alpha = st.slider("NB Alpha", 0.1, 2.0, 1.0, 0.1)
        with col2:
            dt_max_depth = st.slider("DT Max Depth", 3, 30, 10)
        with col3:
            svm_c = st.slider("SVM C", 0.1, 10.0, 1.0, 0.1)

    st.markdown("---")

    # Train button
    if st.button("🚀 Train Models", type="primary", use_container_width=True):
        if not (train_nb or train_dt or train_svm):
            st.warning("⚠️ Pilih minimal satu model!")
            return
        if not (use_bow or use_tfidf):
            st.warning("⚠️ Pilih minimal satu metode fitur!")
            return

        models_to_train = []
        if train_nb:
            models_to_train.append(('naive_bayes', nb_alpha))
        if train_dt:
            models_to_train.append(('decision_tree', dt_max_depth))
        if train_svm:
            models_to_train.append(('svm', svm_c))

        features_to_use = []
        if use_bow:
            features_to_use.append('bow')
        if use_tfidf:
            features_to_use.append('tfidf')

        total_combinations = len(models_to_train) * len(features_to_use)
        progress_bar = st.progress(0)
        status_container = st.empty()

        trainer = ModelTrainer()
        results = {}
        current = 0

        try:
            for model_name, param in models_to_train:
                for feature_type in features_to_use:
                    current += 1
                    key = f"{model_name}_{feature_type}"
                    status_container.info(f"🔄 Training {key}... ({current}/{total_combinations})")

                    if feature_type == 'bow':
                        X_train = st.session_state['X_train_bow']
                        X_test = st.session_state['X_test_bow']
                    else:
                        X_train = st.session_state['X_train_tfidf']
                        X_test = st.session_state['X_test_tfidf']

                    y_train = st.session_state['y_train']

                    start_time = time.time()

                    if model_name == 'naive_bayes':
                        model = trainer.train_naive_bayes(X_train, y_train, alpha=param)
                    elif model_name == 'decision_tree':
                        model = trainer.train_decision_tree(X_train, y_train, max_depth=param)
                    elif model_name == 'svm':
                        model = trainer.train_svm(X_train, y_train, C=param)

                    train_time = time.time() - start_time

                    results[key] = {
                        'model': model,
                        'time': train_time,
                        'feature_type': feature_type,
                        'model_type': model_name
                    }

                    progress_bar.progress(current / total_combinations)

            st.session_state['trained_models'] = results
            st.session_state['training_done'] = True

            status_container.empty()
            st.success(f"✅ Berhasil melatih {total_combinations} model!")

        except Exception as e:
            st.error(f"❌ Error: {str(e)}")

    st.markdown("---")

    # Show summary
    if st.session_state.get('training_done') and st.session_state.get('trained_models'):
        st.markdown("### 📋 Ringkasan Training")

        results = st.session_state['trained_models']

        summary_data = []
        for key, data in results.items():
            summary_data.append({
                'Model': key,
                'Tipe': data['model_type'],
                'Fitur': data['feature_type'].upper(),
                'Waktu': format_time(data['time'])
            })

        st.dataframe(pd.DataFrame(summary_data), use_container_width=True, hide_index=True)

        fig = plot_training_time(results)
        st.pyplot(fig)
        plt.close()


# =============================================================================
# TAB 5: EVALUATION
# =============================================================================
def show_evaluation():
    """Menampilkan evaluasi model."""
    st.markdown("## 📈 Evaluasi Model")

    if not st.session_state.get('training_done'):
        st.warning("⚠️ Silakan latih model terlebih dahulu.")
        return

    results = st.session_state['trained_models']
    y_test = st.session_state['y_test']

    # Model selector
    model_options = list(results.keys())
    selected_model = st.selectbox("📌 Pilih Model untuk Detail:", model_options)

    st.markdown("---")

    # Evaluate
    model_data = results[selected_model]
    model = model_data['model']
    feature_type = model_data['feature_type']

    if feature_type == 'bow':
        X_test = st.session_state['X_test_bow']
    else:
        X_test = st.session_state['X_test_tfidf']

    y_pred = model.predict(X_test)

    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate_model(y_test, y_pred, selected_model)

    # Metrics display
    st.markdown(f"### 📊 Metrik: {selected_model}")
    show_enhanced_metrics({
        'Accuracy': format_percentage(metrics['accuracy']),
        'Precision': format_percentage(metrics['precision']),
        'Recall': format_percentage(metrics['recall']),
        'F1-Score': format_percentage(metrics['f1_score'])
    })

    st.markdown("---")

    # Confusion matrix & Report
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔥 Confusion Matrix")
        labels = sorted(y_test.unique())
        fig_cm = evaluator.plot_confusion_matrix(y_test, y_pred, labels, selected_model)
        st.pyplot(fig_cm)
        plt.close()

    with col2:
        st.markdown("### 📋 Classification Report")
        report_str, _ = evaluator.generate_classification_report(y_test, y_pred, target_names=labels, model_name=selected_model)
        st.text(report_str)

    st.markdown("---")

    # Compare all models
    st.markdown("### 📊 Perbandingan Semua Model")

    all_results = {}
    for key, data in results.items():
        model = data['model']
        feature_type = data['feature_type']

        if feature_type == 'bow':
            X_test = st.session_state['X_test_bow']
        else:
            X_test = st.session_state['X_test_tfidf']

        y_pred = model.predict(X_test)
        all_results[key] = evaluator.evaluate_model(y_test, y_pred, key)

    st.session_state['evaluation_results'] = all_results

    fig_comp = plot_metrics_comparison(all_results)
    st.pyplot(fig_comp)
    plt.close()

    # Results table
    results_df = pd.DataFrame(all_results).T.round(4)
    results_df.index.name = 'Model'
    st.dataframe(results_df, use_container_width=True)

    # Best model
    st.markdown("---")
    best_model_name, best_score = evaluator.get_best_model('f1_score', all_results)
    st.session_state['best_model_name'] = best_model_name

    st.markdown(f"""
        <div style="
            background: linear-gradient(135deg, #28a745 0%, #20c997 100%);
            padding: 1.5rem;
            border-radius: 12px;
            text-align: center;
            color: white;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
        ">
            <div style="font-size: 2rem; margin-bottom: 0.5rem;">🏆</div>
            <h3 style="margin: 0; color: white;">Model Terbaik: {best_model_name}</h3>
            <p style="margin: 0.5rem 0 0 0; opacity: 0.95;">F1-Score: {best_score:.4f} ({best_score*100:.2f}%)</p>
        </div>
    """, unsafe_allow_html=True)


# =============================================================================
# TAB 6: PREDICTION
# =============================================================================
def show_prediction():
    """Menampilkan prediksi teks baru."""
    st.markdown("## 🔮 Prediksi Teks Baru")

    if not st.session_state.get('training_done'):
        st.warning("⚠️ Silakan latih model terlebih dahulu.")
        return

    results = st.session_state['trained_models']

    # Input method
    input_method = st.radio("Metode Input:", ["📝 Text Area", "📁 Upload File"], horizontal=True)

    # Model selection
    model_options = ["🏆 Auto (Model Terbaik)"] + list(results.keys())
    selected_model = st.selectbox("Pilih Model:", model_options)

    st.markdown("---")

    if "Text Area" in input_method:
        user_text = st.text_area(
            "Masukkan teks untuk diprediksi:",
            height=150,
            placeholder="Contoh: Produk ini sangat bagus dan berkualitas tinggi!"
        )

        if st.button("🔮 Prediksi", type="primary", use_container_width=True):
            if not user_text.strip():
                st.error("❌ Teks tidak boleh kosong!")
                return

            # Get model
            if "Auto" in selected_model:
                model_key = st.session_state.get('best_model_name', list(results.keys())[0])
            else:
                model_key = selected_model

            model_data = results[model_key]
            model = model_data['model']
            feature_type = model_data['feature_type']

            if feature_type == 'bow':
                vectorizer = st.session_state['vectorizer_bow']
            else:
                vectorizer = st.session_state['vectorizer_tfidf']

            # Preprocessing
            with st.expander("👁️ Lihat Proses Preprocessing", expanded=True):
                preprocessor = TextPreprocessor(use_stemming=True)

                show_step_indicator(1, "Original", user_text[:150])
                text_lower = preprocessor.case_folding(user_text)
                show_step_indicator(2, "Case Folding", text_lower[:150])
                text_clean = preprocessor.cleaning(text_lower)
                show_step_indicator(3, "Cleaning", text_clean[:150])
                tokens = preprocessor.tokenize(text_clean)
                show_step_indicator(4, "Tokenisasi", str(tokens)[:150])
                tokens_filtered = preprocessor.remove_stopwords(tokens)
                show_step_indicator(5, "Stopword Removal", str(tokens_filtered)[:150])
                tokens_stemmed = preprocessor.stemming(tokens_filtered)
                show_step_indicator(6, "Stemming", str(tokens_stemmed)[:150])

                final_text = ' '.join(tokens_stemmed)

            # Transform & Predict
            X_new = vectorizer.transform([final_text])
            prediction = model.predict(X_new)[0]

            # Get probabilities
            probas = None
            confidence = None
            if hasattr(model, 'predict_proba'):
                try:
                    proba_values = model.predict_proba(X_new)[0]
                    classes = model.classes_
                    probas = {cls: prob for cls, prob in zip(classes, proba_values)}
                    confidence = max(proba_values)
                except:
                    confidence = 0.85  # default confidence jika tidak bisa dihitung

            # Display result
            st.markdown("---")
            st.markdown("### 🎯 Hasil Prediksi")
            show_prediction_result(prediction, confidence, probas)

            st.caption(f"Model yang digunakan: **{model_key}**")

    else:
        # Batch prediction
        uploaded_file = st.file_uploader("Upload file CSV dengan kolom 'text':", type=['csv'])

        if uploaded_file and st.button("🔮 Prediksi Batch", type="primary", use_container_width=True):
            try:
                df_new = pd.read_csv(uploaded_file)

                if 'text' not in df_new.columns:
                    st.error("❌ File harus memiliki kolom 'text'!")
                    return

                if "Auto" in selected_model:
                    model_key = st.session_state.get('best_model_name', list(results.keys())[0])
                else:
                    model_key = selected_model

                model_data = results[model_key]
                model = model_data['model']
                feature_type = model_data['feature_type']

                if feature_type == 'bow':
                    vectorizer = st.session_state['vectorizer_bow']
                else:
                    vectorizer = st.session_state['vectorizer_tfidf']

                preprocessor = TextPreprocessor(use_stemming=True)

                with st.spinner("🔄 Memproses..."):
                    cleaned_texts = [preprocessor.preprocess(t) for t in df_new['text']]
                    X_new = vectorizer.transform(cleaned_texts)
                    predictions = model.predict(X_new)

                df_new['cleaned_text'] = cleaned_texts
                df_new['prediction'] = predictions

                st.success(f"✅ Berhasil memprediksi {len(df_new)} teks!")
                st.dataframe(df_new, use_container_width=True)

                get_csv_download_button(df_new, "predictions.csv", "📥 Download Hasil")

                # Summary
                st.markdown("### 📊 Ringkasan")
                pred_counts = df_new['prediction'].value_counts()
                summary_metrics = {f"{get_label_emoji(l)} {l}": f"{c} ({c/len(df_new)*100:.1f}%)"
                                  for l, c in pred_counts.items()}
                show_enhanced_metrics(summary_metrics, columns=len(summary_metrics))

            except Exception as e:
                st.error(f"❌ Error: {str(e)}")


# =============================================================================
# MAIN APPLICATION
# =============================================================================
def main():
    """Fungsi utama aplikasi."""
    # Enhanced Header
    show_enhanced_header()

    # Setup sidebar
    setup_sidebar()

    # Check if data loaded
    if st.session_state.get('df_raw') is None:
        st.markdown("")
        show_info_card(
            "Mulai dengan Dataset",
            "Upload dataset atau pilih dari folder default di sidebar untuk memulai analisis.",
            "👈"
        )

        st.markdown("### 📖 Panduan Singkat")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("""
            **Langkah-langkah:**
            1. Upload dataset CSV di sidebar
            2. Lihat statistik di tab Overview
            3. Jalankan preprocessing
            4. Extract fitur (BoW/TF-IDF)
            5. Latih model klasifikasi
            6. Evaluasi performa
            7. Prediksi teks baru
            """)

        with col2:
            st.markdown("""
            **Format Dataset:**
            - File: CSV
            - Kolom: `text` (teks) dan `label` (kategori)
            - Encoding: UTF-8

            **Label yang didukung:**
            - Positif / Negatif / Netral
            - Atau kategori lainnya
            """)
        return

    # Main tabs
    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📊 Overview",
        "🔄 Preprocessing",
        "🎯 Features",
        "🚀 Training",
        "📈 Evaluasi",
        "🔮 Prediksi"
    ])

    with tab1:
        show_data_overview()

    with tab2:
        show_preprocessing()

    with tab3:
        show_feature_extraction()

    with tab4:
        show_model_training()

    with tab5:
        show_evaluation()

    with tab6:
        show_prediction()

    # Footer
    show_footer()


if __name__ == "__main__":
    main()

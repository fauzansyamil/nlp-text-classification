# =============================================================================
# Data Loader Module - NLP Text Classification
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Module untuk memuat, memvalidasi, dan memproses dataset.

Module ini menyediakan class DataLoader yang bertugas untuk:
- Memuat dataset dari file CSV
- Memvalidasi format dan struktur dataset
- Menampilkan informasi statistik dataset
- Membagi data menjadi training dan testing set

Author: NLP UAS Project
"""

import os
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


class DataLoader:
    """
    Class untuk memuat dan memproses dataset NLP.

    Class ini menyediakan berbagai method untuk menangani dataset
    dari berbagai sumber, terutama dataset sentiment analysis
    dari Kaggle dalam bahasa Indonesia.

    Attributes
    ----------
    supported_encodings : List[str]
        Daftar encoding yang didukung untuk membaca file CSV
    text_column_variants : List[str]
        Variasi nama kolom teks yang mungkin ada di dataset
    label_column_variants : List[str]
        Variasi nama kolom label yang mungkin ada di dataset

    Examples
    --------
    >>> loader = DataLoader()
    >>> df = loader.load_dataset("data/raw/dataset.csv")
    >>> loader.get_dataset_info(df)
    >>> X_train, X_test, y_train, y_test = loader.split_data(df)
    """

    def __init__(self):
        """Inisialisasi DataLoader dengan konfigurasi default."""
        # Daftar encoding yang akan dicoba saat membaca file
        self.supported_encodings = ['utf-8', 'utf-8-sig', 'latin-1', 'cp1252', 'iso-8859-1']

        # Variasi nama kolom teks yang mungkin ada di dataset
        self.text_column_variants = [
            'text', 'Text', 'TEXT',
            'tweet', 'Tweet', 'TWEET',
            'content', 'Content', 'CONTENT',
            'sentence', 'Sentence', 'SENTENCE',
            'review', 'Review', 'REVIEW',
            'komentar', 'Komentar', 'KOMENTAR',
            'teks', 'Teks', 'TEKS'
        ]

        # Variasi nama kolom label yang mungkin ada di dataset
        self.label_column_variants = [
            'label', 'Label', 'LABEL',
            'sentiment', 'Sentiment', 'SENTIMENT',
            'sentimen', 'Sentimen', 'SENTIMEN',
            'class', 'Class', 'CLASS',
            'category', 'Category', 'CATEGORY',
            'kategori', 'Kategori', 'KATEGORI',
            'target', 'Target', 'TARGET'
        ]

        # Kolom yang terdeteksi
        self.detected_text_column = None
        self.detected_label_column = None

    def load_dataset(
        self,
        filepath: Union[str, Path],
        sep: str = ',',
        encoding: Optional[str] = None
    ) -> Optional[pd.DataFrame]:
        """
        Memuat dataset dari file CSV.

        Method ini akan mencoba berbagai encoding jika encoding
        tidak dispesifikasikan. Mendukung path Windows dan Unix.

        Parameters
        ----------
        filepath : Union[str, Path]
            Path ke file CSV dataset
        sep : str, optional
            Separator/delimiter untuk file CSV (default: ',')
        encoding : str, optional
            Encoding file. Jika None, akan mencoba berbagai encoding

        Returns
        -------
        Optional[pd.DataFrame]
            DataFrame berisi dataset, atau None jika gagal

        Raises
        ------
        FileNotFoundError
            Jika file tidak ditemukan di path yang diberikan

        Examples
        --------
        >>> loader = DataLoader()
        >>> df = loader.load_dataset("data/raw/twitter_sentiment.csv")
        >>> print(df.shape)
        (5000, 2)
        """
        # Konversi ke Path object untuk cross-platform compatibility
        filepath = Path(filepath)

        print(f"\n📂 Memuat dataset dari: {filepath}")

        # Cek apakah file ada
        if not filepath.exists():
            print(f"❌ Error: File tidak ditemukan di path: {filepath}")
            print(f"   Path absolut: {filepath.absolute()}")
            return None

        # Cek apakah file adalah CSV
        if filepath.suffix.lower() not in ['.csv', '.txt', '.tsv']:
            print(f"⚠️ Warning: File bukan CSV/TXT/TSV, mencoba memuat anyway...")

        # Jika encoding dispesifikasikan, gunakan langsung
        if encoding:
            try:
                df = pd.read_csv(filepath, sep=sep, encoding=encoding)
                print(f"✅ Dataset berhasil dimuat dengan encoding: {encoding}")
                return self._post_process_dataframe(df)
            except Exception as e:
                print(f"❌ Error membaca file dengan encoding {encoding}: {str(e)}")
                return None

        # Coba berbagai encoding
        for enc in self.supported_encodings:
            try:
                df = pd.read_csv(filepath, sep=sep, encoding=enc)
                print(f"✅ Dataset berhasil dimuat dengan encoding: {enc}")
                return self._post_process_dataframe(df)
            except UnicodeDecodeError:
                continue
            except Exception as e:
                print(f"⚠️ Warning: Gagal dengan encoding {enc} - {str(e)}")
                continue

        print(f"❌ Error: Tidak dapat membaca file dengan encoding manapun")
        return None

    def _post_process_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Post-processing dataframe setelah dimuat.

        Method internal untuk membersihkan dan menstandardisasi
        nama kolom serta format data.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame yang baru dimuat

        Returns
        -------
        pd.DataFrame
            DataFrame yang sudah diproses
        """
        # Hapus kolom 'Unnamed' yang mungkin muncul
        unnamed_cols = [col for col in df.columns if 'Unnamed' in str(col)]
        if unnamed_cols:
            df = df.drop(columns=unnamed_cols)
            print(f"   🧹 Menghapus {len(unnamed_cols)} kolom 'Unnamed'")

        # Deteksi kolom teks dan label
        self._detect_columns(df)

        # Tampilkan info singkat
        print(f"   📊 Shape: {df.shape[0]} baris x {df.shape[1]} kolom")
        print(f"   📝 Kolom: {list(df.columns)}")

        return df

    def _detect_columns(self, df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
        """
        Mendeteksi kolom teks dan label secara otomatis.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame untuk dideteksi kolomnya

        Returns
        -------
        Tuple[Optional[str], Optional[str]]
            Tuple berisi (nama_kolom_teks, nama_kolom_label)
        """
        columns = df.columns.tolist()

        # Deteksi kolom teks
        self.detected_text_column = None
        for variant in self.text_column_variants:
            if variant in columns:
                self.detected_text_column = variant
                break

        # Deteksi kolom label
        self.detected_label_column = None
        for variant in self.label_column_variants:
            if variant in columns:
                self.detected_label_column = variant
                break

        if self.detected_text_column:
            print(f"   🔍 Kolom teks terdeteksi: '{self.detected_text_column}'")
        if self.detected_label_column:
            print(f"   🏷️ Kolom label terdeteksi: '{self.detected_label_column}'")

        return self.detected_text_column, self.detected_label_column

    def validate_dataset(
        self,
        df: pd.DataFrame,
        text_column: Optional[str] = None,
        label_column: Optional[str] = None,
        min_samples: int = 100
    ) -> Dict[str, Union[bool, str, List]]:
        """
        Memvalidasi dataset untuk memastikan siap diproses.

        Method ini memeriksa berbagai aspek dataset termasuk:
        - Keberadaan kolom teks dan label
        - Missing values
        - Jumlah sampel minimum
        - Distribusi label

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame yang akan divalidasi
        text_column : str, optional
            Nama kolom teks. Jika None, gunakan yang terdeteksi
        label_column : str, optional
            Nama kolom label. Jika None, gunakan yang terdeteksi
        min_samples : int, optional
            Jumlah minimum sampel yang diharapkan (default: 100)

        Returns
        -------
        Dict[str, Union[bool, str, List]]
            Dictionary berisi hasil validasi:
            - is_valid: bool - apakah dataset valid
            - errors: List[str] - daftar error
            - warnings: List[str] - daftar warning
            - text_column: str - nama kolom teks
            - label_column: str - nama kolom label

        Examples
        --------
        >>> loader = DataLoader()
        >>> df = loader.load_dataset("data/raw/dataset.csv")
        >>> validation = loader.validate_dataset(df)
        >>> if validation['is_valid']:
        ...     print("Dataset valid!")
        """
        print(f"\n🔍 Memvalidasi dataset...")

        result = {
            'is_valid': True,
            'errors': [],
            'warnings': [],
            'text_column': None,
            'label_column': None
        }

        # Gunakan kolom yang dispesifikasikan atau yang terdeteksi
        text_col = text_column or self.detected_text_column
        label_col = label_column or self.detected_label_column

        # Validasi 1: Cek apakah DataFrame kosong
        if df is None or df.empty:
            result['errors'].append("Dataset kosong atau None")
            result['is_valid'] = False
            print("   ❌ Dataset kosong!")
            return result

        # Validasi 2: Cek kolom teks
        if text_col is None:
            result['errors'].append("Kolom teks tidak ditemukan")
            result['is_valid'] = False
            print(f"   ❌ Kolom teks tidak ditemukan. Kolom tersedia: {list(df.columns)}")
        else:
            result['text_column'] = text_col
            print(f"   ✅ Kolom teks: '{text_col}'")

        # Validasi 3: Cek kolom label
        if label_col is None:
            result['errors'].append("Kolom label tidak ditemukan")
            result['is_valid'] = False
            print(f"   ❌ Kolom label tidak ditemukan. Kolom tersedia: {list(df.columns)}")
        else:
            result['label_column'] = label_col
            print(f"   ✅ Kolom label: '{label_col}'")

        # Jika kolom tidak ditemukan, return early
        if not result['is_valid']:
            return result

        # Validasi 4: Cek jumlah sampel
        n_samples = len(df)
        if n_samples < min_samples:
            result['warnings'].append(f"Jumlah sampel ({n_samples}) kurang dari minimum ({min_samples})")
            print(f"   ⚠️ Warning: Hanya {n_samples} sampel (minimum: {min_samples})")
        else:
            print(f"   ✅ Jumlah sampel: {n_samples}")

        # Validasi 5: Cek missing values di kolom teks
        text_missing = df[text_col].isna().sum()
        if text_missing > 0:
            pct_missing = (text_missing / n_samples) * 100
            result['warnings'].append(f"Kolom teks memiliki {text_missing} ({pct_missing:.1f}%) missing values")
            print(f"   ⚠️ Warning: {text_missing} ({pct_missing:.1f}%) missing values di kolom teks")
        else:
            print(f"   ✅ Tidak ada missing values di kolom teks")

        # Validasi 6: Cek missing values di kolom label
        label_missing = df[label_col].isna().sum()
        if label_missing > 0:
            pct_missing = (label_missing / n_samples) * 100
            result['warnings'].append(f"Kolom label memiliki {label_missing} ({pct_missing:.1f}%) missing values")
            print(f"   ⚠️ Warning: {label_missing} ({pct_missing:.1f}%) missing values di kolom label")
        else:
            print(f"   ✅ Tidak ada missing values di kolom label")

        # Validasi 7: Cek distribusi label
        label_counts = df[label_col].value_counts()
        n_classes = len(label_counts)
        print(f"   📊 Jumlah kelas: {n_classes}")
        print(f"   📊 Distribusi label:")
        for label, count in label_counts.items():
            pct = (count / n_samples) * 100
            print(f"      - {label}: {count} ({pct:.1f}%)")

        # Warning jika distribusi sangat tidak seimbang
        min_class_pct = (label_counts.min() / n_samples) * 100
        if min_class_pct < 10:
            result['warnings'].append(f"Distribusi label tidak seimbang (kelas terkecil: {min_class_pct:.1f}%)")
            print(f"   ⚠️ Warning: Distribusi label tidak seimbang")

        # Summary
        if result['is_valid']:
            if result['warnings']:
                print(f"\n   ✅ Dataset VALID dengan {len(result['warnings'])} warning(s)")
            else:
                print(f"\n   ✅ Dataset VALID dan siap diproses!")
        else:
            print(f"\n   ❌ Dataset TIDAK VALID dengan {len(result['errors'])} error(s)")

        return result

    def get_dataset_info(
        self,
        df: pd.DataFrame,
        text_column: Optional[str] = None,
        label_column: Optional[str] = None
    ) -> Dict:
        """
        Menampilkan informasi statistik lengkap tentang dataset.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame yang akan dianalisis
        text_column : str, optional
            Nama kolom teks
        label_column : str, optional
            Nama kolom label

        Returns
        -------
        Dict
            Dictionary berisi informasi dataset:
            - n_samples: jumlah sampel
            - n_features: jumlah kolom
            - columns: daftar nama kolom
            - text_stats: statistik kolom teks
            - label_distribution: distribusi label
            - memory_usage: penggunaan memori

        Examples
        --------
        >>> loader = DataLoader()
        >>> df = loader.load_dataset("data/raw/dataset.csv")
        >>> info = loader.get_dataset_info(df)
        >>> print(f"Total sampel: {info['n_samples']}")
        """
        print(f"\n📊 INFORMASI DATASET")
        print("=" * 50)

        # Gunakan kolom yang dispesifikasikan atau yang terdeteksi
        text_col = text_column or self.detected_text_column
        label_col = label_column or self.detected_label_column

        info = {
            'n_samples': len(df),
            'n_features': len(df.columns),
            'columns': list(df.columns),
            'dtypes': df.dtypes.to_dict(),
            'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024 / 1024,
            'missing_values': df.isna().sum().to_dict()
        }

        print(f"\n📈 Statistik Umum:")
        print(f"   - Jumlah sampel: {info['n_samples']:,}")
        print(f"   - Jumlah kolom: {info['n_features']}")
        print(f"   - Penggunaan memori: {info['memory_usage_mb']:.2f} MB")

        # Statistik kolom teks
        if text_col and text_col in df.columns:
            # Hitung statistik teks
            text_lengths = df[text_col].astype(str).str.len()
            word_counts = df[text_col].astype(str).str.split().str.len()

            info['text_stats'] = {
                'column_name': text_col,
                'avg_char_length': text_lengths.mean(),
                'min_char_length': text_lengths.min(),
                'max_char_length': text_lengths.max(),
                'avg_word_count': word_counts.mean(),
                'min_word_count': word_counts.min(),
                'max_word_count': word_counts.max()
            }

            print(f"\n📝 Statistik Teks (kolom: '{text_col}'):")
            print(f"   - Rata-rata panjang karakter: {info['text_stats']['avg_char_length']:.1f}")
            print(f"   - Panjang karakter (min/max): {info['text_stats']['min_char_length']}/{info['text_stats']['max_char_length']}")
            print(f"   - Rata-rata jumlah kata: {info['text_stats']['avg_word_count']:.1f}")
            print(f"   - Jumlah kata (min/max): {info['text_stats']['min_word_count']}/{info['text_stats']['max_word_count']}")

        # Statistik label
        if label_col and label_col in df.columns:
            label_counts = df[label_col].value_counts()
            info['label_distribution'] = label_counts.to_dict()
            info['n_classes'] = len(label_counts)

            print(f"\n🏷️ Distribusi Label (kolom: '{label_col}'):")
            print(f"   - Jumlah kelas: {info['n_classes']}")
            for label, count in label_counts.items():
                pct = (count / len(df)) * 100
                bar = "█" * int(pct / 5)  # Simple bar chart
                print(f"   - {label}: {count:,} ({pct:.1f}%) {bar}")

        print("\n" + "=" * 50)

        return info

    def split_data(
        self,
        df: pd.DataFrame,
        text_column: Optional[str] = None,
        label_column: Optional[str] = None,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = True
    ) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
        """
        Membagi dataset menjadi training dan testing set.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame yang akan dibagi
        text_column : str, optional
            Nama kolom teks
        label_column : str, optional
            Nama kolom label
        test_size : float, optional
            Proporsi data untuk testing (default: 0.2 = 20%)
        random_state : int, optional
            Random seed untuk reproducibility (default: 42)
        stratify : bool, optional
            Apakah menggunakan stratified split (default: True)

        Returns
        -------
        Tuple[pd.Series, pd.Series, pd.Series, pd.Series]
            (X_train, X_test, y_train, y_test)

        Examples
        --------
        >>> loader = DataLoader()
        >>> df = loader.load_dataset("data/raw/dataset.csv")
        >>> X_train, X_test, y_train, y_test = loader.split_data(df, test_size=0.2)
        >>> print(f"Training: {len(X_train)}, Testing: {len(X_test)}")
        """
        print(f"\n✂️ Membagi dataset (test_size={test_size}, stratify={stratify})...")

        # Gunakan kolom yang dispesifikasikan atau yang terdeteksi
        text_col = text_column or self.detected_text_column
        label_col = label_column or self.detected_label_column

        if text_col is None or label_col is None:
            print("❌ Error: Kolom teks atau label tidak ditemukan!")
            print(f"   text_column: {text_col}, label_column: {label_col}")
            return None, None, None, None

        # Ambil data
        X = df[text_col]
        y = df[label_col]

        # Hapus baris dengan missing values
        valid_mask = X.notna() & y.notna()
        X = X[valid_mask]
        y = y[valid_mask]

        if len(X) < len(df):
            removed = len(df) - len(X)
            print(f"   ⚠️ Menghapus {removed} baris dengan missing values")

        # Split data
        try:
            stratify_param = y if stratify else None
            X_train, X_test, y_train, y_test = train_test_split(
                X, y,
                test_size=test_size,
                random_state=random_state,
                stratify=stratify_param
            )

            print(f"   ✅ Data berhasil dibagi!")
            print(f"   📊 Training set: {len(X_train):,} sampel ({(1-test_size)*100:.0f}%)")
            print(f"   📊 Testing set: {len(X_test):,} sampel ({test_size*100:.0f}%)")

            # Tampilkan distribusi label di training dan testing
            print(f"\n   📈 Distribusi label di Training set:")
            for label, count in y_train.value_counts().items():
                pct = (count / len(y_train)) * 100
                print(f"      - {label}: {count:,} ({pct:.1f}%)")

            print(f"\n   📈 Distribusi label di Testing set:")
            for label, count in y_test.value_counts().items():
                pct = (count / len(y_test)) * 100
                print(f"      - {label}: {count:,} ({pct:.1f}%)")

            return X_train, X_test, y_train, y_test

        except ValueError as e:
            print(f"❌ Error saat split data: {str(e)}")
            if "least populated class" in str(e):
                print("   💡 Tip: Coba set stratify=False atau tingkatkan jumlah sampel")
            return None, None, None, None

    def clean_dataset(
        self,
        df: pd.DataFrame,
        text_column: Optional[str] = None,
        label_column: Optional[str] = None,
        drop_duplicates: bool = True,
        drop_missing: bool = True
    ) -> pd.DataFrame:
        """
        Membersihkan dataset dari duplikat dan missing values.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame yang akan dibersihkan
        text_column : str, optional
            Nama kolom teks
        label_column : str, optional
            Nama kolom label
        drop_duplicates : bool, optional
            Hapus baris duplikat (default: True)
        drop_missing : bool, optional
            Hapus baris dengan missing values (default: True)

        Returns
        -------
        pd.DataFrame
            DataFrame yang sudah dibersihkan
        """
        print(f"\n🧹 Membersihkan dataset...")

        # Gunakan kolom yang dispesifikasikan atau yang terdeteksi
        text_col = text_column or self.detected_text_column
        label_col = label_column or self.detected_label_column

        original_len = len(df)
        df_clean = df.copy()

        # Hapus missing values
        if drop_missing and text_col and label_col:
            df_clean = df_clean.dropna(subset=[text_col, label_col])
            dropped_missing = original_len - len(df_clean)
            if dropped_missing > 0:
                print(f"   🗑️ Menghapus {dropped_missing} baris dengan missing values")

        # Hapus duplikat
        if drop_duplicates and text_col:
            before_dedup = len(df_clean)
            df_clean = df_clean.drop_duplicates(subset=[text_col], keep='first')
            dropped_dups = before_dedup - len(df_clean)
            if dropped_dups > 0:
                print(f"   🗑️ Menghapus {dropped_dups} baris duplikat")

        final_len = len(df_clean)
        total_removed = original_len - final_len

        print(f"   ✅ Selesai! {original_len:,} -> {final_len:,} baris ({total_removed} dihapus)")

        return df_clean.reset_index(drop=True)

    def standardize_columns(
        self,
        df: pd.DataFrame,
        text_column: Optional[str] = None,
        label_column: Optional[str] = None
    ) -> pd.DataFrame:
        """
        Menstandardisasi nama kolom ke format standar ('text', 'label').

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame yang akan distandardisasi
        text_column : str, optional
            Nama kolom teks saat ini
        label_column : str, optional
            Nama kolom label saat ini

        Returns
        -------
        pd.DataFrame
            DataFrame dengan nama kolom standar
        """
        print(f"\n🔧 Menstandardisasi nama kolom...")

        # Gunakan kolom yang dispesifikasikan atau yang terdeteksi
        text_col = text_column or self.detected_text_column
        label_col = label_column or self.detected_label_column

        df_std = df.copy()

        # Rename kolom teks
        if text_col and text_col != 'text' and text_col in df_std.columns:
            df_std = df_std.rename(columns={text_col: 'text'})
            print(f"   📝 Renamed '{text_col}' -> 'text'")
            self.detected_text_column = 'text'

        # Rename kolom label
        if label_col and label_col != 'label' and label_col in df_std.columns:
            df_std = df_std.rename(columns={label_col: 'label'})
            print(f"   🏷️ Renamed '{label_col}' -> 'label'")
            self.detected_label_column = 'label'

        print(f"   ✅ Kolom setelah standardisasi: {list(df_std.columns)}")

        return df_std


# =============================================================================
# TESTING
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Testing DataLoader Module")
    print("=" * 60)

    # Inisialisasi loader
    loader = DataLoader()

    # Test dengan sample data
    print("\n📝 Membuat sample dataset untuk testing...")

    sample_data = {
        'text': [
            "Produk ini sangat bagus dan berkualitas",
            "Pelayanan buruk, tidak recommended",
            "Biasa saja, standar lah",
            "Suka banget sama produknya!",
            "Mengecewakan, tidak sesuai ekspektasi",
            "Oke lah untuk harga segitu",
            "Best product ever! Recommended!",
            "Jelek banget, nyesel beli",
            "Lumayan bagus untuk pemula",
            "Tidak worth it, mahal tapi jelek"
        ],
        'label': [
            'positif', 'negatif', 'netral', 'positif', 'negatif',
            'netral', 'positif', 'negatif', 'positif', 'negatif'
        ]
    }

    df_sample = pd.DataFrame(sample_data)
    print(f"   ✅ Sample dataset dibuat: {df_sample.shape}")

    # Test deteksi kolom
    print("\n" + "-" * 60)
    loader._detect_columns(df_sample)

    # Test validasi
    print("\n" + "-" * 60)
    validation = loader.validate_dataset(df_sample)

    # Test info
    print("\n" + "-" * 60)
    info = loader.get_dataset_info(df_sample)

    # Test split
    print("\n" + "-" * 60)
    X_train, X_test, y_train, y_test = loader.split_data(df_sample, test_size=0.3)

    if X_train is not None:
        print(f"\n   📊 Hasil split:")
        print(f"   X_train: {len(X_train)} sampel")
        print(f"   X_test: {len(X_test)} sampel")

    # Test dengan file yang tidak ada
    print("\n" + "-" * 60)
    print("\n🧪 Testing dengan file yang tidak ada...")
    df_none = loader.load_dataset("file_tidak_ada.csv")
    print(f"   Result: {df_none}")

    print("\n" + "=" * 60)
    print("✅ Testing DataLoader selesai!")
    print("=" * 60)

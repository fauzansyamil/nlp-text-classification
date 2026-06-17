# =============================================================================
# Feature Extraction Module - NLP Text Classification
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Module untuk ekstraksi fitur dari teks.

Module ini menyediakan class FeatureExtractor yang mengimplementasikan:
- Bag of Words (BoW)
- TF-IDF (Term Frequency - Inverse Document Frequency)

Author: NLP UAS Project
"""

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import spmatrix

from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


class FeatureExtractor:
    """
    Class untuk ekstraksi fitur dari teks menggunakan BoW dan TF-IDF.

    Class ini menyediakan berbagai method untuk mengekstrak fitur
    numerik dari teks yang dapat digunakan untuk machine learning.

    Attributes
    ----------
    bow_vectorizer : CountVectorizer
        Vectorizer untuk Bag of Words
    tfidf_vectorizer : TfidfVectorizer
        Vectorizer untuk TF-IDF
    current_method : str
        Method yang sedang aktif ('bow' atau 'tfidf')
    is_fitted : bool
        Status apakah vectorizer sudah di-fit

    Examples
    --------
    >>> extractor = FeatureExtractor()
    >>> texts = ['saya suka makan', 'dia suka tidur', 'kami suka bermain']
    >>> X_tfidf = extractor.fit_transform(texts, method='tfidf')
    >>> print(X_tfidf.shape)
    (3, 6)
    """

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: Tuple[int, int] = (1, 1),
        min_df: int = 2,
        max_df: float = 0.95
    ):
        """
        Inisialisasi FeatureExtractor dengan konfigurasi default.

        Parameters
        ----------
        max_features : int, optional
            Jumlah maksimum fitur/vocabulary (default: 5000)
        ngram_range : Tuple[int, int], optional
            Range n-gram (default: (1, 1) untuk unigram)
        min_df : int, optional
            Minimum document frequency (default: 2)
        max_df : float, optional
            Maximum document frequency (default: 0.95)
        """
        print("🔧 Menginisialisasi FeatureExtractor...")

        self.max_features = max_features
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_df = max_df

        # Inisialisasi vectorizers
        self.bow_vectorizer = CountVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df
        )

        self.tfidf_vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=ngram_range,
            min_df=min_df,
            max_df=max_df
        )

        # Status
        self.current_method = None
        self.is_fitted = False
        self.bow_fitted = False
        self.tfidf_fitted = False

        print(f"   📊 Max features: {max_features}")
        print(f"   📊 N-gram range: {ngram_range}")
        print(f"   📊 Min DF: {min_df}, Max DF: {max_df}")
        print("   ✅ FeatureExtractor siap digunakan!")

    def extract_bow(
        self,
        texts: Union[List[str], pd.Series],
        fit: bool = True
    ) -> spmatrix:
        """
        Mengekstrak fitur Bag of Words dari teks.

        Bag of Words merepresentasikan teks sebagai vektor
        frekuensi kemunculan kata dalam dokumen.

        Parameters
        ----------
        texts : Union[List[str], pd.Series]
            Kumpulan teks yang akan diekstrak fiturnya
        fit : bool, optional
            Jika True, fit vectorizer terlebih dahulu (default: True)

        Returns
        -------
        spmatrix
            Sparse matrix berisi fitur BoW

        Examples
        --------
        >>> extractor = FeatureExtractor()
        >>> texts = ['saya suka makan', 'dia suka tidur']
        >>> X_bow = extractor.extract_bow(texts)
        >>> print(X_bow.shape)
        (2, 5)
        """
        print(f"\n📊 Mengekstrak fitur Bag of Words...")

        # Konversi ke list jika pandas Series
        if isinstance(texts, pd.Series):
            texts = texts.tolist()

        # Handle empty strings
        texts = [str(t) if t else '' for t in texts]

        try:
            if fit:
                X = self.bow_vectorizer.fit_transform(texts)
                self.bow_fitted = True
                print(f"   ✅ Vectorizer di-fit dengan {len(texts):,} dokumen")
            else:
                if not self.bow_fitted:
                    raise ValueError("Vectorizer belum di-fit! Set fit=True atau load vectorizer yang sudah di-fit.")
                X = self.bow_vectorizer.transform(texts)
                print(f"   ✅ Transform {len(texts):,} dokumen")

            print(f"   📊 Shape: {X.shape}")
            print(f"   📊 Vocabulary size: {len(self.bow_vectorizer.vocabulary_):,}")
            print(f"   📊 Sparsity: {(1 - X.nnz / (X.shape[0] * X.shape[1])) * 100:.2f}%")

            self.current_method = 'bow'
            self.is_fitted = True

            return X

        except Exception as e:
            print(f"❌ Error saat ekstraksi BoW: {str(e)}")
            return None

    def extract_tfidf(
        self,
        texts: Union[List[str], pd.Series],
        fit: bool = True
    ) -> spmatrix:
        """
        Mengekstrak fitur TF-IDF dari teks.

        TF-IDF (Term Frequency - Inverse Document Frequency) memberikan
        bobot pada kata berdasarkan frekuensi di dokumen dan corpus.

        Parameters
        ----------
        texts : Union[List[str], pd.Series]
            Kumpulan teks yang akan diekstrak fiturnya
        fit : bool, optional
            Jika True, fit vectorizer terlebih dahulu (default: True)

        Returns
        -------
        spmatrix
            Sparse matrix berisi fitur TF-IDF

        Examples
        --------
        >>> extractor = FeatureExtractor()
        >>> texts = ['saya suka makan', 'dia suka tidur']
        >>> X_tfidf = extractor.extract_tfidf(texts)
        >>> print(X_tfidf.shape)
        (2, 5)
        """
        print(f"\n📊 Mengekstrak fitur TF-IDF...")

        # Konversi ke list jika pandas Series
        if isinstance(texts, pd.Series):
            texts = texts.tolist()

        # Handle empty strings
        texts = [str(t) if t else '' for t in texts]

        try:
            if fit:
                X = self.tfidf_vectorizer.fit_transform(texts)
                self.tfidf_fitted = True
                print(f"   ✅ Vectorizer di-fit dengan {len(texts):,} dokumen")
            else:
                if not self.tfidf_fitted:
                    raise ValueError("Vectorizer belum di-fit! Set fit=True atau load vectorizer yang sudah di-fit.")
                X = self.tfidf_vectorizer.transform(texts)
                print(f"   ✅ Transform {len(texts):,} dokumen")

            print(f"   📊 Shape: {X.shape}")
            print(f"   📊 Vocabulary size: {len(self.tfidf_vectorizer.vocabulary_):,}")
            print(f"   📊 Sparsity: {(1 - X.nnz / (X.shape[0] * X.shape[1])) * 100:.2f}%")

            self.current_method = 'tfidf'
            self.is_fitted = True

            return X

        except Exception as e:
            print(f"❌ Error saat ekstraksi TF-IDF: {str(e)}")
            return None

    def fit_transform(
        self,
        texts: Union[List[str], pd.Series],
        method: str = 'tfidf'
    ) -> spmatrix:
        """
        Fit vectorizer dan transform teks dalam satu langkah.

        Parameters
        ----------
        texts : Union[List[str], pd.Series]
            Kumpulan teks untuk fit dan transform
        method : str, optional
            Method ekstraksi ('bow' atau 'tfidf', default: 'tfidf')

        Returns
        -------
        spmatrix
            Sparse matrix berisi fitur

        Examples
        --------
        >>> extractor = FeatureExtractor()
        >>> texts = ['saya suka makan', 'dia suka tidur']
        >>> X = extractor.fit_transform(texts, method='tfidf')
        """
        method = method.lower()

        if method == 'bow':
            return self.extract_bow(texts, fit=True)
        elif method == 'tfidf':
            return self.extract_tfidf(texts, fit=True)
        else:
            print(f"❌ Error: Method '{method}' tidak dikenal. Gunakan 'bow' atau 'tfidf'.")
            return None

    def transform(
        self,
        texts: Union[List[str], pd.Series],
        method: Optional[str] = None
    ) -> spmatrix:
        """
        Transform teks menggunakan vectorizer yang sudah di-fit.

        Parameters
        ----------
        texts : Union[List[str], pd.Series]
            Kumpulan teks untuk di-transform
        method : str, optional
            Method ekstraksi ('bow' atau 'tfidf'). Jika None, gunakan method terakhir

        Returns
        -------
        spmatrix
            Sparse matrix berisi fitur
        """
        # Gunakan method terakhir jika tidak dispesifikasikan
        method = method or self.current_method

        if method is None:
            print("❌ Error: Tidak ada method yang dipilih. Gunakan fit_transform() terlebih dahulu.")
            return None

        method = method.lower()

        if method == 'bow':
            return self.extract_bow(texts, fit=False)
        elif method == 'tfidf':
            return self.extract_tfidf(texts, fit=False)
        else:
            print(f"❌ Error: Method '{method}' tidak dikenal.")
            return None

    def get_feature_names(self, method: Optional[str] = None) -> List[str]:
        """
        Mendapatkan daftar nama fitur (vocabulary).

        Parameters
        ----------
        method : str, optional
            Method ekstraksi ('bow' atau 'tfidf'). Jika None, gunakan method terakhir

        Returns
        -------
        List[str]
            Daftar nama fitur
        """
        method = method or self.current_method

        if method == 'bow' and self.bow_fitted:
            return self.bow_vectorizer.get_feature_names_out().tolist()
        elif method == 'tfidf' and self.tfidf_fitted:
            return self.tfidf_vectorizer.get_feature_names_out().tolist()
        else:
            print("❌ Error: Vectorizer belum di-fit.")
            return []

    def get_top_features(
        self,
        n: int = 20,
        method: Optional[str] = None
    ) -> List[Tuple[str, float]]:
        """
        Mendapatkan top N fitur berdasarkan frekuensi atau IDF score.

        Parameters
        ----------
        n : int, optional
            Jumlah fitur yang akan ditampilkan (default: 20)
        method : str, optional
            Method ekstraksi ('bow' atau 'tfidf')

        Returns
        -------
        List[Tuple[str, float]]
            List tuple (nama_fitur, score)
        """
        method = method or self.current_method

        print(f"\n📊 Top {n} Fitur ({method.upper()}):")
        print("-" * 40)

        if method == 'tfidf' and self.tfidf_fitted:
            feature_names = self.tfidf_vectorizer.get_feature_names_out()
            idf_scores = self.tfidf_vectorizer.idf_

            # Sort by IDF score (lower = more common)
            sorted_indices = np.argsort(idf_scores)
            top_features = [(feature_names[i], idf_scores[i]) for i in sorted_indices[:n]]

            for i, (name, score) in enumerate(top_features, 1):
                print(f"   {i:2d}. {name:20s} (IDF: {score:.4f})")

            return top_features

        elif method == 'bow' and self.bow_fitted:
            feature_names = self.bow_vectorizer.get_feature_names_out()
            # Untuk BoW, kita tidak punya IDF, jadi return berdasarkan urutan alphabet
            top_features = [(name, 0) for name in feature_names[:n]]

            for i, (name, _) in enumerate(top_features, 1):
                print(f"   {i:2d}. {name}")

            return top_features

        else:
            print("❌ Error: Vectorizer belum di-fit.")
            return []

    def compare_methods(
        self,
        texts: Union[List[str], pd.Series]
    ) -> Dict[str, Dict]:
        """
        Membandingkan hasil ekstraksi BoW vs TF-IDF.

        Parameters
        ----------
        texts : Union[List[str], pd.Series]
            Kumpulan teks untuk diekstrak

        Returns
        -------
        Dict[str, Dict]
            Dictionary berisi perbandingan hasil
        """
        print("\n" + "=" * 60)
        print("📊 PERBANDINGAN BOW vs TF-IDF")
        print("=" * 60)

        results = {}

        # Ekstrak BoW
        X_bow = self.extract_bow(texts, fit=True)
        results['bow'] = {
            'shape': X_bow.shape,
            'vocabulary_size': len(self.bow_vectorizer.vocabulary_),
            'sparsity': (1 - X_bow.nnz / (X_bow.shape[0] * X_bow.shape[1])) * 100,
            'non_zero_elements': X_bow.nnz
        }

        # Ekstrak TF-IDF
        X_tfidf = self.extract_tfidf(texts, fit=True)
        results['tfidf'] = {
            'shape': X_tfidf.shape,
            'vocabulary_size': len(self.tfidf_vectorizer.vocabulary_),
            'sparsity': (1 - X_tfidf.nnz / (X_tfidf.shape[0] * X_tfidf.shape[1])) * 100,
            'non_zero_elements': X_tfidf.nnz
        }

        # Tampilkan perbandingan
        print("\n" + "-" * 60)
        print(f"{'Metric':<25} {'BoW':<15} {'TF-IDF':<15}")
        print("-" * 60)
        print(f"{'Shape':<25} {str(results['bow']['shape']):<15} {str(results['tfidf']['shape']):<15}")
        print(f"{'Vocabulary Size':<25} {results['bow']['vocabulary_size']:<15,} {results['tfidf']['vocabulary_size']:<15,}")
        print(f"{'Sparsity':<25} {results['bow']['sparsity']:<14.2f}% {results['tfidf']['sparsity']:<14.2f}%")
        print(f"{'Non-zero Elements':<25} {results['bow']['non_zero_elements']:<15,} {results['tfidf']['non_zero_elements']:<15,}")
        print("-" * 60)

        return results

    def save_vectorizer(
        self,
        filepath: Union[str, Path],
        method: Optional[str] = None
    ) -> bool:
        """
        Menyimpan vectorizer ke file.

        Parameters
        ----------
        filepath : Union[str, Path]
            Path untuk menyimpan file
        method : str, optional
            Method vectorizer yang akan disimpan ('bow', 'tfidf', atau 'both')

        Returns
        -------
        bool
            True jika berhasil, False jika gagal
        """
        filepath = Path(filepath)
        method = method or 'both'

        print(f"\n💾 Menyimpan vectorizer ke: {filepath}")

        try:
            # Buat direktori jika belum ada
            filepath.parent.mkdir(parents=True, exist_ok=True)

            if method == 'both':
                data = {
                    'bow_vectorizer': self.bow_vectorizer if self.bow_fitted else None,
                    'tfidf_vectorizer': self.tfidf_vectorizer if self.tfidf_fitted else None,
                    'bow_fitted': self.bow_fitted,
                    'tfidf_fitted': self.tfidf_fitted,
                    'config': {
                        'max_features': self.max_features,
                        'ngram_range': self.ngram_range,
                        'min_df': self.min_df,
                        'max_df': self.max_df
                    }
                }
            elif method == 'bow':
                data = {
                    'bow_vectorizer': self.bow_vectorizer,
                    'bow_fitted': self.bow_fitted
                }
            elif method == 'tfidf':
                data = {
                    'tfidf_vectorizer': self.tfidf_vectorizer,
                    'tfidf_fitted': self.tfidf_fitted
                }
            else:
                print(f"❌ Error: Method '{method}' tidak dikenal.")
                return False

            joblib.dump(data, filepath)
            print(f"   ✅ Vectorizer berhasil disimpan!")
            return True

        except Exception as e:
            print(f"❌ Error saat menyimpan: {str(e)}")
            return False

    def load_vectorizer(self, filepath: Union[str, Path]) -> bool:
        """
        Memuat vectorizer dari file.

        Parameters
        ----------
        filepath : Union[str, Path]
            Path ke file vectorizer

        Returns
        -------
        bool
            True jika berhasil, False jika gagal
        """
        filepath = Path(filepath)

        print(f"\n📂 Memuat vectorizer dari: {filepath}")

        if not filepath.exists():
            print(f"❌ Error: File tidak ditemukan!")
            return False

        try:
            data = joblib.load(filepath)

            if 'bow_vectorizer' in data and data['bow_vectorizer'] is not None:
                self.bow_vectorizer = data['bow_vectorizer']
                self.bow_fitted = data.get('bow_fitted', True)
                print(f"   ✅ BoW vectorizer dimuat")

            if 'tfidf_vectorizer' in data and data['tfidf_vectorizer'] is not None:
                self.tfidf_vectorizer = data['tfidf_vectorizer']
                self.tfidf_fitted = data.get('tfidf_fitted', True)
                print(f"   ✅ TF-IDF vectorizer dimuat")

            if 'config' in data:
                config = data['config']
                self.max_features = config.get('max_features', self.max_features)
                self.ngram_range = config.get('ngram_range', self.ngram_range)
                self.min_df = config.get('min_df', self.min_df)
                self.max_df = config.get('max_df', self.max_df)

            self.is_fitted = self.bow_fitted or self.tfidf_fitted
            print(f"   ✅ Vectorizer berhasil dimuat!")
            return True

        except Exception as e:
            print(f"❌ Error saat memuat: {str(e)}")
            return False

    def get_vocabulary_stats(self, method: Optional[str] = None) -> Dict:
        """
        Mendapatkan statistik vocabulary.

        Parameters
        ----------
        method : str, optional
            Method vectorizer ('bow' atau 'tfidf')

        Returns
        -------
        Dict
            Dictionary berisi statistik vocabulary
        """
        method = method or self.current_method

        stats = {}

        if method == 'bow' and self.bow_fitted:
            vocab = self.bow_vectorizer.vocabulary_
            stats = {
                'method': 'bow',
                'vocabulary_size': len(vocab),
                'sample_words': list(vocab.keys())[:10]
            }
        elif method == 'tfidf' and self.tfidf_fitted:
            vocab = self.tfidf_vectorizer.vocabulary_
            stats = {
                'method': 'tfidf',
                'vocabulary_size': len(vocab),
                'sample_words': list(vocab.keys())[:10],
                'idf_range': (self.tfidf_vectorizer.idf_.min(), self.tfidf_vectorizer.idf_.max())
            }
        else:
            print("❌ Error: Vectorizer belum di-fit.")
            return {}

        print(f"\n📊 Statistik Vocabulary ({stats['method'].upper()}):")
        print(f"   - Ukuran: {stats['vocabulary_size']:,} kata")
        print(f"   - Sampel: {stats['sample_words']}")
        if 'idf_range' in stats:
            print(f"   - IDF Range: {stats['idf_range'][0]:.4f} - {stats['idf_range'][1]:.4f}")

        return stats


# =============================================================================
# TESTING
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Testing FeatureExtractor Module")
    print("=" * 60)

    # Sample texts untuk testing
    sample_texts = [
        "saya suka makan nasi goreng",
        "dia suka tidur siang",
        "kami suka bermain bola",
        "mereka suka menonton film",
        "kamu suka membaca buku",
        "saya tidak suka makan sayur",
        "dia sangat suka tidur",
        "kami bermain bola setiap hari",
        "mereka menonton film horror",
        "kamu membaca buku sejarah"
    ]

    # Inisialisasi extractor
    extractor = FeatureExtractor(max_features=100, min_df=1)

    # Test BoW
    print("\n" + "-" * 60)
    print("📝 Test Bag of Words (BoW)")
    print("-" * 60)

    X_bow = extractor.extract_bow(sample_texts)
    if X_bow is not None:
        print(f"\n   Matrix shape: {X_bow.shape}")
        print(f"   Feature names: {extractor.get_feature_names('bow')[:10]}")

    # Test TF-IDF
    print("\n" + "-" * 60)
    print("📝 Test TF-IDF")
    print("-" * 60)

    X_tfidf = extractor.extract_tfidf(sample_texts)
    if X_tfidf is not None:
        print(f"\n   Matrix shape: {X_tfidf.shape}")
        print(f"   Feature names: {extractor.get_feature_names('tfidf')[:10]}")

    # Test top features
    print("\n" + "-" * 60)
    extractor.get_top_features(10, method='tfidf')

    # Test perbandingan
    print("\n" + "-" * 60)
    comparison = extractor.compare_methods(sample_texts)

    # Test save/load
    print("\n" + "-" * 60)
    print("📝 Test Save/Load Vectorizer")
    print("-" * 60)

    test_path = Path("models/test_vectorizer.pkl")
    extractor.save_vectorizer(test_path)

    # Load ke extractor baru
    extractor2 = FeatureExtractor()
    extractor2.load_vectorizer(test_path)

    # Test transform dengan extractor yang di-load
    X_test = extractor2.transform(["saya suka makan"], method='tfidf')
    if X_test is not None:
        print(f"   ✅ Transform dengan loaded vectorizer berhasil: {X_test.shape}")

    # Cleanup test file
    if test_path.exists():
        os.remove(test_path)
        print(f"   🗑️ Test file dihapus")

    print("\n" + "=" * 60)
    print("✅ Testing FeatureExtractor selesai!")
    print("=" * 60)

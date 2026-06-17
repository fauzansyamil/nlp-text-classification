# =============================================================================
# Preprocessing Module - NLP Text Classification
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Module untuk preprocessing teks bahasa Indonesia.

Module ini menyediakan class TextPreprocessor yang melakukan:
- Case folding (lowercase)
- Cleaning (hapus URL, mention, hashtag, angka, emoji, dll)
- Tokenisasi
- Stopword removal (bahasa Indonesia)
- Stemming (menggunakan Sastrawi)

Author: NLP UAS Project
"""

import re
import string
from typing import List, Optional, Union, Dict
from pathlib import Path

import pandas as pd
import numpy as np
from tqdm import tqdm

# NLTK imports
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# Sastrawi untuk stemming bahasa Indonesia
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory


class TextPreprocessor:
    """
    Class untuk preprocessing teks bahasa Indonesia.

    Class ini menyediakan pipeline preprocessing lengkap untuk
    teks bahasa Indonesia, termasuk case folding, cleaning,
    tokenisasi, stopword removal, dan stemming.

    Attributes
    ----------
    stemmer : Sastrawi Stemmer
        Stemmer untuk bahasa Indonesia
    stop_words : set
        Set stopwords bahasa Indonesia
    custom_stopwords : set
        Set custom stopwords tambahan

    Examples
    --------
    >>> preprocessor = TextPreprocessor()
    >>> text = "Saya sangat SUKA dengan produk ini! @seller #recommended"
    >>> cleaned = preprocessor.preprocess(text)
    >>> print(cleaned)
    'suka produk'
    """

    def __init__(self, use_stemming: bool = True, custom_stopwords: Optional[List[str]] = None):
        """
        Inisialisasi TextPreprocessor.

        Parameters
        ----------
        use_stemming : bool, optional
            Apakah menggunakan stemming (default: True)
        custom_stopwords : List[str], optional
            Daftar custom stopwords tambahan
        """
        print("🔧 Menginisialisasi TextPreprocessor...")

        # Download NLTK data jika belum ada
        self._download_nltk_data()

        # Inisialisasi stemmer Sastrawi
        self.use_stemming = use_stemming
        if use_stemming:
            print("   📚 Memuat Sastrawi stemmer...")
            factory = StemmerFactory()
            # Sastrawi versi baru menggunakan create_stemmer() bukan createStemmer()
            self.stemmer = factory.create_stemmer()
        else:
            self.stemmer = None

        # Load stopwords Indonesia
        print("   📚 Memuat stopwords Indonesia...")
        try:
            self.stop_words = set(stopwords.words('indonesian'))
        except:
            print("   ⚠️ NLTK Indonesian stopwords tidak tersedia, menggunakan default")
            self.stop_words = self._get_default_stopwords()

        # Tambahkan custom stopwords
        self.custom_stopwords = set(custom_stopwords) if custom_stopwords else set()

        # Gabungkan semua stopwords
        self.all_stopwords = self.stop_words.union(self.custom_stopwords)

        # Tambahkan stopwords umum yang mungkin tidak ada di NLTK
        additional_stopwords = {
            'yg', 'dgn', 'utk', 'dr', 'krn', 'sdh', 'blm', 'jd', 'jg', 'sm',
            'tp', 'tdk', 'gak', 'ga', 'gk', 'nya', 'nih', 'sih', 'deh', 'dong',
            'aja', 'banget', 'bgt', 'emang', 'udah', 'udh', 'kalo', 'klo',
            'gimana', 'gmn', 'gitu', 'gt', 'kok', 'kan', 'loh', 'lah', 'mah',
            'rt', 'via', 'amp', 'yuk', 'ya', 'wkwk', 'wkwkwk', 'haha', 'hehe',
            'xixi', 'hmm', 'ugh', 'duh', 'ah', 'oh', 'eh', 'uh'
        }
        self.all_stopwords = self.all_stopwords.union(additional_stopwords)

        print(f"   ✅ Total stopwords: {len(self.all_stopwords)}")
        print("   ✅ TextPreprocessor siap digunakan!")

        # Statistik preprocessing
        self.stats = {
            'total_processed': 0,
            'total_tokens_before': 0,
            'total_tokens_after': 0,
            'stopwords_removed': 0
        }

    def _download_nltk_data(self):
        """Download NLTK data yang diperlukan."""
        nltk_packages = ['punkt', 'punkt_tab', 'stopwords']
        for package in nltk_packages:
            try:
                nltk.data.find(f'tokenizers/{package}' if 'punkt' in package else f'corpora/{package}')
            except LookupError:
                print(f"   📥 Downloading NLTK {package}...")
                nltk.download(package, quiet=True)

    def _get_default_stopwords(self) -> set:
        """
        Mendapatkan default stopwords jika NLTK tidak tersedia.

        Returns
        -------
        set
            Set default stopwords bahasa Indonesia
        """
        default = {
            'yang', 'dan', 'di', 'dari', 'ini', 'itu', 'dengan', 'untuk',
            'pada', 'adalah', 'ke', 'dalam', 'tidak', 'akan', 'juga',
            'atau', 'ada', 'mereka', 'sudah', 'saya', 'kami', 'kita',
            'bisa', 'lebih', 'seperti', 'karena', 'tetapi', 'hanya',
            'dapat', 'dia', 'saat', 'telah', 'oleh', 'tersebut', 'anda',
            'bukan', 'jika', 'harus', 'antara', 'secara', 'lain', 'sebuah',
            'bahwa', 'sama', 'menjadi', 'sedang', 'apa', 'serta', 'terhadap',
            'begitu', 'masih', 'hal', 'sehingga', 'pun', 'sangat', 'lagi',
            'kali', 'semua', 'tapi', 'maka', 'belum', 'banyak', 'namun'
        }
        return default

    def case_folding(self, text: str) -> str:
        """
        Mengubah semua teks menjadi huruf kecil (lowercase).

        Parameters
        ----------
        text : str
            Teks yang akan diubah

        Returns
        -------
        str
            Teks dalam huruf kecil

        Examples
        --------
        >>> preprocessor = TextPreprocessor()
        >>> preprocessor.case_folding("HELLO World")
        'hello world'
        """
        if not isinstance(text, str):
            return ""
        return text.lower()

    def cleaning(self, text: str) -> str:
        """
        Membersihkan teks dari karakter yang tidak diinginkan.

        Proses cleaning meliputi:
        - Hapus URL (http://, https://, www.)
        - Hapus mention (@username)
        - Hapus hashtag (#hashtag)
        - Hapus angka
        - Hapus tanda baca
        - Hapus emoji dan karakter khusus
        - Hapus extra whitespace

        Parameters
        ----------
        text : str
            Teks yang akan dibersihkan

        Returns
        -------
        str
            Teks yang sudah dibersihkan

        Examples
        --------
        >>> preprocessor = TextPreprocessor()
        >>> text = "Cek link ini https://example.com @user #trending 123!"
        >>> preprocessor.cleaning(text)
        'cek link ini'
        """
        if not isinstance(text, str):
            return ""

        # Hapus URL
        text = re.sub(r'http\S+|www\.\S+', '', text)

        # Hapus mention (@username)
        text = re.sub(r'@\w+', '', text)

        # Hapus hashtag (#hashtag)
        text = re.sub(r'#\w+', '', text)

        # Hapus RT (retweet indicator)
        text = re.sub(r'\brt\b', '', text, flags=re.IGNORECASE)

        # Hapus emoji dan karakter unicode khusus
        # Pattern untuk emoji
        emoji_pattern = re.compile("["
            u"\U0001F600-\U0001F64F"  # emoticons
            u"\U0001F300-\U0001F5FF"  # symbols & pictographs
            u"\U0001F680-\U0001F6FF"  # transport & map symbols
            u"\U0001F1E0-\U0001F1FF"  # flags (iOS)
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            u"\U0001f926-\U0001f937"
            u"\U00010000-\U0010ffff"
            u"\u2640-\u2642"
            u"\u2600-\u2B55"
            u"\u200d"
            u"\u23cf"
            u"\u23e9"
            u"\u231a"
            u"\ufe0f"
            u"\u3030"
            "]+", flags=re.UNICODE)
        text = emoji_pattern.sub('', text)

        # Hapus angka
        text = re.sub(r'\d+', '', text)

        # Hapus tanda baca
        text = text.translate(str.maketrans('', '', string.punctuation))

        # Hapus karakter non-ASCII (kecuali spasi)
        text = re.sub(r'[^\x00-\x7F]+', ' ', text)

        # Hapus karakter khusus yang tersisa
        text = re.sub(r'[^a-zA-Z\s]', '', text)

        # Hapus extra whitespace
        text = re.sub(r'\s+', ' ', text)

        # Strip leading/trailing whitespace
        text = text.strip()

        return text

    def tokenize(self, text: str) -> List[str]:
        """
        Melakukan tokenisasi teks menjadi list kata.

        Parameters
        ----------
        text : str
            Teks yang akan ditokenisasi

        Returns
        -------
        List[str]
            List token/kata

        Examples
        --------
        >>> preprocessor = TextPreprocessor()
        >>> preprocessor.tokenize("saya suka makan")
        ['saya', 'suka', 'makan']
        """
        if not isinstance(text, str) or not text.strip():
            return []

        try:
            tokens = word_tokenize(text)
        except Exception:
            # Fallback ke simple split jika NLTK gagal
            tokens = text.split()

        return tokens

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """
        Menghapus stopwords dari list token.

        Parameters
        ----------
        tokens : List[str]
            List token yang akan difilter

        Returns
        -------
        List[str]
            List token tanpa stopwords

        Examples
        --------
        >>> preprocessor = TextPreprocessor()
        >>> tokens = ['saya', 'sangat', 'suka', 'makan']
        >>> preprocessor.remove_stopwords(tokens)
        ['suka', 'makan']
        """
        if not tokens:
            return []

        # Filter stopwords dan token pendek (< 2 karakter)
        filtered = [
            token for token in tokens
            if token.lower() not in self.all_stopwords and len(token) > 1
        ]

        # Update statistik
        self.stats['stopwords_removed'] += len(tokens) - len(filtered)

        return filtered

    def stemming(self, tokens: List[str]) -> List[str]:
        """
        Melakukan stemming pada list token menggunakan Sastrawi.

        Stemming mengubah kata berimbuhan menjadi kata dasar.
        Contoh: 'berlarian' -> 'lari', 'memakan' -> 'makan'

        Parameters
        ----------
        tokens : List[str]
            List token yang akan di-stem

        Returns
        -------
        List[str]
            List token setelah stemming

        Examples
        --------
        >>> preprocessor = TextPreprocessor()
        >>> tokens = ['berlarian', 'memakan', 'diminum']
        >>> preprocessor.stemming(tokens)
        ['lari', 'makan', 'minum']
        """
        if not self.use_stemming or self.stemmer is None:
            return tokens

        if not tokens:
            return []

        stemmed = []
        for token in tokens:
            try:
                stemmed_token = self.stemmer.stem(token)
                stemmed.append(stemmed_token)
            except Exception:
                # Jika stemming gagal, gunakan token asli
                stemmed.append(token)

        return stemmed

    def preprocess(self, text: str, return_tokens: bool = False) -> Union[str, List[str]]:
        """
        Melakukan preprocessing lengkap pada teks.

        Pipeline preprocessing:
        1. Case folding (lowercase)
        2. Cleaning (hapus URL, mention, hashtag, dll)
        3. Tokenisasi
        4. Stopword removal
        5. Stemming

        Parameters
        ----------
        text : str
            Teks yang akan dipreprocess
        return_tokens : bool, optional
            Jika True, return list token. Jika False, return string (default: False)

        Returns
        -------
        Union[str, List[str]]
            Teks atau token yang sudah dipreprocess

        Examples
        --------
        >>> preprocessor = TextPreprocessor()
        >>> text = "Saya SANGAT suka @produk ini! https://example.com #recommended"
        >>> preprocessor.preprocess(text)
        'suka produk'
        >>> preprocessor.preprocess(text, return_tokens=True)
        ['suka', 'produk']
        """
        # Handle None atau non-string
        if not isinstance(text, str) or pd.isna(text):
            return [] if return_tokens else ""

        # Update statistik
        self.stats['total_processed'] += 1

        # Step 1: Case folding
        text = self.case_folding(text)

        # Step 2: Cleaning
        text = self.cleaning(text)

        # Step 3: Tokenisasi
        tokens = self.tokenize(text)
        self.stats['total_tokens_before'] += len(tokens)

        # Step 4: Stopword removal
        tokens = self.remove_stopwords(tokens)

        # Step 5: Stemming
        tokens = self.stemming(tokens)
        self.stats['total_tokens_after'] += len(tokens)

        if return_tokens:
            return tokens
        else:
            return ' '.join(tokens)

    def preprocess_dataframe(
        self,
        df: pd.DataFrame,
        text_column: str = 'text',
        output_column: str = 'cleaned_text',
        show_progress: bool = True
    ) -> pd.DataFrame:
        """
        Melakukan preprocessing pada seluruh DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame yang berisi teks untuk dipreprocess
        text_column : str, optional
            Nama kolom yang berisi teks (default: 'text')
        output_column : str, optional
            Nama kolom untuk hasil preprocessing (default: 'cleaned_text')
        show_progress : bool, optional
            Tampilkan progress bar (default: True)

        Returns
        -------
        pd.DataFrame
            DataFrame dengan kolom baru berisi teks yang sudah dipreprocess

        Examples
        --------
        >>> preprocessor = TextPreprocessor()
        >>> df = pd.DataFrame({'text': ['Saya suka produk ini!', 'Jelek banget']})
        >>> df_processed = preprocessor.preprocess_dataframe(df)
        >>> print(df_processed['cleaned_text'].tolist())
        ['suka produk', 'jelek']
        """
        print(f"\n🔄 Memulai preprocessing DataFrame...")
        print(f"   📊 Total baris: {len(df):,}")
        print(f"   📝 Kolom input: '{text_column}'")
        print(f"   📝 Kolom output: '{output_column}'")

        # Validasi kolom ada
        if text_column not in df.columns:
            print(f"❌ Error: Kolom '{text_column}' tidak ditemukan!")
            print(f"   Kolom tersedia: {list(df.columns)}")
            return df

        # Reset statistik
        self.stats = {
            'total_processed': 0,
            'total_tokens_before': 0,
            'total_tokens_after': 0,
            'stopwords_removed': 0
        }

        # Copy DataFrame
        df_result = df.copy()

        # Preprocessing dengan progress bar
        if show_progress:
            tqdm.pandas(desc="   🔄 Preprocessing")
            df_result[output_column] = df_result[text_column].progress_apply(self.preprocess)
        else:
            df_result[output_column] = df_result[text_column].apply(self.preprocess)

        # Tampilkan statistik
        self._print_stats()

        return df_result

    def _print_stats(self):
        """Menampilkan statistik preprocessing."""
        print(f"\n📊 Statistik Preprocessing:")
        print(f"   - Total teks diproses: {self.stats['total_processed']:,}")
        print(f"   - Total token sebelum: {self.stats['total_tokens_before']:,}")
        print(f"   - Total token sesudah: {self.stats['total_tokens_after']:,}")
        print(f"   - Stopwords dihapus: {self.stats['stopwords_removed']:,}")

        if self.stats['total_tokens_before'] > 0:
            reduction = (1 - self.stats['total_tokens_after'] / self.stats['total_tokens_before']) * 100
            print(f"   - Reduksi token: {reduction:.1f}%")

        print(f"   ✅ Preprocessing selesai!")

    def get_preprocessing_comparison(
        self,
        df: pd.DataFrame,
        text_column: str = 'text',
        cleaned_column: str = 'cleaned_text',
        n_samples: int = 5
    ) -> pd.DataFrame:
        """
        Menampilkan perbandingan teks sebelum dan sesudah preprocessing.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame dengan kolom teks asli dan teks bersih
        text_column : str, optional
            Nama kolom teks asli (default: 'text')
        cleaned_column : str, optional
            Nama kolom teks bersih (default: 'cleaned_text')
        n_samples : int, optional
            Jumlah sampel untuk ditampilkan (default: 5)

        Returns
        -------
        pd.DataFrame
            DataFrame berisi perbandingan
        """
        print(f"\n📋 Perbandingan Sebelum dan Sesudah Preprocessing")
        print("=" * 80)

        # Ambil sampel
        sample_df = df[[text_column, cleaned_column]].head(n_samples)

        for idx, row in sample_df.iterrows():
            print(f"\n[{idx + 1}] Sebelum:")
            print(f"    {row[text_column][:100]}..." if len(str(row[text_column])) > 100 else f"    {row[text_column]}")
            print(f"    Sesudah:")
            print(f"    {row[cleaned_column]}")

        print("\n" + "=" * 80)

        return sample_df

    def add_custom_stopwords(self, words: List[str]):
        """
        Menambahkan custom stopwords.

        Parameters
        ----------
        words : List[str]
            List kata yang akan ditambahkan sebagai stopwords
        """
        new_words = set(word.lower() for word in words)
        self.custom_stopwords = self.custom_stopwords.union(new_words)
        self.all_stopwords = self.all_stopwords.union(new_words)
        print(f"✅ Ditambahkan {len(new_words)} custom stopwords. Total: {len(self.all_stopwords)}")

    def remove_custom_stopwords(self, words: List[str]):
        """
        Menghapus kata dari custom stopwords.

        Parameters
        ----------
        words : List[str]
            List kata yang akan dihapus dari stopwords
        """
        words_to_remove = set(word.lower() for word in words)
        self.custom_stopwords = self.custom_stopwords - words_to_remove
        self.all_stopwords = self.all_stopwords - words_to_remove
        print(f"✅ Dihapus {len(words_to_remove)} custom stopwords. Total: {len(self.all_stopwords)}")


# =============================================================================
# TESTING
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Testing TextPreprocessor Module")
    print("=" * 60)

    # Inisialisasi preprocessor
    preprocessor = TextPreprocessor(use_stemming=True)

    # Test cases
    test_texts = [
        "Saya SANGAT suka produk ini! @seller #recommended https://example.com",
        "Produknya jelek banget 😠😠😠 gak recommended!!!",
        "RT @user: Cek promo terbaru di website kami www.example.com 123456",
        "Pelayanannya ramah, pengiriman cepat. Terima kasih!",
        "Mengecewakan... barang tidak sesuai foto 😭😭",
        None,  # Test None value
        "",    # Test empty string
        "   ",  # Test whitespace only
    ]

    print("\n" + "-" * 60)
    print("📝 Test Individual Preprocessing Steps")
    print("-" * 60)

    sample_text = test_texts[0]
    print(f"\n🔹 Original: {sample_text}")
    print(f"🔹 Case Folding: {preprocessor.case_folding(sample_text)}")
    print(f"🔹 Cleaning: {preprocessor.cleaning(sample_text.lower())}")
    print(f"🔹 Tokenize: {preprocessor.tokenize(preprocessor.cleaning(sample_text.lower()))}")

    tokens = preprocessor.tokenize(preprocessor.cleaning(sample_text.lower()))
    print(f"🔹 Remove Stopwords: {preprocessor.remove_stopwords(tokens)}")

    filtered = preprocessor.remove_stopwords(tokens)
    print(f"🔹 Stemming: {preprocessor.stemming(filtered)}")

    print("\n" + "-" * 60)
    print("📝 Test Full Preprocessing Pipeline")
    print("-" * 60)

    for i, text in enumerate(test_texts):
        result = preprocessor.preprocess(text)
        print(f"\n[{i+1}] Input: {text}")
        print(f"    Output: '{result}'")

    print("\n" + "-" * 60)
    print("📝 Test DataFrame Preprocessing")
    print("-" * 60)

    # Buat sample DataFrame
    df_test = pd.DataFrame({
        'text': [t for t in test_texts if t and str(t).strip()],
        'label': ['positif', 'negatif', 'netral', 'positif', 'negatif']
    })

    # Preprocess DataFrame
    df_result = preprocessor.preprocess_dataframe(df_test, text_column='text')

    # Tampilkan perbandingan
    preprocessor.get_preprocessing_comparison(df_result)

    print("\n" + "=" * 60)
    print("✅ Testing TextPreprocessor selesai!")
    print("=" * 60)

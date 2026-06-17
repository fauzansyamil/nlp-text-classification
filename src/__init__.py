# =============================================================================
# NLP Text Classification - Source Package
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Package src berisi modul-modul untuk pipeline NLP text classification.

Modules
-------
data_loader
    Class DataLoader untuk memuat dan memvalidasi dataset
preprocessing
    Class TextPreprocessor untuk preprocessing teks Indonesia
feature_extraction
    Class FeatureExtractor untuk ekstraksi fitur BoW dan TF-IDF
model_training
    Class ModelTrainer untuk training model klasifikasi
evaluation
    Class ModelEvaluator untuk evaluasi dan visualisasi model

Usage
-----
>>> from src.data_loader import DataLoader
>>> from src.preprocessing import TextPreprocessor
>>> from src.feature_extraction import FeatureExtractor
>>> from src.model_training import ModelTrainer
>>> from src.evaluation import ModelEvaluator

Atau import semua sekaligus:
>>> from src import DataLoader, TextPreprocessor, FeatureExtractor, ModelTrainer, ModelEvaluator
"""

__version__ = "1.0.0"
__author__ = "NLP UAS Project"
__course__ = "Pemrosesan Bahasa Alami (IF134)"

# Import classes untuk kemudahan akses
from src.data_loader import DataLoader
from src.preprocessing import TextPreprocessor
from src.feature_extraction import FeatureExtractor
from src.model_training import ModelTrainer
from src.evaluation import ModelEvaluator

# Daftar semua exports
__all__ = [
    'DataLoader',
    'TextPreprocessor',
    'FeatureExtractor',
    'ModelTrainer',
    'ModelEvaluator'
]

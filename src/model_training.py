# =============================================================================
# Model Training Module - NLP Text Classification
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Module untuk training model klasifikasi teks.

Module ini menyediakan class ModelTrainer yang mengimplementasikan:
- Naive Bayes (MultinomialNB)
- Decision Tree (DecisionTreeClassifier)
- Support Vector Machine (LinearSVC)

Author: NLP UAS Project
"""

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import joblib
from scipy.sparse import spmatrix

from sklearn.naive_bayes import MultinomialNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import LinearSVC, SVC
from sklearn.calibration import CalibratedClassifierCV


class ModelTrainer:
    """
    Class untuk training model klasifikasi teks.

    Class ini menyediakan interface untuk melatih berbagai
    algoritma machine learning untuk klasifikasi teks.

    Attributes
    ----------
    models : Dict
        Dictionary berisi trained models
    training_times : Dict
        Dictionary berisi waktu training untuk setiap model
    model_configs : Dict
        Dictionary berisi konfigurasi setiap model

    Examples
    --------
    >>> trainer = ModelTrainer()
    >>> nb_model = trainer.train_naive_bayes(X_train, y_train)
    >>> predictions = trainer.predict(nb_model, X_test)
    """

    def __init__(self):
        """Inisialisasi ModelTrainer."""
        print("🔧 Menginisialisasi ModelTrainer...")

        self.models = {}
        self.training_times = {}
        self.model_configs = {}

        print("   ✅ ModelTrainer siap digunakan!")

    def train_naive_bayes(
        self,
        X_train: Union[np.ndarray, spmatrix],
        y_train: Union[np.ndarray, pd.Series, List],
        alpha: float = 1.0,
        fit_prior: bool = True
    ) -> MultinomialNB:
        """
        Melatih model Naive Bayes (MultinomialNB).

        Naive Bayes adalah algoritma probabilistik yang cocok untuk
        klasifikasi teks dengan asumsi fitur independen.

        Parameters
        ----------
        X_train : Union[np.ndarray, spmatrix]
            Fitur training (BoW atau TF-IDF matrix)
        y_train : Union[np.ndarray, pd.Series, List]
            Label training
        alpha : float, optional
            Smoothing parameter (default: 1.0 untuk Laplace smoothing)
        fit_prior : bool, optional
            Apakah mempelajari class prior probabilities (default: True)

        Returns
        -------
        MultinomialNB
            Model Naive Bayes yang sudah ditraining

        Examples
        --------
        >>> trainer = ModelTrainer()
        >>> model = trainer.train_naive_bayes(X_train, y_train)
        >>> print(f"Classes: {model.classes_}")
        """
        print(f"\n🤖 Training Naive Bayes...")
        print(f"   📊 Training samples: {X_train.shape[0]:,}")
        print(f"   📊 Features: {X_train.shape[1]:,}")
        print(f"   ⚙️ Alpha: {alpha}, Fit Prior: {fit_prior}")

        # Inisialisasi model
        model = MultinomialNB(alpha=alpha, fit_prior=fit_prior)

        # Training dengan timing
        start_time = time.time()
        model.fit(X_train, y_train)
        elapsed_time = time.time() - start_time

        # Simpan informasi
        self.models['naive_bayes'] = model
        self.training_times['naive_bayes'] = elapsed_time
        self.model_configs['naive_bayes'] = {
            'alpha': alpha,
            'fit_prior': fit_prior
        }

        # Info hasil
        print(f"   ⏱️ Waktu training: {elapsed_time:.4f} detik")
        print(f"   📊 Classes: {model.classes_.tolist()}")
        print(f"   ✅ Naive Bayes berhasil ditraining!")

        return model

    def train_decision_tree(
        self,
        X_train: Union[np.ndarray, spmatrix],
        y_train: Union[np.ndarray, pd.Series, List],
        max_depth: Optional[int] = 10,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        random_state: int = 42
    ) -> DecisionTreeClassifier:
        """
        Melatih model Decision Tree.

        Decision Tree adalah algoritma yang membuat keputusan berdasarkan
        serangkaian rules yang dipelajari dari data.

        Parameters
        ----------
        X_train : Union[np.ndarray, spmatrix]
            Fitur training
        y_train : Union[np.ndarray, pd.Series, List]
            Label training
        max_depth : int, optional
            Kedalaman maksimum tree (default: 10)
        min_samples_split : int, optional
            Minimum samples untuk split node (default: 2)
        min_samples_leaf : int, optional
            Minimum samples per leaf (default: 1)
        random_state : int, optional
            Random seed (default: 42)

        Returns
        -------
        DecisionTreeClassifier
            Model Decision Tree yang sudah ditraining

        Examples
        --------
        >>> trainer = ModelTrainer()
        >>> model = trainer.train_decision_tree(X_train, y_train, max_depth=15)
        """
        print(f"\n🌳 Training Decision Tree...")
        print(f"   📊 Training samples: {X_train.shape[0]:,}")
        print(f"   📊 Features: {X_train.shape[1]:,}")
        print(f"   ⚙️ Max Depth: {max_depth}, Min Samples Split: {min_samples_split}")

        # Inisialisasi model
        model = DecisionTreeClassifier(
            max_depth=max_depth,
            min_samples_split=min_samples_split,
            min_samples_leaf=min_samples_leaf,
            random_state=random_state
        )

        # Training dengan timing
        start_time = time.time()
        model.fit(X_train, y_train)
        elapsed_time = time.time() - start_time

        # Simpan informasi
        self.models['decision_tree'] = model
        self.training_times['decision_tree'] = elapsed_time
        self.model_configs['decision_tree'] = {
            'max_depth': max_depth,
            'min_samples_split': min_samples_split,
            'min_samples_leaf': min_samples_leaf,
            'random_state': random_state
        }

        # Info hasil
        print(f"   ⏱️ Waktu training: {elapsed_time:.4f} detik")
        print(f"   📊 Actual Depth: {model.get_depth()}")
        print(f"   📊 Number of Leaves: {model.get_n_leaves()}")
        print(f"   📊 Classes: {model.classes_.tolist()}")
        print(f"   ✅ Decision Tree berhasil ditraining!")

        return model

    def train_svm(
        self,
        X_train: Union[np.ndarray, spmatrix],
        y_train: Union[np.ndarray, pd.Series, List],
        C: float = 1.0,
        max_iter: int = 1000,
        random_state: int = 42,
        use_probability: bool = False
    ) -> Union[LinearSVC, CalibratedClassifierCV]:
        """
        Melatih model Support Vector Machine (SVM).

        SVM adalah algoritma yang mencari hyperplane optimal untuk
        memisahkan kelas-kelas dalam feature space.

        Parameters
        ----------
        X_train : Union[np.ndarray, spmatrix]
            Fitur training
        y_train : Union[np.ndarray, pd.Series, List]
            Label training
        C : float, optional
            Regularization parameter (default: 1.0)
        max_iter : int, optional
            Maksimum iterasi (default: 1000)
        random_state : int, optional
            Random seed (default: 42)
        use_probability : bool, optional
            Jika True, bungkus dengan CalibratedClassifierCV untuk predict_proba (default: False)

        Returns
        -------
        Union[LinearSVC, CalibratedClassifierCV]
            Model SVM yang sudah ditraining

        Examples
        --------
        >>> trainer = ModelTrainer()
        >>> model = trainer.train_svm(X_train, y_train, C=0.5)
        """
        print(f"\n⚡ Training Support Vector Machine (SVM)...")
        print(f"   📊 Training samples: {X_train.shape[0]:,}")
        print(f"   📊 Features: {X_train.shape[1]:,}")
        print(f"   ⚙️ C: {C}, Max Iter: {max_iter}")

        # Inisialisasi base model (LinearSVC lebih cepat untuk text)
        base_model = LinearSVC(
            C=C,
            max_iter=max_iter,
            random_state=random_state,
            dual='auto'
        )

        # Training dengan timing
        start_time = time.time()

        if use_probability:
            # Bungkus dengan CalibratedClassifierCV untuk support predict_proba
            model = CalibratedClassifierCV(base_model, cv=3)
            model.fit(X_train, y_train)
            print(f"   📝 Model dibungkus dengan CalibratedClassifierCV untuk probability")
        else:
            model = base_model
            model.fit(X_train, y_train)

        elapsed_time = time.time() - start_time

        # Simpan informasi
        self.models['svm'] = model
        self.training_times['svm'] = elapsed_time
        self.model_configs['svm'] = {
            'C': C,
            'max_iter': max_iter,
            'random_state': random_state,
            'use_probability': use_probability
        }

        # Info hasil
        print(f"   ⏱️ Waktu training: {elapsed_time:.4f} detik")
        if hasattr(model, 'classes_'):
            print(f"   📊 Classes: {model.classes_.tolist()}")
        print(f"   ✅ SVM berhasil ditraining!")

        return model

    def train_all_models(
        self,
        X_train: Union[np.ndarray, spmatrix],
        y_train: Union[np.ndarray, pd.Series, List],
        naive_bayes_params: Optional[Dict] = None,
        decision_tree_params: Optional[Dict] = None,
        svm_params: Optional[Dict] = None
    ) -> Dict[str, Any]:
        """
        Melatih semua model klasifikasi sekaligus.

        Parameters
        ----------
        X_train : Union[np.ndarray, spmatrix]
            Fitur training
        y_train : Union[np.ndarray, pd.Series, List]
            Label training
        naive_bayes_params : Dict, optional
            Parameter untuk Naive Bayes
        decision_tree_params : Dict, optional
            Parameter untuk Decision Tree
        svm_params : Dict, optional
            Parameter untuk SVM

        Returns
        -------
        Dict[str, Any]
            Dictionary berisi semua trained models

        Examples
        --------
        >>> trainer = ModelTrainer()
        >>> models = trainer.train_all_models(X_train, y_train)
        >>> print(models.keys())
        dict_keys(['naive_bayes', 'decision_tree', 'svm'])
        """
        print("\n" + "=" * 60)
        print("🚀 TRAINING SEMUA MODEL")
        print("=" * 60)

        total_start = time.time()

        # Default parameters
        nb_params = naive_bayes_params or {}
        dt_params = decision_tree_params or {}
        svm_params = svm_params or {}

        # Train Naive Bayes
        self.train_naive_bayes(X_train, y_train, **nb_params)

        # Train Decision Tree
        self.train_decision_tree(X_train, y_train, **dt_params)

        # Train SVM
        self.train_svm(X_train, y_train, **svm_params)

        total_time = time.time() - total_start

        # Summary
        print("\n" + "-" * 60)
        print("📊 RINGKASAN TRAINING")
        print("-" * 60)
        print(f"{'Model':<20} {'Waktu (detik)':<15}")
        print("-" * 60)
        for model_name, train_time in self.training_times.items():
            print(f"{model_name:<20} {train_time:<15.4f}")
        print("-" * 60)
        print(f"{'TOTAL':<20} {total_time:<15.4f}")
        print("=" * 60)

        return self.models

    def predict(
        self,
        model: Any,
        X: Union[np.ndarray, spmatrix]
    ) -> np.ndarray:
        """
        Melakukan prediksi menggunakan model.

        Parameters
        ----------
        model : Any
            Model classifier yang sudah ditraining
        X : Union[np.ndarray, spmatrix]
            Fitur untuk diprediksi

        Returns
        -------
        np.ndarray
            Array hasil prediksi

        Examples
        --------
        >>> predictions = trainer.predict(model, X_test)
        >>> print(predictions[:5])
        ['positif', 'negatif', 'netral', 'positif', 'positif']
        """
        try:
            predictions = model.predict(X)
            return predictions
        except Exception as e:
            print(f"❌ Error saat prediksi: {str(e)}")
            return np.array([])

    def predict_proba(
        self,
        model: Any,
        X: Union[np.ndarray, spmatrix]
    ) -> Optional[np.ndarray]:
        """
        Mendapatkan probability scores untuk setiap kelas.

        Parameters
        ----------
        model : Any
            Model classifier yang sudah ditraining
        X : Union[np.ndarray, spmatrix]
            Fitur untuk diprediksi

        Returns
        -------
        Optional[np.ndarray]
            Array probability scores, atau None jika model tidak mendukung

        Notes
        -----
        Tidak semua model mendukung predict_proba. LinearSVC memerlukan
        pembungkusan dengan CalibratedClassifierCV.
        """
        try:
            if hasattr(model, 'predict_proba'):
                return model.predict_proba(X)
            else:
                print("⚠️ Warning: Model tidak mendukung predict_proba")
                return None
        except Exception as e:
            print(f"❌ Error saat predict_proba: {str(e)}")
            return None

    def save_model(
        self,
        model: Any,
        filepath: Union[str, Path],
        model_name: Optional[str] = None
    ) -> bool:
        """
        Menyimpan model ke file.

        Parameters
        ----------
        model : Any
            Model yang akan disimpan
        filepath : Union[str, Path]
            Path untuk menyimpan file
        model_name : str, optional
            Nama model untuk metadata

        Returns
        -------
        bool
            True jika berhasil, False jika gagal

        Examples
        --------
        >>> trainer.save_model(nb_model, "models/naive_bayes.pkl", "naive_bayes")
        """
        filepath = Path(filepath)

        print(f"\n💾 Menyimpan model ke: {filepath}")

        try:
            # Buat direktori jika belum ada
            filepath.parent.mkdir(parents=True, exist_ok=True)

            # Data yang akan disimpan
            save_data = {
                'model': model,
                'model_name': model_name,
                'config': self.model_configs.get(model_name, {}),
                'training_time': self.training_times.get(model_name, 0)
            }

            joblib.dump(save_data, filepath)
            print(f"   ✅ Model berhasil disimpan!")
            return True

        except Exception as e:
            print(f"❌ Error saat menyimpan: {str(e)}")
            return False

    def load_model(self, filepath: Union[str, Path]) -> Optional[Any]:
        """
        Memuat model dari file.

        Parameters
        ----------
        filepath : Union[str, Path]
            Path ke file model

        Returns
        -------
        Optional[Any]
            Model yang dimuat, atau None jika gagal

        Examples
        --------
        >>> model = trainer.load_model("models/naive_bayes.pkl")
        """
        filepath = Path(filepath)

        print(f"\n📂 Memuat model dari: {filepath}")

        if not filepath.exists():
            print(f"❌ Error: File tidak ditemukan!")
            return None

        try:
            data = joblib.load(filepath)

            if isinstance(data, dict) and 'model' in data:
                model = data['model']
                model_name = data.get('model_name', 'unknown')
                config = data.get('config', {})
                train_time = data.get('training_time', 0)

                # Simpan ke instance
                if model_name:
                    self.models[model_name] = model
                    self.model_configs[model_name] = config
                    self.training_times[model_name] = train_time

                print(f"   📝 Model: {model_name}")
                print(f"   ⏱️ Training time: {train_time:.4f} detik")
                print(f"   ✅ Model berhasil dimuat!")

                return model
            else:
                # Untuk backward compatibility dengan model yang disimpan langsung
                print(f"   ✅ Model berhasil dimuat (format lama)")
                return data

        except Exception as e:
            print(f"❌ Error saat memuat: {str(e)}")
            return None

    def save_all_models(self, directory: Union[str, Path]) -> bool:
        """
        Menyimpan semua trained models ke direktori.

        Parameters
        ----------
        directory : Union[str, Path]
            Direktori untuk menyimpan models

        Returns
        -------
        bool
            True jika semua berhasil, False jika ada yang gagal
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        print(f"\n💾 Menyimpan semua model ke: {directory}")

        success = True
        for model_name, model in self.models.items():
            filepath = directory / f"{model_name}.pkl"
            if not self.save_model(model, filepath, model_name):
                success = False

        if success:
            print(f"\n✅ Semua {len(self.models)} model berhasil disimpan!")
        else:
            print(f"\n⚠️ Warning: Beberapa model gagal disimpan")

        return success

    def load_all_models(self, directory: Union[str, Path]) -> Dict[str, Any]:
        """
        Memuat semua models dari direktori.

        Parameters
        ----------
        directory : Union[str, Path]
            Direktori yang berisi file models

        Returns
        -------
        Dict[str, Any]
            Dictionary berisi loaded models
        """
        directory = Path(directory)

        print(f"\n📂 Memuat semua model dari: {directory}")

        if not directory.exists():
            print(f"❌ Error: Direktori tidak ditemukan!")
            return {}

        loaded_models = {}
        for filepath in directory.glob("*.pkl"):
            model = self.load_model(filepath)
            if model is not None:
                model_name = filepath.stem
                loaded_models[model_name] = model

        print(f"\n✅ Total {len(loaded_models)} model berhasil dimuat!")
        return loaded_models

    def get_model_info(self, model: Any) -> Dict:
        """
        Mendapatkan informasi tentang model.

        Parameters
        ----------
        model : Any
            Model untuk dianalisis

        Returns
        -------
        Dict
            Dictionary berisi informasi model
        """
        info = {
            'type': type(model).__name__,
            'params': model.get_params() if hasattr(model, 'get_params') else {},
            'classes': model.classes_.tolist() if hasattr(model, 'classes_') else []
        }

        # Informasi spesifik per model
        if isinstance(model, MultinomialNB):
            info['feature_log_prob_shape'] = model.feature_log_prob_.shape
        elif isinstance(model, DecisionTreeClassifier):
            info['depth'] = model.get_depth()
            info['n_leaves'] = model.get_n_leaves()
            info['n_features'] = model.n_features_in_
        elif isinstance(model, (LinearSVC, SVC)):
            if hasattr(model, 'coef_'):
                info['coef_shape'] = model.coef_.shape

        print(f"\n📊 Informasi Model:")
        for key, value in info.items():
            print(f"   - {key}: {value}")

        return info

    def get_training_summary(self) -> pd.DataFrame:
        """
        Mendapatkan ringkasan training dalam bentuk DataFrame.

        Returns
        -------
        pd.DataFrame
            DataFrame berisi ringkasan training
        """
        data = []
        for model_name in self.models.keys():
            data.append({
                'Model': model_name,
                'Waktu Training (s)': self.training_times.get(model_name, 0),
                'Config': str(self.model_configs.get(model_name, {}))
            })

        return pd.DataFrame(data)


# =============================================================================
# TESTING
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Testing ModelTrainer Module")
    print("=" * 60)

    from sklearn.datasets import make_classification
    from sklearn.model_selection import train_test_split

    # Buat sample data untuk testing
    print("\n📝 Membuat sample dataset untuk testing...")
    X, y = make_classification(
        n_samples=500,
        n_features=100,
        n_informative=20,
        n_classes=3,
        random_state=42
    )

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"   ✅ Training set: {X_train.shape}")
    print(f"   ✅ Testing set: {X_test.shape}")

    # Inisialisasi trainer
    trainer = ModelTrainer()

    # Test training semua model
    print("\n" + "-" * 60)
    models = trainer.train_all_models(X_train, y_train)

    # Test prediksi
    print("\n" + "-" * 60)
    print("📝 Testing Prediksi")
    print("-" * 60)

    for model_name, model in models.items():
        predictions = trainer.predict(model, X_test)
        accuracy = (predictions == y_test).mean()
        print(f"   {model_name}: Accuracy = {accuracy:.4f}")

    # Test save/load
    print("\n" + "-" * 60)
    print("📝 Testing Save/Load")
    print("-" * 60)

    test_dir = Path("models/test_models")
    trainer.save_all_models(test_dir)

    # Load ke trainer baru
    trainer2 = ModelTrainer()
    loaded_models = trainer2.load_all_models(test_dir)

    # Test prediksi dengan loaded models
    print("\n📝 Prediksi dengan Loaded Models:")
    for model_name, model in loaded_models.items():
        predictions = trainer2.predict(model, X_test)
        accuracy = (predictions == y_test).mean()
        print(f"   {model_name}: Accuracy = {accuracy:.4f}")

    # Cleanup test files
    import shutil
    if test_dir.exists():
        shutil.rmtree(test_dir)
        print(f"\n   🗑️ Test directory dihapus")

    # Test model info
    print("\n" + "-" * 60)
    print("📝 Testing Model Info")
    print("-" * 60)
    trainer.get_model_info(models['naive_bayes'])

    # Training summary
    print("\n" + "-" * 60)
    print("📝 Training Summary")
    print("-" * 60)
    summary = trainer.get_training_summary()
    print(summary.to_string(index=False))

    print("\n" + "=" * 60)
    print("✅ Testing ModelTrainer selesai!")
    print("=" * 60)

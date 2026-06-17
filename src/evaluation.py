# =============================================================================
# Evaluation Module - NLP Text Classification
# Mata Kuliah: Pemrosesan Bahasa Alami (IF134) - UAS
# =============================================================================
"""
Module untuk evaluasi model klasifikasi teks.

Module ini menyediakan class ModelEvaluator yang mengimplementasikan:
- Perhitungan metrik (Accuracy, Precision, Recall, F1-Score)
- Confusion Matrix dengan visualisasi heatmap
- Grafik perbandingan antar model
- Perbandingan BoW vs TF-IDF
- Generate classification report

Author: NLP UAS Project
"""

import os
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


class ModelEvaluator:
    """
    Class untuk evaluasi model klasifikasi teks.

    Class ini menyediakan berbagai method untuk mengevaluasi
    performa model klasifikasi dan membuat visualisasi.

    Attributes
    ----------
    results : Dict
        Dictionary berisi hasil evaluasi semua model
    figures : Dict
        Dictionary berisi figure visualisasi

    Examples
    --------
    >>> evaluator = ModelEvaluator()
    >>> metrics = evaluator.evaluate_model(y_true, y_pred, "Naive Bayes")
    >>> evaluator.plot_confusion_matrix(y_true, y_pred, labels, "Naive Bayes")
    """

    def __init__(self, figsize: Tuple[int, int] = (10, 8)):
        """
        Inisialisasi ModelEvaluator.

        Parameters
        ----------
        figsize : Tuple[int, int], optional
            Ukuran default figure untuk plot (default: (10, 8))
        """
        print("🔧 Menginisialisasi ModelEvaluator...")

        self.figsize = figsize
        self.results = {}
        self.figures = {}

        # Set style matplotlib
        plt.style.use('seaborn-v0_8-whitegrid')
        sns.set_palette("husl")

        print("   ✅ ModelEvaluator siap digunakan!")

    def evaluate_model(
        self,
        y_true: Union[np.ndarray, pd.Series, List],
        y_pred: Union[np.ndarray, pd.Series, List],
        model_name: str,
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """
        Menghitung semua metrik evaluasi untuk model.

        Parameters
        ----------
        y_true : Union[np.ndarray, pd.Series, List]
            Label sebenarnya
        y_pred : Union[np.ndarray, pd.Series, List]
            Label hasil prediksi
        model_name : str
            Nama model untuk identifikasi
        average : str, optional
            Metode averaging untuk multiclass ('weighted', 'macro', 'micro')

        Returns
        -------
        Dict[str, float]
            Dictionary berisi metrik evaluasi:
            - accuracy: float
            - precision: float
            - recall: float
            - f1_score: float

        Examples
        --------
        >>> evaluator = ModelEvaluator()
        >>> metrics = evaluator.evaluate_model(y_true, y_pred, "Naive Bayes")
        >>> print(f"Accuracy: {metrics['accuracy']:.4f}")
        """
        print(f"\n📊 Mengevaluasi model: {model_name}")
        print("-" * 40)

        # Konversi ke numpy array
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Hitung metrik
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average=average, zero_division=0),
            'recall': recall_score(y_true, y_pred, average=average, zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average=average, zero_division=0)
        }

        # Simpan hasil
        self.results[model_name] = metrics

        # Tampilkan hasil
        print(f"   📈 Accuracy:  {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"   📈 Precision: {metrics['precision']:.4f}")
        print(f"   📈 Recall:    {metrics['recall']:.4f}")
        print(f"   📈 F1-Score:  {metrics['f1_score']:.4f}")
        print("-" * 40)

        return metrics

    def plot_confusion_matrix(
        self,
        y_true: Union[np.ndarray, pd.Series, List],
        y_pred: Union[np.ndarray, pd.Series, List],
        labels: Optional[List[str]] = None,
        model_name: str = "Model",
        save_path: Optional[Union[str, Path]] = None,
        normalize: bool = False,
        cmap: str = 'Blues'
    ) -> plt.Figure:
        """
        Membuat visualisasi confusion matrix sebagai heatmap.

        Parameters
        ----------
        y_true : Union[np.ndarray, pd.Series, List]
            Label sebenarnya
        y_pred : Union[np.ndarray, pd.Series, List]
            Label hasil prediksi
        labels : List[str], optional
            Nama-nama label untuk axes
        model_name : str, optional
            Nama model untuk judul
        save_path : Union[str, Path], optional
            Path untuk menyimpan gambar
        normalize : bool, optional
            Jika True, normalisasi nilai (default: False)
        cmap : str, optional
            Colormap untuk heatmap (default: 'Blues')

        Returns
        -------
        plt.Figure
            Figure confusion matrix

        Examples
        --------
        >>> evaluator.plot_confusion_matrix(y_true, y_pred,
        ...     labels=['positif', 'negatif', 'netral'],
        ...     model_name="Naive Bayes",
        ...     save_path="visualizations/confusion_matrix/nb.png")
        """
        print(f"\n📊 Membuat Confusion Matrix untuk: {model_name}")

        # Konversi ke numpy array
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Hitung confusion matrix
        cm = confusion_matrix(y_true, y_pred)

        # Normalisasi jika diminta
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
            title_suffix = ' (Normalized)'
        else:
            fmt = 'd'
            title_suffix = ''

        # Dapatkan labels jika tidak disediakan
        if labels is None:
            labels = sorted(list(set(y_true) | set(y_pred)))

        # Buat figure
        fig, ax = plt.subplots(figsize=self.figsize)

        # Plot heatmap
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            cbar_kws={'shrink': 0.8},
            linewidths=0.5,
            linecolor='white'
        )

        # Labels dan title
        ax.set_xlabel('Predicted Label', fontsize=12, fontweight='bold')
        ax.set_ylabel('True Label', fontsize=12, fontweight='bold')
        ax.set_title(f'Confusion Matrix - {model_name}{title_suffix}',
                     fontsize=14, fontweight='bold', pad=20)

        # Rotate x labels
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)

        plt.tight_layout()

        # Simpan jika path disediakan
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"   💾 Gambar disimpan ke: {save_path}")

        # Simpan figure
        self.figures[f'confusion_matrix_{model_name}'] = fig

        print(f"   ✅ Confusion Matrix berhasil dibuat!")

        return fig

    def plot_model_comparison(
        self,
        results_dict: Optional[Dict[str, Dict[str, float]]] = None,
        save_path: Optional[Union[str, Path]] = None,
        metrics_to_plot: List[str] = ['accuracy', 'precision', 'recall', 'f1_score']
    ) -> plt.Figure:
        """
        Membuat grafik perbandingan metrik antar model.

        Parameters
        ----------
        results_dict : Dict[str, Dict[str, float]], optional
            Dictionary hasil evaluasi. Jika None, gunakan self.results
        save_path : Union[str, Path], optional
            Path untuk menyimpan gambar
        metrics_to_plot : List[str], optional
            Metrik yang akan di-plot

        Returns
        -------
        plt.Figure
            Figure perbandingan model

        Examples
        --------
        >>> results = {
        ...     'Naive Bayes': {'accuracy': 0.85, 'precision': 0.84, ...},
        ...     'Decision Tree': {'accuracy': 0.80, 'precision': 0.79, ...},
        ... }
        >>> evaluator.plot_model_comparison(results)
        """
        print(f"\n📊 Membuat grafik perbandingan model...")

        # Gunakan results dari instance jika tidak disediakan
        results = results_dict or self.results

        if not results:
            print("❌ Error: Tidak ada hasil evaluasi untuk di-plot!")
            return None

        # Siapkan data
        models = list(results.keys())
        n_models = len(models)
        n_metrics = len(metrics_to_plot)

        # Buat figure
        fig, ax = plt.subplots(figsize=(12, 6))

        # Posisi bar
        x = np.arange(n_models)
        width = 0.8 / n_metrics

        # Warna untuk setiap metrik
        colors = sns.color_palette("husl", n_metrics)

        # Plot setiap metrik
        for i, metric in enumerate(metrics_to_plot):
            values = [results[model].get(metric, 0) for model in models]
            offset = width * i - width * (n_metrics - 1) / 2
            bars = ax.bar(x + offset, values, width, label=metric.replace('_', ' ').title(),
                         color=colors[i], edgecolor='white', linewidth=0.5)

            # Tambah label nilai di atas bar
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.annotate(f'{value:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=8)

        # Labels dan title
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_ylabel('Score', fontsize=12, fontweight='bold')
        ax.set_title('Perbandingan Performa Model Klasifikasi',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend(loc='upper right', frameon=True)
        ax.set_ylim(0, 1.15)

        # Grid
        ax.yaxis.grid(True, linestyle='--', alpha=0.7)
        ax.set_axisbelow(True)

        plt.tight_layout()

        # Simpan jika path disediakan
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"   💾 Gambar disimpan ke: {save_path}")

        # Simpan figure
        self.figures['model_comparison'] = fig

        print(f"   ✅ Grafik perbandingan berhasil dibuat!")

        return fig

    def plot_feature_comparison(
        self,
        bow_results: Dict[str, Dict[str, float]],
        tfidf_results: Dict[str, Dict[str, float]],
        save_path: Optional[Union[str, Path]] = None,
        metric: str = 'accuracy'
    ) -> plt.Figure:
        """
        Membuat grafik perbandingan BoW vs TF-IDF.

        Parameters
        ----------
        bow_results : Dict[str, Dict[str, float]]
            Hasil evaluasi menggunakan BoW
        tfidf_results : Dict[str, Dict[str, float]]
            Hasil evaluasi menggunakan TF-IDF
        save_path : Union[str, Path], optional
            Path untuk menyimpan gambar
        metric : str, optional
            Metrik yang akan dibandingkan (default: 'accuracy')

        Returns
        -------
        plt.Figure
            Figure perbandingan BoW vs TF-IDF

        Examples
        --------
        >>> bow_results = {'Naive Bayes': {'accuracy': 0.82}, ...}
        >>> tfidf_results = {'Naive Bayes': {'accuracy': 0.85}, ...}
        >>> evaluator.plot_feature_comparison(bow_results, tfidf_results)
        """
        print(f"\n📊 Membuat grafik perbandingan BoW vs TF-IDF...")

        # Siapkan data
        models = list(set(bow_results.keys()) & set(tfidf_results.keys()))
        n_models = len(models)

        if n_models == 0:
            print("❌ Error: Tidak ada model yang sama di kedua hasil!")
            return None

        # Buat figure
        fig, ax = plt.subplots(figsize=(10, 6))

        # Posisi bar
        x = np.arange(n_models)
        width = 0.35

        # Nilai untuk setiap method
        bow_values = [bow_results[model].get(metric, 0) for model in models]
        tfidf_values = [tfidf_results[model].get(metric, 0) for model in models]

        # Plot bars
        bars1 = ax.bar(x - width/2, bow_values, width, label='Bag of Words (BoW)',
                       color='#3498db', edgecolor='white', linewidth=0.5)
        bars2 = ax.bar(x + width/2, tfidf_values, width, label='TF-IDF',
                       color='#e74c3c', edgecolor='white', linewidth=0.5)

        # Tambah label nilai
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.3f}',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=9, fontweight='bold')

        # Labels dan title
        ax.set_xlabel('Model', fontsize=12, fontweight='bold')
        ax.set_ylabel(metric.replace('_', ' ').title(), fontsize=12, fontweight='bold')
        ax.set_title(f'Perbandingan BoW vs TF-IDF ({metric.replace("_", " ").title()})',
                     fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend(loc='upper right', frameon=True)
        ax.set_ylim(0, 1.15)

        # Grid
        ax.yaxis.grid(True, linestyle='--', alpha=0.7)
        ax.set_axisbelow(True)

        plt.tight_layout()

        # Simpan jika path disediakan
        if save_path:
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"   💾 Gambar disimpan ke: {save_path}")

        # Simpan figure
        self.figures['feature_comparison'] = fig

        print(f"   ✅ Grafik perbandingan BoW vs TF-IDF berhasil dibuat!")

        return fig

    def generate_classification_report(
        self,
        y_true: Union[np.ndarray, pd.Series, List],
        y_pred: Union[np.ndarray, pd.Series, List],
        target_names: Optional[List[str]] = None,
        model_name: str = "Model"
    ) -> Tuple[str, Dict]:
        """
        Generate classification report lengkap dari sklearn.

        Parameters
        ----------
        y_true : Union[np.ndarray, pd.Series, List]
            Label sebenarnya
        y_pred : Union[np.ndarray, pd.Series, List]
            Label hasil prediksi
        target_names : List[str], optional
            Nama-nama kelas
        model_name : str, optional
            Nama model untuk identifikasi

        Returns
        -------
        Tuple[str, Dict]
            (report_string, report_dict)

        Examples
        --------
        >>> report_str, report_dict = evaluator.generate_classification_report(
        ...     y_true, y_pred, target_names=['positif', 'negatif', 'netral']
        ... )
        >>> print(report_str)
        """
        print(f"\n📋 Classification Report - {model_name}")
        print("=" * 60)

        # Generate report
        report_str = classification_report(y_true, y_pred, target_names=target_names, zero_division=0)
        report_dict = classification_report(y_true, y_pred, target_names=target_names,
                                           output_dict=True, zero_division=0)

        print(report_str)
        print("=" * 60)

        return report_str, report_dict

    def save_evaluation_results(
        self,
        results: Optional[Dict] = None,
        filepath: Union[str, Path] = "evaluation_results.json",
        format: str = 'json'
    ) -> bool:
        """
        Menyimpan hasil evaluasi ke file.

        Parameters
        ----------
        results : Dict, optional
            Hasil evaluasi. Jika None, gunakan self.results
        filepath : Union[str, Path]
            Path untuk menyimpan file
        format : str, optional
            Format file ('json' atau 'csv')

        Returns
        -------
        bool
            True jika berhasil, False jika gagal
        """
        filepath = Path(filepath)
        results = results or self.results

        print(f"\n💾 Menyimpan hasil evaluasi ke: {filepath}")

        try:
            # Buat direktori jika belum ada
            filepath.parent.mkdir(parents=True, exist_ok=True)

            if format.lower() == 'json':
                with open(filepath, 'w', encoding='utf-8') as f:
                    json.dump(results, f, indent=4, ensure_ascii=False)
            elif format.lower() == 'csv':
                # Konversi ke DataFrame
                df = pd.DataFrame(results).T
                df.index.name = 'Model'
                df.to_csv(filepath)
            else:
                print(f"❌ Error: Format '{format}' tidak didukung!")
                return False

            print(f"   ✅ Hasil evaluasi berhasil disimpan!")
            return True

        except Exception as e:
            print(f"❌ Error saat menyimpan: {str(e)}")
            return False

    def load_evaluation_results(self, filepath: Union[str, Path]) -> Optional[Dict]:
        """
        Memuat hasil evaluasi dari file.

        Parameters
        ----------
        filepath : Union[str, Path]
            Path ke file hasil evaluasi

        Returns
        -------
        Optional[Dict]
            Dictionary hasil evaluasi, atau None jika gagal
        """
        filepath = Path(filepath)

        print(f"\n📂 Memuat hasil evaluasi dari: {filepath}")

        if not filepath.exists():
            print(f"❌ Error: File tidak ditemukan!")
            return None

        try:
            if filepath.suffix.lower() == '.json':
                with open(filepath, 'r', encoding='utf-8') as f:
                    results = json.load(f)
            elif filepath.suffix.lower() == '.csv':
                df = pd.read_csv(filepath, index_col=0)
                results = df.to_dict('index')
            else:
                print(f"❌ Error: Format file tidak didukung!")
                return None

            self.results.update(results)
            print(f"   ✅ Hasil evaluasi berhasil dimuat!")
            return results

        except Exception as e:
            print(f"❌ Error saat memuat: {str(e)}")
            return None

    def get_best_model(
        self,
        metric: str = 'f1_score',
        results: Optional[Dict] = None
    ) -> Tuple[str, float]:
        """
        Mendapatkan model terbaik berdasarkan metrik tertentu.

        Parameters
        ----------
        metric : str, optional
            Metrik untuk menentukan model terbaik (default: 'f1_score')
        results : Dict, optional
            Hasil evaluasi. Jika None, gunakan self.results

        Returns
        -------
        Tuple[str, float]
            (nama_model_terbaik, score)
        """
        results = results or self.results

        if not results:
            print("❌ Error: Tidak ada hasil evaluasi!")
            return None, 0.0

        best_model = None
        best_score = -1

        for model_name, metrics in results.items():
            score = metrics.get(metric, 0)
            if score > best_score:
                best_score = score
                best_model = model_name

        print(f"\n🏆 Model Terbaik (berdasarkan {metric}):")
        print(f"   Model: {best_model}")
        print(f"   Score: {best_score:.4f}")

        return best_model, best_score

    def create_summary_table(
        self,
        results: Optional[Dict] = None
    ) -> pd.DataFrame:
        """
        Membuat tabel ringkasan hasil evaluasi.

        Parameters
        ----------
        results : Dict, optional
            Hasil evaluasi. Jika None, gunakan self.results

        Returns
        -------
        pd.DataFrame
            DataFrame berisi ringkasan evaluasi
        """
        results = results or self.results

        if not results:
            print("❌ Error: Tidak ada hasil evaluasi!")
            return pd.DataFrame()

        # Buat DataFrame
        df = pd.DataFrame(results).T
        df.index.name = 'Model'

        # Format sebagai persentase
        df_formatted = df.copy()
        for col in df.columns:
            df_formatted[col] = df[col].apply(lambda x: f"{x:.4f} ({x*100:.2f}%)")

        print("\n📊 Tabel Ringkasan Evaluasi:")
        print("=" * 70)
        print(df_formatted.to_string())
        print("=" * 70)

        return df


# =============================================================================
# TESTING
# =============================================================================
if __name__ == "__main__":
    print("=" * 60)
    print("🧪 Testing ModelEvaluator Module")
    print("=" * 60)

    # Buat sample data untuk testing
    np.random.seed(42)
    n_samples = 100

    # Labels
    labels = ['positif', 'negatif', 'netral']
    y_true = np.random.choice(labels, n_samples)
    y_pred_nb = np.random.choice(labels, n_samples)
    y_pred_dt = np.random.choice(labels, n_samples)
    y_pred_svm = np.random.choice(labels, n_samples)

    # Inisialisasi evaluator
    evaluator = ModelEvaluator()

    # Test evaluate_model
    print("\n" + "-" * 60)
    print("📝 Test Evaluate Model")
    print("-" * 60)

    metrics_nb = evaluator.evaluate_model(y_true, y_pred_nb, "Naive Bayes")
    metrics_dt = evaluator.evaluate_model(y_true, y_pred_dt, "Decision Tree")
    metrics_svm = evaluator.evaluate_model(y_true, y_pred_svm, "SVM")

    # Test confusion matrix
    print("\n" + "-" * 60)
    print("📝 Test Confusion Matrix")
    print("-" * 60)

    fig_cm = evaluator.plot_confusion_matrix(
        y_true, y_pred_nb,
        labels=labels,
        model_name="Naive Bayes",
        save_path="visualizations/confusion_matrix/test_nb.png"
    )

    # Test model comparison
    print("\n" + "-" * 60)
    print("📝 Test Model Comparison")
    print("-" * 60)

    fig_comp = evaluator.plot_model_comparison(
        save_path="visualizations/comparison_charts/test_comparison.png"
    )

    # Test feature comparison
    print("\n" + "-" * 60)
    print("📝 Test Feature Comparison (BoW vs TF-IDF)")
    print("-" * 60)

    bow_results = {
        'Naive Bayes': {'accuracy': 0.82, 'f1_score': 0.81},
        'Decision Tree': {'accuracy': 0.75, 'f1_score': 0.74},
        'SVM': {'accuracy': 0.85, 'f1_score': 0.84}
    }

    tfidf_results = {
        'Naive Bayes': {'accuracy': 0.85, 'f1_score': 0.84},
        'Decision Tree': {'accuracy': 0.78, 'f1_score': 0.77},
        'SVM': {'accuracy': 0.88, 'f1_score': 0.87}
    }

    fig_feat = evaluator.plot_feature_comparison(
        bow_results, tfidf_results,
        save_path="visualizations/comparison_charts/test_bow_vs_tfidf.png"
    )

    # Test classification report
    print("\n" + "-" * 60)
    print("📝 Test Classification Report")
    print("-" * 60)

    report_str, report_dict = evaluator.generate_classification_report(
        y_true, y_pred_nb,
        target_names=labels,
        model_name="Naive Bayes"
    )

    # Test save/load results
    print("\n" + "-" * 60)
    print("📝 Test Save/Load Results")
    print("-" * 60)

    evaluator.save_evaluation_results(filepath="visualizations/test_results.json")

    # Load ke evaluator baru
    evaluator2 = ModelEvaluator()
    loaded = evaluator2.load_evaluation_results("visualizations/test_results.json")
    print(f"   Loaded results: {list(loaded.keys())}")

    # Test best model
    print("\n" + "-" * 60)
    print("📝 Test Get Best Model")
    print("-" * 60)

    best_model, best_score = evaluator.get_best_model(metric='f1_score')

    # Test summary table
    print("\n" + "-" * 60)
    print("📝 Test Summary Table")
    print("-" * 60)

    summary = evaluator.create_summary_table()

    # Cleanup test files
    import shutil
    test_files = [
        "visualizations/confusion_matrix/test_nb.png",
        "visualizations/comparison_charts/test_comparison.png",
        "visualizations/comparison_charts/test_bow_vs_tfidf.png",
        "visualizations/test_results.json"
    ]
    for f in test_files:
        if Path(f).exists():
            Path(f).unlink()
            print(f"   🗑️ Deleted: {f}")

    # Close all figures
    plt.close('all')

    print("\n" + "=" * 60)
    print("✅ Testing ModelEvaluator selesai!")
    print("=" * 60)

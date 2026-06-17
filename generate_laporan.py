# =============================================================================
# Script Generate Laporan UAS - NLP Text Classification
# Format: Microsoft Word (DOCX)
# =============================================================================
"""
Script untuk membuat laporan UAS dalam format DOCX.
Jalankan: python generate_laporan.py
"""

from docx import Document
from docx.shared import Inches, Pt, Cm, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.style import WD_STYLE_TYPE
from docx.oxml.ns import qn
from docx.oxml import OxmlElement
import os

def set_document_margins(doc, top=2.5, bottom=2.5, left=2.5, right=2.5):
    """Set document margins in cm."""
    for section in doc.sections:
        section.top_margin = Cm(top)
        section.bottom_margin = Cm(bottom)
        section.left_margin = Cm(left)
        section.right_margin = Cm(right)

def set_paragraph_format(paragraph, space_after=12, line_spacing=1.5):
    """Set paragraph formatting."""
    paragraph.paragraph_format.space_after = Pt(space_after)
    paragraph.paragraph_format.line_spacing = line_spacing

def add_heading_custom(doc, text, level=1):
    """Add custom heading with Times New Roman font."""
    if level == 1:
        heading = doc.add_heading(text, level=1)
        heading.alignment = WD_ALIGN_PARAGRAPH.LEFT
        for run in heading.runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(14)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0, 0, 0)
    elif level == 2:
        heading = doc.add_heading(text, level=2)
        for run in heading.runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0, 0, 0)
    elif level == 3:
        heading = doc.add_heading(text, level=3)
        for run in heading.runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)
            run.font.bold = True
            run.font.color.rgb = RGBColor(0, 0, 0)
    return heading

def add_paragraph_custom(doc, text, bold=False, italic=False, indent=0):
    """Add paragraph with Times New Roman font."""
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.bold = bold
    run.italic = italic
    set_paragraph_format(p)
    if indent > 0:
        p.paragraph_format.left_indent = Cm(indent)
    return p

def add_bullet_list(doc, items, indent=1):
    """Add bullet list."""
    for item in items:
        p = doc.add_paragraph(item, style='List Bullet')
        for run in p.runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)
        p.paragraph_format.left_indent = Cm(indent)
        set_paragraph_format(p, space_after=6)

def add_numbered_list(doc, items, indent=1):
    """Add numbered list."""
    for item in items:
        p = doc.add_paragraph(item, style='List Number')
        for run in p.runs:
            run.font.name = 'Times New Roman'
            run.font.size = Pt(12)
        p.paragraph_format.left_indent = Cm(indent)
        set_paragraph_format(p, space_after=6)

def add_table(doc, headers, rows):
    """Add table with formatting."""
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = 'Table Grid'
    table.alignment = WD_TABLE_ALIGNMENT.CENTER

    # Header row
    header_cells = table.rows[0].cells
    for i, header in enumerate(headers):
        header_cells[i].text = header
        for paragraph in header_cells[i].paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.font.name = 'Times New Roman'
                run.font.size = Pt(11)
                run.font.bold = True

    # Data rows
    for row_data in rows:
        row = table.add_row()
        for i, cell_data in enumerate(row_data):
            row.cells[i].text = str(cell_data)
            for paragraph in row.cells[i].paragraphs:
                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in paragraph.runs:
                    run.font.name = 'Times New Roman'
                    run.font.size = Pt(11)

    return table

def add_screenshot_placeholder(doc, description):
    """Add placeholder for screenshot."""
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(f"\n[INSERT SCREENSHOT: {description}]\n")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(11)
    run.italic = True
    run.font.color.rgb = RGBColor(128, 128, 128)
    set_paragraph_format(p)

def add_page_break(doc):
    """Add page break."""
    doc.add_page_break()

def create_cover_page(doc):
    """Create cover page."""
    # Add spacing at top
    for _ in range(3):
        doc.add_paragraph()

    # Logo placeholder
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("[LOGO INSTITUSI]")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.italic = True

    doc.add_paragraph()

    # Title
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("LAPORAN UJIAN AKHIR SEMESTER (UAS)")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(16)
    run.bold = True

    doc.add_paragraph()

    # Subtitle
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("PEMROSESAN BAHASA ALAMI")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(14)
    run.bold = True

    doc.add_paragraph()
    doc.add_paragraph()

    # Project title
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("KLASIFIKASI TEKS BAHASA INDONESIA\nMENGGUNAKAN NATURAL LANGUAGE PROCESSING\nDAN MACHINE LEARNING")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(14)
    run.bold = True

    for _ in range(4):
        doc.add_paragraph()

    # Course info
    info_items = [
        "Mata Kuliah: Pemrosesan Bahasa Alami (IF134)",
        "Dosen Pengampu: Anas Nasrulloh, S.Kom., M.Kom."
    ]
    for item in info_items:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(item)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)

    for _ in range(3):
        doc.add_paragraph()

    # Student info
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("Disusun Oleh:")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("[NAMA MAHASISWA]")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("[NIM]")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.bold = True

    for _ in range(4):
        doc.add_paragraph()

    # Institution
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("PROGRAM STUDI TEKNOLOGI INFORMASI")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("INSTITUT TEKNOLOGI TANGERANG SELATAN")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.bold = True

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run("2025")
    run.font.name = 'Times New Roman'
    run.font.size = Pt(12)
    run.bold = True

def create_daftar_isi(doc):
    """Create table of contents."""
    add_heading_custom(doc, "DAFTAR ISI", level=1)

    toc_items = [
        ("DAFTAR ISI", "ii"),
        ("DAFTAR TABEL", "iii"),
        ("DAFTAR GAMBAR", "iv"),
        ("", ""),
        ("BAB I PENDAHULUAN", "1"),
        ("    1.1 Latar Belakang", "1"),
        ("    1.2 Rumusan Masalah", "2"),
        ("    1.3 Tujuan Penelitian", "2"),
        ("    1.4 Manfaat Penelitian", "3"),
        ("", ""),
        ("BAB II LANDASAN TEORI", "4"),
        ("    2.1 Natural Language Processing", "4"),
        ("    2.2 Text Preprocessing", "4"),
        ("    2.3 Feature Extraction", "5"),
        ("    2.4 Algoritma Klasifikasi", "6"),
        ("    2.5 Evaluasi Model", "7"),
        ("", ""),
        ("BAB III METODOLOGI", "8"),
        ("    3.1 Dataset", "8"),
        ("    3.2 Preprocessing Pipeline", "8"),
        ("    3.3 Feature Extraction", "9"),
        ("    3.4 Model Training", "9"),
        ("    3.5 Evaluasi Model", "10"),
        ("", ""),
        ("BAB IV IMPLEMENTASI", "11"),
        ("    4.1 Arsitektur Sistem", "11"),
        ("    4.2 Tech Stack", "11"),
        ("    4.3 Implementasi Preprocessing", "12"),
        ("    4.4 Implementasi Feature Extraction", "12"),
        ("    4.5 Implementasi Training", "13"),
        ("    4.6 Implementasi Aplikasi Web", "13"),
        ("", ""),
        ("BAB V HASIL DAN ANALISIS", "14"),
        ("    5.1 Hasil Preprocessing", "14"),
        ("    5.2 Hasil Feature Extraction", "15"),
        ("    5.3 Hasil Training Model", "16"),
        ("    5.4 Analisis Performa Model", "16"),
        ("    5.5 Analisis Perbandingan BoW vs TF-IDF", "17"),
        ("", ""),
        ("BAB VI KESIMPULAN DAN SARAN", "18"),
        ("    6.1 Kesimpulan", "18"),
        ("    6.2 Saran", "19"),
        ("", ""),
        ("DAFTAR PUSTAKA", "20"),
    ]

    for item, page in toc_items:
        if item == "":
            doc.add_paragraph()
            continue
        p = doc.add_paragraph()
        if item.startswith("    "):
            p.paragraph_format.left_indent = Cm(1)
            text = item.strip()
        else:
            text = item

        # Add tab stops for alignment
        run = p.add_run(text)
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)

        if page:
            tab_run = p.add_run("\t" * 8 + page)
            tab_run.font.name = 'Times New Roman'
            tab_run.font.size = Pt(12)

def create_bab1_pendahuluan(doc):
    """Create BAB I - PENDAHULUAN."""
    add_heading_custom(doc, "BAB I\nPENDAHULUAN", level=1)

    # 1.1 Latar Belakang
    add_heading_custom(doc, "1.1 Latar Belakang", level=2)

    paragraphs = [
        "Perkembangan teknologi informasi dan komunikasi telah menghasilkan pertumbuhan data teks yang sangat pesat, terutama dari media sosial, e-commerce, dan platform digital lainnya. Data teks ini mengandung informasi berharga yang dapat dimanfaatkan untuk berbagai keperluan, seperti analisis sentimen, deteksi spam, kategorisasi dokumen, dan lain sebagainya. Natural Language Processing (NLP) hadir sebagai solusi untuk memproses dan menganalisis data teks secara otomatis menggunakan komputer.",

        "Bahasa Indonesia memiliki karakteristik linguistik yang unik dan berbeda dengan bahasa Inggris, seperti morfologi yang kompleks dengan sistem afiksasi (awalan, akhiran, sisipan), penggunaan kata tidak baku dalam komunikasi informal, serta variasi dialek dan bahasa daerah yang sering tercampur. Hal ini menjadikan pemrosesan teks bahasa Indonesia memiliki tantangan tersendiri yang memerlukan pendekatan khusus, terutama dalam tahap preprocessing dan stemming.",

        "Klasifikasi teks merupakan salah satu tugas fundamental dalam NLP yang bertujuan untuk mengkategorikan dokumen teks ke dalam kelas-kelas yang telah ditentukan. Dalam konteks analisis sentimen, klasifikasi teks digunakan untuk menentukan apakah suatu teks mengandung sentimen positif, negatif, atau netral. Teknik ini sangat berguna untuk memahami opini publik terhadap suatu produk, layanan, atau topik tertentu.",

        "Penelitian ini mengimplementasikan sistem klasifikasi teks bahasa Indonesia menggunakan pendekatan machine learning. Sistem ini mencakup pipeline NLP lengkap mulai dari preprocessing data, ekstraksi fitur menggunakan Bag of Words (BoW) dan TF-IDF, hingga training dan evaluasi model klasifikasi menggunakan algoritma Naive Bayes, Decision Tree, dan Support Vector Machine (SVM). Aplikasi dibangun menggunakan framework Streamlit untuk menyediakan antarmuka web yang interaktif dan user-friendly."
    ]

    for para in paragraphs:
        add_paragraph_custom(doc, para)

    # 1.2 Rumusan Masalah
    add_heading_custom(doc, "1.2 Rumusan Masalah", level=2)
    add_paragraph_custom(doc, "Berdasarkan latar belakang yang telah diuraikan, rumusan masalah dalam penelitian ini adalah:")

    problems = [
        "Bagaimana mengimplementasikan tahapan preprocessing teks bahasa Indonesia yang meliputi case folding, cleaning, tokenisasi, stopword removal, dan stemming?",
        "Bagaimana mengekstraksi fitur dari teks menggunakan metode Bag of Words (BoW) dan TF-IDF, serta membandingkan representasi fitur yang dihasilkan?",
        "Bagaimana performa algoritma klasifikasi Naive Bayes, Decision Tree, dan SVM dalam mengklasifikasikan sentimen teks bahasa Indonesia?",
        "Metode ekstraksi fitur mana (BoW atau TF-IDF) yang memberikan hasil klasifikasi terbaik untuk dataset yang digunakan?",
        "Bagaimana membangun aplikasi web interaktif yang mengintegrasikan seluruh pipeline NLP untuk klasifikasi teks?"
    ]
    add_numbered_list(doc, problems)

    # 1.3 Tujuan Penelitian
    add_heading_custom(doc, "1.3 Tujuan Penelitian", level=2)
    add_paragraph_custom(doc, "Tujuan dari penelitian ini adalah:")

    objectives = [
        "Mengimplementasikan pipeline preprocessing teks bahasa Indonesia yang lengkap menggunakan library NLTK dan Sastrawi.",
        "Mengekstraksi fitur teks menggunakan metode Bag of Words dan TF-IDF serta menganalisis perbedaan representasi fitur yang dihasilkan.",
        "Melatih dan mengevaluasi model klasifikasi menggunakan algoritma Naive Bayes, Decision Tree, dan Support Vector Machine.",
        "Membandingkan performa model berdasarkan metrik evaluasi accuracy, precision, recall, dan F1-score.",
        "Membangun aplikasi web berbasis Streamlit yang menyediakan antarmuka interaktif untuk seluruh proses klasifikasi teks."
    ]
    add_numbered_list(doc, objectives)

    # 1.4 Manfaat Penelitian
    add_heading_custom(doc, "1.4 Manfaat Penelitian", level=2)

    add_paragraph_custom(doc, "Manfaat Akademik:", bold=True)
    academic_benefits = [
        "Memberikan pemahaman mendalam tentang tahapan preprocessing teks bahasa Indonesia.",
        "Menjadi referensi implementasi ekstraksi fitur BoW dan TF-IDF untuk teks berbahasa Indonesia.",
        "Menyediakan perbandingan empiris performa berbagai algoritma klasifikasi untuk analisis sentimen."
    ]
    add_bullet_list(doc, academic_benefits)

    add_paragraph_custom(doc, "Manfaat Praktis:", bold=True)
    practical_benefits = [
        "Menyediakan sistem klasifikasi sentimen yang dapat digunakan untuk menganalisis opini pelanggan.",
        "Memberikan template aplikasi NLP berbasis web yang dapat dikembangkan lebih lanjut.",
        "Membantu pengambilan keputusan bisnis berdasarkan analisis sentimen dari data tekstual."
    ]
    add_bullet_list(doc, practical_benefits)

def create_bab2_landasan_teori(doc):
    """Create BAB II - LANDASAN TEORI."""
    add_heading_custom(doc, "BAB II\nLANDASAN TEORI", level=1)

    # 2.1 Natural Language Processing
    add_heading_custom(doc, "2.1 Natural Language Processing", level=2)

    add_paragraph_custom(doc, "Natural Language Processing (NLP) adalah cabang kecerdasan buatan yang berfokus pada interaksi antara komputer dan bahasa manusia. NLP memungkinkan komputer untuk memahami, menginterpretasi, dan menghasilkan bahasa manusia dengan cara yang bermakna dan berguna. Aplikasi NLP mencakup berbagai bidang seperti machine translation, sentiment analysis, text summarization, question answering, dan chatbot.")

    add_paragraph_custom(doc, "Dalam konteks klasifikasi teks, NLP digunakan untuk mengubah data teks mentah menjadi representasi numerik yang dapat diproses oleh algoritma machine learning. Proses ini melibatkan beberapa tahapan penting yaitu preprocessing, feature extraction, dan classification.")

    # 2.2 Text Preprocessing
    add_heading_custom(doc, "2.2 Text Preprocessing", level=2)

    add_paragraph_custom(doc, "Text preprocessing adalah tahapan awal dalam pipeline NLP yang bertujuan untuk membersihkan dan menormalisasi data teks. Tahapan ini sangat penting karena kualitas preprocessing akan mempengaruhi hasil analisis selanjutnya. Berikut adalah tahapan preprocessing yang diimplementasikan:")

    add_paragraph_custom(doc, "a) Case Folding", bold=True)
    add_paragraph_custom(doc, "Case folding adalah proses mengubah semua huruf dalam teks menjadi huruf kecil (lowercase). Tujuannya adalah untuk menyamakan representasi kata yang sama namun ditulis dengan kapitalisasi berbeda, misalnya 'Bagus', 'BAGUS', dan 'bagus' akan menjadi 'bagus'.")

    add_paragraph_custom(doc, "b) Cleaning", bold=True)
    add_paragraph_custom(doc, "Cleaning adalah proses menghapus elemen-elemen yang tidak relevan dari teks, meliputi: URL dan link, mention (@username), hashtag (#), angka dan digit, tanda baca dan simbol khusus, emoji dan emoticon, serta karakter berulang yang tidak wajar.")

    add_paragraph_custom(doc, "c) Tokenisasi", bold=True)
    add_paragraph_custom(doc, "Tokenisasi adalah proses memecah teks menjadi unit-unit yang lebih kecil yang disebut token. Dalam konteks ini, tokenisasi dilakukan pada level kata, sehingga sebuah kalimat akan dipecah menjadi array kata-kata individual.")

    add_paragraph_custom(doc, "d) Stopword Removal", bold=True)
    add_paragraph_custom(doc, "Stopword removal adalah proses menghapus kata-kata umum yang sering muncul namun tidak membawa makna signifikan untuk analisis. Contoh stopword dalam bahasa Indonesia: 'yang', 'dan', 'di', 'ke', 'dari', 'ini', 'itu', 'dengan', 'untuk', 'pada', dan sebagainya.")

    add_paragraph_custom(doc, "e) Stemming", bold=True)
    add_paragraph_custom(doc, "Stemming adalah proses mengubah kata berimbuhan menjadi kata dasarnya. Untuk bahasa Indonesia, digunakan library Sastrawi yang mengimplementasikan algoritma stemming khusus untuk bahasa Indonesia. Contoh: 'berlarian' menjadi 'lari', 'memakan' menjadi 'makan', 'pembelajaran' menjadi 'ajar'.")

    # 2.3 Feature Extraction
    add_heading_custom(doc, "2.3 Feature Extraction", level=2)

    add_paragraph_custom(doc, "Feature extraction adalah proses mengubah data teks menjadi representasi numerik (vektor) yang dapat diproses oleh algoritma machine learning. Dua metode yang umum digunakan adalah Bag of Words dan TF-IDF.")

    add_heading_custom(doc, "2.3.1 Bag of Words (BoW)", level=3)
    add_paragraph_custom(doc, "Bag of Words adalah metode representasi teks yang paling sederhana. Metode ini merepresentasikan dokumen sebagai vektor frekuensi kemunculan kata. Setiap dimensi vektor merepresentasikan satu kata unik dalam vocabulary, dan nilainya adalah jumlah kemunculan kata tersebut dalam dokumen.")

    add_paragraph_custom(doc, "Kelebihan BoW adalah kesederhanaannya dan mudah diimplementasikan. Namun, kelemahannya adalah tidak mempertimbangkan urutan kata dan memberikan bobot yang sama untuk semua kata terlepas dari kepentingannya.")

    add_heading_custom(doc, "2.3.2 TF-IDF (Term Frequency - Inverse Document Frequency)", level=3)
    add_paragraph_custom(doc, "TF-IDF adalah metode pembobotan kata yang mempertimbangkan dua faktor: seberapa sering kata muncul dalam dokumen (TF) dan seberapa jarang kata tersebut muncul di seluruh koleksi dokumen (IDF).")

    add_paragraph_custom(doc, "Rumus TF-IDF:", bold=True)
    add_paragraph_custom(doc, "TF(t,d) = frekuensi kata t dalam dokumen d")
    add_paragraph_custom(doc, "IDF(t) = log(N / df(t))")
    add_paragraph_custom(doc, "TF-IDF(t,d) = TF(t,d) x IDF(t)")

    add_paragraph_custom(doc, "Dimana N adalah total jumlah dokumen dan df(t) adalah jumlah dokumen yang mengandung kata t. TF-IDF memberikan bobot tinggi untuk kata yang sering muncul dalam dokumen tertentu namun jarang di dokumen lain, sehingga lebih baik dalam mengidentifikasi kata-kata yang distinktif.")

    # 2.4 Algoritma Klasifikasi
    add_heading_custom(doc, "2.4 Algoritma Klasifikasi", level=2)

    add_heading_custom(doc, "2.4.1 Naive Bayes", level=3)
    add_paragraph_custom(doc, "Naive Bayes adalah algoritma klasifikasi probabilistik berdasarkan Teorema Bayes dengan asumsi independensi antar fitur. Algoritma ini menghitung probabilitas posterior setiap kelas berdasarkan probabilitas prior dan likelihood dari fitur-fitur yang diamati.")
    add_paragraph_custom(doc, "Untuk klasifikasi teks, varian Multinomial Naive Bayes sering digunakan karena cocok dengan data frekuensi kata. Algoritma ini efisien secara komputasi dan bekerja baik untuk dataset dengan dimensi tinggi.")

    add_heading_custom(doc, "2.4.2 Decision Tree", level=3)
    add_paragraph_custom(doc, "Decision Tree adalah algoritma klasifikasi yang membangun model dalam bentuk struktur pohon keputusan. Setiap node internal merepresentasikan pengujian pada suatu atribut, setiap cabang merepresentasikan hasil pengujian, dan setiap node daun merepresentasikan label kelas.")
    add_paragraph_custom(doc, "Algoritma ini mudah diinterpretasi dan dapat menangani data numerik maupun kategorikal. Namun, rentan terhadap overfitting terutama pada pohon yang terlalu dalam.")

    add_heading_custom(doc, "2.4.3 Support Vector Machine (SVM)", level=3)
    add_paragraph_custom(doc, "Support Vector Machine adalah algoritma klasifikasi yang bekerja dengan mencari hyperplane optimal yang memisahkan kelas-kelas berbeda dengan margin maksimal. SVM sangat efektif untuk data berdimensi tinggi seperti data teks.")
    add_paragraph_custom(doc, "Untuk klasifikasi teks, Linear SVM (LinearSVC) sering digunakan karena efisien untuk data sparse dan berdimensi tinggi yang dihasilkan dari representasi BoW atau TF-IDF.")

    # 2.5 Evaluasi Model
    add_heading_custom(doc, "2.5 Evaluasi Model", level=2)

    add_paragraph_custom(doc, "Evaluasi model klasifikasi dilakukan menggunakan beberapa metrik standar:")

    metrics_explanation = [
        "Accuracy: Proporsi prediksi benar dari total prediksi. Accuracy = (TP + TN) / (TP + TN + FP + FN)",
        "Precision: Proporsi prediksi positif yang benar. Precision = TP / (TP + FP)",
        "Recall: Proporsi actual positive yang berhasil diprediksi. Recall = TP / (TP + FN)",
        "F1-Score: Harmonic mean dari precision dan recall. F1 = 2 x (Precision x Recall) / (Precision + Recall)",
        "Confusion Matrix: Matriks yang menampilkan jumlah True Positive, True Negative, False Positive, dan False Negative untuk setiap kelas."
    ]
    add_bullet_list(doc, metrics_explanation)

def create_bab3_metodologi(doc):
    """Create BAB III - METODOLOGI."""
    add_heading_custom(doc, "BAB III\nMETODOLOGI", level=1)

    # 3.1 Dataset
    add_heading_custom(doc, "3.1 Dataset", level=2)

    add_paragraph_custom(doc, "Penelitian ini menggunakan dataset ulasan produk dari Tokopedia yang diperoleh dari Kaggle. Dataset telah diproses untuk membuat label sentimen berdasarkan rating yang diberikan oleh pengguna.")

    # Table: Dataset Info
    headers = ["Informasi", "Detail"]
    rows = [
        ["Sumber", "Kaggle - Tokopedia Product Reviews 2019"],
        ["Jumlah Data", "2,775 data (balanced)"],
        ["Label", "Positif, Negatif, Netral"],
        ["Distribusi", "925 data per label"],
        ["Bahasa", "Indonesia"],
        ["Kolom Utama", "text, label"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Dataset telah di-balance untuk memastikan distribusi yang merata antar kelas, sehingga model tidak bias terhadap kelas mayoritas.")

    # 3.2 Preprocessing Pipeline
    add_heading_custom(doc, "3.2 Preprocessing Pipeline", level=2)

    add_paragraph_custom(doc, "Pipeline preprocessing yang diimplementasikan terdiri dari lima tahapan berurutan:")

    # Table: Preprocessing Steps
    headers = ["No", "Tahap", "Deskripsi", "Contoh"]
    rows = [
        ["1", "Case Folding", "Ubah ke huruf kecil", "'BAGUS Sekali' -> 'bagus sekali'"],
        ["2", "Cleaning", "Hapus URL, mention, hashtag, angka, emoji", "'@user bagus! #happy' -> 'bagus'"],
        ["3", "Tokenisasi", "Pisahkan menjadi token kata", "'saya suka' -> ['saya', 'suka']"],
        ["4", "Stopword Removal", "Hapus kata umum", "['saya', 'suka'] -> ['suka']"],
        ["5", "Stemming", "Ubah ke kata dasar", "'berlarian' -> 'lari'"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Stemming menggunakan library Sastrawi yang khusus dikembangkan untuk bahasa Indonesia dengan kamus kata dasar dan aturan morfologi bahasa Indonesia.")

    # 3.3 Feature Extraction
    add_heading_custom(doc, "3.3 Feature Extraction", level=2)

    add_paragraph_custom(doc, "Ekstraksi fitur dilakukan menggunakan dua metode untuk perbandingan:")

    # Table: Feature Extraction Config
    headers = ["Parameter", "Bag of Words", "TF-IDF"]
    rows = [
        ["Max Features", "1000", "1000"],
        ["N-gram Range", "(1, 1) Unigram", "(1, 1) Unigram"],
        ["Min Document Frequency", "2", "2"],
        ["Tipe Nilai", "Integer (frekuensi)", "Float (0-1)"],
        ["Normalisasi", "Tidak", "L2 Norm"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    # 3.4 Model Training
    add_heading_custom(doc, "3.4 Model Training", level=2)

    add_paragraph_custom(doc, "Training dilakukan untuk tiga algoritma klasifikasi dengan parameter sebagai berikut:")

    # Table: Model Config
    headers = ["Model", "Library", "Parameter Utama"]
    rows = [
        ["Naive Bayes", "MultinomialNB", "alpha=1.0 (Laplace smoothing)"],
        ["Decision Tree", "DecisionTreeClassifier", "max_depth=10, random_state=42"],
        ["SVM", "LinearSVC", "C=1.0, max_iter=1000"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Setiap model dilatih dengan dua jenis fitur (BoW dan TF-IDF), menghasilkan total 6 kombinasi model yang dievaluasi:")

    combinations = [
        "Naive Bayes + BoW",
        "Naive Bayes + TF-IDF",
        "Decision Tree + BoW",
        "Decision Tree + TF-IDF",
        "SVM + BoW",
        "SVM + TF-IDF"
    ]
    add_numbered_list(doc, combinations)

    add_paragraph_custom(doc, "Data dibagi dengan stratified split ratio 80:20 untuk training dan testing, dengan random_state=42 untuk reproducibility.")

    # 3.5 Evaluasi Model
    add_heading_custom(doc, "3.5 Evaluasi Model", level=2)

    add_paragraph_custom(doc, "Evaluasi model dilakukan menggunakan metrik-metrik berikut:")

    eval_metrics = [
        "Accuracy - mengukur persentase prediksi yang benar secara keseluruhan",
        "Precision - mengukur ketepatan prediksi positif (macro average untuk multiclass)",
        "Recall - mengukur kemampuan model menemukan semua instance positif",
        "F1-Score - harmonic mean dari precision dan recall, digunakan sebagai metrik utama untuk pemilihan model terbaik",
        "Confusion Matrix - visualisasi detail prediksi vs aktual untuk setiap kelas"
    ]
    add_bullet_list(doc, eval_metrics)

    add_paragraph_custom(doc, "Model dengan F1-Score tertinggi akan dipilih sebagai model terbaik untuk digunakan pada fitur prediksi teks baru.")

def create_bab4_implementasi(doc):
    """Create BAB IV - IMPLEMENTASI."""
    add_heading_custom(doc, "BAB IV\nIMPLEMENTASI", level=1)

    # 4.1 Arsitektur Sistem
    add_heading_custom(doc, "4.1 Arsitektur Sistem", level=2)

    add_paragraph_custom(doc, "Sistem dibangun dengan arsitektur modular yang terdiri dari enam layer utama:")

    layers = [
        "Data Layer: Menangani loading dan validasi dataset (data_loader.py)",
        "Preprocessing Layer: Pipeline preprocessing teks (preprocessing.py)",
        "Feature Layer: Ekstraksi fitur BoW dan TF-IDF (feature_extraction.py)",
        "Model Layer: Training algoritma klasifikasi (model_training.py)",
        "Evaluation Layer: Perhitungan metrik dan visualisasi (evaluation.py)",
        "Presentation Layer: Aplikasi web Streamlit (streamlit_app.py)"
    ]
    add_numbered_list(doc, layers)

    add_screenshot_placeholder(doc, "Diagram Arsitektur Sistem")

    # 4.2 Tech Stack
    add_heading_custom(doc, "4.2 Tech Stack", level=2)

    # Table: Tech Stack
    headers = ["Kategori", "Teknologi", "Versi"]
    rows = [
        ["Bahasa", "Python", "3.9+"],
        ["Data Processing", "pandas, numpy", "Latest"],
        ["Machine Learning", "scikit-learn", "Latest"],
        ["NLP", "NLTK, Sastrawi", "Latest"],
        ["Visualisasi", "matplotlib, seaborn", "Latest"],
        ["Web Framework", "Streamlit", "Latest"],
        ["Model Persistence", "joblib", "Latest"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    # 4.3 Implementasi Preprocessing
    add_heading_custom(doc, "4.3 Implementasi Preprocessing", level=2)

    add_paragraph_custom(doc, "Class TextPreprocessor diimplementasikan di file src/preprocessing.py dengan method-method berikut:")

    methods = [
        "case_folding(text): Mengubah teks ke lowercase",
        "cleaning(text): Menghapus URL, mention, hashtag, angka, emoji, dan karakter khusus menggunakan regex",
        "tokenize(text): Memecah teks menjadi list token menggunakan NLTK word_tokenize",
        "remove_stopwords(tokens): Menghapus stopword bahasa Indonesia menggunakan NLTK stopwords",
        "stemming(tokens): Mengubah kata ke bentuk dasar menggunakan Sastrawi StemmerFactory",
        "preprocess(text): Method utama yang menjalankan seluruh pipeline"
    ]
    add_bullet_list(doc, methods)

    add_paragraph_custom(doc, "Preprocessor juga mencatat statistik seperti jumlah token sebelum dan sesudah preprocessing, serta jumlah stopword yang dihapus.")

    # 4.4 Implementasi Feature Extraction
    add_heading_custom(doc, "4.4 Implementasi Feature Extraction", level=2)

    add_paragraph_custom(doc, "Class FeatureExtractor diimplementasikan di file src/feature_extraction.py dengan fitur:")

    features = [
        "CountVectorizer untuk Bag of Words dengan parameter max_features dan ngram_range yang dapat dikonfigurasi",
        "TfidfVectorizer untuk TF-IDF dengan normalisasi L2 dan sublinear_tf untuk scaling logaritmik",
        "Method extract_bow() dan extract_tfidf() untuk transformasi teks ke matriks fitur",
        "Penyimpanan vectorizer untuk digunakan saat prediksi teks baru"
    ]
    add_bullet_list(doc, features)

    # 4.5 Implementasi Training
    add_heading_custom(doc, "4.5 Implementasi Training", level=2)

    add_paragraph_custom(doc, "Class ModelTrainer diimplementasikan di file src/model_training.py dengan method:")

    training_methods = [
        "train_naive_bayes(X, y, alpha): Training MultinomialNB dengan Laplace smoothing",
        "train_decision_tree(X, y, max_depth): Training DecisionTreeClassifier dengan batasan kedalaman",
        "train_svm(X, y, C): Training LinearSVC dengan regularization parameter",
        "save_model(model, path): Menyimpan model terlatih ke file pickle",
        "load_model(path): Memuat model dari file pickle"
    ]
    add_bullet_list(doc, training_methods)

    # 4.6 Implementasi Aplikasi Web
    add_heading_custom(doc, "4.6 Implementasi Aplikasi Web", level=2)

    add_paragraph_custom(doc, "Aplikasi web dibangun menggunakan Streamlit dengan struktur 6 tab utama:")

    # Table: App Tabs
    headers = ["Tab", "Fungsi", "Fitur Utama"]
    rows = [
        ["Overview", "Eksplorasi dataset", "Statistik, distribusi label, preview data"],
        ["Preprocessing", "Pembersihan teks", "Pipeline 5 tahap, progress bar, detail step"],
        ["Features", "Ekstraksi fitur", "BoW & TF-IDF, tabel perbandingan, top words"],
        ["Training", "Pelatihan model", "3 algoritma, hyperparameter, waktu training"],
        ["Evaluasi", "Analisis performa", "Metrics, confusion matrix, grafik perbandingan"],
        ["Prediksi", "Klasifikasi teks baru", "Single input, batch upload, probabilitas"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Fitur tambahan yang diimplementasikan:")

    additional_features = [
        "Data Sampling: Opsi membatasi jumlah data untuk testing lebih cepat",
        "Custom CSS: Styling profesional dengan gradient dan animasi",
        "Session State: Menyimpan hasil antar tab untuk alur kerja yang seamless",
        "Download Results: Export hasil preprocessing dan prediksi ke CSV",
        "Responsive UI: Layout yang menyesuaikan dengan ukuran layar"
    ]
    add_bullet_list(doc, additional_features)

    add_screenshot_placeholder(doc, "Tampilan Halaman Utama Aplikasi")
    add_screenshot_placeholder(doc, "Tampilan Tab Preprocessing")
    add_screenshot_placeholder(doc, "Tampilan Tab Feature Extraction")

def create_bab5_hasil_analisis(doc):
    """Create BAB V - HASIL DAN ANALISIS."""
    add_heading_custom(doc, "BAB V\nHASIL DAN ANALISIS", level=1)

    # 5.1 Hasil Preprocessing
    add_heading_custom(doc, "5.1 Hasil Preprocessing", level=2)

    add_paragraph_custom(doc, "Preprocessing berhasil dilakukan pada seluruh dataset dengan hasil sebagai berikut:")

    # Table: Preprocessing Results
    headers = ["Metrik", "Nilai"]
    rows = [
        ["Total Teks Diproses", "[NILAI]"],
        ["Total Token Sebelum", "[NILAI]"],
        ["Total Token Sesudah", "[NILAI]"],
        ["Stopword Dihapus", "[NILAI]"],
        ["Rata-rata Panjang Teks (sebelum)", "[NILAI] karakter"],
        ["Rata-rata Panjang Teks (sesudah)", "[NILAI] karakter"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Contoh hasil preprocessing:")

    # Table: Preprocessing Example
    headers = ["Teks Original", "Teks Setelah Preprocessing"]
    rows = [
        ["[CONTOH TEKS ORIGINAL 1]", "[CONTOH TEKS BERSIH 1]"],
        ["[CONTOH TEKS ORIGINAL 2]", "[CONTOH TEKS BERSIH 2]"],
        ["[CONTOH TEKS ORIGINAL 3]", "[CONTOH TEKS BERSIH 3]"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_screenshot_placeholder(doc, "Tabel Perbandingan Sebelum dan Sesudah Preprocessing")

    # 5.2 Hasil Feature Extraction
    add_heading_custom(doc, "5.2 Hasil Feature Extraction", level=2)

    add_paragraph_custom(doc, "Hasil ekstraksi fitur menggunakan BoW dan TF-IDF:")

    # Table: Feature Extraction Results
    headers = ["Metrik", "Bag of Words", "TF-IDF"]
    rows = [
        ["Jumlah Fitur (Vocabulary)", "[NILAI]", "[NILAI]"],
        ["Shape Matrix Training", "[NILAI]", "[NILAI]"],
        ["Shape Matrix Testing", "[NILAI]", "[NILAI]"],
        ["Sparsity", "[NILAI]%", "[NILAI]%"],
        ["Tipe Nilai", "Integer", "Float (0-1)"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Top 10 kata dengan frekuensi/skor tertinggi:")

    # Table: Top Words
    headers = ["No", "Kata (BoW)", "Frekuensi", "Kata (TF-IDF)", "Score"]
    rows = [
        ["1", "[KATA]", "[NILAI]", "[KATA]", "[NILAI]"],
        ["2", "[KATA]", "[NILAI]", "[KATA]", "[NILAI]"],
        ["3", "[KATA]", "[NILAI]", "[KATA]", "[NILAI]"],
        ["4", "[KATA]", "[NILAI]", "[KATA]", "[NILAI]"],
        ["5", "[KATA]", "[NILAI]", "[KATA]", "[NILAI]"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_screenshot_placeholder(doc, "Perbandingan Representasi Fitur BoW vs TF-IDF")

    # 5.3 Hasil Training Model
    add_heading_custom(doc, "5.3 Hasil Training Model", level=2)

    add_paragraph_custom(doc, "Training berhasil dilakukan untuk 6 kombinasi model dengan waktu sebagai berikut:")

    # Table: Training Time
    headers = ["Model", "Fitur", "Waktu Training"]
    rows = [
        ["Naive Bayes", "BoW", "[NILAI] detik"],
        ["Naive Bayes", "TF-IDF", "[NILAI] detik"],
        ["Decision Tree", "BoW", "[NILAI] detik"],
        ["Decision Tree", "TF-IDF", "[NILAI] detik"],
        ["SVM", "BoW", "[NILAI] detik"],
        ["SVM", "TF-IDF", "[NILAI] detik"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_screenshot_placeholder(doc, "Grafik Perbandingan Waktu Training")

    # 5.4 Analisis Performa Model
    add_heading_custom(doc, "5.4 Analisis Performa Model", level=2)

    add_paragraph_custom(doc, "Hasil evaluasi performa seluruh model:")

    # Table: Model Performance
    headers = ["Model", "Accuracy", "Precision", "Recall", "F1-Score"]
    rows = [
        ["Naive Bayes + BoW", "[NILAI]", "[NILAI]", "[NILAI]", "[NILAI]"],
        ["Naive Bayes + TF-IDF", "[NILAI]", "[NILAI]", "[NILAI]", "[NILAI]"],
        ["Decision Tree + BoW", "[NILAI]", "[NILAI]", "[NILAI]", "[NILAI]"],
        ["Decision Tree + TF-IDF", "[NILAI]", "[NILAI]", "[NILAI]", "[NILAI]"],
        ["SVM + BoW", "[NILAI]", "[NILAI]", "[NILAI]", "[NILAI]"],
        ["SVM + TF-IDF", "[NILAI]", "[NILAI]", "[NILAI]", "[NILAI]"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Analisis per algoritma:", bold=True)

    add_paragraph_custom(doc, "Naive Bayes: [Analisis performa Naive Bayes, kelebihan dan kekurangan berdasarkan hasil]")
    add_paragraph_custom(doc, "Decision Tree: [Analisis performa Decision Tree, kelebihan dan kekurangan berdasarkan hasil]")
    add_paragraph_custom(doc, "SVM: [Analisis performa SVM, kelebihan dan kekurangan berdasarkan hasil]")

    add_paragraph_custom(doc, "Model Terbaik:", bold=True)
    add_paragraph_custom(doc, "Berdasarkan evaluasi, model terbaik adalah [NAMA MODEL] dengan F1-Score [NILAI]. Model ini dipilih karena [ALASAN].")

    add_screenshot_placeholder(doc, "Grafik Perbandingan Performa Semua Model")
    add_screenshot_placeholder(doc, "Confusion Matrix Model Terbaik")

    # 5.5 Analisis Perbandingan BoW vs TF-IDF
    add_heading_custom(doc, "5.5 Analisis Perbandingan BoW vs TF-IDF", level=2)

    add_paragraph_custom(doc, "Perbandingan performa antara fitur BoW dan TF-IDF:")

    # Table: BoW vs TF-IDF
    headers = ["Algoritma", "F1 (BoW)", "F1 (TF-IDF)", "Selisih", "Lebih Baik"]
    rows = [
        ["Naive Bayes", "[NILAI]", "[NILAI]", "[NILAI]", "[BoW/TF-IDF]"],
        ["Decision Tree", "[NILAI]", "[NILAI]", "[NILAI]", "[BoW/TF-IDF]"],
        ["SVM", "[NILAI]", "[NILAI]", "[NILAI]", "[BoW/TF-IDF]"]
    ]
    add_table(doc, headers, rows)
    doc.add_paragraph()

    add_paragraph_custom(doc, "Analisis:")
    analysis_points = [
        "[Analisis mengapa BoW/TF-IDF lebih baik untuk algoritma tertentu]",
        "[Analisis pengaruh pembobotan TF-IDF terhadap klasifikasi]",
        "[Rekomendasi penggunaan metode fitur berdasarkan hasil]"
    ]
    add_bullet_list(doc, analysis_points)

    add_screenshot_placeholder(doc, "Grafik Perbandingan BoW vs TF-IDF untuk Setiap Algoritma")

def create_bab6_kesimpulan(doc):
    """Create BAB VI - KESIMPULAN DAN SARAN."""
    add_heading_custom(doc, "BAB VI\nKESIMPULAN DAN SARAN", level=1)

    # 6.1 Kesimpulan
    add_heading_custom(doc, "6.1 Kesimpulan", level=2)

    add_paragraph_custom(doc, "Berdasarkan hasil penelitian dan analisis yang telah dilakukan, dapat diambil kesimpulan sebagai berikut:")

    conclusions = [
        "Pipeline preprocessing teks bahasa Indonesia berhasil diimplementasikan dengan lima tahapan: case folding, cleaning, tokenisasi, stopword removal, dan stemming menggunakan Sastrawi. Proses ini berhasil mengurangi noise dan menormalisasi teks untuk analisis lebih lanjut.",

        "Ekstraksi fitur menggunakan Bag of Words dan TF-IDF berhasil menghasilkan representasi numerik dari teks. TF-IDF memberikan pembobotan yang lebih baik dengan mempertimbangkan kepentingan relatif kata dalam dokumen.",

        "Dari tiga algoritma yang diuji (Naive Bayes, Decision Tree, dan SVM), [NAMA MODEL] menunjukkan performa terbaik dengan F1-Score [NILAI] menggunakan fitur [BoW/TF-IDF].",

        "[Perbandingan BoW vs TF-IDF] - metode [BoW/TF-IDF] secara umum memberikan hasil yang lebih baik untuk klasifikasi sentimen pada dataset yang digunakan.",

        "Aplikasi web berbasis Streamlit berhasil dibangun dengan fitur lengkap meliputi upload dataset, preprocessing, ekstraksi fitur, training model, evaluasi, dan prediksi teks baru.",

        "Sistem klasifikasi yang dikembangkan dapat digunakan sebagai dasar untuk aplikasi analisis sentimen bahasa Indonesia dengan tingkat akurasi yang memadai."
    ]
    add_numbered_list(doc, conclusions)

    # 6.2 Saran
    add_heading_custom(doc, "6.2 Saran", level=2)

    add_paragraph_custom(doc, "Untuk pengembangan lebih lanjut, disarankan:")

    suggestions = [
        "Menggunakan dataset yang lebih besar dan beragam untuk meningkatkan generalisasi model.",
        "Mengeksplorasi teknik deep learning seperti LSTM, CNN, atau Transformer (BERT Indonesia) untuk perbandingan dengan metode tradisional.",
        "Mengimplementasikan word embedding seperti Word2Vec atau FastText untuk representasi fitur yang lebih kaya semantik.",
        "Menambahkan fitur aspect-based sentiment analysis untuk analisis yang lebih detail.",
        "Mengoptimalkan hyperparameter menggunakan teknik seperti Grid Search atau Random Search.",
        "Mengimplementasikan model ensemble untuk meningkatkan performa klasifikasi.",
        "Menambahkan fitur real-time sentiment analysis dari media sosial menggunakan API.",
        "Mengembangkan REST API untuk integrasi dengan sistem lain."
    ]
    add_numbered_list(doc, suggestions)

def create_daftar_pustaka(doc):
    """Create DAFTAR PUSTAKA."""
    add_heading_custom(doc, "DAFTAR PUSTAKA", level=1)

    references = [
        'Bird, S., Klein, E., & Loper, E. (2009). Natural Language Processing with Python. O\'Reilly Media.',

        'Jurafsky, D., & Martin, J. H. (2023). Speech and Language Processing (3rd ed.). Stanford University.',

        'Manning, C. D., Raghavan, P., & Schutze, H. (2008). Introduction to Information Retrieval. Cambridge University Press.',

        'Aggarwal, C. C., & Zhai, C. (2012). Mining Text Data. Springer.',

        'Liu, B. (2012). Sentiment Analysis and Opinion Mining. Morgan & Claypool Publishers.',

        'Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research, 12, 2825-2830.',

        'Asian, J., Williams, H. E., & Tahaghoghi, S. M. (2005). Stemming Indonesian. Proceedings of the 28th Australasian Conference on Computer Science.',

        'Tala, F. Z. (2003). A Study of Stemming Effects on Information Retrieval in Bahasa Indonesia. M.Sc. Thesis, University of Amsterdam.',

        'Sastrawi. (2023). Sastrawi - Indonesian Stemmer. GitHub Repository. https://github.com/sastrawi/sastrawi',

        'NLTK Project. (2023). Natural Language Toolkit Documentation. https://www.nltk.org/',

        'Streamlit. (2023). Streamlit Documentation. https://docs.streamlit.io/',

        'Scikit-learn Developers. (2023). Scikit-learn User Guide. https://scikit-learn.org/stable/user_guide.html'
    ]

    for i, ref in enumerate(references, 1):
        p = doc.add_paragraph()
        p.paragraph_format.left_indent = Cm(1)
        p.paragraph_format.first_line_indent = Cm(-1)
        run = p.add_run(f"[{i}] {ref}")
        run.font.name = 'Times New Roman'
        run.font.size = Pt(12)
        set_paragraph_format(p, space_after=8)

def main():
    """Main function to generate the document."""
    print("=" * 60)
    print("GENERATE LAPORAN UAS - NLP TEXT CLASSIFICATION")
    print("=" * 60)

    # Create document
    doc = Document()

    # Set margins
    set_document_margins(doc)

    # Set default font for styles
    style = doc.styles['Normal']
    style.font.name = 'Times New Roman'
    style.font.size = Pt(12)

    print("\n[1/9] Membuat Cover Page...")
    create_cover_page(doc)
    add_page_break(doc)

    print("[2/9] Membuat Daftar Isi...")
    create_daftar_isi(doc)
    add_page_break(doc)

    print("[3/9] Membuat BAB I - Pendahuluan...")
    create_bab1_pendahuluan(doc)
    add_page_break(doc)

    print("[4/9] Membuat BAB II - Landasan Teori...")
    create_bab2_landasan_teori(doc)
    add_page_break(doc)

    print("[5/9] Membuat BAB III - Metodologi...")
    create_bab3_metodologi(doc)
    add_page_break(doc)

    print("[6/9] Membuat BAB IV - Implementasi...")
    create_bab4_implementasi(doc)
    add_page_break(doc)

    print("[7/9] Membuat BAB V - Hasil dan Analisis...")
    create_bab5_hasil_analisis(doc)
    add_page_break(doc)

    print("[8/9] Membuat BAB VI - Kesimpulan dan Saran...")
    create_bab6_kesimpulan(doc)
    add_page_break(doc)

    print("[9/9] Membuat Daftar Pustaka...")
    create_daftar_pustaka(doc)

    # Save document
    output_path = "docs/Laporan_UAS_NLP_Klasifikasi_Teks.docx"

    # Create docs folder if not exists
    os.makedirs("docs", exist_ok=True)

    doc.save(output_path)

    print("\n" + "=" * 60)
    print("LAPORAN BERHASIL DIBUAT!")
    print("=" * 60)
    print(f"\nFile tersimpan di: {output_path}")
    print("\nCatatan:")
    print("- Silakan isi placeholder [NILAI] dengan data aktual")
    print("- Tambahkan screenshot di tempat yang ditandai")
    print("- Isi [NAMA MAHASISWA] dan [NIM] di cover page")
    print("- Review dan sesuaikan konten sesuai kebutuhan")
    print("=" * 60)

if __name__ == "__main__":
    main()

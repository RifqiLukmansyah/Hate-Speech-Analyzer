import streamlit as st
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel
import numpy as np
import nltk
import re

# =======================================================================
# == BAGIAN 1: DEFINISI MODEL (ARSITEKTUR LENGKAP)                     ==
# =======================================================================

class AttentionPooling(nn.Module):
    """Kelas bantuan untuk attention pooling."""
    def __init__(self, input_dim):
        super().__init__()
        self.attention = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, inputs, mask):
        scores = self.attention(inputs).squeeze(-1)
        scores = scores.masked_fill(mask == 0, -1e9)
        weights = torch.softmax(scores, dim=1)
        context = torch.sum(inputs * weights.unsqueeze(-1), dim=1)
        return context


class IndoBERTweetBiGRU(nn.Module):
    """
    Model IndoBERTweet dengan BiGRU dan berbagai pooling method.
    Arsitektur: BERT -> BiGRU -> Pooling -> Fully Connected
    """
    def __init__(self, model_name, hidden_size, num_classes, pooling_method='max', loss_function_name='BCEWithLogitsLoss'):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        self.pooling_method = pooling_method.lower()
        self.loss_function_name = loss_function_name
        
        # BiGRU layer
        self.gru = nn.GRU(
            input_size=self.bert.config.hidden_size,
            hidden_size=hidden_size,
            batch_first=True,
            bidirectional=True
        )

        # Tentukan ukuran input untuk FC layer berdasarkan pooling method
        if self.pooling_method in ['max', 'mean', 'last_hidden', 'attention', 'last_token']:
            fc_input_size = hidden_size * 2
        elif self.pooling_method in ['mean_max', 'first_last']:
            fc_input_size = hidden_size * 4
        elif self.pooling_method == 'cls_gru':
            fc_input_size = hidden_size * 2 + self.bert.config.hidden_size
        else:
            raise ValueError(f"Pooling method '{self.pooling_method}' tidak dikenal.")
        
        self.fc = nn.Linear(fc_input_size, num_classes)
        
        # Attention pooling jika diperlukan
        if self.pooling_method == 'attention':
            self.attn_pool = AttentionPooling(hidden_size * 2)
            
        # Pilih aktivasi akhir berdasarkan loss function
        if loss_function_name == 'BCELoss':
            self.final_activation = nn.Sigmoid()
        else:
            self.final_activation = nn.Identity()

    def forward(self, input_ids, attention_mask):
        # BERT encoding
        outputs = self.bert(input_ids, attention_mask=attention_mask)
        sequence_output = outputs[0]
        
        # GRU processing
        gru_output, hidden = self.gru(sequence_output)
        
        # Pooling berdasarkan method yang dipilih
        if self.pooling_method == 'max':
            pooled_output, _ = torch.max(gru_output, dim=1)
            
        elif self.pooling_method == 'mean':
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(gru_output.size()).float()
            sum_embeddings = torch.sum(gru_output * input_mask_expanded, dim=1)
            sum_mask = input_mask_expanded.sum(dim=1).clamp(min=1e-9)
            pooled_output = sum_embeddings / sum_mask
            
        elif self.pooling_method == 'last_hidden':
            pooled_output = torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1)
            
        elif self.pooling_method == 'mean_max':
            input_mask_expanded = attention_mask.unsqueeze(-1).expand(gru_output.size()).float()
            sum_embeddings = torch.sum(gru_output * input_mask_expanded, dim=1)
            sum_mask = input_mask_expanded.sum(dim=1).clamp(min=1e-9)
            mean_pooled = sum_embeddings / sum_mask
            masked_hidden_state = gru_output.masked_fill(input_mask_expanded == 0, -1e9)
            max_pooled, _ = torch.max(masked_hidden_state, dim=1)
            pooled_output = torch.cat((mean_pooled, max_pooled), dim=1)
            
        elif self.pooling_method == 'attention':
            pooled_output = self.attn_pool(gru_output, attention_mask)
            
        elif self.pooling_method == 'cls_gru':
            cls_output = sequence_output[:, 0, :]
            gru_pooled = gru_output.mean(dim=1)
            pooled_output = torch.cat((gru_pooled, cls_output), dim=1)
            
        elif self.pooling_method == 'first_last':
            first_hidden = gru_output[:, 0, :]
            last_hidden = gru_output[:, -1, :]
            pooled_output = torch.cat((first_hidden, last_hidden), dim=1)
            
        elif self.pooling_method == 'last_token':
            pooled_output = gru_output[:, -1, :]

        # Fully connected layer
        logits = self.fc(pooled_output)
        
        # Aktivasi akhir
        final_output = self.final_activation(logits)
        return final_output


# =======================================================================
# == BAGIAN 2: KONFIGURASI DAN HELPER FUNCTIONS                        ==
# =======================================================================

# Daftar label
LABEL_COLUMNS = [
    'HS', 'Abusive', 'HS_Individual', 'HS_Group', 'HS_Religion', 
    'HS_Race', 'HS_Physical', 'HS_Gender', 'HS_Other', 'HS_Weak', 
    'HS_Moderate', 'HS_Strong', 'PS'
]

# Kategorisasi label
NEGATIVE_LABELS = [
    'HS', 'Abusive', 'HS_Individual', 'HS_Group', 'HS_Religion', 
    'HS_Race', 'HS_Physical', 'HS_Gender', 'HS_Other', 
    'HS_Weak', 'HS_Moderate', 'HS_Strong'
]

POSITIVE_LABELS = ['PS']  # Positive Sentiment

# Konfigurasi model - SESUAIKAN DENGAN MODEL ANDA
MODEL_CONFIG = {
    'model': {
        'name': r'C:\programming\hsal indobertweet\indobertweet-base-uncased',
        'hidden_size': 256,
        'num_classes': 13,
        'pooling_method': 'cls_gru',
    },
    'loss_function': {
        'name': 'BCELoss'
    }
}

MODEL_PATH = r"C:\programming\final_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


@st.cache_resource
def download_nltk_punkt():
    """Mengunduh tokenizer kalimat NLTK."""
    try:
        nltk.data.find('tokenizers/punkt_tab')
    except LookupError:
        st.info("Mengunduh NLTK 'punkt_tab' untuk tokenisasi kalimat...")
        try:
            nltk.download('punkt_tab')
            st.success("NLTK 'punkt_tab' berhasil diunduh.")
        except:
            pass
    
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        try:
            nltk.download('punkt')
        except:
            pass


@st.cache_resource
def load_model_and_tokenizer():
    """Memuat model dan tokenizer yang sudah di-cache."""
    # Load tokenizer
    try:
        tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG['model']['name'])
    except Exception as e:
        try:
            tokenizer = AutoTokenizer.from_pretrained('indolem/indobertweet-base-uncased')
        except Exception as e2:
            return None, None
    
    # Inisialisasi model
    model = IndoBERTweetBiGRU(
        model_name=MODEL_CONFIG['model']['name'],
        hidden_size=MODEL_CONFIG['model']['hidden_size'],
        num_classes=MODEL_CONFIG['model']['num_classes'],
        pooling_method=MODEL_CONFIG['model']['pooling_method'],
        loss_function_name=MODEL_CONFIG['loss_function']['name']
    )
    
    # Load model weights
    try:
        checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(checkpoint)
    except:
        return None, None

    model.to(DEVICE)
    model.eval()
    return model, tokenizer


def preprocess_text(text, tokenizer):
    """Tokenisasi satu kalimat."""
    return tokenizer.encode_plus(
        text,
        add_special_tokens=True,
        max_length=128,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )


def predict_sentence(sentence, model, tokenizer, threshold=0.5):
    """
    Menjalankan prediksi pada satu kalimat.
    LOGIKA BARU: Jika ada label negatif di atas threshold, PS diabaikan.
    """
    if not sentence.strip():
        return [], [], {}

    # Preprocess
    inputs = preprocess_text(sentence, tokenizer)
    input_ids = inputs['input_ids'].to(DEVICE)
    attention_mask = inputs['attention_mask'].to(DEVICE)

    # Predict
    with torch.no_grad():
        outputs = model(input_ids, attention_mask)

    # Post-process
    loss_name = MODEL_CONFIG['loss_function']['name']
    
    if loss_name in ['BCEWithLogitsLoss', 'MultiLabelSoftMarginLoss']:
        probs = torch.sigmoid(outputs).cpu().numpy().flatten()
    else:
        probs = outputs.cpu().numpy().flatten()

    # Terapkan threshold
    predictions = (probs >= threshold).astype(int)
    
    negative_labels = []
    positive_labels = []
    label_probabilities = {}
    
    # Kumpulkan semua label dan probabilitas
    for i, label in enumerate(LABEL_COLUMNS):
        label_probabilities[label] = probs[i]
        if predictions[i] == 1:
            if label in NEGATIVE_LABELS:
                negative_labels.append(label)
            elif label in POSITIVE_LABELS:
                positive_labels.append(label)
    
    # LOGIKA BARU: Jika ada label negatif terdeteksi, hapus PS
    if negative_labels and positive_labels:
        positive_labels = []  # Hapus PS karena ada hate speech
        
    return negative_labels, positive_labels, label_probabilities


def split_into_sentences(text):
    """Split teks menjadi kalimat dengan fallback method."""
    try:
        sentences = nltk.sent_tokenize(text, language='indonesian')
        return sentences
    except Exception as e:
        sentences = re.split(r'(?<=[.!?])\s+', text)
        sentences = [s.strip() for s in sentences if s.strip()]
        return sentences


# =======================================================================
# == BAGIAN 3: STREAMLIT UI                                            ==
# =======================================================================

st.set_page_config(
    page_title="Hate Speech Analyzer",
    layout="wide",
    initial_sidebar_state="collapsed",
    page_icon="🛡️"
)

# Custom CSS
st.markdown("""
<style>
    /* Hide sidebar */
    [data-testid="stSidebar"] {
        display: none;
    }
    
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        margin-bottom: 2rem;
        color: white;
    }
    .main-header h1 {
        margin: 0;
        font-size: 2.5rem;
        font-weight: 700;
    }
    .main-header p {
        margin: 0.5rem 0 0 0;
        font-size: 1.1rem;
        opacity: 0.9;
    }
    .card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        margin-bottom: 1rem;
    }
    .sentence-card {
        background: #f8f9fa;
        border-left: 4px solid #667eea;
        border-radius: 8px;
        padding: 1rem;
        margin: 1rem 0;
    }
    .negative-card {
        border-left-color: #dc3545;
    }
    .positive-card {
        border-left-color: #28a745;
    }
    .neutral-card {
        border-left-color: #6c757d;
    }
    .metric-box {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        margin: 0.5rem 0;
    }
    .metric-box h3 {
        margin: 0;
        font-size: 2rem;
    }
    .metric-box p {
        margin: 0.5rem 0 0 0;
        font-size: 0.9rem;
        opacity: 0.9;
    }
    .stButton>button {
        width: 100%;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem;
        font-size: 1.1rem;
        font-weight: 600;
        border-radius: 8px;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="main-header">
    <h1>🛡️ Hate Speech Analyzer</h1>
    <p>by Rifqi Lukmansyah</p>
</div>
""", unsafe_allow_html=True)

st.markdown("""
<div style="background: #e3f2fd; padding: 1rem; border-radius: 8px; margin-bottom: 1.5rem;">
    <p style="margin: 0; color: #1565c0;">
        <strong>ℹ️ Cara Kerja:</strong> Aplikasi ini menganalisis setiap kalimat secara individual.
    </p>
</div>
""", unsafe_allow_html=True)

# Tabel Panduan Label
st.markdown("### 📋 Panduan Label")
st.markdown("""
<div style="background: white; padding: 1.5rem; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.1); margin: 1rem 0;">
    <table style="width: 100%; border-collapse: collapse;">
        <thead>
            <tr style="background: #1e5064;">
                <th style="padding: 1rem; text-align: left; font-weight: 600; font-size: 1.1rem; color: white; border: 2px solid #1e5064; width: 20%;">LABEL</th>
                <th style="padding: 1rem; text-align: left; font-weight: 600; font-size: 1.1rem; color: white; border: 2px solid #1e5064; width: 80%;">PENGERTIAN</th>
            </tr>
        </thead>
        <tbody>
            <tr style="background: white;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Kalimat mengandung ujaran kebencian</td>
            </tr>
            <tr style="background: #fef5e7;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">Abusive</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Kalimat mengandung bahasa kasar</td>
            </tr>
            <tr style="background: white;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Individual</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian tertuju pada individu</td>
            </tr>
            <tr style="background: #fef5e7;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Group</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian tertuju pada kelompok</td>
            </tr>
            <tr style="background: white;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Religion</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian tertuju pada agama</td>
            </tr>
            <tr style="background: #fef5e7;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Race</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian tertuju pada ras</td>
            </tr>
            <tr style="background: white;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Physical</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian tertuju pada fisik</td>
            </tr>
            <tr style="background: #fef5e7;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Gender</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian tertuju pada jenis kelamin</td>
            </tr>
            <tr style="background: white;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Other</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian yang tidak memenuhi kategori-kategori yang telah disebutkan</td>
            </tr>
            <tr style="background: #fef5e7;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Weak</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian berintensitas ringan</td>
            </tr>
            <tr style="background: white;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Moderate</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian berintensitas sedang</td>
            </tr>
            <tr style="background: #fef5e7;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">HS_Strong</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Ujaran kebencian berintensitas tinggi</td>
            </tr>
            <tr style="background: white;">
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; font-weight: 600; color: #000;">PS</td>
                <td style="padding: 0.75rem 1rem; border: 1px solid #444; color: #000;">Kalimat bersifat netral atau positif</td>
            </tr>
        </tbody>
    </table>
</div>
""", unsafe_allow_html=True)

st.markdown("---")

# Download NLTK
download_nltk_punkt()

# Load Model
model, tokenizer = load_model_and_tokenizer()

if model and tokenizer:
    # UI Layout - VERTICAL (Atas-Bawah)
    
    # BAGIAN INPUT
    st.markdown("### 📝 Input Teks")
    text_input = st.text_area(
        "Masukkan paragraf yang ingin dianalisis:", 
        height=200, 
        placeholder="Contoh:\n\nDia adalah pemain yang sangat buruk sekali!\nSaya sangat benci orang seperti itu.\nTerima kasih atas kerjasamanya.",
        help="Pisahkan dengan titik (.) untuk kalimat yang berbeda"
    )
    
    # BAGIAN PENGATURAN
    col_setting1, col_setting2 = st.columns([3, 1])
    with col_setting1:
        threshold = st.slider(
            "⚙️ Threshold Prediksi", 
            min_value=0.1, 
            max_value=0.9, 
            value=0.5, 
            step=0.05,
            help="Nilai minimum probabilitas untuk mendeteksi label (lebih tinggi = lebih ketat)"
        )
    with col_setting2:
        st.markdown("<br>", unsafe_allow_html=True)
        clear_button = st.button("🗑️ Hapus", use_container_width=True, help="Hapus teks")
    
    process_button = st.button("🔍 Analisis Teks", type="primary", use_container_width=True)
    
    st.markdown("---")
    
    # BAGIAN HASIL ANALISIS
    st.markdown("### 📊 Hasil Analisis")
    
    if clear_button:
        st.rerun()
    
    if process_button and text_input:
        with st.spinner("🔄 Menganalisis kalimat..."):
            sentences = split_into_sentences(text_input)
            
            if not sentences:
                st.warning("⚠️ Tidak ada kalimat yang terdeteksi.")
            else:
                # Summary metrics
                total_negative = 0
                total_positive = 0
                total_neutral = 0
                
                # First pass untuk menghitung statistik
                results = []
                for sentence in sentences:
                    cleaned = re.sub(r'\s+', ' ', sentence).strip()
                    if cleaned:
                        neg, pos, probs = predict_sentence(cleaned, model, tokenizer, threshold)
                        results.append((cleaned, neg, pos, probs))
                        if neg:
                            total_negative += 1
                        elif pos:
                            total_positive += 1
                        else:
                            total_neutral += 1
                
                # Display summary
                st.markdown("#### 📈 Ringkasan")
                col_m1, col_m2 = st.columns(2)
                with col_m1:
                    st.markdown(f"""
                    <div class="metric-box" style="background: linear-gradient(135deg, #dc3545 0%, #c82333 100%);">
                        <h3>{total_negative}</h3>
                        <p>Negatif</p>
                    </div>
                    """, unsafe_allow_html=True)
                with col_m2:
                    st.markdown(f"""
                    <div class="metric-box" style="background: linear-gradient(135deg, #28a745 0%, #218838 100%);">
                        <h3>{total_positive}</h3>
                        <p>Positif atau Netral</p>
                    </div>
                    """, unsafe_allow_html=True)
                
                st.markdown("---")
                st.markdown("#### 🔍 Analisis Detail")
                
                # Display hasil
                for i, (cleaned, neg_labels, pos_labels, label_probs) in enumerate(results):
                    # Tentukan tipe card
                    card_class = "neutral-card"
                    if neg_labels:
                        card_class = "negative-card"
                        status_icon = "🚨"
                        status_text = "NEGATIF"
                        status_color = "#dc3545"
                    elif pos_labels:
                        card_class = "positive-card"
                        status_icon = "✨"
                        status_text = "POSITIF"
                        status_color = "#28a745"
                    else:
                        status_icon = "ℹ️"
                        status_text = "NETRAL"
                        status_color = "#6c757d"
                    
                    st.markdown(f"""
                    <div class="sentence-card {card_class}">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 0.5rem;">
                            <strong style="color: #495057;">Kalimat {i+1}</strong>
                            <span style="background: {status_color}; color: white; padding: 0.25rem 0.75rem; 
                                         border-radius: 20px; font-size: 0.85rem; font-weight: 600;">
                                {status_icon} {status_text}
                            </span>
                        </div>
                        <p style="color: #212529; margin: 0.5rem 0; font-size: 1rem; line-height: 1.6;">
                            "{cleaned}"
                        </p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Tampilkan label
                    if neg_labels:
                        tags = " ".join([f'<span style="background: #dc3545; color: white; padding: 0.25rem 0.5rem; '
                                       f'border-radius: 5px; font-size: 0.85rem; margin: 0.2rem; display: inline-block;">'
                                       f'{label}</span>' for label in neg_labels])
                        st.markdown(f'<div style="margin: 0.5rem 0;">{tags}</div>', unsafe_allow_html=True)
                    
                    elif pos_labels:
                        tags = " ".join([f'<span style="background: #28a745; color: white; padding: 0.25rem 0.5rem; '
                                       f'border-radius: 5px; font-size: 0.85rem; margin: 0.2rem; display: inline-block;">'
                                       f'{label}</span>' for label in pos_labels])
                        st.markdown(f'<div style="margin: 0.5rem 0;">{tags}</div>', unsafe_allow_html=True)
                    
                    # Expander untuk detail
                    with st.expander(f"📊 Detail Probabilitas Kalimat {i+1}"):
                        sorted_probs = sorted(label_probs.items(), key=lambda x: x[1], reverse=True)
                        
                        for label, prob in sorted_probs[:5]:  # Top 5 saja
                            label_emoji = '✨' if label == 'PS' else '🚨' if label in NEGATIVE_LABELS else '⚪'
                            
                            # Indikator jika PS diabaikan
                            label_display = label
                            if label == 'PS' and neg_labels and prob >= threshold:
                                label_display += " (diabaikan)"
                            
                            col_l1, col_l2 = st.columns([3, 1])
                            with col_l1:
                                st.write(f"{label_emoji} {label_display}")
                            with col_l2:
                                st.write(f"{prob:.1%}")
                            st.progress(float(prob))
                    
                    st.markdown("<br>", unsafe_allow_html=True)

    elif process_button:
        st.warning("⚠️ Silakan masukkan teks terlebih dahulu.")
    else:
        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #6c757d;">
            <h3>👆 Masukkan teks di atas</h3>
            <p>Lalu klik tombol "Analisis Teks"</p>
        </div>
        """, unsafe_allow_html=True)

else:
    st.error("❌ Gagal memuat model. Silakan periksa konfigurasi.")
    st.info("""
    **Tips troubleshooting:**
    1. Pastikan path model benar
    2. Verifikasi `pooling_method` sesuai dengan training
    3. Cek `hidden_size` dan `loss_function` name
    4. Pastikan file model (.pth) ada dan tidak corrupt
    """)
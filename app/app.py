import gradio as gr
import torch
import torch.nn as nn
from pythainlp.tokenize import word_tokenize
from torchtext.data.utils import get_tokenizer
from model_architecture import Encoder, Decoder, Seq2Seq, AdditiveAttention # ดึง Class มาจากไฟล์เมื่อกี้

# ==========================================
# 1. Config & Setup
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_PATH = '../model/model_Additive_Attention.pt' # เช็ค Path ดีๆ นะครับ
VOCAB_PATH = '../model/vocab.pt'

# Hyperparameters (ต้องตรงกับตอนเทรนเป๊ะๆ!)
ENC_EMB_DIM = 256
DEC_EMB_DIM = 256
ENC_HID_DIM = 512
DEC_HID_DIM = 512
ENC_DROPOUT = 0.5
DEC_DROPOUT = 0.5

# ==========================================
# 2. Load Resources (Vocab & Model)
# ==========================================
print("⏳ Loading Vocabulary...")
vocab_data = torch.load(VOCAB_PATH, map_location=device)
vocab_th = vocab_data['vocab_th']
vocab_en = vocab_data['vocab_en']

INPUT_DIM = len(vocab_th)
OUTPUT_DIM = len(vocab_en)

print("⏳ Loading Model...")
# สร้างโครงสร้างบ้าน (Architecture)
attn = AdditiveAttention(ENC_HID_DIM, DEC_HID_DIM)
enc = Encoder(INPUT_DIM, ENC_EMB_DIM, ENC_HID_DIM, DEC_HID_DIM, ENC_DROPOUT)
dec = Decoder(OUTPUT_DIM, DEC_EMB_DIM, ENC_HID_DIM, DEC_HID_DIM, DEC_DROPOUT, attn)
model = Seq2Seq(enc, dec, device).to(device)

# ขนเฟอร์นิเจอร์เข้าบ้าน (Load Weights)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()
print("✅ Model Ready!")

# ==========================================
# 3. Helper Functions (Text Processing)
# ==========================================
# สร้าง Tokenizer (ต้องเหมือนตอนเทรน)
def tokenize_th(text):
    return word_tokenize(text, engine="newmm")

# Text Transform Pipeline
def text_transform_th(text):
    tokens = tokenize_th(text)
    unk_idx = vocab_th['<unk>']
    # แปลงคำเป็นตัวเลข
    idx_list = [vocab_th[token] if token in vocab_th else unk_idx for token in tokens]
    # เติม <sos>, <eos>
    idx_list = [vocab_th['<sos>']] + idx_list + [vocab_th['<eos>']]
    return torch.LongTensor(idx_list)

# ==========================================
# 4. Prediction Function
# ==========================================
def predict_translation(sentence):
    try:
        src_tensor = text_transform_th(sentence).unsqueeze(1).to(device)
        src_len = torch.LongTensor([src_tensor.shape[0]])

        with torch.no_grad():
            encoder_outputs, hidden = model.encoder(src_tensor, src_len)

        trg_indexes = [vocab_en['<sos>']]
        max_len = 50

        for i in range(max_len):
            trg_tensor = torch.LongTensor([trg_indexes[-1]]).to(device)
            with torch.no_grad():
                output, hidden, attention = model.decoder(trg_tensor, hidden, encoder_outputs)
            
            pred_token = output.argmax(1).item()
            trg_indexes.append(pred_token)
            if pred_token == vocab_en['<eos>']:
                break
        
        # แปลงตัวเลขกลับเป็นคำ
        trg_tokens = [vocab_en.lookup_token(i) for i in trg_indexes]
        
        # ตัด <sos>, <eos>
        result = [t for t in trg_tokens[1:] if t != '<eos>']
        return " ".join(result)
        
    except Exception as e:
        return f"Error: {str(e)}"

# ==========================================
# 5. Launch App
# ==========================================
interface = gr.Interface(
    fn=predict_translation,
    inputs=gr.Textbox(label="Thai Input", placeholder="ใส่ประโยคภาษาไทย..."),
    outputs=gr.Textbox(label="English Translation"),
    title="🇹🇭 Thai-English Translator (Additive Attention)",
    description="Machine Translation Assignment. Powered by PyTorch & Gradio.",
    examples=[["ฉันรักคุณ"], ["แมวกินปลา"], ["โรงเรียนของเราน่าอยู่"]]
)

if __name__ == "__main__":
    interface.launch()
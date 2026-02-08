# Import modules
from datasets import load_dataset
import torchtext
import torch
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence
from torchtext.data.utils import get_tokenizer
from pythainlp.tokenize import word_tokenize
import spacy
from torchtext.vocab import build_vocab_from_iterator
from pythainlp.util import normalize
import torch.nn as nn
import torch.nn.functional as F
import random
import time
import math
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from tqdm.auto import tqdm # ใช้ tqdm แบบ auto (สวยใน Notebook)
import pandas as pd

# The Encoder (ตัวอ่านภาษาไทย)
class Encoder(nn.Module):
    def __init__(self, input_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, emb_dim)
        
        # ใช้ GRU เพราะเทรนไวกว่า LSTM และประสิทธิภาพใกล้เคียงกัน 
        self.rnn = nn.GRU(emb_dim, enc_hid_dim, bidirectional = True)
        
        # FC layer เพื่อปรับ dimension ของ hidden state จาก Encoder ให้เข้ากับ Decoder
        self.fc = nn.Linear(enc_hid_dim * 2, dec_hid_dim)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, src, src_len):
        # src = [src len, batch size]
        
        embedded = self.dropout(self.embedding(src))
        # embedded = [src len, batch size, emb dim]
        
        # Pack sequence เพื่อให้ RNN ไม่ต้องประมวลผลส่วนที่เป็น <pad> (ช่วยเรื่องประสิทธิภาพ)
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, src_len.to('cpu'), enforce_sorted=False)
        
        packed_outputs, hidden = self.rnn(packed_embedded)
        
        # Unpack กลับมาเป็น output ปกติ
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs)
        # outputs = [src len, batch size, hid dim * num directions]
        # hidden = [n layers * num directions, batch size, hid dim]
        
        # เอา hidden state ตัวสุดท้ายของทั้ง forward และ backward มารวมกัน แล้วปรับ dimension
        hidden = torch.tanh(self.fc(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim = 1)))
        
        return outputs, hidden
    
# General Attention (Dot Product)
# Equation: e_i = s^T * h_i
class GeneralAttention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        # ปรับ dimension ของ encoder ให้เท่ากับ decoder ก่อน dot product
        self.attn = nn.Linear(enc_hid_dim * 2, dec_hid_dim)

    def forward(self, hidden, encoder_outputs):
        # hidden = [batch size, dec hid dim]
        # encoder_outputs = [src len, batch size, enc hid dim * 2]
        
        # ปรับ shape ของ encoder_outputs ให้เป็น batch first
        encoder_outputs = encoder_outputs.permute(1, 0, 2)
        # encoder_outputs = [batch size, src len, enc hid dim * 2]
        
        # ผ่าน Linear layer เพื่อเตรียม Dot product
        energy = self.attn(encoder_outputs) 
        # energy = [batch size, src len, dec hid dim]
        
        # เตรียม hidden state (query) สำหรับคูณ
        # เราต้องการ shape [batch size, dec hid dim, 1] เพื่อเอาไปคูณกับ energy
        hidden = hidden.unsqueeze(2)
        
        # Calculate Dot Product (Attention Score)
        # [b, s, d] x [b, d, 1] => [b, s, 1]
        attention = torch.bmm(energy, hidden).squeeze(2)
        # attention = [batch size, src len]
        
        return F.softmax(attention, dim=1)
    
# Additive Attention (Bahdanau)
# Equation: e_i = v^T * tanh(W1 * h_i + W2 * s)
class AdditiveAttention(nn.Module):
    def __init__(self, enc_hid_dim, dec_hid_dim):
        super().__init__()
        
        # W1 * h_i
        self.attn_in = nn.Linear(enc_hid_dim * 2, dec_hid_dim)
        # W2 * s
        self.attn_hid = nn.Linear(dec_hid_dim, dec_hid_dim)
        
        # v^T
        self.v = nn.Linear(dec_hid_dim, 1, bias = False)
        
    def forward(self, hidden, encoder_outputs):
        # hidden = [batch size, dec hid dim]
        # encoder_outputs = [src len, batch size, enc hid dim * 2]
        
        src_len = encoder_outputs.shape[0]
        
        # ทำ hidden ให้ซ้ำๆ กันเท่าจำนวน src_len
        hidden = hidden.unsqueeze(1).repeat(1, src_len, 1)
        # hidden = [batch size, src len, dec hid dim]
        
        encoder_outputs = encoder_outputs.permute(1, 0, 2)
        # encoder_outputs = [batch size, src len, enc hid dim * 2]
        
        # คำนวณ e_i = v * tanh(W1*h_i + W2*s)
        energy = torch.tanh(self.attn_in(encoder_outputs) + self.attn_hid(hidden))
        
        # attention = [batch size, src len]
        attention = self.v(energy).squeeze(2)
        
        return F.softmax(attention, dim=1)
    
# The Decoder
class Decoder(nn.Module):
    def __init__(self, output_dim, emb_dim, enc_hid_dim, dec_hid_dim, dropout, attention):
        super().__init__()
        
        self.output_dim = output_dim
        self.attention = attention # รับ module Attention ที่สร้างมาก่อนหน้า
        
        self.embedding = nn.Embedding(output_dim, emb_dim)
        self.rnn = nn.GRU(enc_hid_dim * 2 + emb_dim, dec_hid_dim)
        self.fc_out = nn.Linear(enc_hid_dim * 2 + dec_hid_dim + emb_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, input, hidden, encoder_outputs):
        # input = [batch size] (มาทีละคำ)
        # hidden = [batch size, dec hid dim]
        # encoder_outputs = [src len, batch size, enc hid dim * 2]
        
        input = input.unsqueeze(0)
        # input = [1, batch size]
        
        embedded = self.dropout(self.embedding(input))
        # embedded = [1, batch size, emb dim]
        
        # -----------------------------------------------
        # เรียกใช้ Attention Mechanism ตรงนี้
        # a = [batch size, src len]
        a = self.attention(hidden, encoder_outputs)
        # -----------------------------------------------
        
        a = a.unsqueeze(1)
        # a = [batch size, 1, src len]
        
        encoder_outputs = encoder_outputs.permute(1, 0, 2)
        # encoder_outputs = [batch size, src len, enc hid dim * 2]
        
        # เอา Attention weight ไปคูณกับ Encoder output เพื่อหา Context Vector (weighted sum)
        weighted = torch.bmm(a, encoder_outputs)
        # weighted = [batch size, 1, enc hid dim * 2]
        
        weighted = weighted.permute(1, 0, 2)
        # weighted = [1, batch size, enc hid dim * 2]
        
        # เอาคำปัจจุบัน (embedded) + บริบทที่สนใจ (weighted) ส่งเข้า RNN
        rnn_input = torch.cat((embedded, weighted), dim = 2)
        
        output, hidden = self.rnn(rnn_input, hidden.unsqueeze(0))
        
        embedded = embedded.squeeze(0)
        output = output.squeeze(0)
        weighted = weighted.squeeze(0)
        
        # ทำ Prediction
        prediction = self.fc_out(torch.cat((output, weighted, embedded), dim = 1))
        
        return prediction, hidden.squeeze(0), a.squeeze(1) # คืนค่า a (attention map) ออกมาด้วยสำหรับ Task 3
    
# Seq2Seq Model 
class Seq2Seq(nn.Module):
    def __init__(self, encoder, decoder, device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device = device
        
    def forward(self, src, trg, teacher_forcing_ratio = 0.5):
        # src = [src len, batch size]
        # trg = [trg len, batch size]
        
        batch_size = src.shape[1]
        trg_len = trg.shape[0]
        trg_vocab_size = self.decoder.output_dim
        
        # เตรียมที่เก็บผลลัพธ์
        outputs = torch.zeros(trg_len, batch_size, trg_vocab_size).to(self.device)
        
        # เก็บ attention map เพื่อเอาไปพลอตกราฟใน Task 3
        # attentions = [trg len-1, batch size, src len]
        # (จะเก็บไว้ใช้วิเคราะห์ทีหลัง)
        
        encoder_outputs, hidden = self.encoder(src, src_len=torch.tensor([src.shape[0]]*batch_size)) # Simplified src_len
        
        # input ตัวแรก = <sos>
        input = trg[0,:]
        
        for t in range(1, trg_len):
            # ส่ง input, hidden, encoder_outputs ไปให้ Decoder
            # รับ attention map (a) กลับมาด้วย
            output, hidden, a = self.decoder(input, hidden, encoder_outputs)
            
            outputs[t] = output
            
            # Teacher Forcing: ตัดสินใจว่าจะใช้คำเฉลยจริง หรือคำที่โมเดลทายมา เป็น input รอบถัดไป
            teacher_force = random.random() < teacher_forcing_ratio
            top1 = output.argmax(1) 
            input = trg[t] if teacher_force else top1
            
        return outputs
    

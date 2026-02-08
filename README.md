# **🇹🇭 Thai-English Neural Machine Translation (Seq2Seq with Attention) 🇬🇧**

This repository contains the implementation of a Neural Machine Translation (NMT) system capable of translating Thai sentences into English. The project compares two different Attention Mechanisms—**General (Luong) Attention** and **Additive (Bahdanau) Attention**—using a Sequence-to-Sequence (Seq2Seq) architecture built with PyTorch.

## 📂 Project Structure

```bash
├── app/                  # Web Application files (Gradio)
├── code_along/           # Practice notebooks
├── figure/               # Saved plots and screenshots
├── model/                # Saved model weights (.pt) and vocabulary
├── notebook/             # Main training notebooks (Jupyter)
└── README.md             # Project documentation
```

---

## 📊 Dataset Source & Acknowledgments

In this assignment, I utilize the **SCB_MT_ENTH_2020** dataset for training the machine translation model. This is a large-scale English-Thai corpus provided by SCB TechX.

* **Dataset Name:** SCB_MT_ENTH_2020
* **Source:** [Hugging Face Datasets: scb_mt_enth_2020](https://huggingface.co/datasets/scb_mt_enth_2020)
* **Developer:** SCB TechX
* **Sub-dataset used:** `enth` (General domain)

**Citation:**

> Lowphansirikul, L., Chareonsuk, L., Jantrakulchai, N., & Kosawat, K. (2020). scb_mt_enth_2020: A Large-Scale English-Thai Parallel Corpus. *arXiv preprint arXiv:2007.03541*.

### ✂️ Data Resampling (Subsampling)

The original dataset contains approximately **801,402 sentence pairs**, which is computationally expensive for this experimental scope. To facilitate faster experimentation and analysis within the assignment timeframe, I performed random subsampling:

* **Original Size:** ~801,402 pairs
* **Resampled Size:** **5,000 pairs** (Randomly selected with fixed seed)

---

## ⚙️ Data Preprocessing & Tokenization

Preprocessing is a critical step in Neural Machine Translation (NMT) to convert raw text into a format suitable for the model.

### 1. Text Normalization

* **English:** Converted to lowercase to reduce vocabulary size and handle case sensitivity.
* **Thai:** Removed excessive whitespace and invisible control characters.

### 2. Tokenization (Word Segmentation)

Since Thai is a *scriptio continua* language (written without spaces), specialized tokenization is required.

* **Thai (Source):** Utilized **PyThaiNLP** with the `newmm` (Maximum Matching) engine.
* **English (Target):** Utilized **spaCy** for robust tokenization.

### 3. Vocabulary Building

Built a vocabulary index for each language, including special tokens: `<unk>` (unknown), `<pad>` (padding), `<sos>` (start of sentence), and `<eos>` (end of sentence).

---

## 🧠 Model Architecture & Hyperparameters

The core architecture is a **Seq2Seq (Encoder-Decoder)** model with RNNs (GRU). I experimented with two attention mechanisms to handle the alignment between Thai and English words.

| Hyperparameter | Value | Description |
| --- | --- | --- |
| **Input Dimension** | `len(vocab_th)` | Size of Thai Vocabulary |
| **Output Dimension** | `len(vocab_en)` | Size of English Vocabulary |
| **Encoder Embedding** | 256 | Dimension of word vectors (Source) |
| **Decoder Embedding** | 256 | Dimension of word vectors (Target) |
| **Hidden Dimension** | 512 | Size of the hidden states in GRU |
| **Dropout** | 0.5 | Probability for Dropout layers |
| **Batch Size** | 64 | Number of samples per update |
| **Epochs** | 10 | Number of training passes |
| **Gradient Clip** | 1 | Max norm for gradient clipping |

---

## 📈 Experimental Results

### 1. Performance Comparison

The table below shows the best Loss and Perplexity (PPL) achieved by each model.

![alt text](figure/performance_table.png)

* **Additive Attention** achieved a slightly lower Validation Loss compared to General Attention, indicating better generalization on this specific subset of data.

### 2. Learning Curves

We tracked the Training and Validation Loss over 10 epochs.

![alt text](figure/val_loss_train_loss.png)

**Analysis:**

* Both models showed a significant decrease in Training Loss, proving they were learning effectively.
* **Overfitting:** Around Epoch 5, the Validation Loss started to plateau or slightly increase while Training Loss continued to drop. This is a classic sign of overfitting, which is expected given the small dataset size (5,000 samples) relative to the model complexity (Hidden Dim 512).

### 3. Attention Visualization

Below are the attention maps generated during translation.

**General Attention**

![alt text](figure/gen_attention_map.png)

**Additive Attention**

![alt text](figure/add_attention_map.png)

*Note: Due to the limited training data and short training duration, the attention alignment is not yet perfectly diagonal, but the model has begun to learn to focus on specific parts of the input sequence.*

---

## 🌐 Web Application (Gradio)

To demonstrate the model's capabilities, I developed a simple web interface using **Gradio**. Users can input Thai sentences, and the system (powered by the Additive Attention model) will generate English translations.

![alt text](figure/gradio_ui_app.png)

### How to Run the App

1. Navigate to the `app` directory.
2. Run the python script:
```bash
python app.py

```


3. Open the local URL provided in the terminal (e.g., `http://127.0.0.1:7860`).

---

## 🛠️ Libraries & Tools

* **PyTorch**: Deep Learning Framework
* **PyThaiNLP**: Thai Text Processing
* **spaCy**: English Text Processing
* **Hugging Face `datasets**`: Data Loading
* **Gradio**: Web Interface
* **Matplotlib / Pandas**: Visualization
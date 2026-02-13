# NLP Emotion Classification Project

> A comprehensive comparison of neural network architectures for text emotion classification

This project implements and compares three state-of-the-art deep learning approaches for classifying emotions in text: Fully Connected Neural Networks, Recurrent Neural Networks (LSTM/GRU), and fine-tuned Transformers.

---

## 📋 Table of Contents

- [Project Overview](#project-overview)
- [Dataset](#dataset)
- [Models](#models)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Results](#results)
- [Key Learnings](#key-learnings)
- [Resources](#resources)

---

## 🎯 Project Overview

### Objective
Train and compare different neural network architectures for emotion classification on Twitter text data.

### Emotions
- Joy 😊
- Sadness 😢
- Fear 😨
- Anger 😠
- Love ❤️
- Surprise 😲

### Models Implemented
1. **Fully Connected Neural Network (FCNN)** - Baseline using TF-IDF features
2. **Recurrent Neural Network (RNN)** - LSTM and GRU variants for sequence modeling
3. **Transformer** - Fine-tuned DistilBERT for state-of-the-art performance

---

## 📊 Dataset

**Source**: Twitter emotion dataset  
**Format**: `text;emotion` (semicolon-separated)

**Example**:
```
i feel so happy and excited today;joy
this situation makes me really sad;sadness
i am terrified of what might happen;fear
```

**Splits**:
- Training set: For model learning
- Test set: For model evaluation
- Validation set: For final verification (provided later)

---

## 🤖 Models

### 1. Fully Connected Neural Network (FCNN)

**Architecture**:
```
TF-IDF (5000 features)
    ↓
Dense(512) + ReLU + Dropout(0.5)
    ↓
Dense(256) + ReLU + Dropout(0.4)
    ↓
Dense(128) + ReLU + Dropout(0.3)
    ↓
Dense(6) + Softmax
```

**Key Features**:
- TF-IDF vectorization
- Bag-of-words approach
- Fast training and inference
- Good baseline performance

**Pros**: Simple, fast, interpretable  
**Cons**: Loses word order, no sequence understanding

---

### 2. Recurrent Neural Network (RNN)

**Architecture (LSTM)**:
```
Embedding(10000 vocab → 128 dim)
    ↓
Bidirectional LSTM(128)
    ↓
Bidirectional LSTM(64)
    ↓
Dense(64) + ReLU
    ↓
Dense(6) + Softmax
```

**Key Features**:
- Word embeddings learned from scratch
- Sequential processing with LSTM/GRU cells
- Bidirectional context
- Captures word order and dependencies

**Pros**: Understands sequences, maintains context  
**Cons**: Slower training, sequential processing bottleneck

---

### 3. Transformer (DistilBERT)

**Architecture**:
```
Pre-trained DistilBERT (66M parameters)
    ↓
[CLS] token representation
    ↓
Classification Head
    ↓
Dense(6) + Softmax
```

**Key Features**:
- Transfer learning from pre-trained model
- Self-attention mechanism
- Parallel processing
- Contextual word representations

**Pros**: State-of-the-art performance, pre-trained knowledge  
**Cons**: Computationally expensive, requires more memory

---

## 📁 Project Structure

```
emotion_classification/
│
├── data/
│   ├── train.txt                 # Training data
│   ├── test.txt                  # Test data
│   ├── validation.txt            # Validation data (added later)
│   ├── train_processed.csv       # Preprocessed training data
│   ├── test_processed.csv        # Preprocessed test data
│   └── label_encoder.pkl         # Label encoder
│
├── models/
│   ├── fcnn_model.keras          # Trained FCNN model
│   ├── lstm_model.keras          # Trained LSTM model
│   ├── gru_model.keras           # Trained GRU model
│   ├── transformer_model/        # Fine-tuned Transformer
│   ├── tfidf_vectorizer.pkl      # TF-IDF vectorizer
│   ├── tokenizer.pkl             # Word tokenizer for RNN
│   ├── fcnn_results.pkl          # FCNN results
│   ├── rnn_results.pkl           # RNN results
│   ├── transformer_results.pkl   # Transformer results
│   └── final_comparison.csv      # Model comparison
│
├── notebooks/
│   ├── 01_exploration.ipynb      # Data exploration & preprocessing
│   ├── 02_fcnn.ipynb            # FCNN implementation
│   ├── 03_rnn.ipynb             # RNN/LSTM/GRU implementation
│   ├── 04_transformer.ipynb      # Transformer fine-tuning
│   └── 05_comparison.ipynb       # Model comparison & analysis
│
├── requirements.txt              # Python dependencies
├── EXECUTION_GUIDE.md           # Detailed step-by-step guide
├── CONCEPTS_REFERENCE.md        # Quick concepts reference
├── report_template.md           # Report template
└── README.md                    # This file
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- 8GB RAM minimum (16GB recommended for Transformers)
- GPU (optional, but recommended for Transformer training)

### Installation

1. **Clone or download the project**:
   ```bash
   cd emotion_classification
   ```

2. **Create virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

4. **Prepare your data**:
   - Place your data files in the `data/` folder
   - Format: `text;emotion` per line

### Quick Start

Run the notebooks in order:

```bash
# 1. Data exploration
jupyter notebook notebooks/01_exploration.ipynb

# 2. Train FCNN
jupyter notebook notebooks/02_fcnn.ipynb

# 3. Train RNN
jupyter notebook notebooks/03_rnn.ipynb

# 4. Train Transformer
jupyter notebook notebooks/04_transformer.ipynb

# 5. Compare models
jupyter notebook notebooks/05_comparison.ipynb
```

**⏱️ Estimated Time**: 15-20 hours total

---

## 📈 Results

### Performance Comparison

| Model | Test Accuracy | Test Loss | Training Time |
|-------|--------------|-----------|---------------|
| FCNN | [Fill after training] | [Fill] | ~10 min |
| LSTM | [Fill after training] | [Fill] | ~20 min |
| GRU | [Fill after training] | [Fill] | ~15 min |
| Transformer | [Fill after training] | [Fill] | ~30 min |

*Times are approximate and depend on hardware*

### Key Findings

[Fill this section after completing all experiments]

1. **Best performing model**: [Model name]
   - Why: [Reason]

2. **Most efficient model**: [Model name]
   - Trade-off: [Analysis]

3. **Insights**:
   - [Key insight 1]
   - [Key insight 2]
   - [Key insight 3]

---

## 🎓 Key Learnings

### Technical Concepts Covered

1. **Text Preprocessing**:
   - TF-IDF vectorization
   - Word tokenization
   - Sequence padding
   - Subword tokenization (WordPiece)

2. **Neural Network Architectures**:
   - Fully connected layers
   - Recurrent units (LSTM, GRU)
   - Attention mechanisms
   - Transfer learning

3. **Training Techniques**:
   - Regularization (Dropout, Weight Decay)
   - Early stopping
   - Learning rate scheduling
   - Batch normalization

4. **Evaluation Methods**:
   - Accuracy, Precision, Recall, F1-Score
   - Confusion matrices
   - Learning curves
   - Error analysis

### Practical Skills Developed

- ✅ Data exploration and preprocessing
- ✅ Model architecture design
- ✅ Training and validation strategies
- ✅ Hyperparameter tuning
- ✅ Model comparison and selection
- ✅ Performance analysis and reporting

### Architecture Insights

**When to use each model**:

**FCNN**: 
- Quick prototyping
- Limited resources
- Baseline performance needed
- Word order not critical

**RNN/LSTM**:
- Sequential patterns important
- Moderate resources available
- Training from scratch
- Interpretable sequence processing

**Transformer**:
- Best performance required
- GPU available
- Transfer learning possible
- Complex language understanding needed

---

## 📚 Resources

### Documentation
- [TensorFlow/Keras Docs](https://www.tensorflow.org/api_docs)
- [PyTorch Docs](https://pytorch.org/docs/stable/index.html)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/index)

### Papers
- [Original Dataset Paper](https://aclanthology.org/D18-1404/)
- [Attention Is All You Need (Transformers)](https://arxiv.org/abs/1706.03762)
- [BERT: Pre-training of Deep Bidirectional Transformers](https://arxiv.org/abs/1810.04805)
- [DistilBERT](https://arxiv.org/abs/1910.01108)

### Tutorials
- [TensorFlow Text Classification](https://www.tensorflow.org/tutorials/keras/text_classification)
- [HuggingFace Fine-tuning](https://huggingface.co/docs/transformers/training)

---

## 🤝 Contributing

This is an educational project. Feel free to:
- Experiment with different architectures
- Try different hyperparameters
- Add new features or preprocessing techniques
- Improve documentation

---

## 📝 Citation

If you use this project for your coursework, please cite the original dataset:

```bibtex
@inproceedings{saravia-etal-2018-carer,
    title = "{CARER}: Contextualized Affect Representations for Emotion Recognition",
    author = "Saravia, Elvis  and
      Liu, Hsien-Chi Toby  and
      Huang, Yen-Hao  and
      Wu, Junlin  and
      Chen, Yi-Shin",
    booktitle = "Proceedings of the 2018 Conference on Empirical Methods in Natural Language Processing",
    year = "2018",
    url = "https://aclanthology.org/D18-1404",
}
```

---

## 📧 Contact

For questions about this project:
- Check the `EXECUTION_GUIDE.md` for detailed instructions
- Review `CONCEPTS_REFERENCE.md` for concept explanations
- Consult your course instructor

---

## 🎯 Project Checklist

Before submission, ensure:

- [ ] All notebooks run without errors
- [ ] All models are trained and saved
- [ ] Performance metrics are documented
- [ ] Visualizations are clear and labeled
- [ ] Report is complete and well-written
- [ ] Code is well-commented
- [ ] Validation results are included
- [ ] Comparison analysis is thorough
- [ ] Error analysis is insightful
- [ ] All questions are answered

---

## 🌟 Good Luck!

This project will give you hands-on experience with modern NLP techniques and deep learning architectures. Take your time to understand each concept, experiment with the code, and document your findings thoroughly.

**Remember**: Understanding WHY is more important than just getting results!

---

**Version**: 1.0  
**Last Updated**: [Current Date]  
**Course**: NLP Course - Graded Project

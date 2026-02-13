# NLP Emotion Classification - Project Report

**Course**: NLP Course  
**Date**: 10/02/2026  
**Student(s)**: Muzammil Akbar, Rumman Jamil

---

## Executive Summary

This project implements and compares three different neural network architectures for emotion classification on tweet data: Fully Connected Neural Network (FCNN), Recurrent Neural Network (LSTM/GRU), and a fine-tuned Transformer model (DistilBERT).

**Key Results**:
- Best Model: Transformer
- Best Accuracy: 0.9315
- All models successfully learned to classify emotions with varying degrees of success

---

## 1. Introduction

### 1.1 Problem Statement
Emotion classification in text is a crucial NLP task with applications in:
- Social media sentiment monitoring
- Customer feedback analysis
- Mental health assessment
- Content recommendation systems

### 1.2 Dataset
- **Source**: Twitter emotion dataset
- **Emotions**: joy, sadness, fear, anger, love, surprise
- **Split**: Training, Test, and Validation sets
- **Size**: 24000
  - Training: X samples (16000)
  - Test: Y samples (2000)
  - Validation: Z samples (6000)

### 1.3 Objectives
1. Implement three different model architectures
2. Compare their performance and characteristics
3. Understand the trade-offs between different approaches
4. Provide recommendations for future text classification tasks

---

## 2. Data Exploration & Preprocessing

### 2.1 Data Characteristics

**Emotion Distribution**:
- joy: 5362 samples
- sadness: 4666 samples
- anger:  2159 samples
- fear:    1937 samples
- love:    1304 samples
- surprise:   572 samples

**Text Statistics**:
- Average length: 96.845812 characters / 19.166313 words
- Max length: 300.000000 characters / 66.000000 words
- Min length: 7.000000 characters / 2.000000 words

**Key Observations**:
Average text characteristics by emotion:
          text_length  word_count
emotion                          
anger           96.91       19.23
fear            96.12       18.84
joy             98.55       19.50
love           104.03       20.70
sadness         92.55       18.36
surprise       101.68       19.97

### 2.2 Preprocessing Steps
1. **Text Cleaning**:
   - Lowercasing
   - URL removal
   - User mention removal
   - Whitespace normalization

2. **Label Encoding**:
   - Emotions mapped to numerical labels (0-5)

3. **Model-Specific Preprocessing**:
   - FCNN: TF-IDF vectorization
   - RNN: Word tokenization and padding
   - Transformer: Subword tokenization (WordPiece)

---

## 3. Model Implementations

### 3.1 Fully Connected Neural Network (FCNN)

**Architecture**:
```
Input (TF-IDF features: 5000 dimensions)
    ↓
Dense Layer (512 units, ReLU)
    ↓
BatchNorm + Dropout (0.5)
    ↓
Dense Layer (256 units, ReLU)
    ↓
BatchNorm + Dropout (0.4)
    ↓
Dense Layer (128 units, ReLU)
    ↓
BatchNorm + Dropout (0.3)
    ↓
Output Layer (6 units, Softmax)
```

**Key Concepts**:
- **TF-IDF**: Weights words by importance (frequent locally, rare globally)
- **Dense Layers**: Fully connected layers that learn feature combinations
- **Dropout**: Prevents overfitting by randomly dropping neurons during training
- **BatchNormalization**: Stabilizes training by normalizing layer inputs

**Hyperparameters**:
- Optimizer: Adam (lr=0.001)
- Batch size: 32
- Epochs: 50 (with early stopping)
- Loss: Sparse categorical crossentropy

**Results**:
- Test Accuracy: 0.8275
- Test Loss: 0.5179
- Training Time: ~8 minutes

**Strengths**:
- Fast training and inference
- Simple architecture
- Good baseline performance

**Limitations**:
- No sequence understanding
- Loses word order information
- Fixed input size

---

### 3.2 Recurrent Neural Network (LSTM/GRU)

**Architecture (LSTM)**:
```
Input (Sequences: max_len=100)
    ↓
Embedding Layer (10000 vocab → 128 dimensions)
    ↓
SpatialDropout1D (0.3)
    ↓
Bidirectional LSTM (128 units, return_sequences=True)
    ↓
Dropout (0.3)
    ↓
Bidirectional LSTM (64 units)
    ↓
Dropout (0.3)
    ↓
Dense Layer (64 units, ReLU)
    ↓
Dropout (0.3)
    ↓
Output Layer (6 units, Softmax)
```

**Key Concepts**:
- **LSTM**: Long Short-Term Memory cells with gates to control information flow
  - Forget gate: What to forget from previous state
  - Input gate: What new information to add
  - Output gate: What to output to next layer
- **GRU**: Simpler alternative with 2 gates (reset, update)
- **Bidirectional**: Processes sequence forward and backward
- **Embedding**: Learns dense vector representations of words

**Comparison: LSTM vs GRU**:
- LSTM Accuracy: 0.9075
- GRU Accuracy: 0.9160
- LSTM Parameters: ~1716166
- GRU Parameters: ~1610438
**Results (Best Model: GRU)**:
- Test Accuracy: 0.9160 
- Test Loss: 0.232530     
- Training Time: ~18 minutes

**Strengths**:
- Captures sequential patterns
- Understands word order
- Handles variable-length inputs

**Limitations**:
- Slower than FCNN
- Sequential processing (less parallelizable)
- Learns embeddings from scratch

---

### 3.3 Transformer (Fine-tuned DistilBERT)

**Architecture**:
```
Pre-trained DistilBERT (66M parameters)
    ↓
[CLS] token representation
    ↓
Dropout
    ↓
Classification Head (Dense layer, 6 units)
```

**Key Concepts**:
- **Self-Attention**: Each word attends to all other words
  - Query, Key, Value matrices
  - Attention scores determine importance of word relationships
- **Multi-Head Attention**: Multiple attention mechanisms in parallel
- **Position Encoding**: Adds information about word position
- **Pre-training**: Model already understands language from massive corpora
- **Fine-tuning**: Adapt pre-trained model to emotion task

**Why DistilBERT?**:
- 40% smaller than BERT
- 60% faster inference
- Retains 97% of BERT's performance
- Trained via knowledge distillation

**Hyperparameters**:
- Base model: distilbert-base-uncased
- Learning rate: 2e-5 (with warmup)
- Batch size: 16 (train), 32 (eval)
- Epochs: 4
- Max sequence length: 128

**Results**:
- Test Accuracy: 0.9315
- Test Loss: 0.1639
- Training Time: ~6 hours

**Strengths**:
- State-of-the-art performance
- Leverages pre-trained knowledge
- Parallel processing
- Contextual understanding

**Limitations**:
- Computationally expensive
- Requires more memory
- Slower inference than simpler models
- Less interpretable

---

## 4. Results & Comparison

### 4.1 Performance Summary

============================================================
MODEL PERFORMANCE COMPARISON
============================================================
      Model  Test Accuracy  Test Loss
Transformer         0.9315   0.163920
        GRU         0.9160   0.232530
       LSTM         0.9075   0.254218
       FCNN         0.8275   0.517856


## 5. Discussion & Analysis

### 5.1 Why Different Models Perform Differently

FCNN (Fully Connected):

Treats text as bag-of-words
Fast and simple baseline
Loses word order information
Good for: Quick prototyping, when speed matters
RNN/LSTM/GRU:

Processes sequences, maintains context
Captures word order and dependencies
LSTM: More complex with better long-term memory
GRU: Simpler, faster, similar performance
Good for: Sequential data when context matters
Transformers:

Parallel processing with attention
Captures global context efficiently
Benefits from pre-training on massive datasets
Good for: Best performance, transfer learning
2. Performance Patterns
Expected trend: Transformer > RNN > FCNN
Why?: More sophisticated models capture more patterns
Trade-off: Performance vs computational cost
3. When to Use Each Model
Use FCNN when:

Need fast inference
Limited computational resources
Building a baseline
Word order less important
Use RNN/LSTM when:

Sequential patterns matter
Moderate resources available
Training from scratch (no pre-trained model)
Need interpretable sequential processing
Use Transformers when:

Best performance required
Have GPU resources
Can leverage pre-training
Complex language understanding needed



## 6. Recommendations

### 6.1 For Another Text Classification Task

**Step 1: Start with EDA**
- Understand data characteristics
- Check class balance
- Analyze text length and complexity

**Step 2: Choose Baseline**
- Quick FCNN for initial benchmark
- Helps establish if task is learnable

**Step 3: Choose Primary Approach Based On**:

**If you have**:
- ✅ Large labeled dataset → Train RNN from scratch
- ✅ Small dataset + Similar domain → Fine-tune Transformer
- ✅ Limited compute → Stick with FCNN or lightweight model
- ✅ Need real-time inference → FCNN or distilled model
- ✅ Need best accuracy → Transformer

**Step 4: Iterate**
- Start simple, add complexity as needed
- Monitor for overfitting
- Use validation set to guide decisions

### 6.2 Potential Improvements

1. **Data**:
   - Augmentation for rare emotions
   - Address class imbalance (weighted loss, SMOTE)
   - More training data

2. **Models**:
   - Ensemble of multiple models
   - Larger Transformer (BERT-base, RoBERTa)
   - Multi-task learning (predict intensity + category)

3. **Training**:
   - Advanced hyperparameter tuning
   - Learning rate scheduling
   - Cross-validation for robust estimates

4. **Features**:
   - Emoji encoding
   - Emotional lexicons
   - Additional context features

---

## 7. Conclusion

This project successfully implemented and compared three neural network architectures for emotion classification:


**Best Model**:Transformer  with   0.9315 accuracy
- **Why it won**: 	Parallel processing with attention
			Captures global context efficiently
			Benefits from pre-training on massive datasets
			Good for: Best performance, transfer learning
- **When to use it**: 	Best performance required
			Have GPU resources
			Can leverage pre-training
			Complex language understanding needed

**Practical Takeaway**:
For text classification tasks, [recommendation based on your results]. The choice depends on:
- Available data
- Computational resources
- Performance requirements
- Deployment constraints

This exercise demonstrated the evolution of NLP models from simple bag-of-words to sophisticated attention mechanisms, highlighting the trade-offs between simplicity, performance, and computational cost.

---

## 8. References

1. Original paper: https://aclanthology.org/D18-1404/
2. Vaswani et al. (2017). "Attention Is All You Need"
3. Devlin et al. (2018). "BERT: Pre-training of Deep Bidirectional Transformers"
4. Sanh et al. (2019). "DistilBERT, a distilled version of BERT"
5. Hochreiter & Schmidhuber (1997). "Long Short-Term Memory"
6. Cho et al. (2014). "Learning Phrase Representations using RNN Encoder-Decoder"

---

## Appendix A: Code Structure

```
emotion_classification/
│
├── data/
│   ├── train.txt
│   ├── test.txt
│   ├── validation.txt
│   ├── train_processed.csv
│   ├── test_processed.csv
│   └── label_encoder.pkl
│
├── models/
│   ├── fcnn_model.keras
│   ├── lstm_model.keras
│   ├── gru_model.keras
│   ├── transformer_model/
│   ├── tfidf_vectorizer.pkl
│   ├── tokenizer.pkl
│   └── *_results.pkl
│
├── notebooks/
│   ├── 01_exploration.ipynb
│   ├── 02_fcnn.ipynb
│   ├── 03_rnn.ipynb
│   ├── 04_transformer.ipynb
│   └── 05_comparison.ipynb
│
└── report.md
```

## Appendix B: Validation Results

[Run your models on the validation set when it's provided]

| Model | Validation Accuracy | Validation Loss |
|-------|-------------------|-----------------|
| FCNN | [Fill] | [Fill] |
| LSTM | [Fill] | [Fill] |
| GRU | [Fill] | [Fill] |
| Transformer | [Fill] | [Fill] |

**Analysis**: [Does performance on validation match test set? Any signs of overfitting?]

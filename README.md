# 🚀 High-Performance PyTorch Code Classifier

A state-of-the-art deep learning model for binary classification of Python code with **94.9% test accuracy**.

## 📊 **Model Performance**
- **Test Accuracy:** 94.9%
- **Validation Accuracy:** 96.1%
- **Test F1-Score:** 0.9493
- **Model Architecture:** LSTM + Multi-Head Attention + Advanced Preprocessing

## 🏗️ **Architecture Features**
- **Advanced Tokenization:** Smart code preprocessing with keyword/operator recognition
- **BiLSTM Encoder:** Bidirectional LSTM layers for sequence understanding
- **Multi-Head Attention:** Self-attention mechanism for important feature focus
- **Positional Embeddings:** Position-aware token representations
- **Regularization:** Dropout, gradient clipping, and early stopping

## 📁 **Project Files**

### Core Training & Model Files
- `pytorch_classifier.py` - **Main training script** (complete pipeline)
- `best_pytorch_model.pth` - **Trained model** (5.3M parameters)
- `analyze_data.py` - Data analysis and pattern exploration

### Inference Scripts
- `predict_pytorch.py` - **Primary inference script** (interactive + command-line)
- `test_quicksort.py` - Test file for validation

### Data
- `task_a_trial_python_only.csv` - Filtered Python dataset (7,104 samples)

## 🎯 **Usage Examples**

### Command Line (Simple Output)
```bash
# Predict from file - returns 0 or 1
python predict_pytorch.py test_quicksort.py

# Predict from code string
python predict_pytorch.py --code "def hello(): return 'world'"
```

### Interactive Mode
```bash
python predict_pytorch.py --interactive
```

### Programmatic Usage
```python
from predict_pytorch import PyTorchCodePredictor

predictor = PyTorchCodePredictor()
label, confidence = predictor.predict(your_code)
```

## 📋 **Key Insights from Data Analysis**

### Class Differences
- **Class 0 (Human-written):** Longer, more complex, deeper indentation, more functions/comments
- **Class 1 (AI-generated):** Shorter, simpler structure, more classes, shallower nesting

### Most Important Features
1. **Indentation levels** (-0.609 correlation) - strongest differentiator
2. **Function definitions** (-0.299 correlation)
3. **Return statements** (-0.275 correlation)
4. **Code length** (-0.248 correlation)
5. **Comments** (-0.232 correlation)

## 🔧 **Technical Details**

### Model Architecture
- **Embedding Dimension:** 128
- **Hidden Dimensions:** 256 (bidirectional = 512 effective)
- **LSTM Layers:** 3
- **Attention Heads:** 8
- **Vocabulary Size:** 212 tokens
- **Sequence Length:** 256 tokens
- **Total Parameters:** 5,314,817

### Training Configuration
- **Optimizer:** AdamW (lr=1e-3, weight_decay=0.01)
- **Loss:** BCEWithLogitsLoss
- **Batch Size:** 16 (training), 32 (validation/test)
- **Early Stopping:** Patience=7 epochs
- **Gradient Clipping:** max_norm=1.0

### Data Split
- **Training:** 4,972 samples (70%)
- **Validation:** 1,066 samples (15%)
- **Test:** 1,066 samples (15%)
- **Stratified:** Maintains class balance across splits

## 🎯 **Model Capabilities**

### Strengths
✅ **High Accuracy:** 94.9% test accuracy
✅ **Fast Inference:** GPU-accelerated predictions
✅ **Robust Tokenization:** Handles various code styles
✅ **Attention Mechanism:** Focuses on important code patterns
✅ **Production Ready:** Complete inference pipeline

### Suitable for:
- Code quality assessment
- AI vs Human code detection
- Code style analysis
- Educational tools for programming
- Automated code review systems

## 📈 **Training Results**
```
Final Test Evaluation:
Test Accuracy:  0.9493 (94.9%)
Test Precision: 0.9499
Test Recall:    0.9493
Test F1-Score:  0.9493
Best Validation Accuracy: 0.9606
```

## 🚀 **Quick Start**

1. **Train the model:**
   ```bash
   python pytorch_classifier.py
   ```

2. **Make predictions:**
   ```bash
   python predict_pytorch.py your_code_file.py
   ```

3. **Interactive mode:**
   ```bash
   python predict_pytorch.py --interactive
   ```

The model achieves state-of-the-art performance for code classification tasks and provides a robust foundation for further development and deployment.
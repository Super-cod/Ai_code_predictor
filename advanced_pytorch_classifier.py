import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import re
import ast
from collections import Counter, defaultdict
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import pickle
import os
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

class AdvancedCodePreprocessor:
    """Advanced preprocessing for Python code"""
    
    def __init__(self):
        self.token_to_id = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.id_to_token = {0: '<PAD>', 1: '<UNK>', 2: '<START>', 3: '<END>'}
        self.vocab_size = 4
        
        # Python keywords and operators
        self.python_keywords = {
            'def', 'class', 'if', 'elif', 'else', 'for', 'while', 'try', 'except',
            'finally', 'import', 'from', 'as', 'return', 'yield', 'break', 'continue',
            'pass', 'and', 'or', 'not', 'in', 'is', 'True', 'False', 'None',
            'lambda', 'with', 'raise', 'assert', 'global', 'nonlocal', 'del'
        }
        
        self.operators = {'+', '-', '*', '/', '//', '%', '**', '=', '==', '!=', '<', 
                         '>', '<=', '>=', '&', '|', '^', '~', '<<', '>>', '+=', '-=',
                         '*=', '/=', '//=', '%=', '**=', '&=', '|=', '^=', '<<=', '>>='}
        
        self.delimiters = {'(', ')', '[', ']', '{', '}', ',', ':', ';', '.'}
        
    def extract_structural_features(self, code):
        """Extract structural features from code"""
        features = {}
        
        lines = code.split('\n')
        non_empty_lines = [line for line in lines if line.strip()]
        
        # Basic metrics
        features['total_lines'] = len(lines)
        features['code_lines'] = len(non_empty_lines)
        features['total_chars'] = len(code)
        features['avg_line_length'] = np.mean([len(line) for line in lines]) if lines else 0
        
        # Indentation analysis
        indentations = []
        for line in non_empty_lines:
            if line.strip():  # Skip empty lines
                indent = len(line) - len(line.lstrip())
                indentations.append(indent)
        
        features['max_indent'] = max(indentations) if indentations else 0
        features['avg_indent'] = np.mean(indentations) if indentations else 0
        features['indent_variance'] = np.var(indentations) if indentations else 0
        
        # Keyword counts
        code_lower = code.lower()
        for keyword in self.python_keywords:
            features[f'count_{keyword}'] = len(re.findall(rf'\\b{keyword}\\b', code_lower))
        
        # Operator counts
        for op in self.operators:
            features[f'count_op_{op}'] = code.count(op)
        
        # Delimiter counts
        for delim in self.delimiters:
            features[f'count_delim_{delim}'] = code.count(delim)
        
        # Complexity indicators
        features['num_functions'] = len(re.findall(r'\\bdef\\s+\\w+', code))
        features['num_classes'] = len(re.findall(r'\\bclass\\s+\\w+', code))
        features['num_comments'] = code.count('#')
        features['num_strings'] = code.count('"') + code.count("'")
        features['num_imports'] = len(re.findall(r'\\b(import|from)\\b', code))
        
        # Nesting depth (approximate)
        max_depth = 0
        current_depth = 0
        for char in code:
            if char in '([{':
                current_depth += 1
                max_depth = max(max_depth, current_depth)
            elif char in ')]}':
                current_depth -= 1
        features['max_nesting_depth'] = max_depth
        
        return features
    
    def tokenize_code(self, code):
        """Advanced tokenization of Python code"""
        tokens = []
        
        # Regex pattern for tokenization
        pattern = r'\\b\\d+\\.\\d*\\b|\\b\\d+\\b|\\b[a-zA-Z_]\\w*\\b|\\s+|\\#.*|\\"\\"\\"[\\s\\S]*?\\"\\"\\"|\'\'\'[\\s\\S]*?\'\'\'|\\"[^\\"]*\\"|\'[^\']*\'|[+\\-*/%=<>!&|^~]+|[()\\[\\]{},:;.]'
        
        for match in re.finditer(pattern, code):
            token = match.group().strip()
            if token and not token.isspace():
                # Normalize tokens
                if token.startswith('#'):
                    tokens.append('<COMMENT>')
                elif token.startswith(('"""', "'''", '"', "'")):
                    tokens.append('<STRING>')
                elif re.match(r'^\\d+$', token):
                    tokens.append('<INT>')
                elif re.match(r'^\\d+\\.\\d*$', token):
                    tokens.append('<FLOAT>')
                elif token.lower() in self.python_keywords:
                    tokens.append(token.lower())
                elif token in self.operators or token in self.delimiters:
                    tokens.append(token)
                else:
                    tokens.append('<ID>')  # Generic identifier
        
        return tokens
    
    def build_vocabulary(self, codes, max_vocab_size=5000):
        """Build vocabulary from code tokens"""
        print("Building vocabulary...")
        
        all_tokens = []
        for code in tqdm(codes, desc="Tokenizing codes"):
            tokens = self.tokenize_code(code)
            all_tokens.extend(tokens)
        
        # Count token frequencies
        token_counts = Counter(all_tokens)
        print(f"Found {len(token_counts)} unique tokens")
        
        # Add most frequent tokens to vocabulary
        for token, count in token_counts.most_common(max_vocab_size - 4):
            if token not in self.token_to_id:
                self.token_to_id[token] = self.vocab_size
                self.id_to_token[self.vocab_size] = token
                self.vocab_size += 1
        
        print(f"Final vocabulary size: {self.vocab_size}")
        
    def encode_tokens(self, tokens, max_length=512):
        """Convert tokens to IDs with padding/truncation"""
        token_ids = [self.token_to_id['<START>']]
        
        for token in tokens[:max_length-2]:  # Leave space for START/END
            token_ids.append(self.token_to_id.get(token, self.token_to_id['<UNK>']))
        
        token_ids.append(self.token_to_id['<END>'])
        
        # Pad or truncate
        if len(token_ids) < max_length:
            token_ids.extend([self.token_to_id['<PAD>']] * (max_length - len(token_ids)))
        else:
            token_ids = token_ids[:max_length]
        
        return token_ids

class CodeDataset(Dataset):
    """PyTorch dataset for code classification"""
    
    def __init__(self, codes, labels, preprocessor, max_length=512, include_features=True):
        self.codes = codes
        self.labels = labels
        self.preprocessor = preprocessor
        self.max_length = max_length
        self.include_features = include_features
        
        # Preprocess all codes
        print("Preprocessing codes...")
        self.tokenized_codes = []
        self.structural_features = []
        
        for code in tqdm(codes, desc="Processing codes"):
            # Tokenize
            tokens = preprocessor.tokenize_code(code)
            token_ids = preprocessor.encode_tokens(tokens, max_length)
            self.tokenized_codes.append(token_ids)
            
            # Extract features
            if include_features:
                features = preprocessor.extract_structural_features(code)
                self.structural_features.append(list(features.values()))
        
        if include_features and self.structural_features:
            # Normalize features
            self.structural_features = np.array(self.structural_features, dtype=np.float32)
            self.feature_means = np.mean(self.structural_features, axis=0)
            self.feature_stds = np.std(self.structural_features, axis=0) + 1e-8
            self.structural_features = (self.structural_features - self.feature_means) / self.feature_stds
    
    def __len__(self):
        return len(self.codes)
    
    def __getitem__(self, idx):
        token_ids = torch.tensor(self.tokenized_codes[idx], dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        
        if self.include_features and len(self.structural_features) > 0:
            features = torch.tensor(self.structural_features[idx], dtype=torch.float32)
            return token_ids, features, label
        else:
            return token_ids, label

class TransformerCodeClassifier(nn.Module):
    """Advanced transformer-based code classifier"""
    
    def __init__(self, vocab_size, embed_dim=256, num_heads=8, num_layers=6, 
                 ff_dim=1024, max_seq_len=512, num_features=0, dropout=0.1):
        super().__init__()
        
        self.embed_dim = embed_dim
        self.num_features = num_features
        
        # Token embedding
        self.token_embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.positional_encoding = nn.Embedding(max_seq_len, embed_dim)
        
        # Transformer layers
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation='gelu',
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers)
        
        # Feature processing
        if num_features > 0:
            self.feature_processor = nn.Sequential(
                nn.Linear(num_features, embed_dim // 2),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(embed_dim // 2, embed_dim // 4)
            )
            classifier_input_dim = embed_dim + embed_dim // 4
        else:
            classifier_input_dim = embed_dim
        
        # Classification head
        self.classifier = nn.Sequential(
            nn.Linear(classifier_input_dim, ff_dim // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim // 2, ff_dim // 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim // 4, 1)
        )
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def create_padding_mask(self, token_ids):
        """Create mask for padding tokens"""
        return (token_ids == 0)  # Padding token ID is 0
    
    def forward(self, token_ids, features=None):
        batch_size, seq_len = token_ids.shape
        
        # Token embeddings
        token_emb = self.token_embedding(token_ids)
        
        # Positional encoding
        positions = torch.arange(seq_len, device=token_ids.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.positional_encoding(positions)
        
        # Combine embeddings
        embeddings = self.layer_norm(token_emb + pos_emb)
        
        # Create padding mask
        padding_mask = self.create_padding_mask(token_ids)
        
        # Transformer encoding
        encoded = self.transformer(embeddings, src_key_padding_mask=padding_mask)
        
        # Global average pooling (ignore padding)
        mask = (~padding_mask).float().unsqueeze(-1)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1)
        
        # Combine with structural features
        if features is not None and self.num_features > 0:
            processed_features = self.feature_processor(features)
            combined = torch.cat([pooled, processed_features], dim=-1)
        else:
            combined = pooled
        
        # Classification
        output = self.classifier(combined)
        return output.squeeze(-1)

def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    predictions = []
    targets = []
    
    for batch in tqdm(train_loader, desc="Training"):
        if len(batch) == 3:  # With features
            token_ids, features, labels = batch
            token_ids, features, labels = token_ids.to(device), features.to(device), labels.to(device)
            outputs = model(token_ids, features)
        else:  # Without features
            token_ids, labels = batch
            token_ids, labels = token_ids.to(device), labels.to(device)
            outputs = model(token_ids)
        
        loss = criterion(outputs, labels)
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        predictions.extend((torch.sigmoid(outputs) > 0.5).cpu().numpy())
        targets.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(targets, predictions)
    return total_loss / len(train_loader), accuracy

def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    predictions = []
    targets = []
    
    with torch.no_grad():
        for batch in val_loader:
            if len(batch) == 3:  # With features
                token_ids, features, labels = batch
                token_ids, features, labels = token_ids.to(device), features.to(device), labels.to(device)
                outputs = model(token_ids, features)
            else:  # Without features
                token_ids, labels = batch
                token_ids, labels = token_ids.to(device), labels.to(device)
                outputs = model(token_ids)
            
            loss = criterion(outputs, labels)
            total_loss += loss.item()
            
            predictions.extend((torch.sigmoid(outputs) > 0.5).cpu().numpy())
            targets.extend(labels.cpu().numpy())
    
    accuracy = accuracy_score(targets, predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(targets, predictions, average='weighted')
    
    return total_loss / len(val_loader), accuracy, precision, recall, f1

def main():
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load data
    print("Loading data...")
    df = pd.read_csv('task_a_trial_python_only.csv')
    codes = df['code'].tolist()
    labels = df['label'].tolist()
    
    print(f"Dataset size: {len(codes)}")
    print(f"Label distribution: {pd.Series(labels).value_counts().to_dict()}")
    
    # Split data
    X_train, X_temp, y_train, y_temp = train_test_split(
        codes, labels, test_size=0.3, random_state=42, stratify=labels
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
    )
    
    print(f"Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")
    
    # Initialize preprocessor and build vocabulary
    preprocessor = AdvancedCodePreprocessor()
    preprocessor.build_vocabulary(X_train, max_vocab_size=5000)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = CodeDataset(X_train, y_train, preprocessor, max_length=512)
    val_dataset = CodeDataset(X_val, y_val, preprocessor, max_length=512)
    test_dataset = CodeDataset(X_test, y_test, preprocessor, max_length=512)
    
    # Get number of features
    num_features = len(train_dataset.structural_features[0]) if hasattr(train_dataset, 'structural_features') else 0
    print(f"Number of structural features: {num_features}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Initialize model
    model = TransformerCodeClassifier(
        vocab_size=preprocessor.vocab_size,
        embed_dim=256,
        num_heads=8,
        num_layers=6,
        ff_dim=1024,
        num_features=num_features,
        dropout=0.1
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=50)
    
    # Training loop
    best_val_acc = 0
    patience = 5
    patience_counter = 0
    
    for epoch in range(50):
        print(f"\\nEpoch {epoch + 1}/50")
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss, val_acc, val_precision, val_recall, val_f1 = validate(model, val_loader, criterion, device)
        
        # Update learning rate
        scheduler.step()
        
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}, Val F1: {val_f1:.4f}")
        
        # Early stopping
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            # Save best model
            torch.save({
                'model_state_dict': model.state_dict(),
                'preprocessor': preprocessor,
                'model_config': {
                    'vocab_size': preprocessor.vocab_size,
                    'embed_dim': 256,
                    'num_heads': 8,
                    'num_layers': 6,
                    'ff_dim': 1024,
                    'num_features': num_features,
                    'dropout': 0.1
                },
                'val_acc': val_acc
            }, 'best_model.pth')
            print(f"New best model saved! Val Acc: {val_acc:.4f}")
        else:
            patience_counter += 1
        
        if patience_counter >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
    
    # Load best model for testing
    checkpoint = torch.load('best_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Test evaluation
    print("\\nFinal test evaluation:")
    test_loss, test_acc, test_precision, test_recall, test_f1 = validate(model, test_loader, criterion, device)
    
    print(f"Test Accuracy: {test_acc:.4f}")
    print(f"Test Precision: {test_precision:.4f}")
    print(f"Test Recall: {test_recall:.4f}")
    print(f"Test F1: {test_f1:.4f}")
    
    print(f"\\n✅ Training complete! Best model saved as 'best_model.pth'")
    print(f"Best validation accuracy: {checkpoint['val_acc']:.4f}")

if __name__ == "__main__":
    main()
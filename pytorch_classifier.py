import torch
import torch.nn as nn
import torch.nn.functional as F
import pandas as pd
import numpy as np
import re
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import pickle
import warnings
warnings.filterwarnings('ignore')

class CodeTokenizer:
    """Simple but effective code tokenizer"""
    
    def __init__(self):
        self.token_to_id = {'<PAD>': 0, '<UNK>': 1, '<START>': 2, '<END>': 3}
        self.vocab_size = 4
        
    def simple_tokenize(self, code):
        """Simple tokenization strategy"""
        # Remove comments
        code = re.sub(r'#.*', '', code)
        # Replace strings with placeholder
        code = re.sub(r'".*?"', ' <STR> ', code)
        code = re.sub(r"'.*?'", ' <STR> ', code)
        # Replace numbers with placeholder
        code = re.sub(r'\\b\\d+\\b', ' <NUM> ', code)
        # Split on whitespace and punctuation
        tokens = re.findall(r'\\b\\w+\\b|[^\\w\\s]', code.lower())
        return tokens
    
    def build_vocab(self, codes, max_vocab_size=3000):
        """Build vocabulary from codes"""
        print("Building vocabulary...")
        all_tokens = []
        
        for i, code in enumerate(codes):
            if i % 1000 == 0:
                print(f"Processing {i}/{len(codes)}")
            tokens = self.simple_tokenize(code)
            all_tokens.extend(tokens)
        
        # Count frequencies
        token_counts = Counter(all_tokens)
        print(f"Found {len(token_counts)} unique tokens")
        
        # Add most frequent tokens
        for token, count in token_counts.most_common(max_vocab_size - 4):
            if token not in self.token_to_id:
                self.token_to_id[token] = self.vocab_size
                self.vocab_size += 1
        
        print(f"Final vocab size: {self.vocab_size}")
        
    def encode(self, code, max_length=256):
        """Encode code to token IDs"""
        tokens = self.simple_tokenize(code)
        
        # Convert to IDs
        token_ids = [self.token_to_id['<START>']]
        for token in tokens[:max_length-2]:
            token_ids.append(self.token_to_id.get(token, self.token_to_id['<UNK>']))
        token_ids.append(self.token_to_id['<END>'])
        
        # Pad or truncate
        if len(token_ids) < max_length:
            token_ids.extend([self.token_to_id['<PAD>']] * (max_length - len(token_ids)))
        else:
            token_ids = token_ids[:max_length]
        
        return token_ids

class SimpleCodeDataset(Dataset):
    def __init__(self, codes, labels, tokenizer, max_length=256):
        self.codes = codes
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length
        
        # Preprocess codes
        print("Encoding codes...")
        self.encoded_codes = []
        for i, code in enumerate(codes):
            if i % 1000 == 0:
                print(f"Encoding {i}/{len(codes)}")
            encoded = tokenizer.encode(code, max_length)
            self.encoded_codes.append(encoded)
    
    def __len__(self):
        return len(self.codes)
    
    def __getitem__(self, idx):
        token_ids = torch.tensor(self.encoded_codes[idx], dtype=torch.long)
        label = torch.tensor(self.labels[idx], dtype=torch.float32)
        return token_ids, label

class ImprovedCodeClassifier(nn.Module):
    """Improved code classifier with attention"""
    
    def __init__(self, vocab_size, embed_dim=128, hidden_dim=256, num_layers=3, dropout=0.2):
        super().__init__()
        
        # Embeddings
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.pos_embedding = nn.Embedding(1000, embed_dim)  # Max sequence length
        
        # LSTM layers
        self.lstm = nn.LSTM(
            embed_dim, hidden_dim, num_layers, 
            batch_first=True, dropout=dropout, bidirectional=True
        )
        
        # Attention mechanism
        self.attention = nn.MultiheadAttention(
            hidden_dim * 2, num_heads=8, dropout=dropout, batch_first=True
        )
        
        # Classification layers
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1)
        )
        
        # Layer norm
        self.layer_norm = nn.LayerNorm(embed_dim)
        
    def forward(self, x):
        batch_size, seq_len = x.shape
        
        # Embeddings
        token_emb = self.embedding(x)
        
        # Positional embeddings
        positions = torch.arange(seq_len, device=x.device).unsqueeze(0).expand(batch_size, -1)
        pos_emb = self.pos_embedding(positions)
        
        # Combine and normalize
        embeddings = self.layer_norm(token_emb + pos_emb)
        
        # LSTM
        lstm_out, _ = self.lstm(embeddings)
        
        # Self-attention
        attn_out, _ = self.attention(lstm_out, lstm_out, lstm_out)
        
        # Global average pooling (ignore padding)
        padding_mask = (x == 0).float().unsqueeze(-1)
        masked_out = attn_out * (1 - padding_mask)
        pooled = masked_out.sum(dim=1) / (1 - padding_mask).sum(dim=1).clamp(min=1)
        
        # Classification
        output = self.classifier(pooled)
        return output.squeeze(-1)

def train_epoch(model, train_loader, optimizer, criterion, device):
    """Train for one epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        
        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        predicted = (torch.sigmoid(output) > 0.5).float()
        total += target.size(0)
        correct += (predicted == target).sum().item()
        
        if batch_idx % 20 == 0:
            print(f'Batch {batch_idx}/{len(train_loader)}, Loss: {loss.item():.4f}')
    
    return total_loss / len(train_loader), correct / total

def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    total_loss = 0
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for data, target in val_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            total_loss += loss.item()
            predicted = (torch.sigmoid(output) > 0.5).float()
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(target.cpu().numpy())
    
    accuracy = accuracy_score(all_targets, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_targets, all_preds, average='weighted')
    
    return total_loss / len(val_loader), accuracy, precision, recall, f1

def main():
    # Device setup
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
    
    # Create tokenizer and build vocabulary
    tokenizer = CodeTokenizer()
    tokenizer.build_vocab(X_train, max_vocab_size=3000)
    
    # Create datasets
    train_dataset = SimpleCodeDataset(X_train, y_train, tokenizer, max_length=256)
    val_dataset = SimpleCodeDataset(X_val, y_val, tokenizer, max_length=256)
    test_dataset = SimpleCodeDataset(X_test, y_test, tokenizer, max_length=256)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # Create model
    model = ImprovedCodeClassifier(
        vocab_size=tokenizer.vocab_size,
        embed_dim=128,
        hidden_dim=256,
        num_layers=3,
        dropout=0.2
    ).to(device)
    
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Training setup
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)
    
    # Training loop
    best_val_acc = 0
    patience = 7
    patience_counter = 0
    
    for epoch in range(30):
        print(f'\\nEpoch {epoch + 1}/30')
        print('-' * 50)
        
        # Train
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
        
        # Validate
        val_loss, val_acc, val_precision, val_recall, val_f1 = validate(model, val_loader, criterion, device)
        
        # Update scheduler
        scheduler.step(val_acc)
        
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
        print(f'Val Precision: {val_precision:.4f}, Val Recall: {val_recall:.4f}, Val F1: {val_f1:.4f}')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            patience_counter = 0
            
            torch.save({
                'model_state_dict': model.state_dict(),
                'tokenizer': tokenizer,
                'model_config': {
                    'vocab_size': tokenizer.vocab_size,
                    'embed_dim': 128,
                    'hidden_dim': 256,
                    'num_layers': 3,
                    'dropout': 0.2
                },
                'val_acc': val_acc
            }, 'best_pytorch_model.pth')
            print(f'*** New best model saved! Val Acc: {val_acc:.4f} ***')
        else:
            patience_counter += 1
            
        if patience_counter >= patience:
            print(f'Early stopping triggered after {epoch + 1} epochs')
            break
    
    # Test evaluation
    print('\\n' + '='*60)
    print('FINAL TEST EVALUATION')
    print('='*60)
    
    # Load best model
    checkpoint = torch.load('best_pytorch_model.pth', map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    test_loss, test_acc, test_precision, test_recall, test_f1 = validate(model, test_loader, criterion, device)
    
    print(f'Test Accuracy:  {test_acc:.4f} ({test_acc*100:.1f}%)')
    print(f'Test Precision: {test_precision:.4f}')
    print(f'Test Recall:    {test_recall:.4f}')
    print(f'Test F1-Score:  {test_f1:.4f}')
    print(f'\\nBest Validation Accuracy: {checkpoint["val_acc"]:.4f}')
    
    print('\\n✅ Training completed successfully!')
    print('📁 Model saved as: best_pytorch_model.pth')

if __name__ == "__main__":
    main()
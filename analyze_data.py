import pandas as pd
import numpy as np
from collections import Counter
import re

def analyze_code_patterns():
    """Comprehensive analysis of the Python code dataset"""
    
    # Load data
    print("📊 Loading and analyzing dataset...")
    df = pd.read_csv('task_a_trial_python_only.csv')
    
    print(f"Dataset shape: {df.shape}")
    print(f"Label distribution:")
    print(df['label'].value_counts())
    print(f"Label proportions:")
    print(df['label'].value_counts(normalize=True))
    
    # Basic statistics
    print(f"\n📈 Code Length Statistics:")
    df['code_length'] = df['code'].str.len()
    print(f"Average code length: {df['code_length'].mean():.1f}")
    print(f"Median code length: {df['code_length'].median():.1f}")
    print(f"Min code length: {df['code_length'].min()}")
    print(f"Max code length: {df['code_length'].max()}")
    
    # Code length by label
    print(f"\n📊 Code Length by Label:")
    for label in [0, 1]:
        subset = df[df['label'] == label]['code_length']
        print(f"Label {label}: Mean={subset.mean():.1f}, Median={subset.median():.1f}, Std={subset.std():.1f}")
    
    # Generator analysis
    print(f"\n🤖 Generator Analysis:")
    generator_counts = df['generator'].value_counts()
    print(generator_counts.head(10))
    
    # Generator vs Label
    print(f"\n🔍 Generator vs Label Distribution:")
    gen_label = df.groupby(['generator', 'label']).size().unstack(fill_value=0)
    print(gen_label.head())
    
    # Code complexity metrics
    print(f"\n🔧 Code Complexity Analysis:")
    
    def extract_features(code):
        """Extract features from code"""
        features = {}
        
        # Basic counts
        features['lines'] = code.count('\n') + 1
        features['chars'] = len(code)
        features['words'] = len(code.split())
        
        # Python keywords
        python_keywords = ['def', 'class', 'if', 'else', 'elif', 'for', 'while', 
                          'try', 'except', 'import', 'from', 'return', 'yield']
        for keyword in python_keywords:
            features[f'has_{keyword}'] = 1 if keyword in code.lower() else 0
            features[f'count_{keyword}'] = len(re.findall(rf'\b{keyword}\b', code.lower()))
        
        # Complexity indicators
        features['indent_levels'] = max([len(line) - len(line.lstrip()) 
                                       for line in code.split('\n') if line.strip()], default=0)
        features['brackets'] = code.count('(') + code.count('[') + code.count('{')
        features['operators'] = len(re.findall(r'[+\-*/=<>!&|^%]', code))
        features['comments'] = code.count('#')
        features['strings'] = code.count('"') + code.count("'")
        
        return features
    
    # Extract features for analysis
    print("Extracting code features...")
    features_list = []
    for code in df['code'].head(1000):  # Sample for speed
        features_list.append(extract_features(code))
    
    features_df = pd.DataFrame(features_list)
    features_df['label'] = df['label'].head(1000).values
    
    # Feature correlation with labels
    print(f"\n🎯 Feature Correlation with Labels:")
    correlations = {}
    for col in features_df.columns:
        if col != 'label' and features_df[col].dtype in ['int64', 'float64']:
            corr = features_df[col].corr(features_df['label'])
            correlations[col] = corr
    
    # Sort by absolute correlation
    sorted_corrs = sorted(correlations.items(), key=lambda x: abs(x[1]), reverse=True)
    for feature, corr in sorted_corrs[:15]:
        print(f"{feature:15}: {corr:6.3f}")
    
    # Sample codes from each class
    print(f"\n📋 Sample Codes:")
    print("="*50)
    print("CLASS 0 EXAMPLE:")
    print("="*50)
    class_0_sample = df[df['label'] == 0]['code'].iloc[0]
    print(class_0_sample[:500] + "..." if len(class_0_sample) > 500 else class_0_sample)
    
    print("\n" + "="*50)
    print("CLASS 1 EXAMPLE:")
    print("="*50)
    class_1_sample = df[df['label'] == 1]['code'].iloc[0]
    print(class_1_sample[:500] + "..." if len(class_1_sample) > 500 else class_1_sample)
    
    return df, features_df

if __name__ == "__main__":
    df, features_df = analyze_code_patterns()
    print(f"\n✅ Analysis complete! Dataset has {len(df)} samples.")
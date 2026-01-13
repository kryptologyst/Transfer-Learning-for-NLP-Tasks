#!/usr/bin/env python3
"""
Example usage of Transfer Learning NLP framework.

This script demonstrates the main features of the framework.
"""

import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from transfer_learning_nlp import TransferLearningNLP


def example_zero_shot_classification():
    """Demonstrate zero-shot classification."""
    print("🎯 Zero-Shot Classification Example")
    print("-" * 40)
    
    # Initialize the system
    nlp_system = TransferLearningNLP(model_name="distilbert-base-uncased")
    nlp_system.load_model_and_tokenizer()
    nlp_system.setup_zero_shot_classification()
    
    # Example texts
    texts = [
        "This movie is absolutely fantastic! I loved every minute of it.",
        "I hate this product, it's terrible quality.",
        "The service was okay, nothing special but not bad either.",
        "Amazing customer support! They went above and beyond.",
        "Worst experience ever, completely disappointed."
    ]
    
    # Candidate labels
    labels = ["positive", "negative", "neutral"]
    
    print(f"Classifying {len(texts)} texts with labels: {labels}")
    print()
    
    for i, text in enumerate(texts, 1):
        result = nlp_system.zero_shot_classify(text, labels)
        predicted_label = result['labels'][0]
        confidence = result['scores'][0]
        
        print(f"{i}. Text: {text}")
        print(f"   Predicted: {predicted_label} (confidence: {confidence:.3f})")
        print()


def example_fine_tuning():
    """Demonstrate fine-tuning."""
    print("🔧 Fine-Tuning Example")
    print("-" * 25)
    
    # Initialize the system
    nlp_system = TransferLearningNLP(model_name="distilbert-base-uncased")
    nlp_system.load_model_and_tokenizer()
    
    # Create synthetic dataset
    print("Creating synthetic dataset...")
    dataset = nlp_system.create_synthetic_dataset(num_samples=200)
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    train_dataset = dataset.select(range(train_size))
    eval_dataset = dataset.select(range(train_size, len(dataset)))
    
    print(f"Training samples: {len(train_dataset)}")
    print(f"Evaluation samples: {len(eval_dataset)}")
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    train_dataset = nlp_system.tokenize_dataset(train_dataset)
    eval_dataset = nlp_system.tokenize_dataset(eval_dataset)
    
    # Fine-tune model
    print("Starting fine-tuning...")
    results = nlp_system.fine_tune_model(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir="./models/example_model",
        num_epochs=2,
        learning_rate=2e-5,
        batch_size=4
    )
    
    print("Fine-tuning completed!")
    
    if results:
        print("\nEvaluation Results:")
        for metric, value in results.items():
            print(f"  {metric}: {value:.4f}")
    
    # Test predictions
    print("\nTesting fine-tuned model...")
    test_texts = [
        "This product is amazing!",
        "I hate this service.",
        "It's okay, nothing special."
    ]
    
    predictions = nlp_system.predict(test_texts)
    
    print("Predictions:")
    for text, pred in zip(test_texts, predictions):
        print(f"  '{text}' -> {pred}")


def example_model_comparison():
    """Demonstrate model comparison."""
    print("📊 Model Comparison Example")
    print("-" * 30)
    
    models = ["distilbert-base-uncased", "bert-base-uncased"]
    test_text = "This movie is absolutely fantastic!"
    labels = ["positive", "negative"]
    
    print(f"Comparing models on text: '{test_text}'")
    print(f"Labels: {labels}")
    print()
    
    for model_name in models:
        print(f"Model: {model_name}")
        
        try:
            nlp_system = TransferLearningNLP(model_name=model_name)
            nlp_system.load_model_and_tokenizer()
            nlp_system.setup_zero_shot_classification()
            
            result = nlp_system.zero_shot_classify(test_text, labels)
            predicted = result['labels'][0]
            confidence = result['scores'][0]
            
            print(f"  Prediction: {predicted} (confidence: {confidence:.3f})")
            
        except Exception as e:
            print(f"  Error: {e}")
        
        print()


def main():
    """Run all examples."""
    print("🚀 Transfer Learning NLP Examples")
    print("=" * 50)
    print()
    
    try:
        # Run examples
        example_zero_shot_classification()
        print()
        
        example_fine_tuning()
        print()
        
        example_model_comparison()
        
        print("✅ All examples completed successfully!")
        print("\nNext steps:")
        print("- Try the web interface: python cli.py web")
        print("- Run the full demo: python cli.py demo")
        print("- Explore the CLI: python cli.py --help")
        
    except Exception as e:
        print(f"❌ Error running examples: {e}")
        print("Make sure you have installed all dependencies:")
        print("pip install -r requirements.txt")


if __name__ == "__main__":
    main()

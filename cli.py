"""
Command Line Interface for Transfer Learning NLP

This module provides a CLI for interacting with the transfer learning system.
"""

import argparse
import sys
import os
from pathlib import Path

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from transfer_learning_nlp import TransferLearningNLP
from config import Config


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="Transfer Learning for NLP Tasks",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Zero-shot classification
  python cli.py zero-shot --text "This movie is amazing!" --labels "positive,negative"
  
  # Fine-tune model
  python cli.py fine-tune --model distilbert-base-uncased --epochs 3
  
  # Evaluate model
  python cli.py evaluate --model-path ./models/fine_tuned
  
  # Start web interface
  python cli.py web --port 8501
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # Zero-shot classification command
    zero_shot_parser = subparsers.add_parser('zero-shot', help='Zero-shot classification')
    zero_shot_parser.add_argument('--text', required=True, help='Text to classify')
    zero_shot_parser.add_argument('--labels', required=True, help='Comma-separated labels')
    zero_shot_parser.add_argument('--model', default='distilbert-base-uncased', help='Model name')
    
    # Fine-tuning command
    fine_tune_parser = subparsers.add_parser('fine-tune', help='Fine-tune model')
    fine_tune_parser.add_argument('--model', default='distilbert-base-uncased', help='Model name')
    fine_tune_parser.add_argument('--epochs', type=int, default=3, help='Number of epochs')
    fine_tune_parser.add_argument('--batch-size', type=int, default=8, help='Batch size')
    fine_tune_parser.add_argument('--learning-rate', type=float, default=2e-5, help='Learning rate')
    fine_tune_parser.add_argument('--samples', type=int, default=1000, help='Number of synthetic samples')
    fine_tune_parser.add_argument('--output-dir', default='./models/fine_tuned', help='Output directory')
    
    # Evaluation command
    eval_parser = subparsers.add_parser('evaluate', help='Evaluate model')
    eval_parser.add_argument('--model-path', required=True, help='Path to fine-tuned model')
    eval_parser.add_argument('--test-samples', type=int, default=100, help='Number of test samples')
    
    # Web interface command
    web_parser = subparsers.add_parser('web', help='Start web interface')
    web_parser.add_argument('--port', type=int, default=8501, help='Port number')
    web_parser.add_argument('--host', default='localhost', help='Host address')
    
    # Demo command
    demo_parser = subparsers.add_parser('demo', help='Run full demo')
    demo_parser.add_argument('--model', default='distilbert-base-uncased', help='Model name')
    demo_parser.add_argument('--samples', type=int, default=200, help='Number of samples')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    # Load configuration
    config = Config()
    
    if args.command == 'zero-shot':
        run_zero_shot(args, config)
    elif args.command == 'fine-tune':
        run_fine_tune(args, config)
    elif args.command == 'evaluate':
        run_evaluate(args, config)
    elif args.command == 'web':
        run_web_interface(args)
    elif args.command == 'demo':
        run_demo(args, config)


def run_zero_shot(args, config):
    """Run zero-shot classification."""
    print(f"Running zero-shot classification with model: {args.model}")
    
    # Initialize NLP system
    nlp_system = TransferLearningNLP(model_name=args.model)
    nlp_system.load_model_and_tokenizer()
    nlp_system.setup_zero_shot_classification()
    
    # Parse labels
    labels = [label.strip() for label in args.labels.split(',')]
    
    # Classify text
    result = nlp_system.zero_shot_classify(args.text, labels)
    
    # Display results
    print(f"\nText: {args.text}")
    print(f"Labels: {labels}")
    print("\nResults:")
    for i, (label, score) in enumerate(zip(result['labels'], result['scores'])):
        print(f"{i+1}. {label}: {score:.3f}")


def run_fine_tune(args, config):
    """Run fine-tuning."""
    print(f"Fine-tuning model: {args.model}")
    print(f"Epochs: {args.epochs}, Batch size: {args.batch_size}")
    print(f"Samples: {args.samples}")
    
    # Initialize NLP system
    nlp_system = TransferLearningNLP(model_name=args.model)
    nlp_system.load_model_and_tokenizer()
    
    # Create synthetic dataset
    print("Creating synthetic dataset...")
    dataset = nlp_system.create_synthetic_dataset(num_samples=args.samples)
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    train_dataset = dataset.select(range(train_size))
    eval_dataset = dataset.select(range(train_size, len(dataset)))
    
    # Tokenize datasets
    print("Tokenizing datasets...")
    train_dataset = nlp_system.tokenize_dataset(train_dataset)
    eval_dataset = nlp_system.tokenize_dataset(eval_dataset)
    
    # Fine-tune model
    print("Starting fine-tuning...")
    results = nlp_system.fine_tune_model(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size
    )
    
    print(f"\nFine-tuning completed!")
    print(f"Model saved to: {args.output_dir}")
    
    if results:
        print("\nEvaluation Results:")
        for metric, value in results.items():
            print(f"{metric}: {value:.4f}")


def run_evaluate(args, config):
    """Run model evaluation."""
    print(f"Evaluating model from: {args.model_path}")
    
    # Initialize NLP system
    nlp_system = TransferLearningNLP()
    nlp_system.load_fine_tuned_model(args.model_path)
    
    # Create test dataset
    test_dataset = nlp_system.create_synthetic_dataset(num_samples=args.test_samples)
    test_dataset = nlp_system.tokenize_dataset(test_dataset)
    
    # Evaluate model
    metrics = nlp_system.evaluate_model(test_dataset)
    
    print("\nEvaluation Results:")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")


def run_web_interface(args):
    """Start web interface."""
    print(f"Starting web interface on {args.host}:{args.port}")
    print("Open your browser and navigate to the URL shown above.")
    
    import subprocess
    import sys
    
    # Run Streamlit app
    cmd = [
        sys.executable, "-m", "streamlit", "run", 
        "web_app/app.py", 
        "--server.port", str(args.port),
        "--server.address", args.host
    ]
    
    subprocess.run(cmd)


def run_demo(args, config):
    """Run full demo."""
    print("Running Transfer Learning NLP Demo")
    print("=" * 50)
    
    # Initialize NLP system
    nlp_system = TransferLearningNLP(model_name=args.model)
    nlp_system.load_model_and_tokenizer()
    
    # 1. Zero-shot classification demo
    print("\n1. Zero-Shot Classification Demo")
    print("-" * 30)
    
    nlp_system.setup_zero_shot_classification()
    
    test_texts = [
        "This movie is absolutely fantastic!",
        "I hate this product, it's terrible.",
        "The service was okay, nothing special."
    ]
    
    candidate_labels = ["positive", "negative", "neutral"]
    
    for text in test_texts:
        result = nlp_system.zero_shot_classify(text, candidate_labels)
        print(f"Text: {text}")
        print(f"Predicted: {result['labels'][0]} (confidence: {result['scores'][0]:.3f})")
        print()
    
    # 2. Fine-tuning demo
    print("\n2. Fine-Tuning Demo")
    print("-" * 20)
    
    # Create synthetic dataset
    dataset = nlp_system.create_synthetic_dataset(num_samples=args.samples)
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    train_dataset = dataset.select(range(train_size))
    eval_dataset = dataset.select(range(train_size, len(dataset)))
    
    # Tokenize datasets
    train_dataset = nlp_system.tokenize_dataset(train_dataset)
    eval_dataset = nlp_system.tokenize_dataset(eval_dataset)
    
    # Fine-tune model
    results = nlp_system.fine_tune_model(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir="./models/demo_model",
        num_epochs=2,
        learning_rate=2e-5,
        batch_size=4
    )
    
    print("Fine-tuning completed!")
    
    # 3. Fine-tuned model predictions
    print("\n3. Fine-Tuned Model Predictions")
    print("-" * 35)
    
    predictions = nlp_system.predict(test_texts)
    for text, pred in zip(test_texts, predictions):
        print(f"Text: {text} -> Predicted: {pred}")
    
    print("\nDemo completed successfully!")
    print("You can now use the fine-tuned model or start the web interface with:")
    print("python cli.py web")


if __name__ == "__main__":
    main()

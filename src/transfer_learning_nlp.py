"""
Transfer Learning for NLP Tasks

This module provides a comprehensive framework for transfer learning in NLP,
including fine-tuning pre-trained models, zero-shot classification, and
few-shot learning capabilities.
"""

import logging
import os
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path

import torch
import numpy as np
from datasets import Dataset, load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments,
    pipeline,
    AutoConfig
)
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
import evaluate

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class TransferLearningNLP:
    """
    A comprehensive class for transfer learning in NLP tasks.
    
    Supports:
    - Fine-tuning pre-trained models
    - Zero-shot classification
    - Few-shot learning
    - Model evaluation and comparison
    """
    
    def __init__(
        self,
        model_name: str = "distilbert-base-uncased",
        num_labels: int = 2,
        device: Optional[str] = None
    ):
        """
        Initialize the TransferLearningNLP instance.
        
        Args:
            model_name: Name of the pre-trained model to use
            num_labels: Number of classification labels
            device: Device to run the model on ('cuda', 'cpu', or None for auto)
        """
        self.model_name = model_name
        self.num_labels = num_labels
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        
        # Initialize model components
        self.tokenizer = None
        self.model = None
        self.trainer = None
        self.zero_shot_pipeline = None
        
        logger.info(f"Initialized TransferLearningNLP with model: {model_name}")
        logger.info(f"Using device: {self.device}")
    
    def load_model_and_tokenizer(self) -> None:
        """Load the pre-trained model and tokenizer."""
        try:
            logger.info(f"Loading model and tokenizer: {self.model_name}")
            
            # Load tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            
            # Load model configuration and update num_labels
            config = AutoConfig.from_pretrained(self.model_name)
            config.num_labels = self.num_labels
            
            # Load model
            self.model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, 
                config=config
            )
            
            logger.info("Model and tokenizer loaded successfully")
            
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            raise
    
    def create_synthetic_dataset(self, num_samples: int = 1000) -> Dataset:
        """
        Create a synthetic dataset for demonstration purposes.
        
        Args:
            num_samples: Number of samples to generate
            
        Returns:
            Dataset object with synthetic text classification data
        """
        logger.info(f"Creating synthetic dataset with {num_samples} samples")
        
        # Generate synthetic data
        positive_texts = [
            "This is absolutely amazing and wonderful!",
            "I love this product, it's fantastic!",
            "Outstanding quality and excellent service.",
            "Perfect! Highly recommended to everyone.",
            "Brilliant work, very impressive results.",
            "Excellent performance, exceeded expectations.",
            "Wonderful experience, will definitely buy again.",
            "Fantastic product, great value for money.",
            "Outstanding customer service and support.",
            "Amazing quality, very satisfied with purchase."
        ]
        
        negative_texts = [
            "This is terrible and disappointing.",
            "Worst product I've ever bought.",
            "Poor quality and bad customer service.",
            "Completely useless, waste of money.",
            "Horrible experience, would not recommend.",
            "Very disappointed with this purchase.",
            "Bad quality, broke after one day.",
            "Terrible customer support, no help at all.",
            "Waste of time and money, avoid this.",
            "Poor design and functionality issues."
        ]
        
        # Generate balanced dataset
        texts = []
        labels = []
        
        for _ in range(num_samples // 2):
            texts.append(np.random.choice(positive_texts))
            labels.append(1)  # Positive
            
            texts.append(np.random.choice(negative_texts))
            labels.append(0)  # Negative
        
        # Create dataset
        dataset = Dataset.from_dict({
            "text": texts,
            "label": labels
        })
        
        logger.info(f"Created synthetic dataset with {len(dataset)} samples")
        return dataset
    
    def tokenize_dataset(self, dataset: Dataset) -> Dataset:
        """
        Tokenize the dataset for model training.
        
        Args:
            dataset: Input dataset
            
        Returns:
            Tokenized dataset
        """
        def tokenize_function(examples):
            return self.tokenizer(
                examples["text"],
                padding="max_length",
                truncation=True,
                max_length=512
            )
        
        logger.info("Tokenizing dataset")
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        return tokenized_dataset
    
    def fine_tune_model(
        self,
        train_dataset: Dataset,
        eval_dataset: Optional[Dataset] = None,
        output_dir: str = "./models/fine_tuned",
        num_epochs: int = 3,
        learning_rate: float = 2e-5,
        batch_size: int = 8
    ) -> Dict[str, float]:
        """
        Fine-tune the pre-trained model on the given dataset.
        
        Args:
            train_dataset: Training dataset
            eval_dataset: Evaluation dataset (optional)
            output_dir: Directory to save the fine-tuned model
            num_epochs: Number of training epochs
            learning_rate: Learning rate for training
            batch_size: Batch size for training
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if self.model is None or self.tokenizer is None:
            self.load_model_and_tokenizer()
        
        logger.info("Starting model fine-tuning")
        
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Define training arguments
        training_args = TrainingArguments(
            output_dir=output_dir,
            evaluation_strategy="epoch" if eval_dataset else "no",
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=num_epochs,
            weight_decay=0.01,
            logging_dir=f"{output_dir}/logs",
            logging_steps=100,
            save_strategy="epoch",
            load_best_model_at_end=True if eval_dataset else False,
            metric_for_best_model="eval_accuracy" if eval_dataset else None,
        )
        
        # Initialize trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            tokenizer=self.tokenizer,
        )
        
        # Train the model
        self.trainer.train()
        
        # Evaluate the model
        if eval_dataset:
            results = self.trainer.evaluate()
            logger.info(f"Fine-tuning completed. Results: {results}")
            return results
        else:
            logger.info("Fine-tuning completed")
            return {}
    
    def setup_zero_shot_classification(self) -> None:
        """Set up zero-shot classification pipeline."""
        logger.info("Setting up zero-shot classification pipeline")
        
        self.zero_shot_pipeline = pipeline(
            "zero-shot-classification",
            model=self.model_name,
            device=0 if self.device == "cuda" else -1
        )
    
    def zero_shot_classify(
        self,
        text: str,
        candidate_labels: List[str]
    ) -> Dict[str, Union[str, float, List[float]]]:
        """
        Perform zero-shot classification on the given text.
        
        Args:
            text: Input text to classify
            candidate_labels: List of possible labels
            
        Returns:
            Dictionary with predicted label and scores
        """
        if self.zero_shot_pipeline is None:
            self.setup_zero_shot_classification()
        
        result = self.zero_shot_pipeline(text, candidate_labels)
        return result
    
    def predict(self, texts: Union[str, List[str]]) -> Union[str, List[str]]:
        """
        Make predictions using the fine-tuned model.
        
        Args:
            texts: Input text(s) to predict
            
        Returns:
            Predicted label(s)
        """
        if self.trainer is None:
            raise ValueError("Model must be fine-tuned before making predictions")
        
        # Handle single text input
        if isinstance(texts, str):
            texts = [texts]
            single_input = True
        else:
            single_input = False
        
        # Tokenize inputs
        inputs = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        
        # Move to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        # Make predictions
        with torch.no_grad():
            outputs = self.model(**inputs)
            predictions = torch.nn.functional.softmax(outputs.logits, dim=-1)
            predicted_labels = torch.argmax(predictions, dim=-1)
        
        # Convert to labels
        label_names = ["negative", "positive"]  # Default labels
        predicted_labels = [label_names[label.item()] for label in predicted_labels]
        
        return predicted_labels[0] if single_input else predicted_labels
    
    def evaluate_model(
        self,
        test_dataset: Dataset,
        metric_name: str = "accuracy"
    ) -> Dict[str, float]:
        """
        Evaluate the model on a test dataset.
        
        Args:
            test_dataset: Test dataset
            metric_name: Name of the metric to compute
            
        Returns:
            Dictionary containing evaluation metrics
        """
        if self.trainer is None:
            raise ValueError("Model must be fine-tuned before evaluation")
        
        logger.info("Evaluating model on test dataset")
        
        # Get predictions
        predictions = self.trainer.predict(test_dataset)
        predicted_labels = np.argmax(predictions.predictions, axis=-1)
        true_labels = predictions.label_ids
        
        # Compute metrics
        accuracy = accuracy_score(true_labels, predicted_labels)
        precision, recall, f1, _ = precision_recall_fscore_support(
            true_labels, predicted_labels, average="weighted"
        )
        
        metrics = {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1
        }
        
        logger.info(f"Evaluation metrics: {metrics}")
        return metrics
    
    def save_model(self, path: str) -> None:
        """
        Save the fine-tuned model and tokenizer.
        
        Args:
            path: Directory path to save the model
        """
        if self.model is None or self.tokenizer is None:
            raise ValueError("No model to save")
        
        logger.info(f"Saving model to {path}")
        os.makedirs(path, exist_ok=True)
        
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        
        logger.info("Model saved successfully")
    
    def load_fine_tuned_model(self, path: str) -> None:
        """
        Load a fine-tuned model from disk.
        
        Args:
            path: Directory path containing the saved model
        """
        logger.info(f"Loading fine-tuned model from {path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(path)
        self.model = AutoModelForSequenceClassification.from_pretrained(path)
        
        logger.info("Fine-tuned model loaded successfully")


def main():
    """Main function to demonstrate the transfer learning capabilities."""
    logger.info("Starting Transfer Learning NLP Demo")
    
    # Initialize the transfer learning system
    nlp_system = TransferLearningNLP(
        model_name="distilbert-base-uncased",
        num_labels=2
    )
    
    # Load model and tokenizer
    nlp_system.load_model_and_tokenizer()
    
    # Create synthetic dataset
    dataset = nlp_system.create_synthetic_dataset(num_samples=200)
    
    # Split dataset
    train_size = int(0.8 * len(dataset))
    train_dataset = dataset.select(range(train_size))
    eval_dataset = dataset.select(range(train_size, len(dataset)))
    
    # Tokenize datasets
    train_dataset = nlp_system.tokenize_dataset(train_dataset)
    eval_dataset = nlp_system.tokenize_dataset(eval_dataset)
    
    # Fine-tune the model
    results = nlp_system.fine_tune_model(
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        output_dir="./models/sentiment_classifier",
        num_epochs=2,
        learning_rate=2e-5,
        batch_size=4
    )
    
    # Demonstrate zero-shot classification
    nlp_system.setup_zero_shot_classification()
    
    test_texts = [
        "This movie is absolutely fantastic!",
        "I hate this product, it's terrible.",
        "The service was okay, nothing special."
    ]
    
    candidate_labels = ["positive", "negative", "neutral"]
    
    logger.info("Zero-shot classification results:")
    for text in test_texts:
        result = nlp_system.zero_shot_classify(text, candidate_labels)
        logger.info(f"Text: {text}")
        logger.info(f"Predicted: {result['labels'][0]} (confidence: {result['scores'][0]:.3f})")
    
    # Demonstrate fine-tuned model predictions
    logger.info("Fine-tuned model predictions:")
    predictions = nlp_system.predict(test_texts)
    for text, pred in zip(test_texts, predictions):
        logger.info(f"Text: {text} -> Predicted: {pred}")
    
    logger.info("Transfer Learning NLP Demo completed successfully!")


if __name__ == "__main__":
    main()

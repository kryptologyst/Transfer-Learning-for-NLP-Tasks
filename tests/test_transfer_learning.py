"""
Test suite for Transfer Learning NLP project.
"""

import pytest
import sys
import os
from unittest.mock import Mock, patch

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

from transfer_learning_nlp import TransferLearningNLP
from config import Config


class TestTransferLearningNLP:
    """Test cases for TransferLearningNLP class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.nlp_system = TransferLearningNLP(
            model_name="distilbert-base-uncased",
            num_labels=2
        )
    
    def test_initialization(self):
        """Test class initialization."""
        assert self.nlp_system.model_name == "distilbert-base-uncased"
        assert self.nlp_system.num_labels == 2
        assert self.nlp_system.device in ["cuda", "cpu"]
        assert self.nlp_system.tokenizer is None
        assert self.nlp_system.model is None
    
    @patch('transformers.AutoTokenizer.from_pretrained')
    @patch('transformers.AutoModelForSequenceClassification.from_pretrained')
    @patch('transformers.AutoConfig.from_pretrained')
    def test_load_model_and_tokenizer(self, mock_config, mock_model, mock_tokenizer):
        """Test model and tokenizer loading."""
        # Mock the transformers
        mock_tokenizer.return_value = Mock()
        mock_config.return_value = Mock()
        mock_model.return_value = Mock()
        
        # Test loading
        self.nlp_system.load_model_and_tokenizer()
        
        # Verify calls
        mock_tokenizer.assert_called_once()
        mock_config.assert_called_once()
        mock_model.assert_called_once()
        
        assert self.nlp_system.tokenizer is not None
        assert self.nlp_system.model is not None
    
    def test_create_synthetic_dataset(self):
        """Test synthetic dataset creation."""
        dataset = self.nlp_system.create_synthetic_dataset(num_samples=100)
        
        assert len(dataset) == 100
        assert "text" in dataset.column_names
        assert "label" in dataset.column_names
        
        # Check that labels are balanced
        labels = dataset["label"]
        assert sum(labels) == 50  # Half should be positive (1)
        assert len(labels) - sum(labels) == 50  # Half should be negative (0)
    
    @patch('transformers.AutoTokenizer.from_pretrained')
    def test_tokenize_dataset(self, mock_tokenizer):
        """Test dataset tokenization."""
        # Mock tokenizer
        mock_tokenizer_instance = Mock()
        mock_tokenizer_instance.return_value = {
            'input_ids': [[1, 2, 3, 4, 5]],
            'attention_mask': [[1, 1, 1, 1, 1]]
        }
        mock_tokenizer.return_value = mock_tokenizer_instance
        self.nlp_system.tokenizer = mock_tokenizer_instance
        
        # Create test dataset
        dataset = self.nlp_system.create_synthetic_dataset(num_samples=10)
        
        # Tokenize
        tokenized_dataset = self.nlp_system.tokenize_dataset(dataset)
        
        assert "input_ids" in tokenized_dataset.column_names
        assert "attention_mask" in tokenized_dataset.column_names
    
    def test_zero_shot_classify(self):
        """Test zero-shot classification."""
        # Mock the pipeline
        with patch('transformers.pipeline') as mock_pipeline:
            mock_pipeline_instance = Mock()
            mock_pipeline_instance.return_value = {
                'labels': ['positive', 'negative'],
                'scores': [0.8, 0.2]
            }
            mock_pipeline.return_value = mock_pipeline_instance
            
            # Test zero-shot classification
            result = self.nlp_system.zero_shot_classify(
                "This is great!", 
                ["positive", "negative"]
            )
            
            assert 'labels' in result
            assert 'scores' in result
            assert len(result['labels']) == 2
            assert len(result['scores']) == 2


class TestConfig:
    """Test cases for Config class."""
    
    def test_default_config(self):
        """Test default configuration."""
        config = Config()
        default_config = config.get_default_config()
        
        assert "model" in default_config
        assert "training" in default_config
        assert "data" in default_config
        assert "paths" in default_config
        assert "logging" in default_config
    
    def test_config_get_set(self):
        """Test configuration get and set methods."""
        config = Config()
        
        # Test get with default
        value = config.get("nonexistent.key", "default")
        assert value == "default"
        
        # Test set and get
        config.set("test.key", "test_value")
        value = config.get("test.key")
        assert value == "test_value"
    
    def test_config_update(self):
        """Test configuration update."""
        config = Config()
        
        updates = {
            "model": {
                "name": "bert-base-uncased"
            },
            "training": {
                "epochs": 5
            }
        }
        
        config.update(updates)
        
        assert config.get("model.name") == "bert-base-uncased"
        assert config.get("training.epochs") == 5


@pytest.fixture
def sample_dataset():
    """Create a sample dataset for testing."""
    from datasets import Dataset
    
    return Dataset.from_dict({
        "text": [
            "This is great!",
            "I hate this.",
            "It's okay.",
            "Amazing product!"
        ],
        "label": [1, 0, 1, 1]
    })


def test_dataset_creation(sample_dataset):
    """Test dataset creation."""
    assert len(sample_dataset) == 4
    assert "text" in sample_dataset.column_names
    assert "label" in sample_dataset.column_names


if __name__ == "__main__":
    pytest.main([__file__])

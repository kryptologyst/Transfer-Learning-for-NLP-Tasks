# Transfer Learning for NLP Tasks

A comprehensive framework for transfer learning in Natural Language Processing, featuring fine-tuning of pre-trained models, zero-shot classification, and few-shot learning capabilities.

## Features

- **Fine-tuning**: Fine-tune pre-trained transformer models (BERT, RoBERTa, DistilBERT) on custom datasets
- **Zero-shot Classification**: Classify text without any training using pre-trained models
- **Few-shot Learning**: Leverage small amounts of labeled data for classification
- **Web Interface**: Interactive Streamlit-based web application
- **CLI Interface**: Command-line interface for batch processing and automation
- **Comprehensive Evaluation**: Detailed metrics and visualizations
- **Synthetic Data Generation**: Create synthetic datasets for testing and demonstration
- **Modern Architecture**: Type hints, logging, configuration management, and testing

## Requirements

- Python 3.8+
- PyTorch 2.0+
- Transformers 4.30+
- Streamlit 1.25+
- And other dependencies listed in `requirements.txt`

## 🛠️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/kryptologyst/Transfer-Learning-for-NLP-Tasks.git
   cd Transfer-Learning-for-NLP-Tasks
   ```

2. **Create a virtual environment**:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Quick Start

### Web Interface (Recommended)

Start the interactive web interface:

```bash
python cli.py web
```

Then open your browser and navigate to `http://localhost:8501`

### Command Line Interface

#### Zero-shot Classification
```bash
python cli.py zero-shot --text "This movie is amazing!" --labels "positive,negative"
```

#### Fine-tune a Model
```bash
python cli.py fine-tune --model distilbert-base-uncased --epochs 3 --samples 1000
```

#### Run Full Demo
```bash
python cli.py demo --model distilbert-base-uncased --samples 200
```

### Python API

```python
from src.transfer_learning_nlp import TransferLearningNLP

# Initialize the system
nlp_system = TransferLearningNLP(model_name="distilbert-base-uncased")
nlp_system.load_model_and_tokenizer()

# Zero-shot classification
result = nlp_system.zero_shot_classify(
    "This product is fantastic!", 
    ["positive", "negative"]
)
print(f"Predicted: {result['labels'][0]} (confidence: {result['scores'][0]:.3f})")

# Fine-tuning
dataset = nlp_system.create_synthetic_dataset(num_samples=1000)
train_dataset = nlp_system.tokenize_dataset(dataset)
results = nlp_system.fine_tune_model(train_dataset)
```

## 📁 Project Structure

```
0526_Transfer_Learning_for_NLP_Tasks/
├── src/                          # Source code
│   ├── transfer_learning_nlp.py  # Main NLP system
│   └── config.py                 # Configuration management
├── web_app/                      # Web interface
│   └── app.py                    # Streamlit application
├── tests/                        # Test suite
│   └── test_transfer_learning.py # Unit tests
├── config/                       # Configuration files
│   └── config.yaml               # Default configuration
├── models/                       # Saved models (created at runtime)
├── data/                         # Data files (created at runtime)
├── logs/                         # Log files (created at runtime)
├── cli.py                        # Command-line interface
├── requirements.txt              # Python dependencies
├── .gitignore                    # Git ignore rules
└── README.md                     # This file
```

## 🔧 Configuration

The project uses YAML configuration files. You can modify `config/config.yaml` to customize:

- Model settings (name, number of labels, max length)
- Training parameters (epochs, learning rate, batch size)
- Data settings (train/eval/test splits, synthetic samples)
- Paths for models, data, logs, and output
- Logging configuration

## Testing

Run the test suite:

```bash
# Run all tests
pytest tests/

# Run with coverage
pytest tests/ --cov=src

# Run specific test file
pytest tests/test_transfer_learning.py
```

## Supported Models

- **DistilBERT**: Lightweight and fast
- **BERT**: Original transformer model
- **RoBERTa**: Optimized BERT variant
- **Custom Models**: Any Hugging Face model compatible with AutoModelForSequenceClassification

## Web Interface Features

The Streamlit web interface provides:

1. **Home Tab**: Overview and configuration display
2. **Zero-Shot Classification**: Interactive text classification
3. **Fine-Tuning**: Train models with synthetic or custom datasets
4. **Model Evaluation**: Comprehensive metrics and visualizations

### Web Interface Screenshots

- Interactive text input with real-time classification
- Training progress monitoring
- Confusion matrix and accuracy metrics
- Model comparison tools

## Performance Metrics

The framework provides comprehensive evaluation metrics:

- **Accuracy**: Overall classification accuracy
- **Precision**: Precision for each class
- **Recall**: Recall for each class
- **F1-Score**: Harmonic mean of precision and recall
- **Confusion Matrix**: Visual representation of predictions

## Use Cases

### Sentiment Analysis
```python
# Analyze sentiment of customer reviews
result = nlp_system.zero_shot_classify(
    "The customer service was excellent!", 
    ["positive", "negative", "neutral"]
)
```

### Text Classification
```python
# Classify news articles
result = nlp_system.zero_shot_classify(
    "Breaking: New AI breakthrough announced", 
    ["technology", "sports", "politics", "entertainment"]
)
```

### Custom Domain Fine-tuning
```python
# Fine-tune on domain-specific data
nlp_system.fine_tune_model(
    train_dataset=domain_dataset,
    num_epochs=5,
    learning_rate=1e-5
)
```

## Advanced Features

### Few-Shot Learning
The framework supports few-shot learning by:
- Using small amounts of labeled data
- Leveraging pre-trained representations
- Fine-tuning with minimal samples

### Model Comparison
Compare different models:
```python
models = ["bert-base-uncased", "roberta-base", "distilbert-base-uncased"]
for model_name in models:
    nlp_system = TransferLearningNLP(model_name=model_name)
    # Compare performance...
```

### Custom Datasets
While the framework includes synthetic data generation, you can easily integrate custom datasets:

```python
from datasets import Dataset

# Load your custom dataset
custom_dataset = Dataset.from_dict({
    "text": your_texts,
    "label": your_labels
})

# Use with the framework
tokenized_dataset = nlp_system.tokenize_dataset(custom_dataset)
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or use CPU
2. **Model Loading Errors**: Check internet connection and model name
3. **Import Errors**: Ensure all dependencies are installed

### Debug Mode

Enable debug logging:
```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests for new functionality
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Hugging Face for the transformers library
- Streamlit for the web interface framework
- The open-source NLP community for pre-trained models

## Additional Resources

- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers/)
- [Streamlit Documentation](https://docs.streamlit.io/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [Transfer Learning in NLP](https://arxiv.org/abs/1905.03197)

## Support

For questions, issues, or contributions, please:
1. Check the existing issues
2. Create a new issue with detailed description
3. Contact the maintainers
# Transfer-Learning-for-NLP-Tasks

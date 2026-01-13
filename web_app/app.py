"""
Streamlit Web Interface for Transfer Learning NLP

This module provides a user-friendly web interface for interacting with
the transfer learning NLP system.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from typing import List, Dict
import sys
import os

# Add src directory to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from transfer_learning_nlp import TransferLearningNLP


def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Transfer Learning for NLP",
        page_icon="🤖",
        layout="wide"
    )
    
    st.title("🤖 Transfer Learning for NLP Tasks")
    st.markdown("---")
    
    # Sidebar for configuration
    with st.sidebar:
        st.header("Configuration")
        
        # Model selection
        model_options = {
            "DistilBERT": "distilbert-base-uncased",
            "BERT": "bert-base-uncased",
            "RoBERTa": "roberta-base"
        }
        
        selected_model = st.selectbox(
            "Select Model",
            options=list(model_options.keys()),
            index=0
        )
        
        model_name = model_options[selected_model]
        
        # Number of labels
        num_labels = st.selectbox(
            "Number of Labels",
            options=[2, 3, 4, 5],
            index=0
        )
        
        # Training parameters
        st.subheader("Training Parameters")
        num_epochs = st.slider("Number of Epochs", 1, 10, 3)
        learning_rate = st.slider("Learning Rate", 1e-6, 1e-3, 2e-5, format="%.0e")
        batch_size = st.slider("Batch Size", 1, 16, 4)
        dataset_size = st.slider("Dataset Size", 100, 1000, 200)
    
    # Initialize the NLP system
    if 'nlp_system' not in st.session_state:
        with st.spinner("Initializing NLP system..."):
            st.session_state.nlp_system = TransferLearningNLP(
                model_name=model_name,
                num_labels=num_labels
            )
            st.session_state.nlp_system.load_model_and_tokenizer()
    
    # Main content tabs
    tab1, tab2, tab3, tab4 = st.tabs([
        "🏠 Home", 
        "🎯 Zero-Shot Classification", 
        "🔧 Fine-Tuning", 
        "📊 Model Evaluation"
    ])
    
    with tab1:
        st.header("Welcome to Transfer Learning NLP!")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("What is Transfer Learning?")
            st.markdown("""
            Transfer learning is a machine learning technique where a model 
            trained on one task is reused as the starting point for a model 
            on a second task. In NLP, this typically involves:
            
            - Using pre-trained language models (BERT, RoBERTa, etc.)
            - Fine-tuning on specific tasks
            - Leveraging learned representations
            """)
        
        with col2:
            st.subheader("Features")
            st.markdown("""
            This application provides:
            
            ✅ **Zero-Shot Classification** - Classify text without training
            ✅ **Fine-Tuning** - Train models on custom datasets
            ✅ **Model Evaluation** - Comprehensive metrics and visualizations
            ✅ **Interactive Interface** - Easy-to-use web interface
            """)
        
        st.subheader("Current Model Configuration")
        config_df = pd.DataFrame({
            "Parameter": ["Model", "Number of Labels", "Device"],
            "Value": [
                selected_model,
                num_labels,
                st.session_state.nlp_system.device
            ]
        })
        st.dataframe(config_df, use_container_width=True)
    
    with tab2:
        st.header("Zero-Shot Classification")
        st.markdown("Classify text without any training using pre-trained models.")
        
        # Input text
        input_text = st.text_area(
            "Enter text to classify:",
            value="This movie is absolutely fantastic! I loved every minute of it.",
            height=100
        )
        
        # Candidate labels
        st.subheader("Candidate Labels")
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**Default Labels:**")
            default_labels = ["positive", "negative", "neutral"]
            for i, label in enumerate(default_labels):
                st.write(f"{i+1}. {label}")
        
        with col2:
            st.markdown("**Custom Labels:**")
            custom_labels = st.text_input(
                "Enter custom labels (comma-separated):",
                value="positive, negative"
            )
            custom_labels_list = [label.strip() for label in custom_labels.split(",")]
        
        # Classification button
        if st.button("Classify Text", type="primary"):
            if input_text.strip():
                with st.spinner("Classifying..."):
                    try:
                        # Use custom labels if provided, otherwise use default
                        labels_to_use = custom_labels_list if custom_labels.strip() else default_labels
                        
                        result = st.session_state.nlp_system.zero_shot_classify(
                            input_text, labels_to_use
                        )
                        
                        # Display results
                        st.subheader("Classification Results")
                        
                        # Create results dataframe
                        results_df = pd.DataFrame({
                            "Label": result["labels"],
                            "Score": result["scores"]
                        })
                        
                        # Display as table
                        st.dataframe(results_df, use_container_width=True)
                        
                        # Display as bar chart
                        fig = px.bar(
                            results_df,
                            x="Label",
                            y="Score",
                            title="Classification Confidence Scores",
                            color="Score",
                            color_continuous_scale="viridis"
                        )
                        fig.update_layout(yaxis_title="Confidence Score")
                        st.plotly_chart(fig, use_container_width=True)
                        
                        # Highlight top prediction
                        top_label = result["labels"][0]
                        top_score = result["scores"][0]
                        
                        st.success(f"🎯 **Predicted Label:** {top_label} (Confidence: {top_score:.3f})")
                        
                    except Exception as e:
                        st.error(f"Error during classification: {str(e)}")
            else:
                st.warning("Please enter some text to classify.")
    
    with tab3:
        st.header("Fine-Tuning")
        st.markdown("Fine-tune pre-trained models on custom datasets.")
        
        # Dataset options
        st.subheader("Dataset Options")
        
        dataset_option = st.radio(
            "Choose dataset:",
            ["Synthetic Dataset", "Upload Custom Dataset"],
            index=0
        )
        
        if dataset_option == "Synthetic Dataset":
            st.info(f"Using synthetic dataset with {dataset_size} samples")
            
            if st.button("Start Fine-Tuning", type="primary"):
                with st.spinner("Fine-tuning model..."):
                    try:
                        # Create synthetic dataset
                        dataset = st.session_state.nlp_system.create_synthetic_dataset(
                            num_samples=dataset_size
                        )
                        
                        # Split dataset
                        train_size = int(0.8 * len(dataset))
                        train_dataset = dataset.select(range(train_size))
                        eval_dataset = dataset.select(range(train_size, len(dataset)))
                        
                        # Tokenize datasets
                        train_dataset = st.session_state.nlp_system.tokenize_dataset(train_dataset)
                        eval_dataset = st.session_state.nlp_system.tokenize_dataset(eval_dataset)
                        
                        # Fine-tune model
                        results = st.session_state.nlp_system.fine_tune_model(
                            train_dataset=train_dataset,
                            eval_dataset=eval_dataset,
                            output_dir="./models/fine_tuned",
                            num_epochs=num_epochs,
                            learning_rate=learning_rate,
                            batch_size=batch_size
                        )
                        
                        st.success("Fine-tuning completed successfully!")
                        
                        # Display results
                        if results:
                            st.subheader("Training Results")
                            results_df = pd.DataFrame(list(results.items()), 
                                                     columns=["Metric", "Value"])
                            st.dataframe(results_df, use_container_width=True)
                        
                        # Test predictions
                        st.subheader("Test Predictions")
                        test_texts = [
                            "This is amazing!",
                            "I hate this product.",
                            "It's okay, nothing special."
                        ]
                        
                        predictions = st.session_state.nlp_system.predict(test_texts)
                        
                        test_df = pd.DataFrame({
                            "Text": test_texts,
                            "Prediction": predictions
                        })
                        st.dataframe(test_df, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error during fine-tuning: {str(e)}")
        
        else:
            st.info("Custom dataset upload feature coming soon!")
    
    with tab4:
        st.header("Model Evaluation")
        st.markdown("Evaluate model performance with comprehensive metrics.")
        
        if st.session_state.nlp_system.trainer is not None:
            st.success("✅ Model is fine-tuned and ready for evaluation")
            
            # Create sample evaluation data
            eval_texts = [
                "This product is excellent!",
                "Terrible quality, very disappointed.",
                "Good value for money.",
                "Worst purchase ever made.",
                "Amazing service and support.",
                "Poor customer experience.",
                "Outstanding performance!",
                "Complete waste of time."
            ]
            
            eval_labels = ["positive", "negative", "positive", "negative", 
                          "positive", "negative", "positive", "negative"]
            
            if st.button("Run Evaluation", type="primary"):
                with st.spinner("Evaluating model..."):
                    try:
                        # Make predictions
                        predictions = st.session_state.nlp_system.predict(eval_texts)
                        
                        # Create evaluation dataframe
                        eval_df = pd.DataFrame({
                            "Text": eval_texts,
                            "True Label": eval_labels,
                            "Predicted Label": predictions,
                            "Correct": [true == pred for true, pred in zip(eval_labels, predictions)]
                        })
                        
                        st.subheader("Evaluation Results")
                        st.dataframe(eval_df, use_container_width=True)
                        
                        # Calculate metrics
                        accuracy = sum(eval_df["Correct"]) / len(eval_df)
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Accuracy", f"{accuracy:.3f}")
                        with col2:
                            st.metric("Total Samples", len(eval_df))
                        with col3:
                            st.metric("Correct Predictions", sum(eval_df["Correct"]))
                        
                        # Confusion matrix visualization
                        st.subheader("Confusion Matrix")
                        
                        # Create confusion matrix data
                        labels = ["negative", "positive"]
                        confusion_data = []
                        
                        for true_label in labels:
                            for pred_label in labels:
                                count = sum(
                                    1 for true, pred in zip(eval_labels, predictions)
                                    if true == true_label and pred == pred_label
                                )
                                confusion_data.append({
                                    "True Label": true_label,
                                    "Predicted Label": pred_label,
                                    "Count": count
                                })
                        
                        confusion_df = pd.DataFrame(confusion_data)
                        
                        fig = px.bar(
                            confusion_df,
                            x="True Label",
                            y="Count",
                            color="Predicted Label",
                            title="Confusion Matrix",
                            barmode="group"
                        )
                        st.plotly_chart(fig, use_container_width=True)
                        
                    except Exception as e:
                        st.error(f"Error during evaluation: {str(e)}")
        else:
            st.warning("⚠️ Please fine-tune a model first before evaluation.")
            st.info("Go to the 'Fine-Tuning' tab to train a model.")


if __name__ == "__main__":
    main()

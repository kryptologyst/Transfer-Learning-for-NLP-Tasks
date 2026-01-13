"""
Data generation utilities for Transfer Learning NLP project.
"""

import json
import csv
from pathlib import Path
from typing import List, Dict, Any
import random


def generate_sentiment_dataset(
    output_path: str = "data/sentiment_dataset.json",
    num_samples: int = 1000
) -> None:
    """
    Generate a synthetic sentiment analysis dataset.
    
    Args:
        output_path: Path to save the dataset
        num_samples: Number of samples to generate
    """
    # Positive sentiment templates
    positive_templates = [
        "This {product} is absolutely {adjective}!",
        "I love this {product}, it's {adjective}!",
        "Outstanding {product} with {adjective} quality.",
        "Perfect {product}! Highly recommended.",
        "Brilliant {product}, very {adjective}.",
        "Excellent {product}, exceeded expectations.",
        "Wonderful {product}, will definitely buy again.",
        "Fantastic {product}, great value for money.",
        "Outstanding {product} and customer service.",
        "Amazing {product}, very satisfied."
    ]
    
    # Negative sentiment templates
    negative_templates = [
        "This {product} is terrible and {adjective}.",
        "Worst {product} I've ever bought.",
        "Poor {product} quality and bad service.",
        "Completely useless {product}, waste of money.",
        "Horrible {product}, would not recommend.",
        "Very disappointed with this {product}.",
        "Bad {product} quality, broke quickly.",
        "Terrible {product} support, no help at all.",
        "Waste of time and money, avoid this {product}.",
        "Poor {product} design and functionality."
    ]
    
    # Product categories
    products = [
        "smartphone", "laptop", "headphones", "camera", "tablet",
        "book", "movie", "restaurant", "hotel", "service",
        "app", "website", "game", "software", "tool"
    ]
    
    # Adjectives
    positive_adjectives = [
        "amazing", "wonderful", "fantastic", "excellent", "outstanding",
        "brilliant", "perfect", "great", "superb", "incredible"
    ]
    
    negative_adjectives = [
        "disappointing", "awful", "terrible", "horrible", "useless",
        "poor", "bad", "disgusting", "pathetic", "worthless"
    ]
    
    # Generate dataset
    dataset = []
    
    for i in range(num_samples):
        if i % 2 == 0:  # Positive samples
            template = random.choice(positive_templates)
            product = random.choice(products)
            adjective = random.choice(positive_adjectives)
            label = 1
        else:  # Negative samples
            template = random.choice(negative_templates)
            product = random.choice(products)
            adjective = random.choice(negative_adjectives)
            label = 0
        
        text = template.format(product=product, adjective=adjective)
        
        dataset.append({
            "id": i,
            "text": text,
            "label": label,
            "label_text": "positive" if label == 1 else "negative"
        })
    
    # Save dataset
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    
    print(f"Generated {num_samples} samples and saved to {output_path}")


def generate_classification_dataset(
    output_path: str = "data/classification_dataset.json",
    num_samples: int = 1000,
    categories: List[str] = None
) -> None:
    """
    Generate a synthetic text classification dataset.
    
    Args:
        output_path: Path to save the dataset
        num_samples: Number of samples to generate
        categories: List of categories to generate
    """
    if categories is None:
        categories = ["technology", "sports", "politics", "entertainment", "science"]
    
    # Category-specific templates
    templates = {
        "technology": [
            "New {tech_product} announced with {feature}",
            "Tech company releases {tech_product} with {feature}",
            "Latest {tech_product} features {feature}",
            "Revolutionary {tech_product} includes {feature}",
            "Innovative {tech_product} offers {feature}"
        ],
        "sports": [
            "Team wins championship with {sport_action}",
            "Player scores {sport_action} in game",
            "Match ends with {sport_action}",
            "Athlete achieves {sport_action}",
            "Game features {sport_action}"
        ],
        "politics": [
            "Government announces {policy}",
            "Politician proposes {policy}",
            "New {policy} implemented",
            "Policy change affects {policy}",
            "Political debate about {policy}"
        ],
        "entertainment": [
            "New {entertainment} released",
            "Actor stars in {entertainment}",
            "Movie features {entertainment}",
            "Entertainment industry {entertainment}",
            "Popular {entertainment} continues"
        ],
        "science": [
            "Scientists discover {discovery}",
            "Research shows {discovery}",
            "Study reveals {discovery}",
            "Scientific breakthrough in {discovery}",
            "New findings about {discovery}"
        ]
    }
    
    # Category-specific vocabulary
    vocabulary = {
        "technology": {
            "tech_product": ["smartphone", "computer", "AI system", "robot", "software"],
            "feature": ["advanced AI", "better performance", "new design", "improved battery"]
        },
        "sports": {
            "sport_action": ["amazing goal", "perfect shot", "victory", "record time", "great play"]
        },
        "politics": {
            "policy": ["new law", "economic reform", "healthcare plan", "education policy", "tax changes"]
        },
        "entertainment": {
            "entertainment": ["movie", "TV show", "music album", "book", "game"]
        },
        "science": {
            "discovery": ["new species", "medical breakthrough", "space exploration", "climate research"]
        }
    }
    
    # Generate dataset
    dataset = []
    
    for i in range(num_samples):
        category = random.choice(categories)
        template = random.choice(templates[category])
        
        # Fill template with vocabulary
        text = template
        for key, values in vocabulary[category].items():
            text = text.replace(f"{{{key}}}", random.choice(values))
        
        dataset.append({
            "id": i,
            "text": text,
            "label": categories.index(category),
            "label_text": category
        })
    
    # Save dataset
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(dataset, f, indent=2, ensure_ascii=False)
    
    print(f"Generated {num_samples} samples with {len(categories)} categories")
    print(f"Categories: {', '.join(categories)}")
    print(f"Saved to {output_path}")


def convert_to_csv(json_path: str, csv_path: str) -> None:
    """
    Convert JSON dataset to CSV format.
    
    Args:
        json_path: Path to JSON file
        csv_path: Path to save CSV file
    """
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)
    
    print(f"Converted {json_path} to {csv_path}")


def main():
    """Generate sample datasets."""
    print("Generating synthetic datasets...")
    
    # Generate sentiment analysis dataset
    generate_sentiment_dataset("data/sentiment_dataset.json", num_samples=2000)
    
    # Generate text classification dataset
    generate_classification_dataset(
        "data/classification_dataset.json", 
        num_samples=1500,
        categories=["technology", "sports", "politics", "entertainment", "science"]
    )
    
    # Convert to CSV
    convert_to_csv("data/sentiment_dataset.json", "data/sentiment_dataset.csv")
    convert_to_csv("data/classification_dataset.json", "data/classification_dataset.csv")
    
    print("Dataset generation completed!")


if __name__ == "__main__":
    main()

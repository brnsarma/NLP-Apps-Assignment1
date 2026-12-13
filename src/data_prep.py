import json
import os
from datasets import load_dataset
import random

def prepare_squad_data(sample_size=50, output_dir="data"):
    """
    Loads SQuAD v2.0, extracts a balanced sample of answerable and 
    unanswerable questions, and saves it locally as JSON.
    """
    # Create the data directory if it doesn't exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    print("Downloading/Loading SQuAD v2.0 dataset (this may take a moment)...")
    # Using the namespaced identifier
    dataset = load_dataset("rajpurkar/squad_v2", split="validation")

    answerable = []
    unanswerable = []

    print("Filtering answerable and unanswerable examples...")
    for example in dataset:
        # In SQuAD v2, if 'answers' has text, it's answerable. 
        # If 'answers' is empty, it's impossible to answer.
        is_impossible = len(example['answers']['text']) == 0
        
        if is_impossible:
            unanswerable.append(example)
        else:
            answerable.append(example)

        # Stop once we have enough of each (half and half)
        if len(answerable) >= sample_size // 2 and len(unanswerable) >= sample_size // 2:
            break

    # Combine and shuffle the sample
    sampled_data = answerable[:sample_size // 2] + unanswerable[:sample_size // 2]
    random.seed(42) # For reproducibility
    random.shuffle(sampled_data)

    # Format the data cleanly for our pipelines
    formatted_data = []
    for i, item in enumerate(sampled_data):
        # Extract the gold answers
        gold_answers = item['answers']['text']
        is_imp = len(gold_answers) == 0
        
        formatted_data.append({
            "id": f"q_{i}",
            "question": item['question'],
            "context": item['context'],
            "is_impossible": is_imp,
            "gold_answers": gold_answers
        })

    # Save to JSON
    output_file = os.path.join(output_dir, "squad_sample.json")
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(formatted_data, f, indent=4)

    print(f"\nSuccess! Saved {len(formatted_data)} examples to {output_file}")
    print(f"Answerable questions: {len(answerable[:sample_size // 2])}")
    print(f"Unanswerable questions: {len(unanswerable[:sample_size // 2])}")

if __name__ == "__main__":
    prepare_squad_data(sample_size=50)
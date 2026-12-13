import json
from evaluate_extractive import normalize_text, is_correct

with open('data/extractive_predictions.json', 'r') as f:
    data = json.load(f)

print("--- Cases with Low Recall@1 but High MRR (Correct Answer at Rank 2 or 3) ---\n")

for item in data:
    preds = item['predictions']
    gold = item['gold_answers']
    impossible = item['gold_is_impossible']
    
    # Check if Rank 1 is wrong
    rank1_correct = is_correct(preds[0]['answer'], gold, impossible)
    
    if not rank1_correct and len(preds) > 1:
        # Check if Rank 2 or 3 is correct
        for pred in preds[1:3]:
            if is_correct(pred['answer'], gold, impossible):
                print(f"Question: {item['question']}")
                print(f"  Rank 1 (Wrong): '{preds[0]['answer']}' (Confidence: {preds[0]['confidence']})")
                print(f"  Rank {pred['rank']} (Correct): '{pred['answer']}' (Confidence: {pred['confidence']})")
                print("-" * 50)
                break
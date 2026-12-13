import json
import string
import re

def normalize_text(s):
    """Lowercase, remove punctuation and articles, and fix whitespace."""
    def remove_articles(text):
        return re.sub(r'\b(a|an|the)\b', ' ', text)
    def white_space_fix(text):
        return ' '.join(text.split())
    def remove_punc(text):
        exclude = set(string.punctuation)
        return ''.join(ch for ch in text if ch not in exclude)
    def lower(text):
        return text.lower()
    return white_space_fix(remove_articles(remove_punc(lower(s))))

def is_correct(prediction, gold_answers, is_impossible):
    """Checks if a single prediction is correct."""
    pred_norm = normalize_text(prediction)
    
    if is_impossible:
        return pred_norm == "unanswerable"
    else:
        if pred_norm == "unanswerable":
            return False
        for gold in gold_answers:
            if pred_norm == normalize_text(gold):
                return True
        return False

def calculate_metrics(predictions_file="outputs/extractive_predictions.json"):
    with open(predictions_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    recall_at_k = {k: 0 for k in range(1, 11)}
    reciprocal_ranks = []
    average_precisions = []

    for item in data:
        gold_answers = item['gold_answers']
        is_impossible = item['gold_is_impossible']
        preds = item['predictions']
        
        first_correct_rank = None
        seen_answers = set() # Keep track of duplicates
        num_correct = 0
        sum_precisions = 0.0
        
        for pred in preds:
            rank = pred['rank']
            answer = pred['answer']
            answer_norm = normalize_text(answer)
            
            # Skip duplicates
            if answer_norm in seen_answers:
                continue
            seen_answers.add(answer_norm)
            
            if is_correct(answer, gold_answers, is_impossible):
                if first_correct_rank is None:
                    first_correct_rank = rank
                    # Recall@K: Count a hit for this rank and all larger K
                    for k in range(rank, 11):
                        recall_at_k[k] += 1
                
                # For MAP (Average Precision), we might hit the correct answer 
                # multiple times if there are multiple gold answers. We count it.
                num_correct += 1
                sum_precisions += num_correct / rank
                
        if first_correct_rank is not None:
            reciprocal_ranks.append(1.0 / first_correct_rank)
        else:
            reciprocal_ranks.append(0.0)
            
        if num_correct > 0:
            average_precisions.append(sum_precisions / num_correct)
        else:
            average_precisions.append(0.0)

    total_questions = len(data)
    
    print(f"Evaluated {total_questions} questions.\n")
    
    print("--- Recall@K ---")
    for k in range(1, 11):
        score = recall_at_k[k] / total_questions
        print(f"Recall@{k}: {score:.4f}")
        
    mrr = sum(reciprocal_ranks) / total_questions
    print(f"\n--- Mean Reciprocal Rank (MRR) ---")
    print(f"MRR: {mrr:.4f}")
    
    map_score = sum(average_precisions) / total_questions
    print(f"\n--- Mean Average Precision (MAP) ---")
    print(f"MAP: {map_score:.4f}")

if __name__ == "__main__":
    calculate_metrics()
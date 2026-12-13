import json
import torch
from transformers import pipeline

def run_extractive_qa(input_file="data/squad_sample.json", output_file="outputs/extractive_predictions.json", top_k=5):
    print("Loading Extractive QA model (deepset/roberta-base-squad2)...")
    
    # We use a RoBERTa model fine-tuned on SQuAD v2
    # device=-1 forces CPU usage (safe for your 2GB VRAM), device=0 would use GPU
    qa_pipeline = pipeline(
        "question-answering", 
        model="deepset/roberta-base-squad2", 
        tokenizer="deepset/roberta-base-squad2",
        device=-1 
    )

    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []
    
    print(f"Running inference on {len(data)} examples...")
    for item in data:
        question = item['question']
        context = item['context']
        
        # Run the pipeline. top_k=5 asks for the 5 best span candidates
        # handle_impossible_answer=True allows the model to predict 'no answer'
        predictions = qa_pipeline(
            question=question, 
            context=context, 
            top_k=top_k, 
            handle_impossible_answer=True
        )
        
        # The pipeline returns a list of dicts with 'score', 'start', 'end', 'answer'
        # If the highest score is for an empty string, it's predicting unanswerable.
        
        formatted_preds = []
        is_predicted_unanswerable = False
        
        for i, pred in enumerate(predictions):
            # Transformers uses an empty string for the "no answer" prediction
            if pred['answer'] == "":
                is_predicted_unanswerable = True
                answer_text = "Unanswerable"
            else:
                answer_text = pred['answer']
                
            formatted_preds.append({
                "rank": i + 1,
                "answer": answer_text,
                "confidence": round(float(pred['score']), 4)
            })

        results.append({
            "id": item['id'],
            "question": question,
            "gold_is_impossible": item['is_impossible'],
            "gold_answers": item['gold_answers'],
            "model_is_unanswerable": is_predicted_unanswerable,
            "predictions": formatted_preds
        })
        
        # Print a small sample of the first 3 to verify it's working
        if len(results) <= 3:
            print(f"\nQ: {question}")
            print(f"Gold Impossible: {item['is_impossible']} | Model Flagged Unanswerable: {is_predicted_unanswerable}")
            print(f"Top Prediction: {formatted_preds[0]}")

    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    print(f"\nSuccess! Saved predictions to {output_file}")

if __name__ == "__main__":
    run_extractive_qa()
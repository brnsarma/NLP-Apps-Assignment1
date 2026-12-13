import json
import ollama
import time
import re

def extract_score(judge_response):
    """Helper function to extract the numeric score from the LLM's output."""
    # Look for a digit between 1 and 5 in the response
    match = re.search(r'\b([1-5])\b', judge_response)
    if match:
        return int(match.group(1))
    return 0 # Return 0 if parsing fails

def evaluate_with_llm_judge(input_file="outputs/generative_predictions.json", output_file="outputs/generative_evaluations.json"):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []
    
    print(f"Running LLM-as-a-Judge evaluation on {len(data)} examples...")
    print("This will take a few minutes. Please wait...\n")

    for i, item in enumerate(data):
        question = item['question']
        context = item['context']
        answer = item['generated_answer']
        
        print(f"[{i+1}/{len(data)}] Evaluating: {question[:50]}...")

        # --- 1. Evaluate Faithfulness ---
        faithfulness_prompt = f"""You are an objective evaluator. 
Your task is to rate the FAITHFULNESS of an answer based ONLY on the provided context. 
Score from 1 to 5, where:
5 = The answer is entirely supported by the context.
1 = The answer contradicts the context or contains hallucinations.

Context: {context}
Question: {question}
Answer: {answer}

Provide only the numeric score (1-5). Do not include any other text."""

        try:
            faith_res = ollama.chat(model='qwen3.8:27b', messages=[{'role': 'user', 'content': faithfulness_prompt}], options={'temperature': 0.0})
            faith_score = extract_score(faith_res['message']['content'])
        except Exception as e:
            faith_score = 0

        # --- 2. Evaluate Answer Relevance ---
        relevance_prompt = f"""You are an objective evaluator. 
Your task is to rate the ANSWER RELEVANCE based on how effectively the answer addresses the question.
Score from 1 to 5, where:
5 = The answer directly and fully addresses the question.
1 = The answer is completely off-topic, redundant, or circular.

Question: {question}
Answer: {answer}

Provide only the numeric score (1-5). Do not include any other text."""
        
        try:
            rel_res = ollama.chat(model='qwen3.8:27b', messages=[{'role': 'user', 'content': relevance_prompt}], options={'temperature': 0.0})
            rel_score = extract_score(rel_res['message']['content'])
        except Exception as e:
            rel_score = 0

        print(f"   -> Faithfulness: {faith_score} | Relevance: {rel_score}")

        results.append({
            "id": item['id'],
            "question": question,
            "generated_answer": answer,
            "faithfulness_score": faith_score,
            "relevance_score": rel_score
        })

    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    # Calculate averages
    valid_faith = [r['faithfulness_score'] for r in results if r['faithfulness_score'] > 0]
    valid_rel = [r['relevance_score'] for r in results if r['relevance_score'] > 0]
    
    print("\n--- Final LLM-Judge Results ---")
    if valid_faith:
        print(f"Average Faithfulness Score: {sum(valid_faith)/len(valid_faith):.2f} / 5")
    if valid_rel:
        print(f"Average Relevance Score: {sum(valid_rel)/len(valid_rel):.2f} / 5")
        
    print(f"Success! Saved judge evaluations to {output_file}")

if __name__ == "__main__":
    evaluate_with_llm_judge()
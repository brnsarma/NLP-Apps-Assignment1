import json
import ollama
import time

def run_generative_qa(input_file="data/squad_sample.json", output_file="outputs/generative_predictions.json"):
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results = []
    
    print(f"Running Generative QA on {len(data)} examples using Ollama (qwen3.8:27b)...")
    print("This may take a while depending on your CPU speed. Please wait...\n")

    # We will test on a small subset first to make sure it works and doesn't take hours
    # Change this to len(data) later if you want to run the full 50
    test_data = data[:10] 

    for i, item in enumerate(test_data):
        context = item['context']
        question = item['question']
        
        # Construct the strict RAG prompt
        prompt = f"""You are a strict Question-Answering assistant. 
Answer the question using ONLY the provided context. 
If the answer cannot be found in the context, you must output exactly the word "Unanswerable" and nothing else.

Context:
{context}

Question: {question}

Answer:"""

        print(f"[{i+1}/{len(test_data)}] Processing: {question[:50]}...")
        
        start_time = time.time()
        try:
            response = ollama.chat(
                model='qwen3.8:27b',
                messages=[{'role': 'user', 'content': prompt}],
                options={'temperature': 0.0} # Keep it deterministic
            )
            generated_answer = response['message']['content'].strip()
        except Exception as e:
            generated_answer = f"ERROR: {str(e)}"
        
        elapsed = time.time() - start_time
        print(f"   -> Output: {generated_answer[:100]}")
        print(f"   -> Time taken: {elapsed:.1f}s\n")

        results.append({
            "id": item['id'],
            "question": question,
            "context": context,
            "gold_is_impossible": item['is_impossible'],
            "gold_answers": item['gold_answers'],
            "generated_answer": generated_answer
        })

    # Save to file
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4)
        
    print(f"Success! Saved generative predictions to {output_file}")

if __name__ == "__main__":
    run_generative_qa()
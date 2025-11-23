import os
from ngram_model import TrigramModel

def main():
    # Path to data
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'alice.txt')
    
    if not os.path.exists(data_path):
        print(f"Error: Data file not found at {data_path}")
        return

    print(f"Loading data from {data_path}...")
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()
        
    print(f"Training Trigram Model on {len(text)} characters...")
    model = TrigramModel()
    model.fit(text)
    
    print("Training complete.")
    print("-" * 50)
    print("Generated Text:")
    print("-" * 50)
    
    for i in range(5):
        generated = model.generate(max_length=50)
        print(f"{i+1}. {generated}\n")

if __name__ == "__main__":
    main()

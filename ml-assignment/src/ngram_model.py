import random
from collections import defaultdict, Counter
import re

class TrigramModel:
    def __init__(self):
        """
        Initializes the TrigramModel.
        """
        # counts[w1][w2][w3] = count
        # We use a nested structure: dict -> dict -> Counter
        self.counts = defaultdict(lambda: defaultdict(Counter))

    def fit(self, text):
        """
        Trains the trigram model on the given text.

        Args:
            text (str): The text to train the model on.
        """
        if not text:
            return

        # 1. Cleaning and Tokenizing
        # Convert to lowercase
        text = text.lower()
        
        # Tokenize: separate words and punctuation
        # This regex matches words (\w+) OR punctuation characters
        tokens = re.findall(r'\b\w+\b|[.,!?;]', text)
        
        if not tokens:
            return

        # 2. Padding
        # Trigram model needs 2 previous words context, so we pad with 2 START tokens
        # We also add an END token to learn when to stop
        tokens = ['<START>', '<START>'] + tokens + ['<END>']
        
        # 3. Counting the trigrams
        for i in range(len(tokens) - 2):
            w1 = tokens[i]
            w2 = tokens[i+1]
            w3 = tokens[i+2]
            self.counts[w1][w2][w3] += 1

    def generate(self, max_length=50):
        """
        Generates new text using the trained trigram model.

        Args:
            max_length (int): The maximum length of the generated text.

        Returns:
            str: The generated text.
        """
        # Start with the context of two start tokens
        current_w1 = '<START>'
        current_w2 = '<START>'
        generated_tokens = []
        
        for _ in range(max_length):
            # Get possible next words and their counts given the context (w1, w2)
            possible_next_words = self.counts[current_w1][current_w2]
            
            if not possible_next_words:
                # No observed continuation for this context
                break
            
            # Probabilistic sampling
            words = list(possible_next_words.keys())
            counts = list(possible_next_words.values())
            
            # random.choices handles weighting automatically
            next_word = random.choices(words, weights=counts, k=1)[0]
            
            if next_word == '<END>':
                break
            
            generated_tokens.append(next_word)
            
            # Update context
            current_w1 = current_w2
            current_w2 = next_word
            
        # Join tokens to form the string
        # Simple space joining. 
        # Improvement: Handle punctuation spacing (e.g. "word ." -> "word.")
        # For this assignment, space separation is acceptable, but let's try to be slightly cleaner if easy.
        # We'll just return space separated for now as it's standard for simple N-grams.
        return " ".join(generated_tokens)

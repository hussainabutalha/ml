# Evaluation

## Task 1: Trigram Language Model

### Design Choices

1.  **Data Structure**:
    - I used a nested dictionary structure: `defaultdict(lambda: defaultdict(Counter))`.
    - `self.counts[w1][w2][w3]` stores the count of word `w3` following the bigram context `(w1, w2)`.
    - `Counter` is efficient for counting and provides useful methods.
    - This sparse representation is memory efficient compared to a dense 3D array, as most trigrams never occur.

2.  **Preprocessing & Tokenization**:
    - **Lowercasing**: The text is converted to lowercase to reduce vocabulary size and generalize better.
    - **Tokenization**: I used `re.findall(r'\b\w+\b|[.,!?;]', text)` to split the text.
        - This treats punctuation marks (`.`, `,`, `!`, `?`, `;`) as separate tokens.
        - This is crucial for a language model to learn sentence structure (e.g., ending sentences with a period).
    
3.  **Padding**:
    - Added two `<START>` tokens at the beginning of the text to provide context for the first word.
    - Added one `<END>` token at the end.
    - This allows the model to generate text from a "cold start" and learn when to terminate a sentence/sequence.

4.  **Generation**:
    - **Probabilistic Sampling**: Instead of greedily picking the most frequent next word (which leads to repetitive loops), I used `random.choices` with weights equal to the counts.
    - This ensures the generated text follows the distribution of the training data.
    - **Stopping Condition**: Generation stops when `<END>` is sampled or `max_length` is reached.

### Verification
- Run `pytest ml-assignment/tests/test_ngram.py` to verify core logic.
- Run `python ml-assignment/src/run_trigram.py` to train on "Alice's Adventures in Wonderland" and generate sample text.

---

## Task 2: Scaled Dot-Product Attention (Optional)

### Implementation
- Implemented `scaled_dot_product_attention(Q, K, V, mask=None)` in `src/attention.py` using only **NumPy**.
- **Formula**: $Attention(Q, K, V) = \text{softmax}(\frac{QK^T}{\sqrt{d_k}})V$
- **Masking**: If a mask is provided (0 for masked positions), I set the scores to `-1e9` before softmax. This ensures the attention weight for masked positions is effectively 0.
- **Numerical Stability**: Subtracted the maximum value in the softmax calculation to prevent overflow/underflow.

### Verification
- A demonstration script is provided in `src/demo_attention.py`.
- It shows attention calculation with and without a mask, verifying that masked positions get 0 attention weight.
- Run: `python ml-assignment/src/demo_attention.py`

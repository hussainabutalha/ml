# AI/ML Intern Assignment - Solution

This repository contains the solution for the AI/ML Intern Assignment.

## Setup

1.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    pip install numpy
    ```

## Task 1: Trigram Language Model

The Trigram model is implemented in `src/ngram_model.py`.

### Running Tests
To verify the implementation with unit tests:
```bash
pytest tests/test_ngram.py
```

### Generating Text
To train the model on "Alice's Adventures in Wonderland" and generate text:
1.  Ensure the data is downloaded (it should be in `data/alice.txt`).
2.  Run the runner script:
    ```bash
    python src/run_trigram.py
    ```

## Task 2: Scaled Dot-Product Attention

The attention mechanism is implemented in `src/attention.py` using NumPy.

### Running the Demo
To see a demonstration of the attention function (with and without masking):
```bash
python src/demo_attention.py
```

## Design Choices
Please refer to `evaluation.md` for a detailed explanation of the design choices and implementation details.

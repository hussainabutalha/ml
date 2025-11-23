import numpy as np

def scaled_dot_product_attention(Q, K, V, mask=None):
    """
    Computes the scaled dot-product attention.
    
    Formula: Attention(Q, K, V) = softmax(QK^T / sqrt(d_k))V

    Args:
        Q (numpy.ndarray): Queries, shape (..., seq_len_q, d_k)
        K (numpy.ndarray): Keys, shape (..., seq_len_k, d_k)
        V (numpy.ndarray): Values, shape (..., seq_len_v, d_v)
        mask (numpy.ndarray, optional): Mask tensor. 
                                        If provided, it should be broadcastable to (..., seq_len_q, seq_len_k).
                                        We assume the mask has 0s where we want to mask out (ignore), 
                                        and 1s where we keep.

    Returns:
        output (numpy.ndarray): The attended output, shape (..., seq_len_q, d_v)
        attention_weights (numpy.ndarray): The attention weights, shape (..., seq_len_q, seq_len_k)
    """
    d_k = Q.shape[-1]
    
    # 1. Dot Product: Q * K^T
    # We swap the last two dimensions of K to transpose it for matrix multiplication
    # Q: (..., seq_len_q, d_k)
    # K^T: (..., d_k, seq_len_k)
    # scores: (..., seq_len_q, seq_len_k)
    scores = np.matmul(Q, K.swapaxes(-2, -1))
    
    # 2. Scale
    scores = scores / np.sqrt(d_k)
    
    # 3. Mask (Optional)
    if mask is not None:
        # Apply mask: Set masked positions (where mask is 0) to a very small number (-1e9)
        # so that after softmax they become approximately 0.
        scores = np.where(mask == 0, -1e9, scores)
        
    # 4. Softmax
    # Compute softmax along the last dimension (key dimension)
    # Subtract max for numerical stability
    exp_scores = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
    attention_weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
    
    # 5. Output: weights * V
    # weights: (..., seq_len_q, seq_len_k)
    # V: (..., seq_len_v, d_v) -> Note: seq_len_k must equal seq_len_v usually
    # output: (..., seq_len_q, d_v)
    output = np.matmul(attention_weights, V)
    
    return output, attention_weights

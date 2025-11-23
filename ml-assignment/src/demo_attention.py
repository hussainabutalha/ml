import numpy as np
from attention import scaled_dot_product_attention

def demo():
    print("=== Scaled Dot-Product Attention Demo ===")
    
    # Dimensions
    batch_size = 1
    seq_len_q = 3
    seq_len_k = 3
    d_k = 4
    d_v = 4
    
    print(f"Dimensions: Batch={batch_size}, Seq_Q={seq_len_q}, Seq_K={seq_len_k}, d_k={d_k}, d_v={d_v}")
    
    # Create random Q, K, V
    np.random.seed(42)
    Q = np.random.rand(batch_size, seq_len_q, d_k)
    K = np.random.rand(batch_size, seq_len_k, d_k)
    V = np.random.rand(batch_size, seq_len_k, d_v)
    
    print("\nQuery (Q):")
    print(Q)
    print("\nKey (K):")
    print(K)
    print("\nValue (V):")
    print(V)
    
    # 1. Without Mask
    print("\n--- 1. Attention WITHOUT Mask ---")
    output, weights = scaled_dot_product_attention(Q, K, V)
    print("Attention Weights:")
    print(weights)
    print("Output:")
    print(output)
    
    # Verify weights sum to 1
    print("Weights sum (should be 1):", np.sum(weights, axis=-1))
    
    # 2. With Mask
    print("\n--- 2. Attention WITH Mask ---")
    # Mask out the last key for all queries
    mask = np.array([[[1, 1, 0]]]) # Shape (1, 1, 3) - broadcasts to (1, 3, 3)
    print("Mask:", mask)
    
    output_masked, weights_masked = scaled_dot_product_attention(Q, K, V, mask=mask)
    print("Masked Attention Weights:")
    print(weights_masked)
    print("Masked Output:")
    print(output_masked)
    
    # Verify masked weights are 0
    print("Weights at masked position (should be 0):", weights_masked[:, :, 2])

if __name__ == "__main__":
    demo()

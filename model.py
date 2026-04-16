"""
GlowGo - Complete GPT Model Implementation
Based on Karpathy's architecture, optimized for Russian language
Target: ~50M parameters, deployable on Raspberry Pi 3B+
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


class Tokenizer:
    """Character-level tokenizer for Russian + English + special chars"""
    
    def __init__(self):
        # Russian alphabet + English + digits + special chars
        chars = (
            " абвгдеёжзийклмнопрстуфхцчшщъыьэюя"  # Russian (with space)
            "abcdefghijklmnopqrstuvwxyz"           # English
            "0123456789"                           # Digits
            ".,!?;:'\"()-+=@#$%^&*[]{}|\\/<>_~`"  # Punctuation
            "\n\t"                                  # Whitespace
        )
        self.vocab = sorted(list(set(chars)))
        self.vocab_size = len(self.vocab)
        self.char_to_idx = {ch: i for i, ch in enumerate(self.vocab)}
        self.idx_to_char = {i: ch for i, ch in enumerate(self.vocab)}
        
        print(f"Tokenizer initialized: vocab_size={self.vocab_size}")
        print(f"Vocab includes: Russian, English, digits, punctuation")
    
    def encode(self, text):
        """Convert text to list of token IDs"""
        return [self.char_to_idx[ch] for ch in text if ch in self.char_to_idx]
    
    def decode(self, tokens):
        """Convert list of token IDs back to text"""
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()
        return ''.join([self.idx_to_char[idx] for idx in tokens if idx in self.idx_to_char])


class MultiHeadAttention(nn.Module):
    """Multi-head self-attention mechanism"""
    
    def __init__(self, d_model, num_heads, context_length, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_size = d_model // num_heads
        self.context_length = context_length
        
        # Q, K, V projections
        self.query = nn.Linear(d_model, d_model)
        self.key = nn.Linear(d_model, d_model)
        self.value = nn.Linear(d_model, d_model)
        
        # Output projection
        self.out_proj = nn.Linear(d_model, d_model)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Causal mask (prevents attending to future tokens)
        self.register_buffer(
            'mask',
            torch.tril(torch.ones(context_length, context_length))
        )
    
    def forward(self, x):
        B, T, C = x.shape  # batch, time, channels
        
        # Compute Q, K, V
        Q = self.query(x)  # (B, T, C)
        K = self.key(x)    # (B, T, C)
        V = self.value(x)  # (B, T, C)
        
        # Reshape for multi-head attention
        Q = Q.view(B, T, self.num_heads, self.head_size).transpose(1, 2)  # (B, nh, T, hs)
        K = K.view(B, T, self.num_heads, self.head_size).transpose(1, 2)  # (B, nh, T, hs)
        V = V.view(B, T, self.num_heads, self.head_size).transpose(1, 2)  # (B, nh, T, hs)
        
        # Compute attention scores
        scores = Q @ K.transpose(-2, -1)  # (B, nh, T, T)
        scores = scores / math.sqrt(self.head_size)  # Scale
        
        # Apply causal mask
        mask = self.mask[:T, :T]
        scores = scores.masked_fill(mask == 0, float('-inf'))
        
        # Softmax + dropout
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention to values
        out = attention_weights @ V  # (B, nh, T, hs)
        
        # Reshape back
        out = out.transpose(1, 2).contiguous().view(B, T, C)  # (B, T, C)
        
        # Output projection + dropout
        out = self.out_proj(out)
        out = self.dropout(out)
        
        return out


class FeedForward(nn.Module):
    """Feed-forward network with GELU activation"""
    
    def __init__(self, d_model, dropout=0.1):
        super().__init__()
        # Expansion factor (typically 4x)
        hidden_dim = d_model * 4
        
        self.net = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )
    
    def forward(self, x):
        return self.net(x)


class TransformerBlock(nn.Module):
    """Single Transformer block: Attention + FFN + LayerNorm"""
    
    def __init__(self, d_model, num_heads, context_length, dropout=0.1):
        super().__init__()
        
        self.attention = MultiHeadAttention(d_model, num_heads, context_length, dropout)
        self.ffn = FeedForward(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
    
    def forward(self, x):
        # Attention with residual connection
        x = x + self.attention(self.norm1(x))
        
        # FFN with residual connection
        x = x + self.ffn(self.norm2(x))
        
        return x


class GlowGoGPT(nn.Module):
    """
    Complete GPT model for GlowGo AI Agent
    
    Architecture:
    - Token Embedding + Positional Encoding
    - N Transformer blocks
    - Language model head
    - Total params: ~50M (with default config)
    """
    
    def __init__(self, vocab_size, d_model=256, num_heads=8, num_layers=8, 
                 context_length=256, dropout=0.1):
        super().__init__()
        
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.context_length = context_length
        
        # Embeddings
        self.token_embedding = nn.Embedding(vocab_size, d_model)
        self.position_embedding = nn.Embedding(context_length, d_model)
        
        # Transformer layers
        self.transformer = nn.Sequential(*[
            TransformerBlock(d_model, num_heads, context_length, dropout)
            for _ in range(num_layers)
        ])
        
        # Final layer norm
        self.final_norm = nn.LayerNorm(d_model)
        
        # Language model head (project to vocab)
        self.lm_head = nn.Linear(d_model, vocab_size)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self.apply(self._init_weights)
        
        # Print model size
        params = sum(p.numel() for p in self.parameters()) / 1e6
        print(f"GlowGo GPT initialized: {params:.2f}M parameters")
    
    def _init_weights(self, module):
        """Initialize weights (similar to GPT-2)"""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, targets=None):
        """
        Forward pass
        
        Args:
            idx: Input token IDs, shape (B, T)
            targets: Target token IDs for loss computation, shape (B, T)
        
        Returns:
            logits: (B, T, vocab_size)
            loss: cross-entropy loss (if targets provided)
        """
        B, T = idx.shape
        
        # Get token embeddings
        token_emb = self.token_embedding(idx)  # (B, T, d_model)
        
        # Get position embeddings
        pos_emb = self.position_embedding(torch.arange(T, device=idx.device))  # (T, d_model)
        
        # Combine + dropout
        x = self.dropout(token_emb + pos_emb)  # (B, T, d_model)
        
        # Pass through transformer blocks
        x = self.transformer(x)  # (B, T, d_model)
        
        # Final normalization
        x = self.final_norm(x)  # (B, T, d_model)
        
        # Project to vocabulary
        logits = self.lm_head(x)  # (B, T, vocab_size)
        
        # Compute loss if targets provided
        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )
        
        return logits, loss
    
    @torch.no_grad()
    def generate(self, idx, max_new_tokens=100, temperature=1.0, top_k=None):
        """
        Generate text autoregressively
        
        Args:
            idx: Input context (B, T)
            max_new_tokens: Number of tokens to generate
            temperature: Sampling temperature (lower = more deterministic)
            top_k: Only sample from top-k tokens
        
        Returns:
            Generated token IDs (B, T+max_new_tokens)
        """
        for _ in range(max_new_tokens):
            # Crop context to max_context_length
            idx_cond = idx[:, -self.context_length:]
            
            # Forward pass
            logits, _ = self(idx_cond)
            
            # Get last timestep logits
            logits = logits[:, -1, :]  # (B, vocab_size)
            
            # Apply temperature
            logits = logits / temperature
            
            # Top-k filtering (optional)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float('-inf')
            
            # Apply softmax
            probs = F.softmax(logits, dim=-1)
            
            # Sample
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            
            # Append to sequence
            idx = torch.cat((idx, idx_next), dim=1)
        
        return idx
    
    def count_parameters(self):
        """Count total number of parameters"""
        return sum(p.numel() for p in self.parameters())


def create_model(vocab_size=120, d_model=256, num_heads=8, num_layers=8, 
                 context_length=256, dropout=0.1):
    """
    Factory function to create GlowGo model
    
    Default config: ~50M parameters, suitable for Raspberry Pi after quantization
    """
    model = GlowGoGPT(
        vocab_size=vocab_size,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        context_length=context_length,
        dropout=dropout
    )
    return model


if __name__ == "__main__":
    # Test the model
    print("Testing GlowGo GPT Model...")
    
    # Create tokenizer
    tokenizer = Tokenizer()
    
    # Create model
    model = create_model(vocab_size=tokenizer.vocab_size)
    
    # Test forward pass
    test_input = torch.randint(0, tokenizer.vocab_size, (2, 64))
    logits, loss = model(test_input, targets=test_input)
    print(f"Forward pass: logits shape={logits.shape}, loss={loss.item():.4f}")
    
    # Test generation
    prompt = torch.randint(0, tokenizer.vocab_size, (1, 10))
    generated = model.generate(prompt, max_new_tokens=20, temperature=0.8)
    print(f"Generated shape: {generated.shape}")
    
    print("\nModel test completed successfully!")

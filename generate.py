"""
GlowGo - Text Generation Script
Generate text using trained model
"""

import torch
import os
from model import GlowGoGPT, Tokenizer, create_model
from train import load_checkpoint


def generate_text(model, tokenizer, prompt, max_new_tokens=200, 
                  temperature=0.8, top_k=50):
    """
    Generate text from prompt
    
    Args:
        model: Trained GlowGoGPT model
        tokenizer: Tokenizer instance
        prompt: Starting text
        max_new_tokens: Number of tokens to generate
        temperature: Sampling temperature (0.5-1.0)
        top_k: Top-k sampling
    
    Returns:
        Generated text
    """
    model.eval()
    
    # Encode prompt
    tokens = tokenizer.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long)
    
    # Generate
    with torch.no_grad():
        generated = model.generate(
            x,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k
        )
    
    # Decode
    text = tokenizer.decode(generated[0])
    
    return text


def main():
    # Configuration (must match training config)
    config = {
        'vocab_size': 120,
        'd_model': 384,
        'num_heads': 12,
        'num_layers': 12,
        'context_length': 256,
        'dropout': 0.1,
    }
    
    # Initialize tokenizer
    tokenizer = Tokenizer()
    config['vocab_size'] = tokenizer.vocab_size
    
    # Create model
    model = create_model(
        vocab_size=config['vocab_size'],
        d_model=config['d_model'],
        num_heads=config['num_heads'],
        num_layers=config['num_layers'],
        context_length=config['context_length'],
        dropout=config['dropout']
    )
    
    # Load checkpoint
    checkpoint_path = os.path.join(os.path.dirname(__file__), 
                                   'glowgo_checkpoint_step200.pt')
    
    if not os.path.exists(checkpoint_path):
        print("ERROR: No checkpoint found!")
        print("Run train.py first to train the model.")
        return
    
    load_checkpoint(checkpoint_path, model)
    
    # Generation prompts (Russian)
    prompts = [
        "Привет! Я Glowy,",
        "Команда ls показывает",
        "Температура CPU:",
        "Пользователь: какая температура?",
    ]
    
    print("=" * 60)
    print("GlowGo Text Generation")
    print("=" * 60)
    
    for i, prompt in enumerate(prompts, 1):
        print(f"\n--- Example {i} ---")
        print(f"Prompt: {prompt}")
        
        text = generate_text(
            model,
            tokenizer,
            prompt,
            max_new_tokens=100,
            temperature=0.8,
            top_k=50
        )
        
        print(f"Generated: {text}")
        print()


if __name__ == "__main__":
    main()

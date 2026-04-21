"""
GlowGo - Model Quantization
Convert FP32 model to INT4/INT8 for Raspberry Pi deployment
"""

import torch
import os
from model import GlowGoGPT, Tokenizer, create_model
from train import load_checkpoint


def quantize_model_int8(model):
    """
    Оптимизированное квантование для GlowGo.
    Оставляем nn.Embedding в покое, так как он капризный,
    и фокусируемся на nn.Linear (где сидит весь жир модели).
    """
    print("Quantizing model to INT8 (Safe mode)...")
    
    # Мы явно указываем только nn.Linear. 
    # Эмбеддинги на RPi 3B+ погоды не сделают, а ошибку вызывают.
    quantized_model = torch.quantization.quantize_dynamic(
        model,
        {torch.nn.Linear}, 
        dtype=torch.qint8
    )
    
    print("INT8 quantization completed successfully!")
    return quantized_model


def quantize_to_gguf(model, tokenizer, output_path):
    """
    Convert model to GGUF format for llama.cpp
    This is more complex - requires llama.cpp tools
    For now, we'll save in a format that can be converted later
    """
    print("Preparing model for GGUF conversion...")
    
    # Save model state dict + tokenizer
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'tokenizer_vocab': tokenizer.vocab,
        'config': {
            'vocab_size': tokenizer.vocab_size,
            'd_model': model.d_model,
            'num_heads': model.num_heads if hasattr(model, 'num_heads') else 8,
            'num_layers': len(model.transformer) if hasattr(model, 'transformer') else 8,
            'context_length': model.context_length,
        }
    }
    
    torch.save(checkpoint, output_path)
    print(f"Saved to: {output_path}")
    print("To convert to GGUF, use llama.cpp convert script")
    
    return output_path


def get_model_size(model):
    """Calculate model size in MB"""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_mb = (param_size + buffer_size) / (1024 * 1024)
    return total_mb


def main():
    # Load trained model
    config = {
        'vocab_size': 120,
        'd_model': 256,
        'num_heads': 8,
        'num_layers': 8,
        'context_length': 256,
        'dropout': 0.1,
    }
    
    tokenizer = Tokenizer()
    config['vocab_size'] = tokenizer.vocab_size
    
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
                                   'glowgo_checkpoint_final.pt')
    
    if not os.path.exists(checkpoint_path):
        print("ERROR: No checkpoint found!")
        return
    
    load_checkpoint(checkpoint_path, model)
    
    # Get original size
    original_size = get_model_size(model)
    print(f"Original model size: {original_size:.2f} MB")
    
    # Quantize to INT8
    quantized_model = quantize_model_int8(model)
    
    # Note: Can't easily measure quantized size without saving
    # But should be ~4x smaller
    print(f"Estimated INT8 size: {original_size / 4:.2f} MB")
    
    # Save quantized model
    output_path = os.path.join(os.path.dirname(__file__), 'glowgo_quantized_int8.pt')
    torch.save({
        'model_state_dict': quantized_model.state_dict(),
        'config': config,
        'tokenizer_vocab': tokenizer.vocab,
    }, output_path)
    
    print(f"\nQuantized model saved: {output_path}")
    print(f"Size reduction: {original_size:.2f} MB -> {original_size/4:.2f} MB")
    print(f"Memory savings: {original_size - original_size/4:.2f} MB")


if __name__ == "__main__":
    main()

"""
GlowGo - Training Script
Trains the GPT model on Russian text dataset
"""

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import os
import time
from model import GlowGoGPT, Tokenizer, create_model


class TextDataset(Dataset):
    """Dataset for training on text files"""
    
    def __init__(self, file_paths, tokenizer, context_length):
        """
        Args:
            file_paths: List of text file paths
            tokenizer: Tokenizer instance
            context_length: Sequence length for training
        """
        self.context_length = context_length
        self.tokenizer = tokenizer
        
        # Load and tokenize all text
        print("Loading dataset...")
        self.data = []
        
        for file_path in file_paths:
            if os.path.exists(file_path):
                with open(file_path, 'r', encoding='utf-8') as f:
                    text = f.read()
                    tokens = tokenizer.encode(text)
                    self.data.extend(tokens)
                    print(f"  Loaded {file_path}: {len(tokens)} tokens")
        
        self.data = torch.tensor(self.data, dtype=torch.long)
        print(f"Total tokens: {len(self.data):,}")
    
    def __len__(self):
        return len(self.data) // self.context_length
    
    def __getitem__(self, idx):
        # Get chunk of data
        start = idx * self.context_length
        end = start + self.context_length + 1
        
        chunk = self.data[start:end]
        
        # Input: all but last token
        # Target: all but first token
        x = chunk[:-1]
        y = chunk[1:]
        
        return x, y


def create_dataset(tokenizer, context_length=256):
    """Create dataset from available text files"""
    
    # TODO: Replace with your actual dataset paths
    dataset_files = []
    
    # Check if data directory exists
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    if os.path.exists(data_dir):
        for file in os.listdir(data_dir):
            if file.endswith('.txt'):
                dataset_files.append(os.path.join(data_dir, file))
    
    if not dataset_files:
        print("WARNING: No dataset files found in data/")
        print("Create sample dataset...")
        create_sample_dataset()
        dataset_files = [os.path.join(data_dir, 'sample.txt')]
    
    return TextDataset(dataset_files, tokenizer, context_length)


def create_sample_dataset():
    """Create a small sample dataset for testing"""
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    sample_text = """
Привет! Я Glowy, твой AI агент.
Я могу помочь с системным администрированием.
Давай работать вместе!

Команды Linux:
ls - список файлов
cd - сменить директорию
grep - поиск в файлах
find - найти файлы
chmod - изменить права

Системная информация:
CPU usage, memory usage, temperature
Disk space, network status

Примеры диалогов:
Пользователь: какая температура?
Glowy: Температура CPU: 42 градуса

Пользователь: покажи файлы
Glowy: Выполняю команду ls...

Пользователь: сколько памяти?
Glowy: Использовано 245MB из 1024MB
""".strip()
    
    with open(os.path.join(data_dir, 'sample.txt'), 'w', encoding='utf-8') as f:
        f.write(sample_text)
    
    print(f"Created sample dataset: {os.path.join(data_dir, 'sample.txt')}")


def train_model(model, dataset, config):
    """
    Train the model
    
    Args:
        model: GlowGoGPT instance
        dataset: TextDataset instance
        config: Training configuration dict
    """
    
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    print(f"Training on: {device}")
    
    # Create DataLoader
    batch_size = config['batch_size']
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config['epochs'] * len(dataloader)
    )
    
    # Training loop
    num_epochs = config['epochs']
    eval_interval = config.get('eval_interval', 100)
    save_interval = config.get('save_interval', 500)
    
    print(f"\nStarting training:")
    print(f"  Epochs: {num_epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {config['learning_rate']}")
    print(f"  Dataset size: {len(dataset):,} samples")
    print()
    
    model.train()
    global_step = 0
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        epoch_loss = 0
        epoch_start = time.time()
        
        for batch_idx, (x, y) in enumerate(dataloader):
            # Move to device
            x, y = x.to(device), y.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            logits, loss = model(x, targets=y)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping (prevent exploding gradients)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            # Update weights
            optimizer.step()
            scheduler.step()
            
            epoch_loss += loss.item()
            global_step += 1
            
            # Print progress
            if global_step % eval_interval == 0:
                avg_loss = epoch_loss / (batch_idx + 1)
                elapsed = time.time() - epoch_start
                
                print(f"Epoch {epoch+1}/{num_epochs} | "
                      f"Step {global_step} | "
                      f"Loss: {avg_loss:.4f} | "
                      f"Time: {elapsed:.1f}s")
            
            # Save checkpoint
            if global_step % save_interval == 0:
                if avg_loss < best_loss:
                    best_loss = avg_loss
                    save_checkpoint(model, optimizer, epoch, global_step, 
                                  best_loss, config, suffix='best')
                
                save_checkpoint(model, optimizer, epoch, global_step, 
                              avg_loss, config)
        
        # End of epoch
        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch+1} completed | Avg loss: {epoch_loss/len(dataloader):.4f} | "
              f"Time: {epoch_time:.1f}s")
    
    # Save final model
    save_checkpoint(model, optimizer, num_epochs, global_step, 
                   epoch_loss/len(dataloader), config, suffix='final')
    
    print(f"\nTraining completed!")
    print(f"Best loss: {best_loss:.4f}")


def save_checkpoint(model, optimizer, epoch, step, loss, config, suffix=''):
    """Save model checkpoint"""
    
    checkpoint = {
        'epoch': epoch,
        'step': step,
        'loss': loss,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config,
    }
    
    if suffix:
        filename = f"glowgo_checkpoint_{suffix}.pt"
    else:
        filename = f"glowgo_checkpoint_step{step}.pt"
    
    filepath = os.path.join(os.path.dirname(__file__), filename)
    torch.save(checkpoint, filepath)
    print(f"  Saved checkpoint: {filepath}")


def load_checkpoint(filepath, model, optimizer=None):
    """Load model checkpoint"""
    
    checkpoint = torch.load(filepath, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    
    if optimizer is not None:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    print(f"Loaded checkpoint: {filepath}")
    print(f"  Epoch: {checkpoint['epoch']}")
    print(f"  Step: {checkpoint['step']}")
    print(f"  Loss: {checkpoint['loss']:.4f}")
    
    return checkpoint


if __name__ == "__main__":
    # Configuration
    config = {
        'vocab_size': 120,
        'd_model': 384,
        'num_heads': 12,
        'num_layers': 12,
        'context_length': 256,
        'dropout': 0.1,
        'batch_size': 32,
        'epochs': 50,
        'learning_rate': 3e-4,
        'weight_decay': 0.1,
        'eval_interval': 50,
        'save_interval': 200,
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
    
    # Create dataset
    dataset = create_dataset(tokenizer, config['context_length'])
    
    # Train
    train_model(model, dataset, config)

import sys
import torch
import os
from mascot import GlowyMascot
from terminal import TerminalSession
from model import GlowGoGPT, Tokenizer

class GlowGoModel:
    def __init__(self):
        # Настройки как в твоем тренировочном скрипте
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.tokenizer = Tokenizer()
        
        # Создаем модель (6.44M параметров)
        self.model = GlowGoGPT(
            vocab_size=self.tokenizer.vocab_size,
            d_model=384,
            num_heads=12,
            num_layers=12,
            context_length=256
        )
        
        # Ищем твой чекпоинт
        base_dir = os.path.dirname(os.path.abspath(__file__))
        checkpoint_path = os.path.join(base_dir, 'glowgo_checkpoint_final.pt') # или 'glowgo_checkpoint_best.pt'
        if os.path.exists(checkpoint_path):
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.to(self.device)
            self.model.eval()
            self.loaded = True
        else:
            self.loaded = False

    def process(self, text):
        if not self.loaded:
            return "Ошибка: Веса не найдены. Положи .pt файл в папку с проектом!"
        
        tokens = self.tokenizer.encode(text)
        x = torch.tensor([tokens], dtype=torch.long).to(self.device)
        
        with torch.no_grad():
            # Генерируем ответ
            generated = self.model.generate(x, max_new_tokens=500, temperature=0.1)
        
        full_text = self.tokenizer.decode(generated[0])
        # Отрезаем твой вопрос, чтобы оставить только ответ Глоуви
        response = full_text[len(text):].strip()
        return response if response else "..."

def main():
    print("=" * 60)
    print("  GlowGo AI Agent v0.1 - ONLINE")
    print("=" * 60)
    
    mascot = GlowyMascot()
    terminal = TerminalSession()
    ai = GlowGoModel() # Наш новый мозг
    
    if ai.loaded:
        terminal.add_message("System", "Glowy's brain loaded successfully!")
    else:
        terminal.add_message("System", "Warning: Running in dummy mode (no weights)")

    while True:
        try:
            mascot.draw()
            terminal.display()
            
            cmd = input("> ").strip()
            if not cmd: continue
            if cmd.lower() == "exit": break
            
            if cmd.lower() == "help":
                terminal.show_help()
            else:
                mascot.set_state("thinking")
                # Вот тут происходит магия
                response = ai.process(cmd)
                
                mascot.set_state("talking")
                terminal.add_message("User", cmd)
                terminal.add_message("Glowy", response)
                mascot.set_state("idle")
        
        except KeyboardInterrupt:
            break

if __name__ == "__main__":
    main()
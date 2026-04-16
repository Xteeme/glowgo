"""
GlowGo - Terminal Interface Module
"""

from datetime import datetime

class TerminalSession:
    """Terminal with message history"""
    
    def __init__(self, max_history=50):
        self.history = []
        self.max_history = max_history
    
    def add_message(self, user_input, response=""):
        """Add message to history"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self.history.append({
            "time": timestamp,
            "input": user_input,
            "response": response,
        })
        
        # Trim history
        if len(self.history) > self.max_history:
            self.history = self.history[-self.max_history:]
    
    def display(self):
        """Display terminal history"""
        print("-" * 60)
        print("TERMINAL:")
        print("-" * 60)
        
        # Show last 10 messages
        for msg in self.history[-10:]:
            print(f"[{msg['time']}] > {msg['input']}")
            if msg["response"]:
                print(f"  Glowy: {msg['response']}")
            print()
    
    def show_help(self):
        """Show available commands"""
        help_text = """
Available commands:
  help     - Show this message
  hello    - Greeting
  status   - System status
  time     - Current time
  clear    - Clear terminal
  exit     - Quit GlowGo
"""
        self.add_message("help", help_text)

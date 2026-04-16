"""
GlowGo - Mascot UI Module
"""

class GlowyMascot:
    """ASCII mascot with reactive states"""
    
    STATES = {
        "idle": [
            "    ◉‿◉",
            "   /|█|\\",
            "    / \\",
        ],
        "thinking": [
            "    ◉_◉",
            "   /|█|\\",
            "    / \\",
            "   💭...",
        ],
        "talking": [
            "    ◉‿◉",
            "   /|█|\\",
            "    / \\\\",
            "   [===]",
        ],
        "happy": [
            "    ◉▽◉",
            "   ~|█|~",
            "    / \\",
        ],
        "error": [
            "    ◉﹏◉",
            "   x|█|x",
            "    / \\",
        ],
    }
    
    def __init__(self):
        self.current_state = "idle"
    
    def set_state(self, state):
        """Change mascot state"""
        if state in self.STATES:
            self.current_state = state
    
    def draw(self):
        """Draw mascot"""
        print("\033[H\033[2J")  # Clear screen
        
        print("=" * 60)
        print("  GlowGo AI Agent")
        print("=" * 60)
        print()
        
        # Draw mascot
        for line in self.STATES[self.current_state]:
            print(f"  {line}")
        print()

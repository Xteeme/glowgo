"""
GlowGo - Main Entry Point
"""

import sys
from mascot import GlowyMascot
from terminal import TerminalSession
from model import GlowGoModel

def main():
    print("=" * 60)
    print("  GlowGo AI Agent v0.1")
    print("=" * 60)
    print()
    
    # Initialize components
    mascot = GlowyMascot()
    terminal = TerminalSession()
    model = GlowGoModel()
    
    # Welcome message
    terminal.add_message("System", "GlowGo initialized")
    terminal.add_message("System", "Type 'help' for commands")
    
    # Main loop
    while True:
        try:
            # Draw interface
            mascot.draw()
            terminal.display()
            
            # Get user input
            cmd = input("> ").strip()
            
            if not cmd:
                continue
            
            # Process commands
            if cmd.lower() == "exit":
                print("Bye!")
                break
            elif cmd.lower() == "help":
                terminal.show_help()
            else:
                # Send to AI model
                mascot.set_state("thinking")
                response = model.process(cmd)
                mascot.set_state("talking")
                terminal.add_message(cmd, response)
                mascot.set_state("idle")
        
        except KeyboardInterrupt:
            print("\n\nInterrupted. Exiting...")
            break
        except EOFError:
            break

if __name__ == "__main__":
    main()

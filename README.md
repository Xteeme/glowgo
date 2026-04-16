# GlowGo Project

AI agent for Raspberry Pi with terminal mascot interface.

## Structure

```
proj_test/
├── main.py          # Entry point
├── config.py        # Configuration
├── mascot.py        # Mascot UI
├── terminal.py      # Terminal interface
├── model.py         # AI model (skeleton)
├── requirements.txt # Dependencies
└── README.md        # This file
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Run
python main.py
```

## Architecture

```
User Input → Terminal → Model → Response → Mascot (visual feedback)
```

## Components

- **mascot.py**: ASCII mascot with reactive states (idle, thinking, talking, happy, error)
- **terminal.py**: Message history and command interface
- **model.py**: AI model skeleton (ready for PyTorch integration)
- **config.py**: Hardware and model parameters

## Next Steps

1. Implement actual GPT model (follow Karpathy's course)
2. Add quantization for Raspberry Pi
3. Integrate bash command execution
4. Optimize for 1GB RAM limit

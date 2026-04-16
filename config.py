"""
GlowGo - AI Agent Configuration
"""

# Hardware
RPI_RAM_LIMIT_MB = 1024
TARGET_RAM_USAGE_MB = 600  # Leave 400MB for system

# Model
VOCAB_SIZE = 5000
EMBEDDING_DIM = 128
NUM_HEADS = 4
NUM_LAYERS = 4
CONTEXT_LENGTH = 128

# Quantization
QUANTIZATION_BITS = 4  # INT4 for Pi
USE_FP16 = True

# Terminal
MASCOT_POSITION = "left"
TERMINAL_WIDTH_RATIO = 0.7
REFRESH_RATE_HZ = 30

# Logging
LOG_LEVEL = "INFO"
LOG_FILE = "glowgo.log"

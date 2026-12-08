"""Set up dependencies and data, optionally train legacy models, and launch Scene Seek."""
import subprocess
from pathlib import Path
from scripts.setup_demo import main

if __name__ == '__main__':
    python = main()
    try:
        subprocess.run([str(python), 'scripts/demo.py'], cwd=Path(__file__).resolve().parent, check=True)
    except KeyboardInterrupt:
        pass

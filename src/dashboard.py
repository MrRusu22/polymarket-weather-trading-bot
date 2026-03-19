import sys
import os

# Add the project root directory to the Python path.
# This allows absolute imports from 'src' (e.g., 'from src.alerts import ...')
# which is more robust than relative imports.
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

# Now, import and run the main application.
# We use absolute import from src.
from src.dashboard.dashboard import main

if __name__ == "__main__":
    main()
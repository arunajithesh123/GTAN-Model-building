"""Google Colab setup: install PyG dependencies and print instructions."""

print(
    """
Run these cells in Google Colab before training:

# Install PyTorch Geometric and dependencies
!pip install torch-geometric
!pip install torch-scatter torch-sparse -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
!pip install pandas numpy scikit-learn

# Mount Google Drive
from google.colab import drive
drive.mount('/content/drive')

Upload these files to your Google Drive folder (e.g. MyDrive/GTAN/):

  - node_features.csv
  - edges.csv
  - 05_gtan_model.py
  - 06_train.py

Place the CSV files in: /content/drive/MyDrive/GTAN/data/

Then run training:
!python 06_train.py
"""
)

DATA_DIR = "/content/drive/MyDrive/GTAN/data"
print(f"DATA_DIR: {DATA_DIR}")

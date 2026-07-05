"""Helper script to execute the analysis notebook."""
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor
import os
import sys

# Set working directory
notebook_dir = os.path.dirname(os.path.abspath(__file__))
os.chdir(notebook_dir)

print(f"Working directory: {os.getcwd()}")
print("Reading notebook...")

with open('analysis.ipynb', 'r', encoding='utf-8') as f:
    nb = nbformat.read(f, as_version=4)

print(f"Notebook has {len(nb.cells)} cells")
print("Executing notebook (this may take several minutes)...")

ep = ExecutePreprocessor(timeout=600, kernel_name='python3')
try:
    ep.preprocess(nb, {'metadata': {'path': notebook_dir}})
    print("\n[SUCCESS] Notebook executed successfully!")
except Exception as e:
    print(f"\n[ERROR] Notebook execution encountered an error: {str(e)}")
    print("Saving notebook with partial outputs...")

with open('analysis.ipynb', 'w', encoding='utf-8') as f:
    nbformat.write(nb, f)

print("Notebook saved with outputs.")

# Verify generated files
expected_files = ['charts', 'model_metrics.csv', 'anomaly_data.csv', 
                  'cluster_data.csv', 'monthly_sales.csv', 'weekly_sales.csv', 'summary.docx']
print("\nGenerated files check:")
for fname in expected_files:
    exists = os.path.exists(fname)
    status = "OK" if exists else "MISSING"
    print(f"  [{status}] {fname}")

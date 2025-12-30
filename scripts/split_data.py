import argparse
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser("prep")
parser.add_argument("--input_data", type=str, help="Name of the folder containing input data for this operation")
parser.add_argument("--output_data_train", type=str, help="Name of folder we will write training results out to")
parser.add_argument("--output_data_test", type=str, help="Name of folder we will write test results out to")
args = parser.parse_args()

print("Performing data split...")

print(f"Reading MLTable from: {args.input_data}")

# Find CSV file in mounted directory
input_dir = Path(args.input_data)
csv_files = list(input_dir.glob("*.csv"))
if not csv_files:
    raise FileNotFoundError(f"No CSV files found in {input_dir}")
csv_path = csv_files[0]  # Take first CSV
print(f"Found CSV: {csv_path}")
# Read MLTable data asset
# pandas handles azureml:// MLTable URIs automatically!
df = pd.read_csv(
    csv_path,
    quotechar='"',
    escapechar='\\',
    error_bad_lines=False,  
    engine='python'
)

X = df.drop(columns=['Species'])
y = df['Species']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

train_df = pd.concat([X_train, y_train], axis=1)
test_df = pd.concat([X_test, y_test], axis=1)

# Save to output paths (Azure ML auto-converts to MLTable)
output_train_path = Path(args.output_data_train) / "train_data.csv"
train_df.to_csv(output_train_path, index=False)
output_test_path = Path(args.output_data_test) / "test_data.csv"
test_df.to_csv(output_test_path, index=False)

print("Done data splitting step.")

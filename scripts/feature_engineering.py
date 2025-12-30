import argparse
from pathlib import Path
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder

parser = argparse.ArgumentParser("prep")
parser.add_argument("--input_data", type=str, help="Input data path")
parser.add_argument("--output_data", type=str, help="Output data path")
args = parser.parse_args()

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

scaler = StandardScaler()
label_encoder = LabelEncoder()

# Feature engineering: scale numerical features and encode categorical features
numerical_features = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
categorical_features = ['Species']

df[numerical_features] = scaler.fit_transform(df[numerical_features])
df[categorical_features] = df[categorical_features].apply(label_encoder.fit_transform)
df = df.drop(columns=['Id'])  # Drop Id column if present

print(df.head())
# Save to output path (Azure ML auto-converts to MLTable
output_path = Path(args.output_data) / "Feature_engineered.csv"
df.to_csv(output_path, index=False)


print("Done feature engineering step.")

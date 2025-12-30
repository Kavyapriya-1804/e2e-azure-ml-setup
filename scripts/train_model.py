import argparse
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, precision_score, recall_score, roc_auc_score
import mlflow
import mlflow.sklearn
import json

def parse_args():
    parser = argparse.ArgumentParser("train_model")
    parser.add_argument("--train_data", type=str, help="Path to the training data")
    parser.add_argument("--test_data", type=str, help="Path to the test data")
    parser.add_argument("--model_output", type=str, help="Path to save the trained model")
    parser.add_argument("--test_report", type=str, help="Path to save the test report")
    return parser.parse_args()


def train_model(args):
    print(f"Reading training data from: {args.train_data}")
    train_dir = Path(args.train_data)
    train_csv_files = list(train_dir.glob("*.csv"))
    if not train_csv_files:
        raise FileNotFoundError(f"No CSV files found in {train_dir}")
    
    train_csv_path = train_csv_files[0]
    train_df = pd.read_csv(
        train_csv_path,
        quotechar='"',
        escapechar='\\',
        error_bad_lines=False,  
        engine='python'
    )

    print(f"Reading test data from: {args.test_data}")
    test_dir = Path(args.test_data)
    test_csv_files = list(test_dir.glob("*.csv"))
    if not test_csv_files:
        raise FileNotFoundError(f"No CSV files found in {test_dir}")
    test_csv_path = test_csv_files[0]
    test_df = pd.read_csv(
        test_csv_path,
        quotechar='"',
        escapechar='\\',
        error_bad_lines=False,  
        engine='python'
    )

    X_train = train_df.drop(columns=['Species'])
    y_train = train_df['Species']
    X_test = test_df.drop(columns=['Species'])
    y_test = test_df['Species']

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    f1 = f1_score(y_test, y_pred, average='weighted')

    print(f"Accuracy: {accuracy}")
    print(f"Precision: {precision}")
    print(f"Recall: {recall}")
    print(f"F1 Score: {f1}")

    print('Saving model...')
    mlflow.sklearn.log_model(model, "model")
    mlflow.sklearn.save_model(model, args.model_output)
    print(f"Model saved to: {args.model_output}")

    results={}
    results["accuracy"]=accuracy
    results["f1"]=f1
    results["precision"]=precision
    results["recall"]=recall
    
    
    mlflow.log_metric("accuracy", float(accuracy))
    mlflow.log_metric("f1", float(f1))
    mlflow.log_metric("precision", float(precision))
    mlflow.log_metric("recall", float(recall))

    print(f"Results: {results}")

    print('Saving evauation results...')
    with open(Path(args.test_report) / 'results.json', 'w') as fp:
        json.dump(results, fp)

    # return model
    return model, results


if __name__ == '__main__':
    mlflow.start_run()

    args = parse_args()
    train_model(args)

    mlflow.end_run()
    print("Model training and evaluation completed.")
    
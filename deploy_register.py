from azure.ai.ml import MLClient
from azure.ai.ml.entities import Model
from azure.ai.ml.constants import AssetTypes
from azure.identity import AzureCliCredential


ml_client = MLClient.from_config(credential=AzureCliCredential())
JOB_NAME = "cyan_clock_txfmrb1f5k"  # Replace with your actual job name
MODEL_NAME = "iris-rf-model"
EXISTING_MODEL_PATH = f"azureml://jobs/{JOB_NAME}/outputs/model_output"

named_model = Model(
    path = EXISTING_MODEL_PATH,
    name = MODEL_NAME,
    description = f"Iris RF model from job {JOB_NAME}",
    type = AssetTypes.MLFLOW_MODEL
)

registered_model = ml_client.models.create_or_update(named_model)

print(f"NAMED MODEL: {registered_model.name}:{registered_model.version}")
print(f"Model ID: {registered_model.id}")
print(f"Studio: Models → {MODEL_NAME}")


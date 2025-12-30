import os
from azure.ai.ml import MLClient, Input, Output
from azure.ai.ml.entities import Workspace, AmlCompute, ComputeInstance
from azure.identity import DefaultAzureCredential, AzureCliCredential, InteractiveBrowserCredential
from azure.ai.ml.dsl import pipeline
from azure.ai.ml import load_component
from azure.ai.ml.constants import AssetTypes
from dotenv import load_dotenv

load_dotenv()

WORKSPACE_NAME = os.getenv("WORKSPACE_NAME")
COMPUTE_INSTANCE_NAME = os.getenv("COMPUTE_INSTANCE_NAME")
CLIENT_CONFIG_PATH = os.getenv("CLIENT_CONFIG_PATH")

def get_ml_client()-> MLClient:
    """
    Authenticate and create an MLClient using Azure CLI credentials.
    """
    credential = AzureCliCredential()
    ml_client = MLClient.from_config(credential=credential, path=CLIENT_CONFIG_PATH)

    return ml_client


def get_or_create_compute(ml_client: MLClient) -> ComputeInstance:
    """
    Get or create a compute instance in the specified workspace.
    
    Args:
        ml_client (MLClient): The MLClient instance connected to the workspace.
    """
    try:
        compute_instance = ml_client.compute.get(COMPUTE_INSTANCE_NAME)
        print(f"Compute instance '{COMPUTE_INSTANCE_NAME}' already exists.")
        return compute_instance
    except Exception:
        print(f"Creating new compute instance '{COMPUTE_INSTANCE_NAME}'.")
        compute_instance = ComputeInstance(
            name = COMPUTE_INSTANCE_NAME,
            size="Standard_DS3_v2",
            idle_time_before_shutdown=30
        )
        print(
            f"ComputeInstance with name {compute_instance.name} will be created, with compute size {compute_instance.size}"
        )
        compute_instance = ml_client.compute.begin_create_or_update(compute_instance)

        return compute_instance
    

# Folder where this script lives
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Config folder next to this script (adjust if config is somewhere else)
parent_dir = os.path.join(SCRIPT_DIR, "configs")
feature_engineering = load_component(source=os.path.join(parent_dir, "feature-engineering.yml"))
split_data = load_component(source=os.path.join(parent_dir, "split-data.yml"))
train_model = load_component(source=os.path.join(parent_dir, "train-model.yml"))

@pipeline (
    name="iris_training_pipeline",
    description="Simple iris training pipeline"
)
def build_pipeline_job(raw_data: Input):
    step_feature_engineering = feature_engineering(input_data = raw_data)
    step_split_data = split_data(input_data = step_feature_engineering.outputs.output_data)
    step_trained_model = train_model(
        train_data = step_split_data.outputs.output_data_train, 
        test_data = step_split_data.outputs.output_data_test
    )

    return {
        "model_output" : step_trained_model.outputs.model_output,
        "test_report" : step_trained_model.outputs.test_report
    }


def prepare_pipeline_job(COMPUTE_INSTANCE_NAME: str, ml_client: MLClient):
    """
    Prepare a pipeline job that uses a specified compute instance.
    
    Args:
        COMPUTE_INSTANCE_NAME (str): The name of the compute instance to use.
    """
    data_asset = ml_client.data.get(name="Iris", version="1")
    print(f"Data asset '{data_asset.name}' version '{data_asset.version}' retrieved.")

    raw_data = Input(
        type=AssetTypes.MLTABLE,
        path=data_asset.id
    )

    pipeline_job = build_pipeline_job(raw_data)
    # set pipeline level compute
    pipeline_job.settings.default_compute=COMPUTE_INSTANCE_NAME
    # set pipeline level datastore
    pipeline_job.settings.default_datastore="workspaceblobstore"
    pipeline_job.settings.force_rerun=False
    pipeline_job.display_name="iris_training_pipeline"
    
    return pipeline_job
    




if __name__ == "__main__":
    # Authenticate and create MLClient
    ml_client = get_ml_client()
    print(f"Workspace name: {ml_client.workspaces.get(WORKSPACE_NAME).name}")

    # Get or create compute instance
    compute_instance = get_or_create_compute(ml_client)
    print(f"Compute Instance '{compute_instance.name}' is ready.")

    # Prepare pipeline job
    prepped_job = prepare_pipeline_job(COMPUTE_INSTANCE_NAME, ml_client)

    job = ml_client.jobs.create_or_update(prepped_job, experiment_name="Code first Iris training")

    print("Now look in the Azure ML Jobs UI to see the status of the pipeline job.  This will be in the 'code-first-iris-training' experiment.")

    print("Waiting for pipeline completion...")
    ml_client.jobs.stream(job.name) # To Stream logs in the remote connected machine

    print(f"Pipeline job '{job.name}' completed.")
    

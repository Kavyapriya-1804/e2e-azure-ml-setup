from azure.ai.ml import MLClient
from azure.ai.ml.entities import ManagedOnlineEndpoint, ManagedOnlineDeployment, CodeConfiguration, DataCollector, DeploymentCollection
from azure.identity import AzureCliCredential

ml_client = MLClient.from_config(credential=AzureCliCredential())

ENDPOINT_NAME = "iris-endpoint-prod-v2"
DEPLOYMENT_NAME = "iris-deployment"
MODEL_NAME = "azureml:iris-rf-model:1"

def get_or_create_endpoint():
    """Check if endpoint exists, create if not"""
    try:
        endpoint = ml_client.online_endpoints.get(name=ENDPOINT_NAME)
        print(f"Endpoint exists: {endpoint.provisioning_state}")
        return endpoint
    
    except Exception:
        print("Creating new endpoint...")
        endpoint = ManagedOnlineEndpoint(
            name = ENDPOINT_NAME,
            description = "Iris classifier endpoint"
        )
        ml_client.online_endpoints.begin_create_or_update(endpoint=endpoint).wait()

        print(f"Endpoint created: {ENDPOINT_NAME}")
        return endpoint
    
def create_or_update_deployment():
    try:
        """Check if deployment exists, update if needed"""

        deployment = ml_client.online_deployments.get(name=DEPLOYMENT_NAME, endpoint_name=ENDPOINT_NAME)
        print(f"Deployment exists: {deployment.provisioning_state}")

        # Update existing deployment
        deployment.model = MODEL_NAME  # Update model reference
        deployment.code_configuration = CodeConfiguration(
            code="./scripts",
            scoring_script="score.py"
        )
        print("Updating existing deployment...")
    except Exception:
        print("Creating new deployment...")

        deployment = ManagedOnlineDeployment(
            name=DEPLOYMENT_NAME,
            endpoint_name=ENDPOINT_NAME,
            model = MODEL_NAME,
            environment="azureml://registries/azureml/environments/lightgbm-3.3/versions/2",
            code_configuration = CodeConfiguration(
                code="./scripts",
                scoring_script="score.py"
            ),
            instance_type="Standard_F2s_v2",
            instance_count=1
        )

        # Create DeploymentCollection entities FIRST
        collections = {
            "model_inputs": DeploymentCollection(
                enabled=True,
                data_asset="azureml:iris-inputs-data@latest"  # Use @latest or specific version
            ),
            "model_outputs": DeploymentCollection(
                enabled=True, 
                data_asset="azureml:iris-outputs-data@latest"
            )
        }

        # Create DataCollector entity (REQUIRED structure)
        data_collector = DataCollector(
            collections=collections,
            rolling_rate="minute",  # Options: "minute", "hour", "day"
            sampling_rate=1.0     # 0.0 to 1.0 (100% sampling)
        )

        # Assign to deployment (expects DataCollector object)
        deployment.data_collector = data_collector

        # Deploy/Update
        poller = ml_client.online_deployments.begin_create_or_update(deployment=deployment)
        deployment = poller.result()

    print(f"\nDeployment ready: {deployment.provisioning_state}")
    return deployment


def set_traffic():
    """Set traffic by updating endpoint"""
    endpoint = ml_client.online_endpoints.get(name=ENDPOINT_NAME)
    
    # Set traffic on ENDPOINT (not deployment)
    endpoint.traffic = {DEPLOYMENT_NAME: 100}
    
    # Update endpoint
    ml_client.online_endpoints.begin_create_or_update(endpoint).result()
    print(f"Traffic set: {endpoint.traffic}")


def main():
    print("Checking infrastructure...")
    
    # 1. Handle endpoint (create if missing)
    endpoint = get_or_create_endpoint()
    
    # 2. Handle deployment (update if exists)
    deployment = create_or_update_deployment()

    print("Setting 100% traffic to this deployment...")
    
    set_traffic()
    
    # # 3. Print status & test info
    print("\nDEPLOYMENT COMPLETE!")
    print(f"Endpoint: {ENDPOINT_NAME}")
    print(f"Deployment: {DEPLOYMENT_NAME}")
    print("Traffic 100% to this deployment")
    print(f"Status: {deployment.provisioning_state}")

if __name__ == "__main__":
    main()


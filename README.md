# AZURE ML

# FACETS
1. Create Azure Machine Learning resource (Azure Resource group -> Azure ML resource)
2. Create training pipeline
    1. Create ML Client
    2. Get or create compute instance (eg: Standard_DS3_v2)
    3. Get data from the blobstorage where we uploaded our dataset (v1 - File, Table || v2 - MLtable, File, Folder)
3. Feature engineering pipeline
4. Create a train test split pipeline
5. Create a model training pipeline
6. Register the model
7. Setup model for inference
    1. Create an online managed endpoint
    2. Create deployment
    3. Setup traffic
8. Monitoring
    0. Setup collectors from deployment 
    1. Create score script
9. Event driven actions
    1. Setup Azure function app
        2. Trigger is an Event grid update
        3. Binded to Azure ML workspace events


# Useful VS code extensions
1. Azure Machine Learning - To login, view, manage resources like compute, data etc., from code editor

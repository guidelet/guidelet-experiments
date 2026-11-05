import os
import sys

from mlflow import MlflowClient

client = MlflowClient(tracking_uri=os.environ["MLFLOW_TRACKING_URI"])
client.set_tag(sys.argv[1], "failure", sys.argv[2])
client.set_terminated(sys.argv[1], "FAILED")

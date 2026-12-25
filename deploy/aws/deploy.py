"""Put the model server on AWS Lambda. Needs Docker and a signed-in AWS CLI.

    docker build --platform linux/amd64 --provenance=false --sbom=false -t oil-spill-api:latest -f deploy/aws/Dockerfile .
    python deploy/aws/deploy.py

Run it again after a change to update the function in place. It prints the address for docs/models/manifest.json.
"""
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

REGION = "eu-north-1"
NAME = "oil-spill-api"
ROLE = NAME + "-role"
ORIGIN = "https://symooomzip.github.io"
SETTINGS = ["--memory-size", "3008", "--timeout", "30", "--environment",
            json.dumps({"Variables": {"ALLOWED_ORIGINS": ORIGIN, "PER_IP_PER_HOUR": "200"}})]
CORS = json.dumps({"AllowOrigins": [ORIGIN], "AllowMethods": ["GET", "POST"],
                   "AllowHeaders": ["content-type"], "MaxAge": 86400})
KEEP_NEWEST = json.dumps({"rules": [{"rulePriority": 1, "description": "Keep the newest image", "selection": {
    "tagStatus": "any", "countType": "imageCountMoreThan", "countNumber": 1}, "action": {"type": "expire"}}]})
TRUST = json.dumps({"Version": "2012-10-17", "Statement": [{
    "Effect": "Allow", "Principal": {"Service": "lambda.amazonaws.com"}, "Action": "sts:AssumeRole"}]})
AWS, DOCKER = shutil.which("aws"), shutil.which("docker")


def aws(*args, missing=None):
    """Run an AWS command. Returns None when it fails with the `missing` error."""
    done = subprocess.run([AWS, *args, "--region", REGION, "--output", "json", "--no-cli-pager"],
                          text=True, capture_output=True)
    if done.returncode:
        if missing and missing in done.stderr:
            return None
        raise SystemExit(done.stderr.strip())
    return json.loads(done.stdout) if done.stdout.strip() else {}


def push():
    """Upload the local image and return its exact address."""
    found = aws("ecr", "describe-repositories", "--repository-names", NAME, missing="RepositoryNotFoundException")
    repo = found["repositories"][0] if found else aws("ecr", "create-repository", "--repository-name", NAME)["repository"]
    aws("ecr", "put-lifecycle-policy", "--repository-name", NAME, "--lifecycle-policy-text", KEEP_NEWEST)
    uri = repo["repositoryUri"]
    token = aws("ecr", "get-authorization-token")["authorizationData"][0]["authorizationToken"]
    with tempfile.TemporaryDirectory() as folder:  # the login never reaches the normal Docker settings
        Path(folder, "config.json").write_text(json.dumps({"auths": {uri.split("/")[0]: {"auth": token}}}), "utf8")
        subprocess.run([DOCKER, "tag", f"{NAME}:latest", f"{uri}:latest"], check=True)
        subprocess.run([DOCKER, "--config", folder, "push", "--quiet", f"{uri}:latest"], check=True)
    image = aws("ecr", "describe-images", "--repository-name", NAME, "--image-ids", "imageTag=latest")["imageDetails"][0]
    return f"{uri}@{image['imageDigest']}"


def role():
    """The function may write its own logs and nothing else."""
    found = aws("iam", "get-role", "--role-name", ROLE, missing="NoSuchEntity")
    if not found:
        found = aws("iam", "create-role", "--role-name", ROLE, "--assume-role-policy-document", TRUST)
        aws("iam", "attach-role-policy", "--role-name", ROLE, "--policy-arn",
            "arn:aws:iam::aws:policy/service-role/AWSLambdaBasicExecutionRole")
        time.sleep(12)  # new roles take a moment to work
    return found["Role"]["Arn"]


def install(image):
    function = ["--function-name", NAME]
    if aws("lambda", "get-function-configuration", *function, missing="ResourceNotFoundException"):
        aws("lambda", "update-function-code", *function, "--image-uri", image)
        aws("lambda", "wait", "function-updated-v2", *function)
        aws("lambda", "update-function-configuration", *function, *SETTINGS)
        aws("lambda", "wait", "function-updated-v2", *function)
    else:
        aws("lambda", "create-function", *function, "--role", role(), "--package-type", "Image",
            "--architectures", "x86_64", "--code", f"ImageUri={image}", *SETTINGS)
        aws("lambda", "wait", "function-active-v2", *function)
    url = aws("lambda", "get-function-url-config", *function, missing="ResourceNotFoundException")
    if not url:
        url = aws("lambda", "create-function-url-config", *function, "--auth-type", "NONE", "--cors", CORS)
        for sid, action, extra in [
                ("public-url", "lambda:InvokeFunctionUrl", ["--function-url-auth-type", "NONE"]),
                ("url-only-invoke", "lambda:InvokeFunction", ["--invoked-via-function-url"])]:
            aws("lambda", "add-permission", *function, "--statement-id", sid, "--principal", "*", "--action", action, *extra)
    return url["FunctionUrl"]


if __name__ == "__main__":
    image = push()
    print("Uploaded the image.", flush=True)
    print("Address:", install(image))

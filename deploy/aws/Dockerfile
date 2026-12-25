# Build from the repository root: docker build -f deploy/aws/Dockerfile .
FROM public.ecr.aws/lambda/python:3.13
RUN pip install --no-cache-dir onnxruntime==1.32.0 numpy==2.4.4
COPY deploy/aws/models/*.onnx ${LAMBDA_TASK_ROOT}/models/
COPY deploy/aws/server.py ${LAMBDA_TASK_ROOT}/
CMD ["server.handler"]

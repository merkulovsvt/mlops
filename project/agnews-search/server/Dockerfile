FROM nvcr.io/nvidia/tritonserver:26.11-py3

RUN pip install --no-cache-dir --break-system-packages faiss-cpu==1.16.0

COPY model_repository /models
CMD ["tritonserver", "--model-repository=/models"]

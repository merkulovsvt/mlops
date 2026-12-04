import json

import faiss
import numpy as np
import triton_python_backend_utils as pb_utils

TOP_K = 5


class TritonPythonModel:
    def initialize(self, args):
        config = json.loads(args["model_config"])
        path = config["parameters"]["index_path"]["string_value"]
        self.dim = int(config["input"][0]["dims"][0])

        # индекс читается один раз при старте, эмбеддинги здесь не считаются
        self.index = faiss.read_index(path)
        if self.index.d != self.dim:
            raise ValueError(f"index dim {self.index.d} != EMBEDDING dim {self.dim}")
        print(f"loaded {path}: {self.index.ntotal} vectors, dim {self.index.d}", flush=True)

    def execute(self, requests):
        responses = []
        for request in requests:
            vector = pb_utils.get_input_tensor_by_name(request, "EMBEDDING").as_numpy()
            if vector.shape != (self.dim,) or not np.isfinite(vector).all():
                error = pb_utils.TritonError(f"EMBEDDING must be finite FP32[{self.dim}]")
                responses.append(pb_utils.InferenceResponse(error=error))
                continue

            query = np.array(vector, dtype=np.float32).reshape(1, -1)
            faiss.normalize_L2(query)
            _, ids = self.index.search(query, TOP_K)
            output = pb_utils.Tensor("NEIGHBOR_IDS", ids[0].astype(np.int64))
            responses.append(pb_utils.InferenceResponse(output_tensors=[output]))
        return responses

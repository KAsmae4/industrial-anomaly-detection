"""Export the bottle checkpoint and compare local CPU inference backends."""
from time import perf_counter

import numpy as np
import onnxruntime as ort
import torch

from benchmark import MEAN, OUT, STD, category_path, load_image, write_csv
from inspection_api import load_detector


class ExportModel(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model
        self.register_buffer("mean", MEAN)
        self.register_buffer("std", STD)

    def forward(self, image):
        result = self.model((image - self.mean) / self.std)
        return result.pred_score, result.anomaly_map


def timing(backend, predict, inputs, model_path):
    for _ in range(3):
        for item in inputs:
            predict(item)
    samples = []
    for _ in range(25):
        for item in inputs:
            start = perf_counter()
            predict(item)
            samples.append((perf_counter() - start) * 1000)
    return dict(backend=backend, runs=len(samples), median_ms=np.median(samples),
                p95_ms=np.percentile(samples,95), model_mib=model_path.stat().st_size/2**20)


@torch.inference_mode()
def main():
    torch.set_num_threads(2)
    directory = category_path("bottle") / "test"
    images = [load_image(directory / folder / "000.png")[None]
              for folder in ("good", "broken_large")]
    model, threshold, _ = load_detector("bottle")
    wrapper = ExportModel(model).eval()
    target = OUT / "deployment"
    target.mkdir(exist_ok=True)
    onnx_path = target / "bottle_patchcore_10.onnx"
    torch.onnx.export(wrapper, images[0], str(onnx_path), input_names=["image"],
                      output_names=["score", "map"], opset_version=17, dynamo=False)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(onnx_path), sess_options=options,
                                   providers=["CPUExecutionProvider"])
    def predict_onnx(image):
        return session.run(None, {"image": image.numpy()})

    for image in images:
        torch_score, torch_map = wrapper(image)
        ort_score, ort_map = predict_onnx(image)
        np.testing.assert_allclose(ort_score, torch_score.numpy(), rtol=1e-4, atol=1e-3)
        np.testing.assert_allclose(ort_map, torch_map.numpy(), rtol=1e-4, atol=1e-3)
        assert bool(ort_score.item() > threshold) == bool(torch_score.item() > threshold)
    checkpoint = OUT / "checkpoints" / "bottle_PatchCore_0.1.pt"
    rows = [timing("PyTorch CPU", wrapper, images, checkpoint),
            timing("ONNX Runtime CPU", predict_onnx, images, onnx_path)]
    write_csv(target / "backend_latency.csv", rows)
    for row in rows:
        print(row)


if __name__ == "__main__":
    main()

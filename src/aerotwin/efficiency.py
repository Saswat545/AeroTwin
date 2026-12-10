"""Export a trained logistic pipeline and compare native and ONNX CPU inference."""

import sys
import time
from pathlib import Path

import numpy as np

from .model import extract


def peak_rss_bytes():
    if sys.platform == "win32":
        import psutil
        return psutil.Process().memory_info().peak_wset
    import resource
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum if sys.platform == "darwin" else maximum * 1024


def p95(run, samples=100):
    run()
    values = []
    for _ in range(samples):
        start = time.perf_counter_ns()
        run()
        values.append((time.perf_counter_ns() - start) / 1e6)
    return float(np.percentile(values, 95))


def benchmark_onnx(detector, record, output: Path):
    import onnxruntime as ort
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import FloatTensorType

    sample = extract(record.filtered(), detector.reference, detector.mode, detector.physics)[0]
    sample = sample[None].astype("float32")
    estimator = detector.estimators[0]
    graph = convert_sklearn(estimator, initial_types=[("features", FloatTensorType([None, len(sample[0])]))],
                            options={id(estimator[-1]): {"zipmap": False}}, target_opset=17)
    output.write_bytes(graph.SerializeToString())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(output), sess_options=options, providers=["CPUExecutionProvider"])

    def native():
        return estimator.predict_proba(sample)

    def onnx():
        return session.run(None, {"features": sample})[1]

    np.testing.assert_allclose(native(), onnx(), atol=1e-5, rtol=1e-5)
    return dict(onnx_bytes=output.stat().st_size, logistic_native_p95_ms=p95(native),
                logistic_onnx_p95_ms=p95(onnx), peak_experiment_rss_bytes=peak_rss_bytes())

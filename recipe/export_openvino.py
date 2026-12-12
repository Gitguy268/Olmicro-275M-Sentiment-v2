import sys
from pathlib import Path

import openvino as ov

root = Path(sys.argv[1])
model = ov.convert_model(str(root / "onnx/model.onnx"))
ov.save_model(model, str(root / "openvino/model.xml"), compress_to_fp16=True)

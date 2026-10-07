import tensorflow as tf
from pathlib import Path

models_dir = Path("F:/SheAlert-Women-Safety-System/shealert_audio_pipeline/output/models")
for name in ["stage1_head_fp32.tflite", "stage1_head_fp16.tflite"]:
    p = models_dir / name
    data = p.read_bytes()
    interp = tf.lite.Interpreter(model_content=data)
    interp.allocate_tensors()
    # Check ops details if available
    try:
        ops = interp._get_ops_details()
        print(f"{name}: {len(ops)} ops")
        for i, op in enumerate(ops):
            print(f"  op {i}: {op.get('op_name', op)}")
    except Exception as e:
        print(f"{name} _get_ops_details error: {e}")
        # Try schema inspection or another method

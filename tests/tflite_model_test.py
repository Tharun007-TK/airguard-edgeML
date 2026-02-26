import numpy as np
import tensorflow as tf
import json
import time

# Load TFLite model
interpreter = tf.lite.Interpreter(model_path="./model_output/model_float32.tflite")
interpreter.allocate_tensors()

# Get input/output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

print("Input shape:", input_details[0]['shape'])
print("Input dtype:", input_details[0]['dtype'])
print("Output shape:", output_details[0]['shape'])

# Create dummy input (adjust size to your model input)
input_shape = input_details[0]['shape']
dummy_input = np.random.random_sample(input_shape).astype(np.float32)

# Set input tensor
interpreter.set_tensor(input_details[0]['index'], dummy_input)

# Measure inference time
start_time = time.time()
interpreter.invoke()
end_time = time.time()

# Get output
output_data = interpreter.get_tensor(output_details[0]['index'])

print("Prediction:", output_data)
print("Inference time (ms):", (end_time - start_time) * 1000)
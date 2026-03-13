import numpy as np
import tensorflow as tf

from train import soft_f1_loss

# Load original keras model
model = keras.models.load_model('model_output/best_model.h5', 
                                 custom_objects={'soft_f1_loss': soft_f1_loss})

# Load tflite model
interpreter = tf.lite.Interpreter(model_path="model_float32.tflite")
interpreter.allocate_tensors()

input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Create same test input
test_input = np.random.random_sample((1, 80)).astype(np.float32)

# Keras prediction
keras_pred = keras_model.predict(test_input)

# TFLite prediction
interpreter.set_tensor(input_details[0]['index'], test_input)
interpreter.invoke()
tflite_pred = interpreter.get_tensor(output_details[0]['index'])

print("Keras:", keras_pred)
print("TFLite:", tflite_pred)
print("Difference:", np.abs(keras_pred - tflite_pred))
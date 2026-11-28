import keras
import numpy as np


x = np.array([1,2,7,8], dtype=np.float32)
y = keras.ops.convert_to_tensor(x)

print(y)
print(y.device)
y = keras.ops.convert_to_tensor([6,2,5,4], dtype="float32")
print(y)


print(keras.backend.backend())

import tensorflow as tf
import numpy as np


x = np.array([1,2,7,8], dtype=np.float32)
y_constant = tf.convert_to_tensor(x)
y_variable = tf.Variable(x)
print(y_constant)
print(y_variable)

y_contant = tf.constant([6,2,5,4], dtype=tf.float32)
y_variable = tf.Variable([6,2,5,4], dtype=tf.float32)
print(y_constant)
print(y_variable)


from keras import Sequential, layers, Input
import tensorflow as tf

def build_discriminator():
	return Sequential([
    Input(shape=(32, 32, 3)),
    layers.Conv2D(16, 4, strides=2, padding="same"),
    layers.LeakyReLU(negative_slope=0.2),
    layers.Conv2D(32, 4, strides=2, padding="same"),
    layers.LeakyReLU(negative_slope=0.2),
    layers.Flatten(),
    layers.Dropout(0.25),
    layers.Dense(1)
])

def train_discriminator(generator, discriminator, real, z, optimizer, bce):
	generated = tf.stop_gradient(generator(z, training=False))

	with tf.GradientTape() as tape:
		real_grades = discriminator(real, training=True)
		generated_grades = discriminator(generated, training=True)
		loss_1 = bce(tf.ones_like(real_grades), real_grades)
		loss_0 = bce(tf.zeros_like(generated_grades), generated_grades)
		loss = (loss_1 + loss_0) / 2

	weights = discriminator.trainable_variables
	gradients = tape.gradient(loss, weights)
	optimizer.apply_gradients(zip(gradients, weights))
	return loss

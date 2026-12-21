from keras import Sequential, layers, Input
import tensorflow as tf

def build_generator(latent_dim : int):
	return Sequential([
		Input(shape=(latent_dim,)),
		layers.Dense(8 * 8 * 32, use_bias=False),
		layers.Reshape((8, 8, 32)),
		layers.BatchNormalization(),
		layers.LeakyReLU(negative_slope=0.2),
		layers.Conv2DTranspose(16, 4, strides=2, padding="same", use_bias=False),
		layers.BatchNormalization(),
		layers.LeakyReLU(negative_slope=0.2),
		layers.Conv2DTranspose(3, 4, strides=2, padding="same", activation="tanh"),
	])

def train_generator(generator, discriminator, z, optimizer, bce):
	with tf.GradientTape() as tape:
		generated = generator(z, training=True)
		grades = discriminator(generated, training=False)
		loss = bce(tf.ones_like(grades), grades)

	weights = generator.trainable_variables
	gradients = tape.gradient(loss, weights)
	optimizer.apply_gradients(zip(gradients, weights))
	return loss
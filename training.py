import tensorflow as tf

from generator import train_generator
from discriminator import train_discriminator

def train_gan(configuration, generator, discriminator, optimizer_G,
			  optimizer_D, bce, random_z, real):

	shape = (tf.shape(real)[0], configuration.latent_dim)
	z_D = random_z.normal(shape)
	z_G = random_z.normal(shape)

	loss_D = train_discriminator(
		generator,
		discriminator,
		real,
		z_D,
		optimizer_D,
		bce
	)

	loss_G = train_generator(
		generator,
		discriminator,
		z_G,
		optimizer_G,
		bce
	)

	return loss_D, loss_G

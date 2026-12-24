from time import perf_counter
import tensorflow as tf
import numpy as np
from generator import train_generator
from discriminator import train_discriminator

def train_gan(configuration, generator, discriminator, optimizer_G,
			  optimizer_D, bce, random_z, real):

	shape = (tf.shape(real)[0], configuration.latent_dim)
	z_D = random_z.normal(shape)
	z_G = random_z.normal(shape)

	if configuration.training_strategy == "simultaneous":
		return train_gan_simultaneously(
			generator, discriminator, real, z_D, z_G, optimizer_G, optimizer_D, bce
		)
	if configuration.training_strategy != "alternating":
		raise ValueError(f"Unknown training strategy: {configuration.training_strategy}")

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


def train_gan_simultaneously(generator, discriminator, real, z_D, z_G,
							 optimizer_G, optimizer_D, bce):
	generated_D = tf.stop_gradient(generator(z_D, training=False))

	# Compute both gradients before applying either optimizer update.
	with tf.GradientTape(persistent=True) as tape:
		real_grades = discriminator(real, training=True)
		generated_grades = discriminator(generated_D, training=True)
		loss_D = (
			bce(tf.ones_like(real_grades), real_grades)
			+ bce(tf.zeros_like(generated_grades), generated_grades)
		) / 2

		generated_G = generator(z_G, training=True)
		generator_grades = discriminator(generated_G, training=False)
		loss_G = bce(tf.ones_like(generator_grades), generator_grades)

	discriminator_gradients = tape.gradient(loss_D, discriminator.trainable_variables)
	generator_gradients = tape.gradient(loss_G, generator.trainable_variables)
	del tape

	optimizer_D.apply_gradients(zip(discriminator_gradients, discriminator.trainable_variables))
	optimizer_G.apply_gradients(zip(generator_gradients, generator.trainable_variables))
	return loss_D, loss_G


def train_model(configuration, train_set, generator, discriminator,
				optimizer_G, optimizer_D, bce):

	np.random.seed(configuration.seed)
	tf.random.set_seed(configuration.seed)

	random_z = tf.random.Generator.from_seed(configuration.seed)
	z_compare = random_z.normal((8, configuration.latent_dim))

	random = np.random.default_rng(configuration.seed)
	indexes = random.choice(len(train_set), size=configuration.training_samples, replace=False)
	images = train_set[indexes].astype("float32") * 2.0 - 1.0

	batches = tf.data.Dataset.from_tensor_slices(images)
	batches = batches.shuffle(len(images), seed=configuration.seed)
	batches = batches.batch(configuration.batch_size).prefetch(1)

	history_D = []
	history_G = []
	sample = {0: generator(z_compare, training=False).numpy()}
	training_start = perf_counter()
	for epoch in range(1, configuration.epochs + 1):
		epoch_start = perf_counter()
		mean_D, mean_G = 0.0, 0.0
		processed = 0

		for batch in batches:
			loss_D, loss_G = train_gan(
				configuration,
				generator,
				discriminator,
				optimizer_G,
				optimizer_D,
				bce,
				random_z,
				batch
			)
			mean_D += float(loss_D) * len(batch)
			mean_G += float(loss_G) * len(batch)
			processed += len(batch)

		history_D.append(mean_D / processed)
		history_G.append(mean_G / processed)

		if epoch in (5, 10, 25, 50) or epoch == configuration.epochs:
			sample[epoch] = generator(z_compare, training=False).numpy()
			now = perf_counter()
			print(f"================\n Model {configuration.name} | Epoka {epoch:3d} | D: {history_D[-1]:.3f} | G: {history_G[-1]:.3f} "
				  f"| Czas epoki: {now - epoch_start:.1f} s | Czas treningu: {now - training_start:.1f} s")
	return history_D, history_G, sample
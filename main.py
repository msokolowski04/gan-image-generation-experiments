import json
from pathlib import Path
from tempfile import mkdtemp

import tensorflow as tf
import numpy as np

from generator import build_generator
from discriminator import build_discriminator
from configuration import Configuration
from data import load_cifar10
from keras import optimizers, losses
from training import train_gan
from presentation import compare_samples, graph_losses

TRAINING_SAMPLES = 6000

def setup_training(configuration, train_set, generator, discriminator,
                   optimizer_G, optimizer_D, bce):

	np.random.seed(configuration.seed)
	tf.random.set_seed(configuration.seed)

	random_z = tf.random.Generator.from_seed(configuration.seed)
	z_compare = random_z.normal((8, configuration.latent_dim))

	random = np.random.default_rng(configuration.seed)
	indexes = random.choice(len(train_set), size=TRAINING_SAMPLES, replace=False)
	images = train_set[indexes].astype("float32") * 2.0 - 1.0

	batches = tf.data.Dataset.from_tensor_slices(images)
	batches = batches.shuffle(len(images), seed=configuration.seed)
	batches = batches.batch(configuration.batch_size).prefetch(1)

	history_D = []
	history_G = []
	sample = {0: generator(z_compare, training=False).numpy()}
	for epoch in range(1, configuration.epochs + 1):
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

		if epoch in (6, 25, 50, configuration.epochs):
			sample[epoch] = generator(z_compare, training=False).numpy()
			print(f"================\n Model {configuration.name} | Epoka {epoch:3d} | D: {history_D[-1]:.3f} | G: {history_G[-1]:.3f}")
	return history_D, history_G, sample


def save_results(configuration, generator, discriminator, optimizer_G, optimizer_D,
				 history_D, history_G):
	experiment_directory = Path("results") / str(configuration.name)
	experiment_directory.mkdir(parents=True, exist_ok=True)
	run_directory = Path(mkdtemp(prefix="run_", dir=experiment_directory))
	generator.save_weights(run_directory / "generator.weights.h5")
	discriminator.save_weights(run_directory / "discriminator.weights.h5")
	(run_directory / "results.json").write_text(json.dumps({
		"configuration": vars(configuration),
		"training_samples": TRAINING_SAMPLES,
		"optimizers": {"generator": optimizer_G.get_config(), "discriminator": optimizer_D.get_config()},
		"history": {"discriminator_loss": history_D, "generator_loss": history_G},
	}, indent=2, allow_nan=False), encoding="utf-8")

if __name__ == "__main__":
	(x_train, y_train), (x_test, y_test) = load_cifar10()

	optimizer_G = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
	optimizer_D = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
	bce = losses.BinaryCrossentropy(from_logits=True)

	configuration_1 = Configuration(
		latent_dim=32,
		epochs=50,
		batch_size=64,
		seed=42,
		name="GAN_01"
	)

	generator_1 = build_generator(configuration_1.latent_dim)
	discriminator_1 = build_discriminator()

	history_D1, history_G1, sample_1 = setup_training(
		configuration_1,
		x_train,
		generator_1,
		discriminator_1,
		optimizer_G,
		optimizer_D,
		bce
	)

	save_results(configuration_1, generator_1, discriminator_1, optimizer_G, optimizer_D, history_D1, history_G1)
	compare_samples(x_test, sample_1)
	graph_losses(history_D1, history_G1, len(history_D1))

	configuration_2 = Configuration(
		latent_dim=64,
		epochs=50,
		batch_size=64,
		seed=42,
		name="GAN_02"
	)

	generator_2 = build_generator(configuration_2.latent_dim)
	discriminator_2 = build_discriminator()
	optimizer_G = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
	optimizer_D = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)

	history_D2, history_G2, sample_2 = setup_training(
		configuration_2,
		x_train,
		generator_2,
		discriminator_2,
		optimizer_G,
		optimizer_D,
		bce
	)

	save_results(configuration_2, generator_2, discriminator_2, optimizer_G, optimizer_D, history_D2, history_G2)
	compare_samples(x_test, sample_2)
	graph_losses(history_D2, history_G2, len(history_D2))
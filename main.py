import matplotlib.pyplot as plt
from generator import build_generator
from discriminator import build_discriminator
from configuration import Configuration
from data import load_cifar10, save_results
from keras import optimizers, losses
from training import train_model
from presentation import compare_samples, graph_losses
from comparison import print_comparison

if __name__ == "__main__":
	(x_train, y_train), (x_test, y_test) = load_cifar10()

	optimizer_G = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
	optimizer_D = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
	bce = losses.BinaryCrossentropy(from_logits=True)

	configuration_1 = Configuration(
		latent_dim=32,
		epochs=100,
		batch_size=64,
		seed=42,
		training_samples=6000,
		name="GAN_01"
	)

	generator_1 = build_generator(configuration_1.latent_dim)
	discriminator_1 = build_discriminator()

	history_D1, history_G1, sample_1 = train_model(
		configuration_1,
		x_train,
		generator_1,
		discriminator_1,
		optimizer_G,
		optimizer_D,
		bce
	)

	save_results(configuration_1, generator_1, discriminator_1, optimizer_G, optimizer_D, history_D1, history_G1)

	configuration_2 = Configuration(
		latent_dim=64,
		epochs=100,
		batch_size=64,
		seed=42,
		training_samples=6000,
		name="GAN_02"
	)

	generator_2 = build_generator(configuration_2.latent_dim)
	discriminator_2 = build_discriminator()
	optimizer_G = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)
	optimizer_D = optimizers.Adam(learning_rate=0.0002, beta_1=0.5)

	history_D2, history_G2, sample_2 = train_model(
		configuration_2,
		x_train,
		generator_2,
		discriminator_2,
		optimizer_G,
		optimizer_D,
		bce
	)

	save_results(configuration_2, generator_2, discriminator_2, optimizer_G, optimizer_D, history_D2, history_G2)
	print_comparison([
		(configuration_1, history_D1, history_G1),
		(configuration_2, history_D2, history_G2),
	])
	compare_samples(x_test, [(configuration_1.name, sample_1), (configuration_2.name, sample_2)])
	graph_losses([
		(configuration_1.name, history_D1, history_G1),
		(configuration_2.name, history_D2, history_G2),
	])
	plt.show()
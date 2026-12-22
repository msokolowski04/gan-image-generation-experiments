class Configuration:
	def __init__(self, latent_dim, epochs, batch_size, seed, training_samples, name=None):
		self.latent_dim = latent_dim
		self.epochs = epochs
		self.batch_size = batch_size
		self.seed = seed
		self.training_samples = training_samples
		self.name = name


def print_comparison(models):
	print(f"\n{'Model':<16} {'Strategy':<14} {'Latent dim':>10} {'Epoki':>7} {'Batch':>7} {'Seed':>7} {'Strata D':>10} {'Strata G':>10}")
	for configuration, history_D, history_G in models:
		print(f"{configuration.name:<16} {configuration.training_strategy:<14} {configuration.latent_dim:>10} {configuration.epochs:>7} "
			  f"{configuration.batch_size:>7} {configuration.seed:>7} {history_D[-1]:>10.4f} {history_G[-1]:>10.4f}")

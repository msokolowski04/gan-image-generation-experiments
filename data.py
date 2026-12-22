from keras.datasets import cifar10
import json
from pathlib import Path
from tempfile import mkdtemp

def load_cifar10():
	(x_train, y_train), (x_test, y_test) = cifar10.load_data()
	x_train = x_train.astype('float32') / 255.0
	x_test = x_test.astype('float32') / 255.0
	#32x32
	return (x_train, y_train), (x_test, y_test)

def save_results(configuration, generator, discriminator, optimizer_G, optimizer_D,
				 history_D, history_G):
	experiment_directory = Path("results") / str(configuration.name)
	experiment_directory.mkdir(parents=True, exist_ok=True)
	run_directory = Path(mkdtemp(prefix="run_", dir=experiment_directory))
	generator.save_weights(run_directory / "generator.weights.h5")
	discriminator.save_weights(run_directory / "discriminator.weights.h5")
	(run_directory / "results.json").write_text(json.dumps({
		"configuration": vars(configuration),
		"training_samples": configuration.training_samples,
		"optimizers": {"generator": optimizer_G.get_config(), "discriminator": optimizer_D.get_config()},
		"history": {"discriminator_loss": history_D, "generator_loss": history_G},
	}, indent=2, allow_nan=False), encoding="utf-8")
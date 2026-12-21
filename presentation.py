import matplotlib.pyplot as plt


def compare_samples(test, samples):
	real_images = test[:8].astype("float32") * 2.0 - 1.0
	rows = [("Prawdziwe", real_images)]
	rows += [(f"Epoka {epoch}", images) for epoch, images in samples.items()]

	fig, axes = plt.subplots(len(rows), 8, figsize=(10, len(rows) * 1.25), layout="constrained")
	for row, (label, images) in zip(axes, rows):
		for axis, image in zip(row, images):
			axis.imshow(((image + 1.0) / 2.0).clip(0, 1))
			axis.set(xticks=[], yticks=[])
		row[0].set_ylabel(label, rotation=0, labelpad=34, va="center")
	plt.show()


def graph_losses(history_D, history_G, epochs):
	epoch_numbers = range(1, epochs + 1)

	plt.figure(figsize=(9, 4))
	plt.plot(epoch_numbers, history_D, label="Dyskryminator (D)")
	plt.plot(epoch_numbers, history_G, label="Generator (G)")
	plt.xlabel("Epoka")
	plt.ylabel("Średnia strata")
	plt.xlim(1, epochs)
	plt.legend()
	plt.tight_layout()
	plt.show()
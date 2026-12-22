import matplotlib.pyplot as plt


def compare_samples(test, models):
	real_images = test[:8].astype("float32") * 2.0 - 1.0
	epochs = sorted({epoch for _, samples in models for epoch in samples})
	row_count = len(epochs) + 1
	fig, axes = plt.subplots(row_count, 8 * len(models), figsize=(10 * len(models), row_count * 1.25),
							 squeeze=False, layout="constrained")
	for axis in axes.flat:
		axis.set_visible(False)
	for model_index, (name, samples) in enumerate(models):
		rows = [(0, "Prawdziwe", real_images)]
		rows += [(epochs.index(epoch) + 1, f"Epoka {epoch}", images) for epoch, images in samples.items()]
		start = model_index * 8
		axes[0, start + 3].set_title(name)
		for row_index, label, images in rows:
			for axis, image in zip(axes[row_index, start:start + 8], images):
				axis.set_visible(True)
				axis.imshow(((image + 1.0) / 2.0).clip(0, 1))
				axis.set(xticks=[], yticks=[])
			axes[row_index, start].set_ylabel(label, rotation=0, labelpad=34, va="center")


def graph_losses(models):
	fig, axes = plt.subplots(1, len(models), figsize=(9 * len(models), 4), squeeze=False, sharey=True)
	for axis, (name, history_D, history_G) in zip(axes[0], models):
		axis.plot(range(1, len(history_D) + 1), history_D, label="Dyskryminator (D)")
		axis.plot(range(1, len(history_G) + 1), history_G, label="Generator (G)")
		axis.set(title=name, xlabel="Epoka", ylabel="Średnia strata")
		axis.legend()
	fig.tight_layout()
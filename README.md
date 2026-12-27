# Fashion-MNIST classifiers

How much does it help to keep neighboring pixels together? I trained a dense network and a convolutional neural network (CNN) on the same ten clothing categories in TensorFlow/Keras.

## Results

Both notebooks evaluate on the same 10,000 test images. These are the saved outputs from one run of each model.

| Notebook | Image representation | Test accuracy | Test loss |
| --- | --- | ---: | ---: |
| [Dense network](FashionMnist_Dense_layer.ipynb) | 784 pixels in a vector | 88.42% | 0.3430 |
| [CNN](FashionMnist_CNN.ipynb) | 28 × 28 grayscale grid | **91.05%** | **0.2450** |

The CNN classified **263 more images correctly** in these runs. That's a difference of 2.63 percentage points. The validation splits, batch sizes and stopping rules also changed, so the comparison can't isolate the effect of convolutions alone.

## What changed between runs

- **Dense network.** The model flattens each image before two hidden layers with 128 and 64 units. It trained for 20 epochs with batches of 32 and a 20% validation split. The last cells plot the learning curves and confusion matrices.
- **CNN.** Two blocks with 32 and 64 filters use 3 × 3 convolutions, batch normalization, ReLU and max pooling. The classifier uses 128 hidden units and 50% dropout. Training used batches of 64, a 10% validation split and early stopping with the best validation weights restored.

Both models scale pixels to the range 0–1 and use Adam with sparse categorical cross-entropy.

## Run the notebooks

From a Python virtual environment in this folder, run

```bash
python -m pip install tensorflow jupyterlab numpy pandas matplotlib scikit-learn seaborn
python -m jupyterlab
```

Open either notebook and run the cells in order. Keras downloads Fashion-MNIST on the first run. Results can vary with initialization and shuffling.

**Try it.** In the CNN notebook, change `index = 123` and rerun the prediction cells. At index 123 the saved run correctly identifies an ankle boot.

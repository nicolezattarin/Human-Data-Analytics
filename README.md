<p align="center">
  <img src="assets/cover.png" alt="Cover: a microscope slide compressed and reconstructed by an autoencoder" width="100%" />
</p>

# Human Data Analytics

Deep learning notebooks and models developed for the Human Data Analytics course at the University of Padova. All of them use TensorFlow and Keras.

| Project | Task | Notebook |
| --- | --- | --- |
| [Image classification](#image-classification) | Recognize hand signs with a CNN | [`CNN_tf.ipynb`](CNN/CNN_tf.ipynb) |
| [Autoencoders](#autoencoders) | Reconstruct and denoise images of blood cells | [`CNN_autoencoders.ipynb`](CNNAutoencoders/CNN_autoencoders.ipynb) |
| [Recurrent networks](#recurrent-networks) | Classify time series | [`Recurrent_NN.ipynb`](RNNClassifier/Recurrent_NN.ipynb) |
| [Inception-v4](#inception-v4) | Build the network block by block | [`Inception_networks.ipynb`](inceptionV4/Inception_networks.ipynb) |

## Image classification

The [`CNN`](CNN) folder contains the same kind of convolutional classifier written in two ways:

- [`sequentialCNN.py`](CNN/sequentialCNN.py) uses the Keras `Sequential` class.
- [`modelCNN.py`](CNN/modelCNN.py) uses the Keras `Model` class.

The example dataset contains pictures of hand signs:

<p align="center">
  <img src="CNN/images/SIGNS.png" alt="Samples from the hand signs dataset" width="400" />
</p>

## Autoencoders

The [`CNNAutoencoders`](CNNAutoencoders) folder uses autoencoders to compress, reconstruct and denoise images. The dataset contains segmented cells from thin blood smear slides, collected by the Malaria Screener research activity.

<p align="center">
  <img src="CNNAutoencoders/images/malaria.png" alt="Samples from the malaria cell dataset" width="400" />
</p>

An encoder compresses the image into a short code, and a decoder rebuilds the image from that code:

<p align="center">
  <img src="CNNAutoencoders/images/autoencoder_images.png" alt="Structure of an autoencoder" width="400" />
</p>

**Linear autoencoder.** The first model works much like a principal component analysis. For an image of size (N, M):

- Encoder: flatten, then dense (`code_size`)
- Decoder: dense (N x M), then reshape to (N, M)

<p align="center">
  <img src="CNNAutoencoders/images/PCAReconstruct.png" alt="Images reconstructed by the linear autoencoder" width="400" />
</p>

**Convolutional autoencoder.** The second model replaces the dense layers with convolutions to improve the reconstruction:

<p align="center">
  <img src="CNNAutoencoders/images/CNNreconstruct.png" alt="Images reconstructed by the convolutional autoencoder" width="400" />
</p>

## Recurrent networks

The [`RNNClassifier`](RNNClassifier) notebook covers the full pipeline for a time series: baseline wander removal, normalization, data loading with the TensorFlow Dataset API, and a recurrent classifier.

## Inception-v4

The [`inceptionV4`](inceptionV4) notebook builds the stem and the Inception-A, B and C blocks, then combines them into the full network.

<p align="center">
  <img src="inceptionV4/images/inceptionv4.png" alt="Inception-v4 architecture" width="400" />
</p>

## License

Released under the [MIT License](LICENSE).

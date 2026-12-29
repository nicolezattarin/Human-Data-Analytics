<p align="center">
  <img src="assets/cover.png" alt="Cover: a microscope slide compressed and reconstructed by an autoencoder" width="100%" />
</p>

# Human-Data-Analytics

Collection of resources developed for the Human Data Analytics course at the University of Padova.

In particular, projects concern data analysis by means of deep learning techniques.

## Overview

### [Convolutional Neural Networks](https://github.com/nicolezattarin/Human-Data-Analytics/tree/main/CNN)

We provide two different implementations of a CNN for image classification using tensorflow and keras. The first is based on using the sequential class from tensorflow, while the second relies on the model class. 

An example of a possible dataset on which this can be applied follows:

<p align="center">
  <img src="CNN/images/SIGNS.png" width="400" />
</p>

### [CNN-based autoencoder](https://github.com/nicolezattarin/Human-Data-Analytics/blob/main/CNNAutoencoders/CNN_autoencoders.ipynb) for image reconstruction and denoising

  We provide an implementation of a CNN-based autoencoder for image reconstruction and denoising.
  The dataset consists of segmented cells from the thin blood smear slide images from the Malaria Screener research activity, an example follows:

  <p align="center">
    <img src="CNNAutoencoders/images/malaria.png" width="400" />
  </p>

  The generic model structure is:

  <p align="center">
    <img src="CNNAutoencoders/images/autoencoder_images.png" width="400" />
  </p>


1. **Linear autoencoder**: first we train a linear autoencoder, working as a sort of PCA. The architecture for an image of size (N, M) and a given code_size is:
	
  * Encoder: flatten -> dense (code_size)
  * Decoder: dense (code_size) -> dense (N x M) -> reshape ((N, M))
		
An example of the reconstruction of the images follows:

<p align="center">
  <img src="CNNAutoencoders/images/PCAReconstruct.png" width="400" />
</p>

 2. **CNN autoencoder**: in order to increase performances we train a CNN autoencoder. An example of reconstruction follows:

  <p align="center">
    <img src="CNNAutoencoders/images/CNNreconstruct.png" width="400" />
  </p>

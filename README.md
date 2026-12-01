## Project Information
* **Creation date**: April 27, 2026
* **Context**: Master's Degree Project

## Overview
GPU image box-filtering project written in CUDA. It applies convolution filters to images and chains several kernels to build a complete **Canny Edge Detector**, which is the main goal of the project. It's also used to explore how techniques such as constant memory, shared memory and block size affect performance.

## Features
### Canny Edge Detector
* Full pipeline running on the GPU:
  * Grayscale conversion
  * Gaussian blur (5x5) to remove noise
  * Sobel filters and gradient magnitude and direction
  * Non-maximum suppression along the gradient direction
  * Double threshold, classifying pixels as strong, weak or irrelevant
  * Hysteresis, promoting weak pixels connected to strong ones
  * Optional outline step for thicker, more defined edges
* Maximum value of the image obtained with a parallel reduction, used to set the thresholds
<p align = "center">
 <img width="300" height="240" alt="canny edge" src="https://github.com/user-attachments/assets/8de58ec9-6a6e-4c5c-940c-8fbf5566e1b0" />
 <img width="425" height="240" alt="canny edge" src="https://github.com/user-attachments/assets/a7eb448c-20d9-4f83-abbc-1b8a36037060" />
</p>

### Single filters
* Generic convolution kernel with border handling by clamping (edge values are repeated)
* Per-channel processing: the image is split into its RGB channels, filtered and recombined
* Included filters: Gaussian blur, Laplacian, sharpening, horizontal and vertical Sobel, edge detection and sharpness
<p align = "center">
 <img width="300" height="240" alt="laplacian" src="https://github.com/user-attachments/assets/d6cf18a0-d4eb-4207-80de-1ef1a792bc83" />
 <img width="300" height="240" alt="edge detection" src="https://github.com/user-attachments/assets/15dffd26-51f1-495c-a667-91095737019f" />
</p>

### Configurable behavior
* Switch between Canny Edge Detector and single filters by changing `#defines` in the source code
* Constant memory can be enabled or disabled
* Shared memory can be enabled or disabled independently for convolutions and for hysteresis/outline

### Performance Study
The project was used to compare optimization techniques on different image sizes and filters:

* **Constant memory:** slower than regular global memory on the test GPU, since modern caches already handle filter accesses well
* **Shared memory in convolutions:** big gains with large filters and images (up to ~23% faster with a 9x9 blur), but not worth it for small 3x3 filters, where the overhead of loading the halo outweighs its benefits
* **Shared memory in hysteresis and outline:** slower, for the same reason
* **Block size:** 16x16 gave the best results compared to 8x8 and 32x32
* **Scalability:** sublinear time growth, with larger images making better use of the GPU

## Technologies
* C++
* CUDA

## Requirements
* NVIDIA GPU with CUDA support
* [CUDA Toolkit](https://developer.nvidia.com/cuda/toolkit)

## Usage
* Open the project in Visual Studio with the CUDA Toolkit installed
* Run it with the input image as a command line argument
* To use a single filter instead of Canny, switch the corresponding `#define` in the source and pass the filter as an additional argument. Make sure that the variable FILTERSIZE matches the chosen filter.
* The filtered image is saved as `output`

## Disclaimer
I developed only the code in `func.cu`. The rest of the project was provided by the professor and is included only so it can run.

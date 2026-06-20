# Data Pipeline Setup
**Assigned to:** Saundariya

## 📍 Where you will work
All your code, notebooks, and temporary data should be stored inside the `saundariya_data_pipeline/` directory. 

## ❓ Why are we doing this?
Deep learning models are only as good as the data they are fed. The models Samruddhi and Jay are building need thousands of perfectly aligned "patches" (small squares of images, e.g., 256x256 pixels) to learn. If a thermal pixel does not perfectly align with the exact same RGB pixel physically on the ground, the AI will learn garbage. 

## 🛠️ How to do it (Technical Guide)

### 1. Downloading the Data
- **Tool:** You can use `earthexplorer.usgs.gov` or the `pystac-client` in Python to fetch Landsat 9 Level-2 data.
- **Bands needed:** B2 (Blue), B3 (Green), B4 (Red), B10 (Thermal IR).

### 2. Merging & Downscaling
- **Libraries needed:** `rasterio`, `numpy`, `cv2` (OpenCV).
- **RGB Image:** Read B4, B3, B2 using `rasterio`, stack them using `numpy.dstack()`.
- **Downscaling:** The jury specified exact downscaling factors. Use `cv2.resize()` or `rasterio.enums.Resampling.bilinear`:
  - **Branch 1:** Downscale RGB by 3.3x to simulate 100m resolution.
  - **Branch 2:** Downscale TIR B10 by 3.3x to simulate 100m resolution.
  - **Branch 3:** Downscale TIR B10 by 6.7x to simulate 200m resolution.

### 3. Creating Patches
- Satellite images are massive (e.g., 8000x8000). Models crash if fed the whole thing.
- Write a Python script using a sliding window approach to crop these massive arrays into smaller `256x256` arrays.
- **Crucial:** When you take a 256x256 crop of the 200m TIR image, you must take the *exact corresponding geographic crop* of the 100m TIR and 100m RGB images.
- **Saving:** Save these matched patches as `.npy` files or a combined `.h5` file so PyTorch can load them instantly during training.

### Next Steps:
Create a `dataset.py` in your folder with a PyTorch `Dataset` class that loads these arrays and returns them!

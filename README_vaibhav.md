# Integration, Evaluation & Physics
**Assigned to:** Vaibhav

## 📍 Where you will work
Your code will span across the `vaibhav_integration_evaluation/` folder, but you will be importing files from Samruddhi and Jay's folders. 

## ❓ Why are we doing this?
The jury isn't going to grade fragmented pieces of code. They want a single, executable pipeline that spits out results, along with mathematical proof (metrics) that the results are good. Furthermore, the **Physics-Informed Bonus** is what will separate this team from the others and win the hackathon.

## 🛠️ How to do it (Technical Guide)

### 1. End-to-End Pipeline
- Create a master script `run_inference.py`.
- **Workflow:**
  1. Load a raw 200m TIR `.tif` file using `rasterio`.
  2. Convert it to a PyTorch tensor.
  3. Pass it through `samruddhi_super_resolution/model.py` -> returns a 100m TIR tensor.
  4. Pass that tensor through `jay_colorization/model.py` -> returns a 100m RGB tensor.
  5. Save the output to disk as a `.tif` image.
- Measure the time it takes using Python's `time` module to prove "low inference time".

### 2. Evaluation Metrics
- **PSNR & SSIM:** Use `skimage.metrics.peak_signal_noise_ratio` and `skimage.metrics.structural_similarity`.
- **FID:** FID is harder to calculate from scratch. Use the `torchmetrics.image.fid.FrechetInceptionDistance` library. It requires passing large batches of real and generated images through an InceptionV3 network.

### 3. The Bonus: Physics-Informed Modeling
- **The Concept:** Neural networks only know pixels. They don't know physics. You need to teach them physics.
- **The Application:** Thermal radiation follows physical laws (like Stefan-Boltzmann law or emissivity properties). Water has a very specific thermal emissivity compared to concrete.
- **How to implement:** Create a custom PyTorch loss function `physics_loss(pred_rgb, input_tir)`. 
  - For example, if a pixel in `input_tir` indicates a specific temperature range known to be water, but the `pred_rgb` model colors it brown (dirt), the `physics_loss` heavily penalizes the model. 
  - Give this loss function to Jay so he can add it to his Pix2Pix training loop!

### Next Steps:
Create `evaluate.py` and write the functions to calculate PSNR and SSIM on two dummy numpy arrays so it's ready when the models are done. Start researching Thermal Emissivity of Landsat bands for your physics loss!

# Super-Resolution Model
**Assigned to:** Samruddhi

## 📍 Where you will work
All your model architectures, training scripts, and weight files should be saved in the `samruddhi_super_resolution/` directory.

## ❓ Why are we doing this?
Thermal sensors on satellites often capture images at lower resolutions than visible cameras. The jury wants us to take a highly pixelated 200m Thermal (TIR) image and enhance it to 100m before we attempt to colorize it. This ensures the structural details (edges of buildings, roads, coastlines) are sharp.

## 🛠️ How to do it (Technical Guide)

### 1. Model Architecture Selection
- **Libraries needed:** `torch`, `torchvision`.
- Since the jury prioritizes **"Low inference time"**, heavy diffusion models might be too slow.
- **Recommendation:** Start with **ESRGAN** (Enhanced Super-Resolution Generative Adversarial Network) or **SwinIR** (a lightweight transformer for image restoration).
- Your network needs to take a 1-channel tensor (TIR 200m) and output a 1-channel tensor (TIR 100m) that is exactly 2x the height and width of the input.

### 2. Loss Functions
- Don't just use standard Mean Squared Error (MSE). MSE causes blurry images.
- To maximize the jury's metrics, implement **SSIM Loss** (Structural Similarity). This forces the model to care about sharp edges and textures, not just pixel intensity.
- `Loss = 0.5 * MSE_Loss + 0.5 * (1 - SSIM_Loss)` is a great starting point.

### 3. Training Loop
- Import the DataLoader from Saundariya's `saundariya_data_pipeline` folder.
- You will only use the `200m TIR` patches (Input) and `100m TIR` patches (Ground Truth Target).
- Train the model until the PSNR curve flattens. Save the model weights (`sr_model.pth`).

### Next Steps:
Create a `train.py` and `model.py` in your folder. Build a dummy model that simply upscales an array by 2x using interpolation, just to make sure your training loop works!

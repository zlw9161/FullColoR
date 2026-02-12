# Import core libraries for PSD parsing and PNG saving
from psd_tools import PSDImage
from PIL import Image

# Set your PSD input path and PNG output path
psd_path = "../art/TXTP/white_horse/白马笼头100X100原始稿.psd"
png_path = "../art/TXTP/white_horse/白马笼头100X100原始稿.png"

# Load PSD file and composite all layers
psd = PSDImage.open(psd_path)
image = psd.composite()

# Save as PNG image
image.save(png_path, "PNG")

print(f"PSD converted to PNG successfully! Saved to {png_path}")

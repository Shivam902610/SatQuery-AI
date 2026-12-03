
import rasterio
import numpy as np
from PIL import Image

image_path = "data/buildings/spacenet2_paris/images/SN2_buildings_train_AOI_3_Paris_PS-RGB_img1235.tif"

with rasterio.open(image_path) as src:
    image = src.read([1, 2, 3]).astype(np.float32)

    for i in range(3):
        low, high = np.percentile(image[i], [2, 98])
        image[i] = np.clip((image[i] - low) / (high - low + 1e-6) * 255, 0, 255)

    image = np.moveaxis(image, 0, -1).astype(np.uint8)

Image.fromarray(image).save("building_test.png")

print("Saved building_test.png")

import os
import random
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.preprocessing.image import load_img, img_to_array

from data import IMG_HEIGHT, IMG_WIDTH

CLASSNAMES = [
    "battery", "biological", "brown-glass", "cardboard",
    "clothes",  "green-glass", "metal",      "paper",
    "plastic",  "shoes",       "trash",      "white-glass",
]
 
CATEGORY_MAP = {
    "battery":     "trash",
    "biological":  "compost",
    "brown-glass": "recycle",
    "cardboard":   "recycle",
    "clothes":     "trash",
    "green-glass": "recycle",
    "metal":       "recycle",
    "paper":       "recycle",
    "plastic":     "recycle",
    "shoes":       "trash",
    "trash":       "trash",
    "white-glass": "recycle",
}

def predict_image(path: str, model, classnames=CLASSNAMES):
    img = load_img(path, target_size=(IMG_HEIGHT, IMG_WIDTH))
    img_array = img_to_array(img)/255.0
    img_array = np.expand_dims(img_array, 0)

    pred = model.predict(img_array, verbose=0)
    index = np.argmax(pred[0])
    fine_label = classnames[index]
    main_category = CATEGORY_MAP[fine_label]
    confidence = np.max(pred[0])

    return fine_label, main_category, confidence, img_array[0]

def test_random_images(num_samples=6):
    plt.figure(figsize=(15,5))

    for i in range(num_samples):
      classname = random.choice(classnames)
      class_path = os.path.join(data_dir, classname)

      imgs = os.listdir(class_path)
      img_file = random.choice(imgs)
      img_path = os.path.join(class_path, img_file)

      fine, main, confidence, img_array = predict_image(img_path, model, classnames)

      plt.subplot(1, num_samples, i+1)
      plt.imshow(img_array)
      plt.axis('off')
      plt.title(f"{fine}\n{main}\n{confidence:.2f}")
    plt.show()
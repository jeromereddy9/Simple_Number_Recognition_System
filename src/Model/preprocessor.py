from src.Model.equaliser import EqualisationStrategy
import cv2
import numpy as np

class Preprocessor:
    def __init__(self,image_path, equalisation_strategy:EqualisationStrategy):
        self.image_path = image_path
        self.equalisation = equalisation_strategy

    def preprocess(self):
        # Read image from path into memory
        with open(self.image_path, 'rb') as f:
            img_bytes = np.frombuffer(f.read(), dtype=np.uint8)

        # Decode raw image byte data and convert to gray-scale
        img_matrix = cv2.imdecode(img_bytes, cv2.IMREAD_GRAYSCALE)

        # Equalise Image
        equalised_img = self.equalisation.equalise_img(img_matrix)

        cv2.imshow('img',equalised_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()





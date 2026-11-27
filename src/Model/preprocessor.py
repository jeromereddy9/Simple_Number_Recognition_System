from src.Model.equaliser import EqualisationStrategy
from abc import ABC, abstractmethod
import cv2
import numpy as np

class Preprocessor(ABC):
    def __init__(self,image_path, equalisation_strategy:EqualisationStrategy):
        self.image_path = image_path
        self.equalisation = equalisation_strategy

    def preprocess(self):
        # Read image from path into memory
        image = self.read_image(self.image_path)

        # Decode raw image byte data and convert to gray-scale
        img_matrix = self.decode_image(image)

        # Equalise Image
        equalised_img = self.equalise_image(img_matrix)

        # Return Equalised Image Matrix
        return equalised_img

    def read_image(self,path):
        with open(self.image_path, 'rb') as f:
            img_bytes = np.frombuffer(f.read(), dtype=np.uint8)

        return img_bytes

    def decode_image(self, img_bytes):
        img_matrix = cv2.imdecode(img_bytes, cv2.IMREAD_GRAYSCALE)
        return img_matrix

    def equalise_image(self, img_matrix):
        equalised_img = self.equalisation.equalise_img(img_matrix)
        return equalised_img

class PreprocessorV1(Preprocessor):
    def __init__(self,image_path, equalisation_strategy:EqualisationStrategy):
        super().__init__(image_path, equalisation_strategy)



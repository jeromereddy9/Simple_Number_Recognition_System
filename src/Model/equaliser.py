from typing import Protocol
import numpy as np
from cv2 import equalizeHist, createCLAHE

class EqualisationStrategy(Protocol):
    def equalise_img(self,img_matrix) -> np.ndarray: pass

class HistogramEqualisation(EqualisationStrategy):
    def equalise_img(self,img_matrix) -> np.ndarray:
        eq_img = equalizeHist(img_matrix)
        return eq_img

class ClACHEEqualisation(EqualisationStrategy):
    def equalise_img(self,img_matrix,clipLimit=2.0,tileGridSize=(2,2)) -> np.ndarray:
        clache = createCLAHE(clipLimit=clipLimit,tileGridSize=tileGridSize)
        eq_img = clache.apply(img_matrix)
        return eq_img
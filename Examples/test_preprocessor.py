from src.Model.preprocessor import PreprocessorV3
from src.Model.equaliser import ClACHEEqualisation
import cv2
from utils import path_builder

path = path_builder("Examples/Images/Number_3.jpeg")

p = PreprocessorV3(path,ClACHEEqualisation())

image_tensor = p.preprocess(200,240,40,255,erosion_itr=1)

display_img = image_tensor.squeeze().detach().cpu().numpy()

cv2.imshow("Processed Grayscale Tensor", display_img)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(display_img.shape)
from src.Model.equaliser import EqualisationStrategy
from typing import Protocol
import cv2
import numpy as np
from torchvision.transforms import v2
import torch as t

class Preprocessor(Protocol):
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
    def __init__(self,image_path,equalisation_strategy:EqualisationStrategy):
        super().__init__(image_path, equalisation_strategy)

    def resize_image(self,img_matrix,height,width):
        resized_img = cv2.resize(img_matrix,(width,height),interpolation=cv2.INTER_AREA)
        return resized_img

    def pad_image(self,img_matrix,pad_dims):
        padded_img = np.pad(img_matrix,pad_dims,'constant',constant_values=0)
        return padded_img

    def preprocess(self,height,width,pad_dims):
        # Read image from path into memory
        image = self.read_image(self.image_path)

        # Decode raw image byte data and convert to gray-scale
        img_matrix = self.decode_image(image)

        # Equalise Image
        equalised_img = self.equalise_image(img_matrix)

        # Resize Image
        resized_img = self.resize_image(equalised_img,height,width)

        # Pad image
        padded_img = self.pad_image(resized_img,pad_dims)

        # Return Padded Image Matrix
        return padded_img


class PreprocessorV2(Preprocessor):
    def __init__(self,image_path,equalisation_strategy:EqualisationStrategy):
        super().__init__(image_path, equalisation_strategy)

    def subject_isolation(self,img_matrix,lower_bound, upper_bound):

        mask = cv2.inRange(img_matrix, lower_bound, upper_bound)

        img_matrix[mask > 0] = 255

        return img_matrix

    def enhance_subject(self,image_matrix,upper_bound):
        mask = cv2.inRange(image_matrix, 0, upper_bound)

        image_matrix[mask > 0] = 0

        return image_matrix

    def resize_image(self,img_tensor, size=20):
        resized_img = v2.Resize(size=size)(img_tensor)
        return resized_img

    def pad_image(self,img_tensor,size):
        _,new_height, new_width = img_tensor.shape
        pad_height = (size - new_height)
        pad_width = (size - new_width)
        padding = [pad_height//2, pad_width//2,pad_height - (pad_height//2),pad_width - (pad_width//2)]

        return v2.functional.pad(img_tensor, padding, fill=1)


    def convert_to_tensor(self,img_matrix):
        return t.from_numpy(img_matrix).unsqueeze(0).float()/255.0


    def preprocess(self,size,lower_bound,upper_bound):
        # Read image from path into memory
        image = self.read_image(self.image_path)

        # Decode raw image byte data and convert to gray-scale
        img_matrix = self.decode_image(image)

        # Equalise Image
        equalised_img = self.equalise_image(img_matrix)

        # Isolate Subject
        isolated_img = self.subject_isolation(equalised_img,lower_bound,upper_bound)

        # Enhance Subject
        enhanced_img = self.enhance_subject(isolated_img,upper_bound=(lower_bound-1))

        # Convert to tensor
        img_tensor = self.convert_to_tensor(enhanced_img)

        # Resize Image
        resized_img = self.resize_image(img_tensor,size)

        # Pad Image
        padded_img = self.pad_image(resized_img,size)

        return padded_img


class PreprocessorV3(Preprocessor):
    def __init__(self,image_path,equalisation_strategy:EqualisationStrategy):
        super().__init__(image_path, equalisation_strategy)

    def subject_isolation(self,img_matrix,lower_bound, upper_bound):

        mask = cv2.inRange(img_matrix, lower_bound, upper_bound)

        img_matrix[mask > 0] = 255

        return img_matrix

    def enhance_subject(self,image_matrix,upper_bound):
        mask = cv2.inRange(image_matrix, 0, upper_bound)

        image_matrix[mask > 0] = 0

        return image_matrix

    def remove_border_artifacts(self,img_matrix,lower_bound):
        mask = img_matrix <= lower_bound

        mask_uint8 = mask.astype(np.uint8) * 255

        h, w = mask_uint8.shape
        margin = 0

        contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            x, y, cw, ch = cv2.boundingRect(cnt)

            if x <= margin or y <= margin or (x + cw) >= (w - margin) or (y + ch) >= (h - margin):
                cv2.drawContours(mask_uint8, [cnt], -1, 0, thickness=cv2.FILLED)

        cleaned_img = img_matrix.copy()
        cleaned_img[mask_uint8 == 0] = 255

        return cleaned_img

    def find_largest_subject(self,img_matrix,lower_bound):
        mask = img_matrix <= lower_bound
        mask_unit8 = mask.astype(np.uint8)

        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask_unit8)

        if num_labels <= 1:
            return img_matrix

        largest = 1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
        largest_subject = (labels == largest).astype(np.uint8)

        new_img_matrix = img_matrix.copy()
        new_img_matrix[largest_subject == 0] = 255

        return new_img_matrix


    def crop_subject(self,img_matrix,lower_bound,margin):

        mask = img_matrix <= lower_bound
        y_indices, x_indices = np.where(mask)

        if len(x_indices) == 0:
            return img_matrix

        x0,x1 = x_indices.min(),x_indices.max()
        y0,y1 = y_indices.min(),y_indices.max()


        return img_matrix[max(y0-margin,0):y1+margin+1,max(x0-margin,0):x1+margin+1]

    def opening(self, img_matrix,kernel_size):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(kernel_size,kernel_size))
        return cv2.morphologyEx(img_matrix,cv2.MORPH_OPEN,kernel)

    def erode_image(self,img_matrix,kernel_size,erosion_itr):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(kernel_size,kernel_size))
        return cv2.erode(img_matrix,kernel,iterations=erosion_itr)

    def resize_image(self, img_tensor, target=20):
        _, h, w = img_tensor.shape
        scale = target / max(h, w)
        nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
        return v2.Resize(size=(nh, nw))(img_tensor)

    def pad_image(self,img_tensor,size=28):
        _, h, w = img_tensor.shape
        pad_h = max(0, size - h)
        pad_w = max(0, size - w)
        padding = [
            pad_w // 2,  # left
            pad_h // 2,  # top
            pad_w - pad_w // 2,  # right
            pad_h - pad_h // 2,  # bottom
        ]
        return v2.functional.pad(img_tensor, padding, fill=1)


    def convert_to_tensor(self,img_matrix):
        return t.from_numpy(img_matrix).unsqueeze(0).float()/255.0


    def preprocess(self,resize,pad_size,lower_bound,upper_bound,margin=10,kernel_size=7,erosion_itr=1):
        # Read image from path into memory
        image = self.read_image(self.image_path)

        # Decode raw image byte data and convert to gray-scale
        img_matrix = self.decode_image(image)

        # Equalise Image
        equalised_img = self.equalise_image(img_matrix)

        # Isolate Subject
        isolated_img = self.subject_isolation(equalised_img,lower_bound,upper_bound)

        # Enhance Subject
        enhanced_img = self.enhance_subject(isolated_img,upper_bound=(lower_bound-1))

        # Remove Border Artifacts
        cleaned_img = self.remove_border_artifacts(enhanced_img, lower_bound)

        # Find Largest Subject in image matrix
        largest_img = self.find_largest_subject(cleaned_img,lower_bound)

        # Crop subject
        crop_img = self.crop_subject(largest_img,lower_bound,margin)

        # Apply opening
        opening_img = self.opening(crop_img,kernel_size)

        # Apply dilation
        eroded_img = self.erode_image(opening_img,kernel_size,erosion_itr)

        # Convert to tensor
        img_tensor = self.convert_to_tensor(eroded_img)

        # Resize Image
        resized_img = self.resize_image(img_tensor,resize)

        # Pad Image
        padded_img = self.pad_image(resized_img,pad_size)

        return padded_img

class PreprocessorV3_1(PreprocessorV3):
    def __init__(self, image_path, equalisation_strategy: EqualisationStrategy, resize=20, pad_size=28, lower_bound=45,
                 upper_bound=255, margin=10, kernel_size=7, erosion_itr=1):
        super().__init__(image_path, equalisation_strategy)
        self.resize = resize
        self.pad_size = pad_size
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.margin = margin
        self.kernel_size = kernel_size
        self.erosion_itr = erosion_itr

    def preprocess(self):
        # Read image from path into memory
        image = self.read_image(self.image_path)
        # Decode raw image byte data and convert to gray-scale
        img_matrix = self.decode_image(image)

        # Equalise Image
        equalised_img = self.equalise_image(img_matrix)

        # Isolate Subject
        isolated_img = self.subject_isolation(equalised_img, self.lower_bound, self.upper_bound)

        # Enhance Subject
        enhanced_img = self.enhance_subject(isolated_img, upper_bound=(self.lower_bound - 1))

        # Remove Border Artifacts
        cleaned_img = self.remove_border_artifacts(enhanced_img, self.lower_bound)

        # Find Largest Subject in image matrix
        largest_img = self.find_largest_subject(cleaned_img, self.lower_bound)

        # Crop subject
        crop_img = self.crop_subject(largest_img, self.lower_bound, self.margin)

        # Apply opening
        opening_img = self.opening(crop_img, self.kernel_size)

        # Apply dilation
        eroded_img = self.erode_image(opening_img, self.kernel_size, self.erosion_itr)

        # Convert to tensor
        img_tensor = self.convert_to_tensor(eroded_img)

        # Resize Image
        resized_img = self.resize_image(img_tensor, self.resize)

        # Pad Image
        padded_img = self.pad_image(resized_img, self.pad_size)

        return padded_img





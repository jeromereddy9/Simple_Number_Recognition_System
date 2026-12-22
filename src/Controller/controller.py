from src.Model.preprocessor import PreprocessorV3_1
from src.Model.equaliser import ClACHEEqualisation
from src.Controller.classifier import ClassifierV1



_equaliser = ClACHEEqualisation()

def get_prediction(image_path,ckpt_path):
    preprocessor = PreprocessorV3_1(image_path, _equaliser)
    classifier = ClassifierV1(ckpt_path, preprocessor)
    return classifier.predict()
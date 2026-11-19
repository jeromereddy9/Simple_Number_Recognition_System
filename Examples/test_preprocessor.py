from src.Model.preprocessor import PreprocessorV1
from src.Model.equaliser import HistogramEqualisation, ClACHEEqualisation

p = PreprocessorV1("C:/Users/jerom/Documents/GitHub/Simple_Number_Recognition_System/Examples/Images/Number 3.jpeg",HistogramEqualisation())

image = p.preprocess()

print(image)
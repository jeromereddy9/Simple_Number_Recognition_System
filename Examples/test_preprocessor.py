from src.Model.preprocessor import Preprocessor
from src.Model.equaliser import HistogramEqualisation, ClACHEEqualisation

p = Preprocessor("C:/Users/jerom/Documents/GitHub/Simple_Number_Recognition_System/Examples/Images/Number 3.jpeg",HistogramEqualisation())

p.preprocess()


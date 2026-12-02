
from pathlib import Path
import unicodedata
import sklearn.model_selection


class DataPipe:
    def __init__(self):
        self.LoadData()
        self.CleanData()
        self.SplitData()

    def LoadData(self):
        FilePath = Path(__file__).parent / "TextTestDatei.txt"

        with open(FilePath, "r", encoding="utf-8") as InputFile:
            self.Data = InputFile.readlines()

    def CleanData(self):
        CleanedData = []

        for line in self.Data:
            line = line.strip()
            line = line.replace("\"", "")
            line = unicodedata.normalize("NFC", line)
            line = " ".join(line.split())

            if line:
                CleanedData.append(line)

        self.Data = CleanedData

    def SplitData(self):
        self.TrainData, self.ValidationData = (
            sklearn.model_selection.train_test_split(self.Data, test_size=0.2, random_state=42))


Pipeline = DataPipe()

print("Training:", Pipeline.TrainData)
print("Validation:", Pipeline.ValidationData)

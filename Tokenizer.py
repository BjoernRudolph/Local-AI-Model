from DataPipeline import Pipeline

class Tokenizer:

    def BuildVocabulary(self):
        self.TokenToID = {}
        self.IDToToken = {}
        self.TokenToID["UNK"] = 0
        self.IDToToken[0] = "UNK"
        for line in Pipeline.TrainData:
            for word in line.split():
                if word not in self.TokenToID:
                    self.TokenToID[word] = len(self.TokenToID)
                    self.IDToToken[self.TokenToID[word]] = word

    def EncodeTrainData(self):
        self.EncodedTrainData = []
        for line in Pipeline.TrainData:
            EncodedLine = []
            for word in line.split():
                EncodedLine.append(self.TokenToID.get(word, 0))
            self.EncodedTrainData.append(EncodedLine)

    def DecodeTrainData(self):
        self.DecodedTrainData = []
        for line in self.EncodedTrainData:
            DecodedLine = []
            for index in line:
                DecodedLine.append(self.IDToToken.get(index, "UNK"))
            self.DecodedTrainData.append(" ".join(DecodedLine))

    def EncodeValidationData(self):
        self.EncodedValidationData = []
        for line in Pipeline.ValidationData:
            EncodedLine = []
            for word in line.split():
                EncodedLine.append(self.TokenToID.get(word, 0))
            self.EncodedValidationData.append(EncodedLine)

    def DecodeValidationData(self):
        self.DecodedValidationData = []
        for line in self.EncodedValidationData:
            DecodedLine = []
            for index in line:
                DecodedLine.append(self.IDToToken.get(index, "UNK"))
            self.DecodedValidationData.append(" ".join(DecodedLine))


Tokenizer = Tokenizer()
Tokenizer.BuildVocabulary()
Tokenizer.EncodeTrainData()
Tokenizer.DecodeTrainData()
Tokenizer.EncodeValidationData()
Tokenizer.DecodeValidationData()
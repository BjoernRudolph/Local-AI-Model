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
                    for index, Word in enumerate(self.TokenToID):
                        print(index, Word)

    def Encode(self):
        self.EncodedData = []
        for line in Pipeline.TrainData:
            EncodedLine = []
            for word in line.split():
                EncodedLine.append(self.TokenToID.get(word, 0))
            self.EncodedData.append(EncodedLine)

    def Decode(self):
        self.DecodedData = []
        for line in self.EncodedData:
            DecodedLine = []
            for index in line:
                DecodedLine.append(self.IDToToken.get(index, "UNK"))
            self.DecodedData.append(" ".join(DecodedLine))


Tokenizer = Tokenizer()
Tokenizer.BuildVocabulary()
Tokenizer.Encode()
Tokenizer.Decode()

print(Tokenizer.EncodedData)
print(Tokenizer.DecodedData)
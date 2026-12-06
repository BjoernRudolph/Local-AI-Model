from Tokenizer import Tokenizer
import numpy as np

class Embedding:

    def __init__(self):
        self.VocabSize = len(Tokenizer.TokenToID)
        self.EmbeddingDim = 32

    def CreateEmbeddingMatrix(self):
        self.EmbeddingMatrix = np.random.randn(self.VocabSize, self.EmbeddingDim)

    def TrainingData(self):
        Context = 3
        self.ContextTrainWords = []
        self.TargetTrainWord = []

        for line in Tokenizer.EncodedTrainData:
            if len(line) > Context:
                for i in range(len(line) - Context):
                    self.ContextTrainWords.append(line[i:i + Context])
                    self.TargetTrainWord.append(line[i + Context])

    def GetTrainEmbedding(self):
        self.ContextTrainWordsEmbedded = []
        self.TargetTrainWordsEmbedded = []

        for index in self.ContextTrainWords:
            self.ContextTrainWordsEmbedded.append(self.EmbeddingMatrix[index])

    def ValidationData(self):
        Context = 3
        self.ContextValidationWords = []
        self.TargetValidationWord = []

        for line in Tokenizer.EncodedValidationData:
            if len(line) > Context:
                for i in range(len(line) - Context):
                    self.ContextValidationWords.append(line[i:i + Context])
                    self.TargetValidationWord.append(line[i + Context])

    def GetValidationEmbedding(self):
        self.ContextValidationWordsEmbedded = []
        self.TargetValidationWordEmbedded = []

        for index in self.ContextValidationWords:
            self.ContextValidationWordsEmbedded.append(self.EmbeddingMatrix[index])


Embedding = Embedding()
Embedding.CreateEmbeddingMatrix()
Embedding.TrainingData()
Embedding.GetTrainEmbedding()
Embedding.ValidationData()
Embedding.GetValidationEmbedding()
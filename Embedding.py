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
        self.ContextWords = []
        self.TargetWord = []

        for line in Tokenizer.EncodedData:
            if len(line) > Context:
                for i in range(len(line) - Context):
                    self.ContextWords.append(line[i:i + Context])
                    self.TargetWord.append(line[i + Context])

    def GetEmbedding(self):
        self.ContextWordsEmbedded = []
        self.TargetWordsEmbedded = []

        for index in self.ContextWords:
            self.ContextWordsEmbedded.append(self.EmbeddingMatrix[index])


Embedding = Embedding()
Embedding.CreateEmbeddingMatrix()
Embedding.TrainingData()
Embedding.GetEmbedding()
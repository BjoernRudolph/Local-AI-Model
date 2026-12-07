from Tokenizer import Tokenizer
import numpy as np

class Embedding:

    def __init__(self):
        self.VocabSize = Tokenizer.VocabSize
        self.EmbeddingDim = 32
        self.ContextSize = 3

    def CreateEmbeddingMatrix(self):
        self.EmbeddingMatrix = np.random.randn(self.VocabSize, self.EmbeddingDim) * 0.02

    def TrainingData(self):
        self.ContextTrainWords = []
        self.TargetTrainWord = []

        for line in Tokenizer.EncodedTrainData:
            if len(line) > self.ContextSize:
                for i in range(len(line) - self.ContextSize):
                    self.ContextTrainWords.append(line[i:i + self.ContextSize])
                    self.TargetTrainWord.append(line[i + self.ContextSize])

        self.ContextTrainWords = np.asarray(self.ContextTrainWords)
        self.TargetTrainWord = np.asarray(self.TargetTrainWord)

    def ValidationData(self):
        self.ContextValidationWords = []
        self.TargetValidationWord = []

        for line in Tokenizer.EncodedValidationData:
            if len(line) > self.ContextSize:
                for i in range(len(line) - self.ContextSize):
                    self.ContextValidationWords.append(line[i:i + self.ContextSize])
                    self.TargetValidationWord.append(line[i + self.ContextSize])

        self.ContextValidationWords = np.asarray(self.ContextValidationWords)
        self.TargetValidationWord = np.asarray(self.TargetValidationWord)

Embedding = Embedding()
Embedding.CreateEmbeddingMatrix()
Embedding.TrainingData()
Embedding.ValidationData()
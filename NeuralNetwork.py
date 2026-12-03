from Embedding import Embedding
from Tokenizer import Tokenizer
import numpy as np

class NeuralNetwork:
    def __init__(self):
        VocabSize = len(Tokenizer.TokenToID)
        self.Weight1 = np.random.randn(96, 128) * np.sqrt(2 / 96)
        self.Bias1 = np.zeros(128)
        self.Weight2 = np.random.randn(128, VocabSize) * np.sqrt(2 / (128 + VocabSize))
        self.Bias2 = np.zeros(VocabSize)

    def InputLayer(self):
        self.Input = Embedding.ContextWordsEmbedded
        self.Input = np.array(self.Input)
        Batch = self.Input.shape[0]
        self.Input = self.Input.reshape(Batch, 96)

    def HiddenLayer(self):
        self.HiddenData = self.Input @ self.Weight1 + self.Bias1
        self.HiddenData = np.maximum(0, self.HiddenData)
        print(np.shape(self.HiddenData))
        print(np.shape(self.Input))
        print(np.shape(self.Weight1))
        print(np.shape(self.Bias1))

    def OutputLayer(self):
        self.Logits = self.HiddenData @ self.Weight2 + self.Bias2
        print(np.shape(self.Logits))
        print(np.shape(self.HiddenData))
        print(np.shape(self.Weight2))
        print(np.shape(self.Bias2))

    def Softmax(self):
        exp_logits = np.exp(self.Logits - np.max(self.Logits, axis=1, keepdims=True))
        self.Probabilities = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        print(np.shape(self.Probabilities))


NeuralNetwork = NeuralNetwork()
NeuralNetwork.InputLayer()
NeuralNetwork.HiddenLayer()
NeuralNetwork.OutputLayer()
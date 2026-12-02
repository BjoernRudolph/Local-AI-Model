from Embedding import Embedding
import numpy as np

class NeuralNetwork:
    def __init__(self):
        self.Weight1 = np.random.randn(96, 128) * np.sqrt(2 / 96)
        self.Bias1 = np.zeros(128)

    def InputLayer(self):
        self.Input = Embedding.ContextWordsEmbedded
        self.Input = np.array(self.Input)
        Batch = self.Input.shape[0]
        self.Input = self.Input.reshape(Batch, 96)

    def HiddenLayer(self):
        self.NeuralData = self.Input @ self.Weight1 + self.Bias1
        self.NeuralData = np.maximum(0, self.NeuralData)
        print(np.shape(self.NeuralData))
        print(np.shape(self.Input))
        print(np.shape(self.Weight1))
        print(np.shape(self.Bias1))


NeuralNetwork = NeuralNetwork()
NeuralNetwork.InputLayer()
NeuralNetwork.HiddenLayer()
from Embedding import Embedding
from Tokenizer import Tokenizer
import numpy as np
import matplotlib.pyplot as plt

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
        self.Batch = self.Input.shape[0]
        self.Input = self.Input.reshape(self.Batch, 96)

    def HiddenLayer(self):
        self.HiddenRawData = self.Input @ self.Weight1 + self.Bias1
        self.HiddenData = np.maximum(0, self.HiddenRawData)

    def OutputLayer(self):
        self.Logits = self.HiddenData @ self.Weight2 + self.Bias2

    def Softmax(self):
        ExpLogits = np.exp(self.Logits - np.max(self.Logits, axis=1, keepdims=True))
        self.Probabilities = ExpLogits / np.sum(ExpLogits, axis=1, keepdims=True)

    def CrossEntropy(self):
        CorrectProbabilities = self.Probabilities[np.arange(self.Batch), Embedding.TargetWord]
        self.Loss = -np.mean(np.log(np.clip(CorrectProbabilities, 1e-12, 1.0)))

    def Backpropagation(self):
        self.GradLogits = self.Probabilities.copy()
        self.GradLogits[np.arange(self.Batch), Embedding.TargetWord] -= 1
        self.GradLogits /= self.Batch

        self.GradWeight2 = self.HiddenData.T @ self.GradLogits
        self.GradBias2 = np.sum(self.GradLogits, axis=0)

        self.GradHiddenData = self.GradLogits @ self.Weight2.T
        self.GradHiddenRawData = self.GradHiddenData * (self.HiddenRawData > 0)

        self.GradWeight1 = self.Input.T @ self.GradHiddenRawData
        self.GradBias1 = np.sum(self.GradHiddenRawData, axis=0)

    def UpdateParameters(self):
        LearningRate = 0.01
        self.Weight1 -= LearningRate * self.GradWeight1
        self.Bias1 -= LearningRate * self.GradBias1
        self.Weight2 -= LearningRate * self.GradWeight2
        self.Bias2 -= LearningRate * self.GradBias2

    def TrainStep(self):
            self.InputLayer()
            self.HiddenLayer()
            self.OutputLayer()
            self.Softmax()
            self.CrossEntropy()
            self.Backpropagation()
            self.UpdateParameters()

    def Train(self):
        Epoch = 0
        self.Loss = 1
        LossHistory = []
        while self.Loss > 0.01 and Epoch < 30000:
            self.TrainStep()

            Epoch += 1
            LossHistory.append(self.Loss)

            if Epoch % 1000 == 0:
                print(f"Epoch: {Epoch}, Loss: {self.Loss}")

        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("ParameterTraining")
        plt.plot(range(len(LossHistory)), LossHistory)
        plt.show()

        print(f"Epoch: {Epoch}, Loss: {self.Loss}")
        return self.Loss


NeuralNetwork = NeuralNetwork()
Loss = NeuralNetwork.Train()
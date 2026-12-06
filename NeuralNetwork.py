from DataPipeline import DataPipe
from Embedding import Embedding
from Tokenizer import Tokenizer
import numpy as np
import matplotlib.pyplot as plt
import unicodedata

class NeuralNetwork:
    def __init__(self):
        VocabSize = len(Tokenizer.TokenToID)
        self.Weight1 = np.random.randn(96, 128) * np.sqrt(2 / 96)
        self.Bias1 = np.zeros(128)
        self.Weight2 = np.random.randn(128, VocabSize) * np.sqrt(2 / (128 + VocabSize))
        self.Bias2 = np.zeros(VocabSize)

    def InputLayer(self):
        self.Input = np.array(self.Input)
        self.Batch = self.Input.shape[0]
        self.Input = self.Input.reshape(self.Batch, -1)

    def HiddenLayer(self):
        self.HiddenRawData = self.Input @ self.Weight1 + self.Bias1
        self.HiddenData = np.maximum(0, self.HiddenRawData)

    def OutputLayer(self):
        self.Logits = self.HiddenData @ self.Weight2 + self.Bias2

    def Softmax(self):
        ExpLogits = np.exp(self.Logits - np.max(self.Logits, axis=1, keepdims=True))
        self.Probabilities = ExpLogits / np.sum(ExpLogits, axis=1, keepdims=True)

    def CrossEntropy(self):
        CorrectProbabilities = self.Probabilities[np.arange(self.Batch), self.TargetWord]
        self.Loss = -np.mean(np.log(np.clip(CorrectProbabilities, 1e-12, 1.0)))

    def Backpropagation(self):
        self.GradLogits = self.Probabilities.copy()
        self.GradLogits[np.arange(self.Batch), self.TargetWord] -= 1
        self.GradLogits /= self.Batch

        self.GradWeight2 = self.HiddenData.T @ self.GradLogits
        self.GradBias2 = np.sum(self.GradLogits, axis=0)

        self.GradHiddenData = self.GradLogits @ self.Weight2.T
        self.GradHiddenRawData = self.GradHiddenData * (self.HiddenRawData > 0)

        self.GradWeight1 = self.Input.T @ self.GradHiddenRawData
        self.GradBias1 = np.sum(self.GradHiddenRawData, axis=0)
        self.GradInput = self.GradHiddenRawData @ self.Weight1.T
        self.GradEmbedding = self.GradInput.reshape(self.Batch, 3, 32)

    def UpdateParameters(self):
        LearningRate = 1
        EmbeddingLearningRate = 0.1
        self.Weight1 -= LearningRate * self.GradWeight1
        self.Bias1 -= LearningRate * self.GradBias1
        self.Weight2 -= LearningRate * self.GradWeight2
        self.Bias2 -= LearningRate * self.GradBias2
        np.add.at(Embedding.EmbeddingMatrix, self.BatchTokenIDs, - EmbeddingLearningRate * self.GradEmbedding)

    def TrainStep(self, BatchInput, BatchTarget):
            self.BatchTokenIDs = BatchInput
            self.Input = Embedding.EmbeddingMatrix[BatchInput]
            self.TargetWord = BatchTarget

            self.InputLayer()
            self.HiddenLayer()
            self.OutputLayer()
            self.Softmax()
            self.CrossEntropy()
            self.Backpropagation()
            self.UpdateParameters()

            return self.Loss

    def Train(self):
        Epochs = 100
        self.BatchSize = 64

        TrainInputs = np.asarray(Embedding.ContextTrainWords)
        TrainTargets = np.asarray(Embedding.TargetTrainWord)

        BatchAmount = len(TrainInputs)

        LossHistory = []

        for Epoch in range(Epochs):
            Indices = np.random.permutation(BatchAmount)
            EpochLoss = 0

            for Start in range(0, BatchAmount, self.BatchSize):
                BatchIndices = Indices[Start:Start + self.BatchSize]
                BatchInput = TrainInputs[BatchIndices]
                BatchTarget = TrainTargets[BatchIndices]
                BatchLoss = self.TrainStep(BatchInput, BatchTarget)
                EpochLoss += BatchLoss * len(BatchInput)

            EpochLoss /= BatchAmount
            LossHistory.append(EpochLoss)

            if (Epoch + 1) % 5 == 0:
                print(f"Epoch: {Epoch + 1}, Loss: {EpochLoss}")

        self.Loss = EpochLoss

        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("ParameterTraining")
        plt.plot(range(1, len(LossHistory) + 1), LossHistory)
        plt.show()

        return self.Loss

    def Evaluate(self):
        ValidationInputs = np.asarray(Embedding.ContextValidationWords)
        ValidationTargets = np.asarray(Embedding.TargetValidationWord)
        BatchAmount = len(ValidationInputs)
        BatchLoss = 0

        for Start in range(0, BatchAmount, self.BatchSize):
            BatchInput = ValidationInputs[Start:Start + self.BatchSize]
            BatchTarget = ValidationTargets[Start:Start + self.BatchSize]

            self.Input = Embedding.EmbeddingMatrix[BatchInput]
            self.TargetWord = BatchTarget

            self.InputLayer()
            self.HiddenLayer()
            self.OutputLayer()
            self.Softmax()
            self.CrossEntropy()

            BatchLenght = len(BatchInput)
            BatchLoss += self.Loss * BatchLenght

        BatchLoss /= BatchAmount
        self.Loss = BatchLoss
            
        return self.Loss

    def DiagnoseData(self):
        TrainTokens = sum(len(line) for line in Tokenizer.EncodedTrainData)
        ValidationTokens = sum(len(line) for line in Tokenizer.EncodedValidationData)

        UnknownTrain = sum(
            word == 0
            for line in Tokenizer.EncodedTrainData
            for word in line
        )

        UnknownValidation = sum(
            word == 0
            for line in Tokenizer.EncodedValidationData
            for word in line
        )

        TrainExamples = len(Embedding.ContextTrainWords)
        ValidationExamples = len(Embedding.ContextValidationWords)

        print("\n========== DATA DIAGNOSTICS ==========")

        print(f"Vocabulary Size: {len(Tokenizer.TokenToID)}")

        print(f"\nTraining Tokens: {TrainTokens}")
        print(f"Validation Tokens: {ValidationTokens}")

        print(f"\nUnknown Training Tokens: {UnknownTrain}")
        print(f"Unknown Validation Tokens: {UnknownValidation}")

        print(f"\nUnknown Training: {UnknownTrain / max(TrainTokens, 1) * 100:.2f}%")
        print(f"Unknown Validation: {UnknownValidation / max(ValidationTokens, 1) * 100:.2f}%")

        print(f"\nTraining Examples: {TrainExamples}")
        print(f"Validation Examples: {ValidationExamples}")

        print("======================================\n")

    def Generate(self, Text, GenerateAmount):
        Text = Text.strip()
        Text = Text.replace("\"", "")
        Text = unicodedata.normalize("NFC", Text)
        Text = " ".join(Text.split())

        EncodedText= []
        for word in Text.split():
            EncodedText.append(Tokenizer.TokenToID.get(word, 0))

        for i in range(GenerateAmount):
            Context = EncodedText[-3:]
            EmbeddedWords = Embedding.EmbeddingMatrix[Context]
            self.Input = EmbeddedWords.reshape(1, -1)

            self.HiddenLayer()
            self.OutputLayer()
            self.Softmax()

            NextToken = int(np.argmax(self.Probabilities[0]))
            EncodedText.append(NextToken)

        GeneratedText = []
        for index in EncodedText:
            GeneratedText.append(Tokenizer.IDToToken.get(index, "UNK"))

        return " ".join(GeneratedText)


NeuralNetwork = NeuralNetwork()
TrainLoss = NeuralNetwork.Train()
ValidationLoss = NeuralNetwork.Evaluate()
print("Training Loss: ", TrainLoss, "Validation Loss: ", ValidationLoss)
NeuralNetwork.DiagnoseData()
print(NeuralNetwork.Generate("Ich bin sehr", 20))
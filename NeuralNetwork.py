from Tokenizer import Tokenizer
from Embedding import Embedding
import numpy as np
import matplotlib.pyplot as plt
import unicodedata

class NeuralNetwork:
    def __init__(self):
        VocabSize = Tokenizer.VocabSize
        InputSize = Embedding.ContextSize * Embedding.EmbeddingDim

        self.Weight1 = np.random.randn(InputSize, 128) * np.sqrt(2 / InputSize)
        self.Bias1 = np.zeros(128)
        self.Weight2 = np.random.randn(128, VocabSize) * np.sqrt(2 / (128 + VocabSize))
        self.Bias2 = np.zeros(VocabSize)

        self.BatchSize = 64

    def InputLayer(self):
        self.Input = np.asarray(self.Input)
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
        self.GradEmbedding = self.GradInput.reshape(self.Batch, Embedding.ContextSize, Embedding.EmbeddingDim)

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

        TrainInputs = Embedding.ContextTrainWords
        TrainTargets = Embedding.TargetTrainWord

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
                print(f"Epoch: {Epoch + 1}, Loss: {EpochLoss:.4f}")

        self.Loss = EpochLoss

        plt.xlabel("Epochs")
        plt.ylabel("Loss")
        plt.title("ParameterTraining")
        plt.plot(range(1, len(LossHistory) + 1), LossHistory)
        plt.show()

        return self.Loss

    def Evaluate(self):
        ValidationInputs = Embedding.ContextValidationWords
        ValidationTargets = Embedding.TargetValidationWord

        BatchAmount = len(ValidationInputs)
        TotalLoss = 0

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

            TotalLoss += self.Loss * len(BatchInput)

        TotalLoss /= BatchAmount
            
        return TotalLoss

    def DiagnoseData(self):
        TrainTokens = sum(len(line) for line in Tokenizer.EncodedTrainData)
        ValidationTokens = sum(len(line) for line in Tokenizer.EncodedValidationData)

        TrainExamples = len(Embedding.ContextTrainWords)
        ValidationExamples = len(Embedding.ContextValidationWords)

        print("\n========== DATA DIAGNOSTICS ==========")

        print(f"Vocabulary Size: {Tokenizer.VocabSize}")

        print(f"\nTraining Tokens: {TrainTokens}")
        print(f"Validation Tokens: {ValidationTokens}")

        print(f"\nTraining Examples: {TrainExamples}")
        print(f"Validation Examples: {ValidationExamples}")

        print("======================================\n")

    def Generate(self, Text, GenerateAmount):
        Text = Text.strip()
        Text = Text.replace('"', "")
        Text = unicodedata.normalize("NFC", Text)
        Text = " ".join(Text.split())

        EncodedText = Tokenizer.Encode(Text)

        if len(EncodedText) < Embedding.ContextSize:
            raise ValueError("Der Prompt enthält zu wenige Tokens für den aktuellen ContextSize")

        for i in range(GenerateAmount):
            Context = EncodedText[-Embedding.ContextSize:]

            EmbeddedWords = Embedding.EmbeddingMatrix[Context]
            self.Input = EmbeddedWords.reshape(1, -1)

            self.HiddenLayer()
            self.OutputLayer()
            self.Softmax()

            NextToken = int(np.argmax(self.Probabilities[0]))
            EncodedText.append(NextToken)

        return Tokenizer.Decode(EncodedText, Errors="replace")

    def DiagnoseVocabulary(self):
        from collections import Counter

        TokenCounts = Counter(
            Token
            for Line in Tokenizer.EncodedTrainData
            for Token in Line
        )

        UnusedTokens = Tokenizer.VocabSize - len(TokenCounts)

        RareTokens = sum(
            1 for Count in TokenCounts.values()
            if Count < 5
        )

        print("\n========== VOCABULARY DIAGNOSTICS ==========")
        print(f"Vocabulary Size: {Tokenizer.VocabSize}")
        print(f"Used Tokens: {len(TokenCounts)}")
        print(f"Unused Tokens: {UnusedTokens}")
        print(f"Tokens appearing less than 5 times: {RareTokens}")
        print("============================================\n")


NeuralNetwork = NeuralNetwork()

TrainLoss = NeuralNetwork.Train()
ValidationLoss = NeuralNetwork.Evaluate()

print("Training Loss: ", TrainLoss)
print("Validation Loss: ", ValidationLoss)

NeuralNetwork.DiagnoseData()

print(NeuralNetwork.Generate("Ich bin sehr", 20))

NeuralNetwork.DiagnoseVocabulary()
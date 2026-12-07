from DataPipeline import Pipeline

class Tokenizer:
    def InitializeVocabulary(self):
        self.TokenToID = {}
        self.IDToToken = {}

        for i in range(256):
            self.TokenToID[bytes([i])] = i
            self.IDToToken[i] = bytes([i])

        self.VocabSize = 256
        self.Merges = []

    def PrepareTrainingSequences(self):
        self.TrainingSequences = []

        for line in Pipeline.TrainData:
            EncodedLine = line.encode("utf-8")
            EncodedLine = list(EncodedLine)
            self.TrainingSequences.append(EncodedLine)

    def CountPairs(self):
        self.PairCounts = {}

        for Sequence in self.TrainingSequences:
            for i in range(len(Sequence) - 1):
                Pair = (Sequence[i], Sequence[i + 1])
                self.PairCounts[Pair] = self.PairCounts.get(Pair, 0) + 1

        return self.PairCounts

    def MergePair(self, Pair, NewID):
        A = Pair[0]
        B = Pair[1]

        NewToken = self.IDToToken[A] + self.IDToToken[B]
        self.TokenToID[NewToken] = NewID
        self.IDToToken[NewID] = NewToken

        for SequenceIndex, Sequence in enumerate(self.TrainingSequences):
            NewSequence = []
            i = 0

            while i < len(Sequence):
                if i < len(Sequence) - 1 and Sequence[i] == A and Sequence[i + 1] == B:
                    NewSequence.append(NewID)
                    i += 2
                else:
                    NewSequence.append(Sequence[i])
                    i += 1

            self.TrainingSequences[SequenceIndex] = NewSequence

        self.Merges.append((A, B, NewID))
        self.VocabSize += 1

    def TrainBPE(self, NumMerges=2000):
        for i in range(NumMerges):
            PairCounts = self.CountPairs()
            if not PairCounts:
                break
            CommonPair = max(PairCounts, key=PairCounts.get)
            self.MergePair(CommonPair, self.VocabSize)

    def Encode(self, Text):
        Sequence = list(Text.encode("utf-8"))

        for A, B, NewID in self.Merges:
            NewSequence = []
            i = 0

            while i < len(Sequence):
                if i < len(Sequence) -1 and Sequence[i] == A and Sequence[i + 1] == B:
                    NewSequence.append(NewID)
                    i += 2
                else:
                    NewSequence.append(Sequence[i])
                    i += 1

            Sequence = NewSequence

        return Sequence

    def Decode(self, TokenIDs, Errors="strict"):
        Bytes = []

        for index in TokenIDs:
            Bytes.append(self.IDToToken[index])

        DecodedText = b"".join(Bytes).decode("utf-8", errors=Errors)

        return DecodedText

    def EncodeTrainData(self):
        self.EncodedTrainData = []

        for line in Pipeline.TrainData:
            self.EncodedTrainData.append(self.Encode(line))

    def EncodeValidationData(self):
        self.EncodedValidationData = []

        for line in Pipeline.ValidationData:
            self.EncodedValidationData.append(self.Encode(line))


Tokenizer = Tokenizer()
Tokenizer.InitializeVocabulary()
Tokenizer.PrepareTrainingSequences()
Tokenizer.TrainBPE()
Tokenizer.EncodeTrainData()
Tokenizer.EncodeValidationData()
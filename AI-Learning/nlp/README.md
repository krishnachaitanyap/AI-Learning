# Natural Language Processing (NLP)

Complete guide to NLP for AI engineers with executable code examples.

## 📑 Table of Contents

1. [Text Preprocessing](#text-preprocessing)
2. [Word Embeddings](#word-embeddings)
3. [Language Models](#language-models)
4. [Transformer Models](#transformer-models)
5. [Fine-tuning & RAG](#fine-tuning--rag)
6. [Code Examples](#code-examples)

---

## 1. Text Preprocessing

### 1.1 Tokenization

**Concept**: Split text into tokens (words, subwords, characters).

**Code Implementation**:

```python
import re
from collections import Counter
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from transformers import AutoTokenizer

# Simple tokenization
def simple_tokenize(text):
    return text.lower().split()

# NLTK tokenization
nltk.download('punkt')
text = "Hello world! How are you?"
tokens = word_tokenize(text)
print(tokens)  # ['Hello', 'world', '!', 'How', 'are', 'you', '?']

# Sentence tokenization
sentences = sent_tokenize("First sentence. Second sentence!")
print(sentences)

# Subword tokenization (BPE, WordPiece)
tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
tokens = tokenizer.tokenize("Hello world!")
print(tokens)  # ['hello', 'world', '!']
```

### 1.2 Text Cleaning

```python
import string

def clean_text(text):
    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))
    
    # Lowercase
    text = text.lower()
    
    # Remove extra whitespace
    text = ' '.join(text.split())
    
    return text

# Remove stopwords
from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

def remove_stopwords(tokens):
    return [token for token in tokens if token not in stop_words]
```

### 1.3 Stemming & Lemmatization

```python
from nltk.stem import PorterStemmer, WordNetLemmatizer
nltk.download('wordnet')

# Stemming
stemmer = PorterStemmer()
words = ["running", "runner", "ran"]
stems = [stemmer.stem(word) for word in words]
print(stems)  # ['run', 'runner', 'ran']

# Lemmatization
lemmatizer = WordNetLemmatizer()
lemmas = [lemmatizer.lemmatize(word, pos='v') for word in words]
print(lemmas)  # ['run', 'run', 'run']
```

---

## 2. Word Embeddings

### 2.1 Word2Vec

**Concept**: Learn dense vector representations of words.

**Code Implementation**:

```python
from gensim.models import Word2Vec
from gensim.models import KeyedVectors

# Train Word2Vec
sentences = [
    ['the', 'cat', 'sat', 'on', 'the', 'mat'],
    ['the', 'dog', 'ran', 'in', 'the', 'park'],
    ['the', 'cat', 'and', 'dog', 'played']
]

model = Word2Vec(sentences, vector_size=100, window=5, 
                 min_count=1, workers=4)

# Get word vector
vector = model.wv['cat']
print(f"Vector shape: {vector.shape}")

# Find similar words
similar = model.wv.most_similar('cat', topn=5)
print(similar)

# Load pre-trained Word2Vec
# wv = KeyedVectors.load_word2vec_format('GoogleNews-vectors-negative300.bin', binary=True)
```

### 2.2 GloVe

**Concept**: Global vectors for word representation.

```python
# Load pre-trained GloVe embeddings
def load_glove_embeddings(filepath):
    embeddings = {}
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            values = line.split()
            word = values[0]
            vector = np.array(values[1:], dtype='float32')
            embeddings[word] = vector
    return embeddings

# Usage
# glove_embeddings = load_glove_embeddings('glove.6B.100d.txt')
```

### 2.3 FastText

**Concept**: Word embeddings with subword information.

```python
from gensim.models import FastText

model = FastText(sentences, vector_size=100, window=5,
                 min_count=1, workers=4)

# Can handle out-of-vocabulary words
vector = model.wv['unknownword']
```

---

## 3. Language Models

### 3.1 N-gram Language Model

**Concept**: Predict next word based on previous n words.

```python
from collections import defaultdict

class NGramModel:
    def __init__(self, n=3):
        self.n = n
        self.ngrams = defaultdict(lambda: defaultdict(int))
        self.vocab = set()
    
    def train(self, corpus):
        for sentence in corpus:
            tokens = ['<START>'] * (self.n - 1) + sentence + ['<END>']
            self.vocab.update(tokens)
            
            for i in range(len(tokens) - self.n + 1):
                context = tuple(tokens[i:i+self.n-1])
                word = tokens[i+self.n-1]
                self.ngrams[context][word] += 1
    
    def predict(self, context):
        context = tuple(context[-self.n+1:])
        if context in self.ngrams:
            words = list(self.ngrams[context].keys())
            counts = list(self.ngrams[context].values())
            probs = np.array(counts) / sum(counts)
            return np.random.choice(words, p=probs)
        return '<UNK>'

# Usage
corpus = [['the', 'cat', 'sat'], ['the', 'dog', 'ran']]
model = NGramModel(n=3)
model.train(corpus)
print(model.predict(['the', 'cat']))
```

### 3.2 RNN Language Model

```python
import torch
import torch.nn as nn

class RNNLanguageModel(nn.Module):
    def __init__(self, vocab_size, embed_dim, hidden_dim, num_layers):
        super(RNNLanguageModel, self).__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.rnn = nn.LSTM(embed_dim, hidden_dim, num_layers, 
                          batch_first=True)
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x, hidden=None):
        x = self.embedding(x)
        out, hidden = self.rnn(x, hidden)
        out = self.fc(out)
        return out, hidden
```

---

## 4. Transformer Models

### 4.1 BERT

**Concept**: Bidirectional Encoder Representations from Transformers.

**Code Implementation**:

```python
from transformers import AutoModel, AutoTokenizer
import torch

# Load pre-trained BERT
model_name = 'bert-base-uncased'
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModel.from_pretrained(model_name)

# Tokenize text
text = "Hello, how are you?"
inputs = tokenizer(text, return_tensors='pt', padding=True, truncation=True)

# Get embeddings
with torch.no_grad():
    outputs = model(**inputs)
    embeddings = outputs.last_hidden_state
    print(f"Embeddings shape: {embeddings.shape}")  # [batch, seq_len, hidden_size]
```

### 4.2 GPT

**Concept**: Generative Pre-trained Transformer.

```python
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load GPT-2
tokenizer = GPT2Tokenizer.from_pretrained('gpt2')
model = GPT2LMHeadModel.from_pretrained('gpt2')

# Generate text
prompt = "The future of AI is"
inputs = tokenizer.encode(prompt, return_tensors='pt')

with torch.no_grad():
    outputs = model.generate(
        inputs,
        max_length=50,
        num_return_sequences=1,
        temperature=0.7,
        do_sample=True
    )

generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(generated_text)
```

### 4.3 T5 (Text-to-Text Transfer Transformer)

```python
from transformers import T5ForConditionalGeneration, T5Tokenizer

model_name = 't5-small'
tokenizer = T5Tokenizer.from_pretrained(model_name)
model = T5ForConditionalGeneration.from_pretrained(model_name)

# Text-to-text tasks
task = "summarize: "
text = "Your long text here..."
input_ids = tokenizer.encode(task + text, return_tensors='pt', max_length=512)

with torch.no_grad():
    outputs = model.generate(input_ids, max_length=100)
    
summary = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(summary)
```

---

## 5. Fine-tuning & RAG

### 5.1 Fine-tuning BERT for Classification

```python
from transformers import BertForSequenceClassification, Trainer, TrainingArguments
from datasets import Dataset

# Load model
model = BertForSequenceClassification.from_pretrained(
    'bert-base-uncased',
    num_labels=2
)

# Prepare data
def tokenize_function(examples):
    return tokenizer(examples['text'], padding='max_length', truncation=True)

dataset = Dataset.from_dict({'text': texts, 'label': labels})
tokenized_dataset = dataset.map(tokenize_function, batched=True)

# Training arguments
training_args = TrainingArguments(
    output_dir='./results',
    num_train_epochs=3,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    warmup_steps=500,
    weight_decay=0.01,
)

# Train
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
)

trainer.train()
```

### 5.2 LoRA (Low-Rank Adaptation)

**Concept**: Efficient fine-tuning with fewer parameters.

```python
from peft import LoraConfig, get_peft_model, TaskType

# LoRA configuration
lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,  # Rank
    lora_alpha=16,
    lora_dropout=0.1,
    target_modules=["query", "value"]
)

# Apply LoRA
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()  # Shows only LoRA params are trainable
```

### 5.3 RAG (Retrieval-Augmented Generation)

**Concept**: Combine retrieval and generation for better answers.

```python
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import FAISS
from langchain.llms import OpenAI
from langchain.chains import RetrievalQA

# Create embeddings
embeddings = HuggingFaceEmbeddings()

# Create vector store
documents = ["Document 1 text...", "Document 2 text..."]
vectorstore = FAISS.from_texts(documents, embeddings)

# Create RAG chain
llm = OpenAI(temperature=0)
qa_chain = RetrievalQA.from_chain_type(
    llm=llm,
    chain_type="stuff",
    retriever=vectorstore.as_retriever()
)

# Query
query = "What is the main topic?"
answer = qa_chain.run(query)
print(answer)
```

---

## 📚 References

### Books
- "Speech and Language Processing" by Jurafsky & Martin
- "Natural Language Processing with Python" by Bird, Klein, Loper

### Papers
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - Vaswani et al., 2017
- [BERT](https://arxiv.org/abs/1810.04805) - Devlin et al., 2018
- [GPT-3](https://arxiv.org/abs/2005.14165) - Brown et al., 2020
- [RAG](https://arxiv.org/abs/2005.11401) - Lewis et al., 2020

### YouTube Videos
- [NLP with Deep Learning](https://www.youtube.com/playlist?list=PLoROMvV7Bm0rMRJ2ri0K1tfn6H5Li3QCw) - Stanford CS224N
- [Transformers](https://www.youtube.com/watch?v=U0s0f995w14) - StatQuest
- [BERT Explained](https://www.youtube.com/watch?v=xI0HHN5XKDo) - CodeEmporium
- [GPT Explained](https://www.youtube.com/watch?v=kCc8FmEb1nY) - CodeEmporium

---

## 💻 Code Examples

See [examples/](../examples/) directory:
- `text_preprocessing.py` - Complete preprocessing pipeline
- `word2vec_training.py` - Train Word2Vec from scratch
- `bert_finetuning.py` - Fine-tune BERT for classification
- `rag_implementation.py` - RAG system implementation

---

## 🎯 Practice Exercises

1. Build a sentiment analysis model using BERT
2. Implement a text summarization system
3. Create a question-answering system with RAG
4. Fine-tune GPT-2 for domain-specific text generation
5. Build a named entity recognition (NER) model

---

**Next**: [Computer Vision Tutorial](../computer-vision/README.md)


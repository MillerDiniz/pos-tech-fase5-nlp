import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, SpatialDropout1D
from tensorflow.keras.callbacks import EarlyStopping
import matplotlib.pyplot as plt

# Baixar recursos do NLTK
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# 1. Carregar e Limpar os Dados
df = pd.read_csv('/home/ubuntu/upload/complaints-2026-03-29_00_09.csv', low_memory=False)

# Mapear colunas baseado na exploração
# Coluna 1: Product, Coluna 3: Issue, Coluna 5: Consumer complaint narrative
# O CSV tem cabeçalho, então vamos usar os nomes
narrative_col = 'Consumer complaint narrative'
product_col = 'Product'
issue_col = 'Issue'

# Filtrar apenas linhas com narrativa
df_clean = df.dropna(subset=[narrative_col]).copy()

# Limitar o dataset para agilizar o treinamento no sandbox (ex: 5000 amostras)
df_clean = df_clean.sample(min(5000, len(df_clean)), random_state=42)

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    if not isinstance(text, str):
        return ""
    # Remover pontuação e números, converter para minúsculas
    text = re.sub(r'[^a-zA-Z\s]', '', text).lower()
    # Tokenização simples e remoção de stopwords/lematização
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return " ".join(words)

print("Limpando textos...")
df_clean['cleaned_text'] = df_clean[narrative_col].apply(clean_text)

# 2. Criar Coluna de Sentimento (Regra Simples para este exemplo)
# Como o dataset é de reclamações (CFPB), a vasta maioria é negativa.
# Vamos considerar "Closed with monetary relief" ou termos positivos na narrativa como indícios de "Positivo" (resolvido/feedback)
# Caso contrário, "Negativo".
def classify_sentiment(row):
    text = str(row[narrative_col]).lower()
    response = str(row['Company response to consumer']).lower()
    # Regras heurísticas para "Positivo" (no contexto de reclamação resolvida ou feedback)
    positive_terms = ['thank you', 'resolved', 'satisfied', 'appreciated', 'great service']
    if any(term in text for term in positive_terms) or 'monetary relief' in response:
        return 'Positiva'
    return 'Negativa'

print("Classificando sentimentos...")
df_clean['sentimento'] = df_clean.apply(classify_sentiment, axis=1)

# 3. Preparação para Deep Learning
max_words = 5000
max_len = 100

tokenizer = Tokenizer(num_words=max_words, lower=True)
tokenizer.fit_on_texts(df_clean['cleaned_text'].values)
X = tokenizer.texts_to_sequences(df_clean['cleaned_text'].values)
X = pad_sequences(X, maxlen=max_len)

le = LabelEncoder()
Y = le.fit_transform(df_clean['sentimento'])

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# 4. Construção do Modelo Deep Learning (LSTM)
model = Sequential()
model.add(Embedding(max_words, 128, input_length=X.shape[1]))
model.add(SpatialDropout1D(0.2))
model.add(LSTM(64, dropout=0.2, recurrent_dropout=0.2))
model.add(Dense(1, activation='sigmoid'))

model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

print("Treinando o modelo...")
epochs = 5
batch_size = 64

history = model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size, 
                    validation_split=0.1, 
                    callbacks=[EarlyStopping(monitor='val_loss', patience=3, min_delta=0.0001)])

# 5. Avaliação
accr = model.evaluate(X_test, Y_test)
print('Test set\n  Loss: {:0.3f}\n  Accuracy: {:0.3f}'.format(accr[0],accr[1]))

# Salvar resultados para a apresentação
df_clean.to_csv('/home/ubuntu/processed_complaints.csv', index=False)

# Gerar visualização de sentimentos
sentiment_counts = df_clean['sentimento'].value_counts()
plt.figure(figsize=(8,6))
sentiment_counts.plot(kind='bar', color=['red', 'green'])
plt.title('Distribuição de Sentimentos')
plt.ylabel('Quantidade')
plt.savefig('/home/ubuntu/sentiment_distribution.png')

print("Processo concluído.")

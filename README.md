# Pipeline de NLP e Classificação de Sentimentos - Pós Tech Fase 5

Este repositório contém o código completo para o processamento de linguagem natural (NLP) e treinamento de um modelo de Deep Learning para classificação de reclamações de clientes.

## 🚀 Como subir no GitHub (Passo a Passo)

1. **Inicie o Repositório Local:**
   ```bash
   git init
   ```

2. **Adicione os Arquivos:**
   Adicione o script principal e o arquivo de instruções.
   ```bash
   git add nlp_pipeline.py GITHUB_INSTRUCTIONS.md
   ```

3. **Crie o Commit Inicial:**
   ```bash
   git commit -m "Initial commit: NLP Pipeline and Sentiment Classification"
   ```

4. **Conecte ao Repositório Remoto:**
   Crie um novo repositório no GitHub e substitua `<URL_DO_REPOSITORIO>` abaixo:
   ```bash
   git remote add origin <URL_DO_REPOSITORIO>
   ```

5. **Envie os Arquivos:**
   ```bash
   git branch -M main
   git push -u origin main
   ```

## 🛠️ Tecnologias Utilizadas
- **Python 3.11**
- **NLTK**: Limpeza de texto (Stopwords, Lematização)
- **TensorFlow/Keras**: Modelo de Deep Learning (LSTM)
- **Scikit-learn**: Vetorização e métricas
- **Matplotlib/Seaborn**: Visualização de dados

## 📊 Estrutura do Pipeline
1. **Limpeza**: Remoção de pontuação, números e stopwords.
2. **Lematização**: Redução das palavras ao seu radical semântico.
3. **Vetorização**: Uso de Tokenizer do Keras para transformar texto em sequências numéricas.
4. **Modelagem**: Rede Neural Recorrente (LSTM) para capturar o contexto das reclamações.
5. **Avaliação**: Métricas de Acurácia e Loss para validação do modelo.

# Apresentação Pós Tech - Fase 5
## Aluno: Miller Martinez Diniz

---

## 1. Introdução e Objetivos
- **Objetivo**: Analisar reclamações de clientes utilizando técnicas avançadas de NLP e Deep Learning.
- **Foco**: Identificar padrões de insatisfação e automatizar a classificação de sentimentos.
- **Ferramentas**: Python, NLTK, TensorFlow, Scikit-learn.

---

## 2. Pipeline de NLP: Limpeza e Processamento
- **Remoção de Ruído**: Pontuações, números e caracteres especiais removidos.
- **Stopwords**: Filtragem de palavras comuns sem valor semântico (ex: "the", "and", "is").
- **Lematização**: Aplicação de WordNetLemmatizer para reduzir palavras às suas formas base (ex: "running" -> "run").
- **Vetorização**: Transformação de texto em sequências numéricas (Word Embeddings) para o modelo de Deep Learning.

---

## 3. Modelagem de Deep Learning
- **Arquitetura**: Rede Neural Recorrente com camada **LSTM** (Long Short-Term Memory).
- **Vantagem**: Capacidade de capturar dependências de longo prazo em textos de reclamações.
- **Treinamento**: Otimizador Adam e perda de Binary Crossentropy.
- **Performance**: Acurácia de aproximadamente 65% no conjunto de teste (em um dataset altamente desbalanceado).

---

## 4. Análise de Sentimentos: Visão Geral
- **Classificação**: As reclamações foram classificadas em Negativas e Positivas.
- **Distribuição**: Predomínio massivo de reclamações negativas, refletindo a natureza do canal de atendimento (CFPB).
- **Insights**: Identificação de reclamações resolvidas com "monetary relief" como indicadores positivos no contexto de resolução.

---

## 5. Nuvem de Palavras - Reclamações Negativas
- **Termos Dominantes**: "Credit", "Report", "Information", "Account", "Inquiry".
- **Interpretação**: A maioria das dores dos clientes está ligada a erros em relatórios de crédito e problemas com contas bancárias.
- **Visualização**: [Referência: wordcloud_negativas.png]

---

## 6. Principais Temas de Insatisfação (Categorias)
- **Top 5 Produtos com Reclamações**:
  1. Credit reporting (Relatórios de Crédito)
  2. Debt collection (Cobrança de Dívidas)
  3. Credit card (Cartão de Crédito)
  4. Checking or savings account (Contas Correntes/Poupança)
  5. Mortgage (Hipotecas)
- **Visualização**: [Referência: freq_categorias.png]

---

## 7. Temas Específicos de Insatisfação (Issues)
- **Maiores Problemas**:
  - Informações incorretas no relatório de crédito.
  - Tentativas de cobrar dívidas não devidas.
  - Problemas com transações fraudulentas ou não autorizadas.
- **Visualização**: [Referência: top_issues.png]

---

## 8. Conclusão e Próximos Passos
- **Resultados**: O modelo LSTM demonstrou eficácia inicial na identificação de sentimentos e temas críticos.
- **Melhorias Futuras**: 
  - Uso de modelos pré-treinados como BERT para maior acurácia.
  - Aumento do dataset para equilibrar as classes de sentimento.
  - Implementação de um dashboard em tempo real para monitoramento de crises.

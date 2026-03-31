import pandas as pd

# Carregar o arquivo CSV
df = pd.read_csv('/home/ubuntu/upload/complaints-2026-03-29_00_09.csv', header=None)

# Mostrar as primeiras linhas e informações sobre as colunas
print("Primeiras 5 linhas:")
print(df.head())
print("\nInformações do DataFrame:")
print(df.info())

# Tentar identificar as colunas (baseado na estrutura do CFPB que parece ser a fonte)
# A estrutura comum do CFPB é: 
# Date received, Product, Sub-product, Issue, Sub-issue, Consumer complaint narrative, Company public response, Company, State, ZIP code, Tags, Consumer consent provided?, Submitted via, Date sent to company, Company response to consumer, Timely response?, Consumer disputed?, Complaint ID

# Vamos ver se a coluna 5 (índice 5) contém o texto da reclamação
print("\nExemplo da coluna 5 (Narrativa):")
print(df.iloc[:, 5].dropna().head())
